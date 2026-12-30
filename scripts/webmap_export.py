#!/usr/bin/env python3
"""
Static interactive world map exporter for ClassicAge 2.0 (GitHub Pages / any static host).
Pure Python 3 stdlib only (no Pillow/numpy/external dependencies).

Reads MapStore MAP2/MAP1 gzipped region files (dim0 / dim-1) and borders.txt,
writes crisp 512x512 RGBA PNG tiles, meta.json, .nojekyll, and a standalone index.html.
"""
import argparse
import concurrent.futures
import datetime
import gzip
import json
import os
import pathlib
import shutil
import struct
import sys
import tarfile
import tempfile
import urllib.parse
import urllib.request
import zlib

MAGIC_MAP2 = 0x4D415032
MAGIC_MAP1 = 0x4D415031
REGION_CHUNKS = 32
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
BORDER_COLOR_COUNT = 12


def png_chunk(chunk_type: bytes, data: bytes) -> bytes:
    crc = zlib.crc32(chunk_type)
    crc = zlib.crc32(data, crc) & 0xFFFFFFFF
    return struct.pack(">I", len(data)) + chunk_type + data + struct.pack(">I", crc)


def encode_png_512(argb_rows: bytearray) -> bytes:
    """Encodes a 512x512 RGBA buffer (already prefixed with filter byte 0 per row) to PNG."""
    ihdr = struct.pack(">IIBBBBB", 512, 512, 8, 6, 0, 0, 0)
    idat = zlib.compress(bytes(argb_rows), level=1)
    return PNG_SIGNATURE + png_chunk(b"IHDR", ihdr) + png_chunk(b"IDAT", idat) + png_chunk(b"IEND", b"")


def convert_region_file(args):
    """Converts one r.<rx>.<rz>.dat file into a 512x512 RGBA PNG file. Returns (rx, rz) or None."""
    dat_path, out_png, rx, rz = args
    try:
        with gzip.open(dat_path, "rb") as f:
            raw = f.read()
    except OSError:
        return None
    if len(raw) < 4:
        return None
    magic = struct.unpack_from(">I", raw, 0)[0]
    if magic != MAGIC_MAP2 and magic != MAGIC_MAP1:
        return None

    has_seq = magic == MAGIC_MAP2
    row_stride = 1 + 512 * 4
    rgba = bytearray(512 * row_stride)
    pos = 4
    total_len = len(raw)
    any_chunk = False

    for i in range(REGION_CHUNKS * REGION_CHUNKS):
        if pos >= total_len:
            return None
        present = raw[pos]
        pos += 1
        if present != 1:
            continue
        if has_seq:
            pos += 8
        if pos + 1024 > total_len:
            return None
        any_chunk = True
        dst_x = (i & 31) << 4
        dst_z_base = (i >> 5) << 4
        for lz in range(16):
            row_off = (dst_z_base + lz) * row_stride + 1 + dst_x * 4
            for lx in range(16):
                c = struct.unpack_from(">I", raw, pos)[0]
                pos += 4
                p = row_off + lx * 4
                rgba[p] = (c >> 16) & 0xFF
                rgba[p + 1] = (c >> 8) & 0xFF
                rgba[p + 2] = c & 0xFF
                rgba[p + 3] = (c >> 24) & 0xFF

    if not any_chunk:
        return None

    out_png.parent.mkdir(parents=True, exist_ok=True)
    out_png.write_bytes(encode_png_512(rgba))
    return [rx, rz]


def parse_borders(borders_file: pathlib.Path):
    if not borders_file.is_file():
        return []
    out = []
    for line in borders_file.read_text(encoding="utf-8", errors="replace").splitlines():
        parts = line.split("|", 5)
        if len(parts) != 6:
            continue
        try:
            bid = int(parts[0])
            dim = int(parts[1])
            color = int(parts[2])
            name = parts[3].strip()
            xs = []
            zs = []
            for pt in parts[5].split(";"):
                if not pt.strip():
                    continue
                x_s, z_s = pt.split(",", 1)
                xs.append(int(x_s))
                zs.append(int(z_s))
            if dim not in (0, -1) or len(xs) < 3 or color < 0 or color >= BORDER_COLOR_COUNT:
                continue
            out.append({"id": bid, "dim": dim, "color": color, "name": name, "xs": xs, "zs": zs})
        except ValueError:
            continue
    return out


def export_worldmap_dir(worldmap_dir: pathlib.Path, out_dir: pathlib.Path, title: str, spawn_x: int = 0, spawn_z: int = 0):
    if out_dir.exists():
        # Preserve .git and .github and scripts if exporting into an existing repo checkout
        for child in list(out_dir.iterdir()):
            if child.name in (".git", ".github", "scripts"):
                continue
            if child.is_dir():
                shutil.rmtree(child)
            else:
                child.unlink()
    out_dir.mkdir(parents=True, exist_ok=True)

    dims_meta = {"0": [], "-1": []}
    tasks = []
    task_dims = []

    for dim_id in (0, -1):
        dim_dir = worldmap_dir / f"dim{dim_id}"
        if not dim_dir.is_dir():
            continue
        for p in sorted(dim_dir.iterdir()):
            name = p.name
            if not (p.is_file() and name.startswith("r.") and name.endswith(".dat")):
                continue
            parts = name.split(".")
            if len(parts) != 4:
                continue
            try:
                rx = int(parts[1])
                rz = int(parts[2])
            except ValueError:
                continue
            out_png = out_dir / "tiles" / str(dim_id) / f"{rx}_{rz}.png"
            tasks.append((p, out_png, rx, rz))
            task_dims.append(str(dim_id))

    workers = max(2, min(8, (os.cpu_count() or 4)))
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        results = list(ex.map(convert_region_file, tasks))

    for dim_key, res in zip(task_dims, results):
        if res is not None:
            dims_meta[dim_key].append(res)

    dims_meta["0"].sort()
    dims_meta["-1"].sort()

    borders = parse_borders(worldmap_dir / "borders.txt")
    updated_at = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    meta = {
        "title": title,
        "updatedAt": updated_at,
        "spawn": {"x": spawn_x, "z": spawn_z},
        "dims": dims_meta,
        "borders": borders,
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    (out_dir / ".nojekyll").write_text("", encoding="utf-8")
    (out_dir / "index.html").write_text(INDEX_HTML, encoding="utf-8")
    print(f"Exported: dim0={len(dims_meta['0'])} tiles, dim-1={len(dims_meta['-1'])} tiles, borders={len(borders)}, updatedAt={updated_at}")


def load_ptero_env():
    env = {k: os.environ.get(k, "").strip() for k in ("PTERO_URL", "PTERO_SERVER_ID", "PTERO_API_KEY")}
    if all(env.values()):
        return env
    for candidate in (pathlib.Path(".secrets/ptero.env"), pathlib.Path.home() / ".classicage" / "ptero.env"):
        if candidate.is_file():
            for line in candidate.read_text(encoding="utf-8").splitlines():
                s = line.strip()
                if not s or s.startswith("#") or "=" not in s:
                    continue
                k, v = s.split("=", 1)
                k = k.strip()
                v = v.strip().strip('"').strip("'")
                if k in env and not env[k]:
                    env[k] = v
    missing = [k for k, v in env.items() if not v]
    if missing:
        raise SystemExit(f"ERROR: missing Pterodactyl env vars: {', '.join(missing)}")
    return env


def ptero_request(api_base: str, api_key: str, path: str, method: str = "GET", payload=None, timeout: int = 120):
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(
        f"{api_base}{path}",
        data=data,
        method=method,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Accept": "application/json",
            "Content-Type": "application/json",
            "User-Agent": "ClassicAge-MapExporter/1.0",
        },
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read()
        return json.loads(raw.decode("utf-8")) if raw else {}


def fetch_worldmap_from_ptero(level_name: str, dest_dir: pathlib.Path) -> pathlib.Path:
    env = load_ptero_env()
    api_base = f"{env['PTERO_URL'].rstrip('/')}/api/client/servers/{env['PTERO_SERVER_ID']}"
    api_key = env["PTERO_API_KEY"]
    root_path = f"/{level_name.strip('/')}"
    archive_name = None

    try:
        print(f"Compressing {root_path}/worldmap on hosting...")
        comp = ptero_request(api_base, api_key, "/files/compress", method="POST", payload={"root": root_path, "files": ["worldmap"]}, timeout=180)
        archive_name = comp["attributes"]["name"]
        dl_q = urllib.parse.quote(f"{root_path}/{archive_name}", safe="")
        dl_info = ptero_request(api_base, api_key, f"/files/download?file={dl_q}", method="GET", timeout=60)
        dl_url = dl_info["attributes"]["url"]

        archive_path = dest_dir / archive_name
        print(f"Downloading {archive_name}...")
        with urllib.request.urlopen(dl_url, timeout=180) as r, open(archive_path, "wb") as out:
            shutil.copyfileobj(r, out)

        extract_dir = dest_dir / "extracted"
        extract_dir.mkdir(parents=True, exist_ok=True)
        with tarfile.open(archive_path, "r:*") as tf:
            tf.extractall(extract_dir)

        wm_dir = extract_dir / "worldmap"
        if not wm_dir.is_dir():
            # Some panels extract contents directly at root
            wm_dir = extract_dir
        return wm_dir
    finally:
        if archive_name:
            try:
                ptero_request(api_base, api_key, "/files/delete", method="POST", payload={"root": root_path, "files": [archive_name]}, timeout=30)
                print(f"Deleted temporary archive {archive_name} from hosting.")
            except Exception as exc:
                print(f"WARNING: could not delete temporary archive {archive_name}: {exc}", file=sys.stderr)


INDEX_HTML = r"""<!doctype html>
<html lang="ru">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1,maximum-scale=1,user-scalable=no">
<title>ClassicAge 2.0 World Map</title>
<style>
:root{--bg:#121417;--panel:rgba(24,27,32,.92);--border:#3b414a;--txt:#e6e8ec;--muted:#9aa3af;--accent:#5eb8ff;}
*{box-sizing:border-box;margin:0;padding:0;}
html,body{width:100%;height:100%;overflow:hidden;background:var(--bg);color:var(--txt);font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;font-size:13px;}
#map{display:block;width:100%;height:100%;cursor:grab;touch-action:none;image-rendering:pixelated;}
#map.dragging{cursor:grabbing;}
.bar{position:fixed;top:12px;left:12px;right:12px;display:flex;align-items:center;justify-content:space-between;gap:8px;pointer-events:none;z-index:10;}
.group{display:flex;align-items:center;gap:6px;flex-wrap:wrap;pointer-events:auto;}
.chip{background:var(--panel);border:2px solid var(--border);color:var(--txt);padding:6px 10px;border-radius:4px;font-family:inherit;font-size:12px;cursor:pointer;user-select:none;box-shadow:0 2px 8px rgba(0,0,0,.45);}
.chip:hover{border-color:#697382;}
.chip.active{background:#24384a;border-color:var(--accent);color:#fff;}
.title{font-weight:700;cursor:default;letter-spacing:.3px;}
.coords{position:fixed;bottom:12px;left:12px;background:var(--panel);border:2px solid var(--border);padding:5px 10px;border-radius:4px;font-size:12px;color:var(--txt);pointer-events:none;z-index:10;display:flex;gap:12px;align-items:center;}
.zoombox{position:fixed;bottom:12px;right:12px;display:flex;flex-direction:column;gap:4px;z-index:10;}
.zoombox button{width:34px;height:34px;font-size:16px;font-weight:700;display:flex;align-items:center;justify-content:center;padding:0;}
.panel{position:fixed;top:56px;left:12px;width:270px;max-height:calc(100vh - 112px);overflow:auto;background:var(--panel);border:2px solid var(--border);border-radius:4px;padding:10px;z-index:11;display:none;box-shadow:0 6px 20px rgba(0,0,0,.55);}
.panel.open{display:block;}
.panel h3{font-size:12px;text-transform:uppercase;color:var(--muted);margin-bottom:8px;letter-spacing:.6px;}
.list-item{display:flex;align-items:center;justify-content:space-between;gap:8px;padding:6px 8px;border:1px solid transparent;border-radius:3px;cursor:pointer;}
.list-item:hover{background:rgba(255,255,255,.07);border-color:#444b56;}
.dot{width:10px;height:10px;border-radius:2px;flex:0 0 10px;border:1px solid rgba(0,0,0,.5);}
.muted{color:var(--muted);font-size:11px;line-height:1.4;}
@media(max-width:640px){.title{display:none;}.panel{width:calc(100vw - 24px);}.coords .upd{display:none;}}
</style>
</head>
<body>
<canvas id="map"></canvas>
<div class="bar">
  <div class="group">
    <span class="chip title" id="mapTitle">ClassicAge 2.0</span>
    <button class="chip active" id="btnDim0">Overworld</button>
    <button class="chip" id="btnDimN">Nether</button>
    <button class="chip active" id="btnBorders">Borders</button>
    <button class="chip" id="btnCities">Cities</button>
    <button class="chip" id="btnSpawn">Spawn</button>
  </div>
  <div class="group">
    <button class="chip" id="btnLang">RU</button>
  </div>
</div>
<div class="panel" id="citiesPanel"></div>
<div class="coords"><span id="coords">X: 0  Z: 0</span><span class="muted upd" id="updated"></span></div>
<div class="zoombox">
  <button class="chip" id="btnZoomIn">+</button>
  <button class="chip" id="btnZoomOut">&minus;</button>
</div>
<script>
(function(){
const COLORS=['#ff5555','#55ff55','#5555ff','#ffff55','#55ffff','#ff55ff','#ffaa00','#ffffff','#aaaaaa','#aa00aa','#00aaaa','#aa5500'];
const I18N={
  ru:{overworld:'Обычный мир',nether:'Незер',borders:'Границы',cities:'Города',spawn:'Спавн',noCities:'Городов в этом измерении нет.',updated:'Обновлено: '},
  en:{overworld:'Overworld',nether:'Nether',borders:'Borders',cities:'Cities',spawn:'Spawn',noCities:'No cities in this dimension.',updated:'Updated: '}
};
let lang=(navigator.language||'en').toLowerCase().startsWith('ru')?'ru':'en';
const t=k=>I18N[lang][k]||k;
const canvas=document.getElementById('map');
const ctx=canvas.getContext('2d');
let meta={title:'ClassicAge 2.0',updatedAt:'',spawn:{x:0,z:0},dims:{'0':[],'-1':[]},borders:[]};
let regionSets={'0':new Set(),'-1':new Set()};
let tiles=new Map();
let dim=0,camX=0,camZ=0,zoom=0.5,showBorders=true;
let dpr=window.devicePixelRatio||1;
let dragging=false,lastX=0,lastY=0,pinchDist=0;
let rafPending=false;
function scheduleDraw(){if(!rafPending){rafPending=true;requestAnimationFrame(()=>{rafPending=false;draw();});}}
function parseHash(){
  const h=location.hash.replace(/^#/,''); if(!h) return false;
  const p=new URLSearchParams(h); let ok=false;
  if(p.has('dim')){const d=parseInt(p.get('dim'),10);if(d===0||d===-1){dim=d;ok=true;}}
  if(p.has('x')){const x=parseFloat(p.get('x'));if(isFinite(x)){camX=x;ok=true;}}
  if(p.has('z')){const z=parseFloat(p.get('z'));if(isFinite(z)){camZ=z;ok=true;}}
  if(p.has('zoom')){const z=parseFloat(p.get('zoom'));if(isFinite(z)&&z>=0.0625&&z<=8){zoom=z;ok=true;}}
  return ok;
}
let hashT=null;
function saveHash(){
  clearTimeout(hashT);
  hashT=setTimeout(()=>{location.replace('#dim='+dim+'&x='+Math.round(camX)+'&z='+Math.round(camZ)+'&zoom='+Number(zoom.toFixed(3)));},200);
}
function resize(){
  dpr=window.devicePixelRatio||1;
  canvas.width=Math.floor(window.innerWidth*dpr);
  canvas.height=Math.floor(window.innerHeight*dpr);
  canvas.style.width=window.innerWidth+'px';
  canvas.style.height=window.innerHeight+'px';
  scheduleDraw();
}
window.addEventListener('resize',resize);
function updateStamp(){
  const el=document.getElementById('updated');
  if(!meta.updatedAt){el.textContent='';return;}
  try{
    const d=new Date(meta.updatedAt);
    el.textContent=t('updated')+d.toLocaleString(lang==='ru'?'ru-RU':'en-GB',{dateStyle:'short',timeStyle:'short'});
  }catch(e){el.textContent=t('updated')+meta.updatedAt;}
}
function applyI18n(){
  document.documentElement.lang=lang;
  document.getElementById('btnDim0').textContent=t('overworld');
  document.getElementById('btnDimN').textContent=t('nether');
  document.getElementById('btnBorders').textContent=t('borders');
  document.getElementById('btnCities').textContent=t('cities');
  document.getElementById('btnSpawn').textContent=t('spawn');
  document.getElementById('btnLang').textContent=lang==='ru'?'EN':'RU';
  updateStamp();renderCities();
}
function loadTile(d,rx,rz){
  const key=d+':'+rx+':'+rz;
  let entry=tiles.get(key);
  if(entry) return entry;
  entry={img:null,loading:true,failed:false};
  tiles.set(key,entry);
  const img=new Image();
  img.onload=()=>{entry.img=img;entry.loading=false;entry.failed=false;scheduleDraw();};
  img.onerror=()=>{entry.loading=false;entry.failed=true;};
  img.src='./tiles/'+d+'/'+rx+'_'+rz+'.png';
  return entry;
}
function worldToScreen(wx,wz){
  const w=window.innerWidth,h=window.innerHeight;
  return [(wx-camX)*zoom+w/2,(wz-camZ)*zoom+h/2];
}
function screenToWorld(sx,sy){
  const w=window.innerWidth,h=window.innerHeight;
  return [(sx-w/2)/zoom+camX,(sy-h/2)/zoom+camZ];
}
function draw(){
  const w=window.innerWidth,h=window.innerHeight;
  ctx.save();
  ctx.setTransform(dpr,0,0,dpr,0,0);
  ctx.fillStyle=dim===-1?'#1a0f0f':'#121417';
  ctx.fillRect(0,0,w,h);
  ctx.imageSmoothingEnabled=false;
  const minW=screenToWorld(0,0),maxW=screenToWorld(w,h);
  const rMinX=Math.floor(minW[0]/512),rMaxX=Math.floor(maxW[0]/512);
  const rMinZ=Math.floor(minW[1]/512),rMaxZ=Math.floor(maxW[1]/512);
  const rset=regionSets[String(dim)]||new Set();
  for(let rz=rMinZ;rz<=rMaxZ;rz++){
    for(let rx=rMinX;rx<=rMaxX;rx++){
      if(!rset.has(rx+','+rz)) continue;
      const e=loadTile(dim,rx,rz);
      if(e&&e.img){
        const p=worldToScreen(rx*512,rz*512);
        const sz=512*zoom;
        ctx.drawImage(e.img,Math.floor(p[0]),Math.floor(p[1]),Math.ceil(sz),Math.ceil(sz));
      }
    }
  }
  if(showBorders&&meta.borders){
    ctx.lineWidth=Math.max(1.5,Math.min(3,zoom));
    ctx.font='bold 12px ui-monospace,Menlo,monospace';
    ctx.textAlign='center';ctx.textBaseline='middle';
    for(const b of meta.borders){
      if(b.dim!==dim||!b.xs||b.xs.length<3) continue;
      const col=COLORS[b.color%COLORS.length]||'#ffffff';
      ctx.beginPath();
      let cx=0,cz=0;
      for(let i=0;i<b.xs.length;i++){
        const p=worldToScreen(b.xs[i],b.zs[i]);
        cx+=p[0];cz+=p[1];
        if(i===0) ctx.moveTo(p[0],p[1]); else ctx.lineTo(p[0],p[1]);
      }
      ctx.closePath();
      ctx.fillStyle=col+'24';ctx.fill();
      ctx.strokeStyle=col;ctx.stroke();
      if(b.name&&b.name!=='.'){
        cx/=b.xs.length;cz/=b.xs.length;
        ctx.strokeStyle='rgba(0,0,0,.85)';ctx.lineWidth=3;ctx.strokeText(b.name,cx,cz);
        ctx.fillStyle='#fff';ctx.fillText(b.name,cx,cz);
        ctx.lineWidth=Math.max(1.5,Math.min(3,zoom));
      }
    }
  }
  if(dim===0&&meta.spawn){
    const sp=worldToScreen(meta.spawn.x,meta.spawn.z);
    ctx.strokeStyle='#ffd94d';ctx.lineWidth=2;
    ctx.beginPath();ctx.moveTo(sp[0]-6,sp[1]);ctx.lineTo(sp[0]+6,sp[1]);ctx.moveTo(sp[0],sp[1]-6);ctx.lineTo(sp[0],sp[1]+6);ctx.stroke();
  }
  ctx.restore();
}
function setDim(d){
  dim=d;
  document.getElementById('btnDim0').classList.toggle('active',dim===0);
  document.getElementById('btnDimN').classList.toggle('active',dim===-1);
  renderCities();saveHash();scheduleDraw();
}
function esc(s){return String(s).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));}
function renderCities(){
  const el=document.getElementById('citiesPanel');
  const list=(meta.borders||[]).filter(b=>b.dim===dim&&b.name&&b.name!=='.').sort((a,b)=>a.name.localeCompare(b.name,'ru'));
  let html='<h3>'+t('cities')+' ('+list.length+')</h3>';
  if(!list.length){html+='<div class="muted">'+t('noCities')+'</div>';}
  else{
    for(const b of list){
      const col=COLORS[b.color%COLORS.length]||'#fff';
      const cx=Math.round(b.xs.reduce((a,v)=>a+v,0)/b.xs.length);
      const cz=Math.round(b.zs.reduce((a,v)=>a+v,0)/b.zs.length);
      html+='<div class="list-item" data-x="'+cx+'" data-z="'+cz+'"><span style="display:flex;align-items:center;gap:8px;min-width:0"><span class="dot" style="background:'+col+'"></span><span style="overflow:hidden;text-overflow:ellipsis;white-space:nowrap">'+esc(b.name)+'</span></span><span class="muted" style="flex:0 0 auto">'+cx+', '+cz+'</span></div>';
    }
  }
  el.innerHTML=html;
  el.querySelectorAll('.list-item').forEach(it=>{it.onclick=()=>{camX=Number(it.dataset.x);camZ=Number(it.dataset.z);if(zoom<0.75)zoom=0.75;saveHash();scheduleDraw();};});
}
async function loadMeta(){
  try{
    const r=await fetch('./meta.json',{cache:'no-cache'});
    if(!r.ok) return;
    meta=await r.json();
    document.title=meta.title||'ClassicAge 2.0 World Map';
    document.getElementById('mapTitle').textContent=meta.title||'ClassicAge 2.0';
    const s0=new Set(),sn=new Set();
    for(const a of (meta.dims&&meta.dims['0'])||[]) s0.add(a[0]+','+a[1]);
    for(const a of (meta.dims&&meta.dims['-1'])||[]) sn.add(a[0]+','+a[1]);
    regionSets={'0':s0,'-1':sn};
    if(!parseHash()&&meta.spawn){camX=meta.spawn.x;camZ=meta.spawn.z;}
    updateStamp();renderCities();scheduleDraw();
  }catch(e){}
}
function zoomAt(factor,sx,sy){
  const before=screenToWorld(sx,sy);
  zoom=Math.max(0.0625,Math.min(8,zoom*factor));
  const after=screenToWorld(sx,sy);
  camX+=before[0]-after[0];camZ+=before[1]-after[1];
  saveHash();scheduleDraw();
}
canvas.addEventListener('mousedown',e=>{dragging=true;lastX=e.clientX;lastY=e.clientY;canvas.classList.add('dragging');});
window.addEventListener('mouseup',()=>{if(dragging){dragging=false;canvas.classList.remove('dragging');saveHash();}});
window.addEventListener('mousemove',e=>{
  const w=screenToWorld(e.clientX,e.clientY);
  document.getElementById('coords').textContent='X: '+Math.floor(w[0])+'  Z: '+Math.floor(w[1]);
  if(!dragging) return;
  camX-=(e.clientX-lastX)/zoom;camZ-=(e.clientY-lastY)/zoom;
  lastX=e.clientX;lastY=e.clientY;scheduleDraw();
});
canvas.addEventListener('wheel',e=>{e.preventDefault();zoomAt(e.deltaY<0?1.25:0.8,e.clientX,e.clientY);},{passive:false});
canvas.addEventListener('touchstart',e=>{
  if(e.touches.length===1){dragging=true;lastX=e.touches[0].clientX;lastY=e.touches[0].clientY;}
  else if(e.touches.length===2){dragging=false;pinchDist=Math.hypot(e.touches[0].clientX-e.touches[1].clientX,e.touches[0].clientY-e.touches[1].clientY);}
},{passive:true});
canvas.addEventListener('touchmove',e=>{
  if(e.touches.length===1&&dragging){
    const nx=e.touches[0].clientX,ny=e.touches[0].clientY;
    camX-=(nx-lastX)/zoom;camZ-=(ny-lastY)/zoom;lastX=nx;lastY=ny;scheduleDraw();
  }else if(e.touches.length===2){
    const nd=Math.hypot(e.touches[0].clientX-e.touches[1].clientX,e.touches[0].clientY-e.touches[1].clientY);
    if(pinchDist>0){const mx=(e.touches[0].clientX+e.touches[1].clientX)/2,my=(e.touches[0].clientY+e.touches[1].clientY)/2;zoomAt(nd/pinchDist,mx,my);}
    pinchDist=nd;
  }
},{passive:true});
canvas.addEventListener('touchend',()=>{dragging=false;pinchDist=0;saveHash();});
document.getElementById('btnDim0').onclick=()=>setDim(0);
document.getElementById('btnDimN').onclick=()=>setDim(-1);
document.getElementById('btnBorders').onclick=e=>{showBorders=!showBorders;e.currentTarget.classList.toggle('active',showBorders);scheduleDraw();};
document.getElementById('btnCities').onclick=()=>document.getElementById('citiesPanel').classList.toggle('open');
document.getElementById('btnSpawn').onclick=()=>{setDim(0);camX=meta.spawn?meta.spawn.x:0;camZ=meta.spawn?meta.spawn.z:0;zoom=0.5;saveHash();scheduleDraw();};
document.getElementById('btnZoomIn').onclick=()=>zoomAt(1.5,window.innerWidth/2,window.innerHeight/2);
document.getElementById('btnZoomOut').onclick=()=>zoomAt(1/1.5,window.innerWidth/2,window.innerHeight/2);
document.getElementById('btnLang').onclick=()=>{lang=lang==='ru'?'en':'ru';applyI18n();scheduleDraw();};
resize();applyI18n();loadMeta();
})();
</script>
</body>
</html>
"""


def main():
    parser = argparse.ArgumentParser(description="Export ClassicAge 2.0 worldmap to static GitHub Pages site")
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--from-dir", help="Local worldmap directory containing dim0/, dim-1/, borders.txt")
    src.add_argument("--from-ptero", action="store_true", help="Download worldmap archive from Pterodactyl hosting")
    parser.add_argument("--level-name", default="world_ca2", help="World folder name on hosting (default: world_ca2)")
    parser.add_argument("--out", required=True, help="Output directory for static website")
    parser.add_argument("--title", default="ClassicAge 2.0 World Map", help="Page title")
    parser.add_argument("--spawn-x", type=int, default=0)
    parser.add_argument("--spawn-z", type=int, default=0)
    args = parser.parse_args()

    out_dir = pathlib.Path(args.out)
    if args.from_dir:
        export_worldmap_dir(pathlib.Path(args.from_dir), out_dir, args.title, args.spawn_x, args.spawn_z)
    else:
        with tempfile.TemporaryDirectory(prefix="ca_webmap_dl_") as tmp:
            wm_dir = fetch_worldmap_from_ptero(args.level_name, pathlib.Path(tmp))
            export_worldmap_dir(wm_dir, out_dir, args.title, args.spawn_x, args.spawn_z)


if __name__ == "__main__":
    main()
