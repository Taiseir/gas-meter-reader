"""
training/annotate.py - check and correct the dial annotations in your browser.

usage: python training/annotate.py DATASET [--port 8765]

DATASET holds images/ and annotations.json (or is a new folder). Changes are
saved straight away and stay on this computer. Stop with Ctrl-C.
"""
import argparse
import json
import os
import re
import sys
import tempfile
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

LOCK = threading.Lock()
MODEL_LOCK = threading.Lock()  # one photo through the model at a time
ROOT = Path(__file__).resolve().parent.parent
PHOTO_EXTS = {".jpg", ".jpeg", ".png", ".heic", ".heif"}
METER_FOLDERS = {"4-dial", "5-dial"}


# Split a path from the browser into folder names; "", "." and ".." are dropped
# so a path can't point outside the dataset folder
def _parts(rel):
    return [p for p in re.split(r"[\\/]+", rel) if p not in ("", ".", "..")]


def upload_name(rel):
    """File name in images/ for an added photo, from its path inside the chosen
    folder (the same naming as prelabel.safe_name)."""
    parts = _parts(rel)
    # e.g. "5-dial/C-More/IMG_0752.HEIC" -> "5-dial__C-More__IMG_0752.jpg"; odd characters become _
    stem = "__".join(parts[:-1] + [Path(parts[-1]).stem]) if parts else "photo"
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", stem) + ".jpg"


def add_upload(dataset, rel, data, meter):
    """Add one photo sent from the browser. Returns (name, entry), or (name, None)
    if a photo with that name is already in the dataset."""
    # prelabel.py and image_io.py are imported only when a photo is added (they load the models)
    for p in (str(ROOT), str(ROOT / "training")):
        if p not in sys.path:
            sys.path.insert(0, p)
    import image_io
    from prelabel import add_photo
    name = upload_name(rel)
    with LOCK:
        if name in json.loads((dataset / "annotations.json").read_text()):
            return name, None
    # Meter type: the one picked on the page, else a 4-dial/5-dial folder in the path, else the model's guess
    if meter not in METER_FOLDERS:  # auto: a "4-dial"/"5-dial" folder says it, else the model decides
        meter = next((p.lower() for p in _parts(rel) if p.lower() in METER_FOLDERS), None)
    # image_io.load_image wants a file, so write the uploaded bytes to a temporary one first
    fd, tmp = tempfile.mkstemp(suffix=Path(rel).suffix.lower())
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
        img = image_io.load_image(tmp)
    finally:
        os.remove(tmp)
    # Copy the photo into images/ and make its starting annotation (one photo at a time through the model)
    with MODEL_LOCK:
        entry = add_photo(img, name, "/".join(_parts(rel)), meter, dataset)
    return name, entry


# ── The web server ───────────────────────────────────────────────────────────
def make_handler(dataset):
    ann_path = dataset / "annotations.json"
    images = dataset / "images"

    def load():
        return json.loads(ann_path.read_text())

    def save(ann):
        # Write to a temporary file, then swap it in: a crash mid-write can't leave a half-written file
        tmp = ann_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(ann, indent=1))
        os.replace(tmp, ann_path)

    class Handler(BaseHTTPRequestHandler):
        # don't print a line for every request
        def log_message(self, *args):
            pass

        # Send one answer: status code (200 = OK, 404 = not found...), headers, then the data
        def _send(self, body, ctype="application/json", code=200):
            data = body if isinstance(body, bytes) else body.encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        # GET = the browser asks for something
        def do_GET(self):
            url = urlparse(self.path)
            if url.path == "/":
                return self._send(PAGE, "text/html; charset=utf-8")
            if url.path == "/api/list":
                with LOCK:
                    ann = load()
                rows = [{"name": k, "meter": v["meter"], "status": v.get("status", "auto"),
                         "truth": v.get("truth")} for k, v in sorted(ann.items())]
                return self._send(json.dumps(rows))
            if url.path == "/api/ann":
                name = parse_qs(url.query)["name"][0]
                with LOCK:
                    return self._send(json.dumps(load()[name]))
            if url.path.startswith("/img/"):
                # Path(...).name keeps only the file name, so "/img/../../secret" can't reach other folders
                f = images / Path(unquote(url.path[5:])).name
                if f.is_file():
                    return self._send(f.read_bytes(), "image/jpeg")
            self._send("not found", "text/plain", 404)

        # POST = the browser sends something (a new photo or a corrected annotation)
        def do_POST(self):
            url = urlparse(self.path)
            # only this page may change the dataset, not some other website open in the browser
            origin = self.headers.get("Origin")
            if origin and urlparse(origin).hostname not in ("127.0.0.1", "localhost"):
                return self._send("forbidden", "text/plain", 403)
            # Add a photo: the photo's bytes are the request's body
            if url.path == "/api/add":
                q = parse_qs(url.query)
                rel, meter = q.get("path", [""])[0], q.get("meter", ["auto"])[0]
                data = self.rfile.read(int(self.headers["Content-Length"]))
                if Path(rel).suffix.lower() not in PHOTO_EXTS:
                    return self._send("not a JPG, PNG or HEIC photo", "text/plain", 400)
                try:
                    name, entry = add_upload(dataset, rel, data, meter)
                except FileNotFoundError:  # cv2 couldn't decode it
                    return self._send(f"{Path(rel).name} is not a readable photo", "text/plain", 400)
                except Exception as exc:
                    print(f"Could not add {rel}: {exc}")
                    return self._send(f"could not add {Path(rel).name}: {exc}", "text/plain", 500)
                if entry is None:
                    return self._send(json.dumps({"skipped": True, "name": name}))
                with LOCK:
                    ann = load()
                    ann.setdefault(name, entry)
                    save(ann)
                print(f"Added {rel} ({entry['meter']}, model reads {''.join(map(str, entry['pred'])) or '-'})")
                return self._send(json.dumps({"row": {"name": name, "meter": entry["meter"],
                                                      "status": "auto", "truth": None}}))
            # Save a corrected annotation: the body is the photo's entry as JSON
            if url.path != "/api/ann":
                return self._send("not found", "text/plain", 404)
            name = parse_qs(url.query)["name"][0]
            entry = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            with LOCK:
                ann = load()
                if name not in ann:
                    return self._send("unknown photo", "text/plain", 404)
                ann[name] = entry
                save(ann)
            self._send('{"ok": true}')

    return Handler


# ── The page ─────────────────────────────────────────────────────────────────
PAGE = r"""<!doctype html>
<html><head><meta charset="utf-8"><title>Dial annotator</title>
<style>
 :root { --bg:#16181c; --panel:#20242a; --line:#323842; --text:#e6e8eb; --dim:#9aa3ad;
         --ok:#3ecf72; --warn:#f2b33d; --bad:#ff5d5d; --read:#3ecf72; --test:#ff9d2e; }
 * { box-sizing:border-box }
 body { margin:0; background:var(--bg); color:var(--text); font:14px/1.4 system-ui,Segoe UI,sans-serif; display:flex; height:100vh }
 #side { width:250px; border-right:1px solid var(--line); display:flex; flex-direction:column }
 #side header { padding:10px; border-bottom:1px solid var(--line) }
 #list { overflow:auto; flex:1 }
 #list div { padding:4px 10px; cursor:pointer; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; font-size:12px }
 #list div.cur { background:#2d3b52 }
 #list div:hover { background:#2a2f37 }
 #main { flex:1; overflow:auto; padding:12px 16px }
 .bar { display:flex; gap:8px; align-items:center; flex-wrap:wrap; margin-bottom:10px }
 button, select { background:#2b313a; color:var(--text); border:1px solid #3d4552; border-radius:6px; padding:6px 10px; font:inherit; cursor:pointer }
 button:hover { background:#36404c }
 button.primary { background:#1f6f43; border-color:#2a8c56 }
 button.danger { background:#6b2a2a; border-color:#8a3a3a }
 button.on { background:#7a5a12; border-color:#a77d1c }
 #wrap { display:flex; gap:16px; align-items:flex-start; flex-wrap:wrap }
 #over { border:1px solid var(--line); cursor:crosshair; max-width:100% }
 #dials { display:flex; flex-wrap:wrap; gap:12px; flex:1; min-width:300px }
 .dial { background:var(--panel); border:1px solid var(--line); border-radius:8px; padding:8px; width:282px }
 .dial canvas { display:block; cursor:crosshair; border-radius:4px }
 .dial .row { display:flex; justify-content:space-between; align-items:center; margin-top:6px; gap:6px }
 .tag { font-weight:600 }
 .ok { color:var(--ok) } .warn { color:var(--warn) } .bad { color:var(--bad) } .dim { color:var(--dim) }
 #summary { font-size:15px; margin:6px 0 10px }
 kbd { background:#2b313a; border:1px solid #3d4552; border-radius:4px; padding:0 4px; font-size:11px }
</style></head><body>
<div id="side">
 <header>
  <div style="font-weight:600;margin-bottom:6px">Photos</div>
  <select id="filter"><option value="auto">To check</option><option value="all">All</option>
   <option value="checked">Checked</option><option value="excluded">Excluded</option></select>
  <div id="count" class="dim" style="margin-top:6px;font-size:12px"></div>
  <div style="font-weight:600;margin:12px 0 6px">Add photos</div>
  <select id="addMeter" title="Which meter is in the photos"><option value="auto">Meter: auto</option>
   <option value="4-dial">Meter: 4-dial</option><option value="5-dial">Meter: 5-dial</option></select>
  <div style="display:flex;gap:6px;margin-top:6px">
   <button id="addFolder" title="Add every photo in a folder (and its subfolders)">Folder&hellip;</button>
   <button id="addFiles" title="Add single photos">Photos&hellip;</button>
  </div>
  <input type="file" id="pickFolder" webkitdirectory multiple hidden>
  <input type="file" id="pickFiles" multiple accept=".jpg,.jpeg,.png,.heic,.heif" hidden>
  <div id="addStatus" class="dim" style="margin-top:6px;font-size:12px"></div>
 </header>
 <div id="list"></div>
</div>
<div id="main">
 <div class="bar">
  <b id="title"></b>
  <select id="meter"><option>4-dial</option><option>5-dial</option></select>
  <button id="prev">&larr; Prev</button><button id="next">Next &rarr;</button>
  <button class="primary" id="done">&#10003; Correct, next <kbd>Enter</kbd></button>
  <button class="danger" id="excl">Exclude photo <kbd>X</kbd></button>
  <button id="reset">Undo changes</button>
  <span class="dim">Ring angle</span>
  <button id="rotL" title="Turn all yellow rings anticlockwise ([ key, or Shift+scroll)">&#10226;</button><button id="rotR" title="Turn all yellow rings clockwise (] key, or Shift+scroll)">&#10227;</button><button id="rotAuto" title="Back to the automatic angle from the dial row">Auto</button>
  <span id="saved" class="dim"></span>
 </div>
 <div id="summary"></div>
 <div id="wrap"><canvas id="over"></canvas><div id="dials"></div></div>
</div>
<script>
let rows = [], cur = null, entry = null, original = null, img = new Image(), tilt = 0, autoTilt = 0;
const TURN_STEP = 0.5;  // degrees per click / scroll tick when turning the rings
const $ = id => document.getElementById(id);
const FIRST_CCW = {"4-dial": false, "5-dial": true};
const PANEL = 266;

async function api(path, body) {
  const r = await fetch(path, body ? {method: "POST", body: JSON.stringify(body)} : {});
  if (!r.ok) throw new Error(await r.text());
  return r.json();
}
function shown() { const f = $("filter").value; return rows.filter(r => f === "all" || r.status === f); }
function renderList() {
  const s = shown();
  $("count").textContent = `${s.length} shown · ${rows.filter(r => r.status === "checked").length} checked / ${rows.length}`;
  $("list").innerHTML = "";
  for (const r of s) {
    const d = document.createElement("div");
    d.textContent = (r.status === "checked" ? "✓ " : r.status === "excluded" ? "✕ " : "○ ") + r.name + (r.truth ? " ★" : "");
    if (r.name === cur) d.className = "cur";
    d.onclick = () => open(r.name);
    $("list").appendChild(d);
  }
}
async function open(name) {
  cur = name;
  entry = await api("/api/ann?name=" + encodeURIComponent(name));
  original = JSON.stringify(entry);
  $("title").textContent = name;
  $("meter").value = entry.meter;
  img = new Image();
  img.onload = render;
  img.src = "/img/" + encodeURIComponent(name);
  renderList();
  const el = [...$("list").children].find(d => d.className === "cur");
  if (el) el.scrollIntoView({block: "nearest"});
}
async function persist(status) {
  if (status) entry.status = status;
  await api("/api/ann?name=" + encodeURIComponent(cur), entry);
  original = JSON.stringify(entry);
  const r = rows.find(r => r.name === cur); r.status = entry.status; r.meter = entry.meter;
  $("saved").textContent = "saved";
  setTimeout(() => $("saved").textContent = "", 1200);
}
async function step(dir, status) {
  if (!entry) return;
  const list = shown().map(r => r.name);
  let i = list.indexOf(cur);
  if (status || JSON.stringify(entry) !== original) await persist(status);
  const after = shown().map(r => r.name);
  if (status && $("filter").value !== "all" && $("filter").value !== status) {
    // the photo left the filtered list; stay at the same position
    if (after.length) open(after[Math.min(Math.max(i, 0), after.length - 1)]);
  } else if (after.length) open(after[Math.min(Math.max(i + dir, 0), after.length - 1)]);
  renderList();
}

// ── geometry ──
function recomputeOrder() {
  const rd = entry.dials.filter(d => d.cls === "reading");
  entry.dials.forEach(d => d.order = null);
  autoTilt = 0;
  tilt = entry.tilt ?? 0;
  if (!rd.length) return;
  const cy = d => (d.box[1] + d.box[3]) / 2, cx = d => (d.box[0] + d.box[2]) / 2, h = d => d.box[3] - d.box[1];
  // rows as in detection_local.group_rows: group by distance from the row's mean
  // height, level the photo by the top row's slope, group again (a tilted photo
  // otherwise chains a bottom-row dial into the top row)
  const slope = row => {  // least-squares dy/dx of a row, 0 if unknown or steeper than 20 degrees
    if (row.length < 2) return 0;
    const mx = row.reduce((s, d) => s + cx(d), 0) / row.length, my = row.reduce((s, d) => s + cy(d), 0) / row.length;
    const sxx = row.reduce((s, d) => s + (cx(d) - mx) ** 2, 0);
    if (!sxx) return 0;
    const k = row.reduce((s, d) => s + (cx(d) - mx) * (cy(d) - my), 0) / sxx;
    return Math.abs(Math.atan(k) * 180 / Math.PI) <= 20 ? k : 0;
  };
  const group = y => {
    const rows = [];
    for (const d of [...rd].sort((a, b) => y(a) - y(b))) {
      const row = rows[rows.length - 1];
      if (row) {
        const my = row.reduce((s, e) => s + y(e), 0) / row.length, mh = (row.reduce((s, e) => s + h(e), 0) / row.length + h(d)) / 2;
        if (Math.abs(y(d) - my) <= 0.7 * mh) { row.push(d); continue; }
      }
      rows.push([d]);
    }
    return rows;
  };
  let rowsY = group(cy);
  const k0 = slope(rowsY[0]);
  if (k0) {
    const x0 = rd.reduce((s, d) => s + cx(d), 0) / rd.length, lev = d => cy(d) - k0 * (cx(d) - x0);
    rowsY = group(lev).sort((a, b) => a.reduce((s, d) => s + lev(d), 0) / a.length - b.reduce((s, d) => s + lev(d), 0) / b.length);
  }
  // photo rotation from the top row's slope (same as reading_pose.row_tilt),
  // unless the ring angle was set by hand (entry.tilt, same as common.photo_tilt)
  autoTilt = Math.atan(slope(rowsY[0])) * 180 / Math.PI;
  tilt = entry.tilt ?? autoTilt;
  const ordered = [...rowsY[0]].sort((a, b) => cx(b) - cx(a));
  for (const row of rowsY.slice(1)) ordered.push(...[...row].sort((a, b) => cx(a) - cx(b)));
  ordered.forEach((d, i) => d.order = i);
  for (const d of rd) if (!d.pivot) {
    d.pivot = [cx(d), cy(d)]; d.tip = [cx(d), cy(d) - 0.3 * h(d)];
  }
}
function isCcw(d) { return (d.order % 2 === 1) !== FIRST_CCW[entry.meter]; }
function face(d) {  // dial ring [cx, cy, r]: the stored one, else box centre (same default as common.dial_centre)
  if (d.face) return d.face;
  const [x1, y1, x2, y2] = d.box;
  return [(x1 + x2) / 2, (y1 + y2) / 2, 0.42 * Math.max(x2 - x1, y2 - y1)];
}
function dialTilt(d) { return tilt + (d.turn || 0); }  // photo's ring angle + this dial's own turn (as in common.digits_from_annotation)
function radii(f) { return [f[2], f[3] ?? f[2]]; }  // ring [cx, cy, r] (round) or [cx, cy, rx, ry] (oval)
function dialValue(d) {  // continuous value 0..10 along the dial's own direction, ring centre -> tip
  // same as reading_pose.unified_angle: turn back by the photo's tilt (measure from the
  // dial's own top), stretch the oval back to a circle, then take the angle
  const ccw = isCcw(d), c = face(d), [rx, ry] = radii(c), t = dialTilt(d) * Math.PI / 180;
  const dx = d.tip[0] - c[0], dy = d.tip[1] - c[1];
  const u = dx * Math.cos(t) + dy * Math.sin(t), w = (-dx * Math.sin(t) + dy * Math.cos(t)) / (ry / rx);
  let a = ((Math.atan2(u, -w) * 180 / Math.PI) % 360 + 360) % 360;
  if (ccw) a = (360 - a) % 360;
  return a / 36;
}
function readingDigits() {  // right -> left values -> digits left -> right (same rule as reading_main)
  const rd = entry.dials.filter(d => d.cls === "reading").sort((a, b) => a.order - b.order);
  const v = rd.map(dialValue), out = [], approx = [];
  let below = null;  // the dial to the right as already decided (digit + its fraction), not its raw needle
  v.forEach((x, i) => {
    const noRef = i > 0 && rd[i - 1].hidden;   // right-hand neighbour hidden: can't check a needle on a number
    if (rd[i].hidden) { out.push("?"); below = null; }
    else if (below === null) { out.push(Math.floor(x) % 10); below = x; }
    else { const dg = ((Math.round(x - below / 10) % 10) + 10) % 10; out.push(dg); below = dg + below / 10; }
    approx.push(noRef && !rd[i].hidden);
  });
  out.reverse(); out.approx = approx.reverse();
  return out;
}
function sameKnown(digits, want) {  // ignore "?"; allow +-1 where the right-hand neighbour is hidden
  if (digits.length !== want.length) return false;
  return digits.every((c, i) => c === "?" || String(c) === want[i] ||
    (digits.approx[i] && Math.min(Math.abs(c - want[i]), 10 - Math.abs(c - want[i])) === 1));
}

// ── drawing ──
function render() {
  recomputeOrder();
  const over = $("over"), maxW = Math.min(560, window.innerWidth - 300 - 330);
  const s = Math.max(240, maxW) / img.width;
  over.width = img.width * s; over.height = img.height * s; over._s = s;
  const g = over.getContext("2d");
  g.drawImage(img, 0, 0, over.width, over.height);
  for (const d of entry.dials) {
    g.strokeStyle = d.cls === "reading" ? "#3ecf72" : "#ff9d2e"; g.lineWidth = 2;
    const [x1, y1, x2, y2] = d.box.map(v => v * s);
    g.strokeRect(x1, y1, x2 - x1, y2 - y1);
    if (d.cls === "reading") { g.fillStyle = "#3ecf72"; g.font = "bold 13px system-ui"; g.fillText("D" + (d.order + 1), x1 + 2, y1 - 3); }
  }
  if (drag && drag.box) { g.strokeStyle = "#fff"; g.setLineDash([4, 3]); const b = drag.box; g.strokeRect(b[0] * s, b[1] * s, (b[2] - b[0]) * s, (b[3] - b[1]) * s); g.setLineDash([]); }
  renderDials(); renderSummary();
}
function renderSummary() {
  const n = entry.dials.filter(d => d.cls === "reading").length, need = entry.meter === "5-dial" ? 5 : 4;
  const digits = readingDigits(), got = digits.join("");
  let html = `Reading from your dots: <b>${got || "-"}</b>`;
  if (entry.truth) {
    const t = entry.truth.join(""), ok = sameKnown(digits, t), partial = got.includes("?");
    html += ` &nbsp; Spreadsheet: <b>${t}</b> <span class="${ok ? "ok" : "bad"}">${ok ? (partial ? "✓ visible dials match" : "✓ match") : "✗ differs — check the dots (or the spreadsheet)"}</span>`;
  }
  if (got.includes("?")) html += ` &nbsp; <span class="warn">? = needle hidden</span>`;
  const deg = t => `${t > 0 ? "+" : ""}${t.toFixed(1)}°`;
  if (entry.tilt != null) html += ` &nbsp; <span class="warn">ring angle ${deg(tilt)} (set by hand; automatic was ${deg(autoTilt)})</span>`;
  else if (Math.abs(tilt) >= 1) html += ` &nbsp; <span class="dim">photo tilted ${deg(tilt)} (corrected)</span>`;
  if (n !== need) html += ` &nbsp; <span class="warn">${n} reading dials, a ${entry.meter} meter has ${need}</span>`;
  $("summary").innerHTML = html;
}
function renderDials() {
  const host = $("dials"); host.innerHTML = "";
  const sorted = [...entry.dials].sort((a, b) => (a.order ?? 99) - (b.order ?? 99));
  for (const d of sorted) {
    const box = document.createElement("div"); box.className = "dial";
    const c = document.createElement("canvas"); c.width = c.height = PANEL;
    box.appendChild(c);
    const [x1, y1, x2, y2] = d.box, side = Math.max(x2 - x1, y2 - y1) * 1.4;  // room for the ring's numbers
    const view = {x: (x1 + x2) / 2 - side / 2, y: (y1 + y2) / 2 - side / 2, s: PANEL / side};
    drawDial(c, d, view);
    hookDial(c, d, view);
    const row = document.createElement("div"); row.className = "row";
    let label;
    if (d.cls === "reading") {
      const v = dialValue(d), place = (1000 * 10 ** d.order).toLocaleString();
      const n = entry.dials.filter(e => e.cls === "reading").length;
      const want = entry.truth && entry.truth.length === n ? entry.truth[n - 1 - d.order] : null;
      let cls = "", note = "";
      if (want !== null && !d.hidden) {
        const frac = v - Math.floor(v), dig = Math.floor(v) % 10;
        cls = dig === want ? "ok" : ((frac < 0.25 && (dig + 9) % 10 === want) || (frac > 0.75 && (dig + 1) % 10 === want)) ? "warn" : "bad";
        note = ` · sheet <b>${want}</b>`;
      }
      label = `<span class="tag ok">D${d.order + 1}</span> <span class="dim">${place}</span> · ` +
        (d.hidden ? `<b class="warn">needle hidden</b>` : `needle <b class="${cls}">${(Math.floor(v * 10 + 1e-9) / 10 % 10).toFixed(1)}</b>${note}`);  // cut off, not rounded: 3.97 shows 3.9, not 4.0
    } else label = `<span class="tag" style="color:var(--test)">test dial</span>`;
    row.innerHTML = `<span>${label}</span>`;
    const btns = document.createElement("span");
    const t = document.createElement("button"); t.textContent = "Reading ⇄ Test";
    t.onclick = () => { d.cls = d.cls === "reading" ? "test" : "reading"; if (d.cls === "test") { d.pivot = d.tip = null; delete d.hidden; delete d.face; delete d.turn; } render(); };
    const del = document.createElement("button"); del.textContent = "✕"; del.title = "Delete this box";
    del.onclick = () => { entry.dials.splice(entry.dials.indexOf(d), 1); render(); };
    btns.append(t, " ", del); row.appendChild(btns); box.appendChild(row);
    if (d.cls === "reading") {
      const row2 = document.createElement("div"); row2.className = "row";
      const hb = document.createElement("button");
      hb.textContent = d.hidden ? "Needle hidden ✓ (click to undo)" : "Needle hidden";
      hb.title = "The needle can't be seen (glare, dirt): keep the box, skip the dots";
      if (d.hidden) hb.className = "on";
      hb.onclick = () => { if (d.hidden) delete d.hidden; else d.hidden = true; render(); };
      // turn just this dial's ring (on top of the photo's ring angle)
      const turn = document.createElement("span");
      const lbl = document.createElement("span"); lbl.className = d.turn ? "warn" : "dim";
      lbl.textContent = d.turn ? `ring ${d.turn > 0 ? "+" : ""}${d.turn.toFixed(1)}° ` : "turn ring ";
      const tl = document.createElement("button"); tl.innerHTML = "&#10226;"; tl.title = "Turn only this dial's ring anticlockwise";
      const tr = document.createElement("button"); tr.innerHTML = "&#10227;"; tr.title = "Turn only this dial's ring clockwise";
      tl.onclick = () => turnDial(d, -1); tr.onclick = () => turnDial(d, 1);
      turn.append(lbl, tl, tr);
      if (d.turn) {
        const t0 = document.createElement("button"); t0.textContent = "0"; t0.title = "Back to the photo's ring angle";
        t0.onclick = () => { delete d.turn; render(); };
        turn.append(t0);
      }
      row2.append(hb, turn); box.appendChild(row2);
    }
    host.appendChild(box);
  }
}
function drawDial(c, d, view) {
  const g = c.getContext("2d");
  g.fillStyle = "#000"; g.fillRect(0, 0, PANEL, PANEL);
  g.drawImage(img, view.x, view.y, PANEL / view.s, PANEL / view.s, 0, 0, PANEL, PANEL);
  if (d.cls !== "reading" || !d.pivot) return;
  const P = p => [(p[0] - view.x) * view.s, (p[1] - view.y) * view.s];
  // the dial ring: where each printed number should be (photo tilt and turning direction included)
  const f = face(d), [fx, fy] = P(f), [RX, RY] = radii(f).map(r => r * view.s), ccw = isCcw(d);
  const t = dialTilt(d) * Math.PI / 180;
  // a point on the ring at angle a (clockwise from the dial's own top), scaled by k
  const on = (a, k) => { const u = Math.sin(a) * RX * k, w = -Math.cos(a) * RY * k;
    return [fx + u * Math.cos(t) - w * Math.sin(t), fy + u * Math.sin(t) + w * Math.cos(t)]; };
  g.strokeStyle = "rgba(255,214,0,.85)"; g.lineWidth = 1.5;
  g.beginPath(); g.ellipse(fx, fy, RX, RY, t, 0, 2 * Math.PI); g.stroke();
  g.font = "bold 13px system-ui"; g.textAlign = "center"; g.textBaseline = "middle";
  for (let k = 0; k < 10; k++) {
    const a = (ccw ? -36 * k : 36 * k) * Math.PI / 180;
    g.beginPath(); g.moveTo(...on(a, 0.88)); g.lineTo(...on(a, 1.08)); g.stroke();
    const [lx, ly] = on(a, 1.2);
    g.fillStyle = "rgba(0,0,0,.6)"; g.fillRect(lx - 7, ly - 8, 14, 16);
    g.fillStyle = k === 0 ? "#ffffff" : "#ffd600"; g.fillText(String(k), lx, ly);
  }
  g.textAlign = "start"; g.textBaseline = "alphabetic";
  g.beginPath(); g.arc(fx, fy, 5, 0, 7); g.strokeStyle = "#ffd600"; g.lineWidth = 2; g.stroke();
  g.beginPath(); g.moveTo(fx - 8, fy); g.lineTo(fx + 8, fy); g.moveTo(fx, fy - 8); g.lineTo(fx, fy + 8); g.stroke();
  if (d.hidden) {
    g.fillStyle = "rgba(0,0,0,.55)"; g.fillRect(0, PANEL / 2 - 18, PANEL, 36);
    g.fillStyle = "#ffcc55"; g.font = "bold 16px system-ui"; g.textAlign = "center";
    g.fillText("needle hidden", PANEL / 2, PANEL / 2 + 6); g.textAlign = "start";
    return;
  }
  const [px, py] = P(d.pivot), [tx, ty] = P(d.tip);
  g.strokeStyle = "rgba(255,60,200,.9)"; g.lineWidth = 2;
  g.beginPath(); g.moveTo(px, py); g.lineTo(tx, ty); g.stroke();
  for (const [x, y, col] of [[px, py, "#3fd7ff"], [tx, ty, "#ff4d4d"]]) {
    g.beginPath(); g.arc(x, y, 6, 0, 7); g.fillStyle = col; g.fill(); g.strokeStyle = "#000"; g.lineWidth = 1.5; g.stroke();
  }
}
function hookDial(c, d, view) {
  let which = null;
  const at = e => { const r = c.getBoundingClientRect(); return [(e.clientX - r.left) / view.s + view.x, (e.clientY - r.top) / view.s + view.y]; };
  const place = (p) => {
    if (which === "face") { const f = face(d); d.face = [p[0], p[1], ...f.slice(2)]; } else d[which] = p;
  };
  c.onmousedown = e => {
    if (d.cls !== "reading") return;
    const p = at(e), f = face(d);
    const dist = q => Math.hypot(p[0] - q[0], p[1] - q[1]) * view.s;
    // grab the nearest handle within reach: ring centre (yellow) or hub (blue); otherwise move the tip
    const cands = [["face", dist(f)]];
    if (!d.hidden) cands.push(["pivot", dist(d.pivot)]);
    const best = cands.filter(x => x[1] < 11).sort((a, b) => a[1] - b[1])[0];
    if (!best && d.hidden) return;
    which = best ? best[0] : "tip";
    if (which === "tip") place(p);
    drawDial(c, d, view);
    dialEnd = () => { if (which) { which = null; render(); } };
  };
  c.onmousemove = e => { if (which) { place(at(e)); drawDial(c, d, view); } };
  c.onwheel = e => {  // resize the ring so its numbers sit on the printed ones; Shift: turn all rings
    if (d.cls !== "reading") return;
    e.preventDefault();
    const dir = (e.deltaY || e.deltaX) < 0;
    if (e.shiftKey) { turnRings(dir ? 1 : -1); return; }
    // Ctrl: wider / narrower only, Alt: taller / shorter only (an oval), plain: both
    const f = face(d), k = e.ctrlKey || e.altKey ? (dir ? 1.02 : 1 / 1.02) : (dir ? 1.04 : 1 / 1.04);
    let [rx, ry] = radii(f);
    if (!e.altKey) rx *= k;
    if (!e.ctrlKey) ry *= k;
    d.face = Math.abs(rx / ry - 1) < 0.005 ? [f[0], f[1], rx] : [f[0], f[1], rx, ry];
    drawDial(c, d, view);
    clearTimeout(wheelTimer); wheelTimer = setTimeout(render, 400);  // then update the numbers
  };
}
function turnRings(dir) {  // turn every ring on the photo (the photo's rotation), +1 = clockwise
  if (!entry) return;
  entry.tilt = Math.round((tilt + dir * TURN_STEP) * 10) / 10;
  render();
}
function turnDial(d, dir) {  // turn one dial's ring only (a dial printed or seen turned against the others)
  const v = Math.round(((d.turn || 0) + dir * TURN_STEP) * 10) / 10;
  if (v) d.turn = v; else delete d.turn;
  render();
}
$("rotL").onclick = () => turnRings(-1);
$("rotR").onclick = () => turnRings(1);
$("rotAuto").onclick = () => { if (entry) { delete entry.tilt; render(); } };
let drag = null, dialEnd = null, wheelTimer = null;
$("over").onmousedown = e => { const s = $("over")._s, r = $("over").getBoundingClientRect(); const x = (e.clientX - r.left) / s, y = (e.clientY - r.top) / s; drag = {x, y, box: null}; };
$("over").onmousemove = e => {
  if (!drag) return; const s = $("over")._s, r = $("over").getBoundingClientRect();
  const x = (e.clientX - r.left) / s, y = (e.clientY - r.top) / s;
  drag.box = [Math.min(drag.x, x), Math.min(drag.y, y), Math.max(drag.x, x), Math.max(drag.y, y)]; render();
};
window.addEventListener("mouseup", () => {
  if (dialEnd) { dialEnd(); dialEnd = null; }
  if (!drag) return;
  if (drag.box && drag.box[2] - drag.box[0] > 15 && drag.box[3] - drag.box[1] > 15)
    entry.dials.push({box: drag.box.map(Math.round), cls: "reading", order: null, pivot: null, tip: null});
  drag = null; render();
});
$("meter").onchange = () => { if (entry) { entry.meter = $("meter").value; render(); } };
$("prev").onclick = () => step(-1);
$("next").onclick = () => step(1);
$("done").onclick = () => step(1, "checked");
$("excl").onclick = () => step(1, "excluded");
$("reset").onclick = () => { if (!entry) return; entry = JSON.parse(original); $("meter").value = entry.meter; render(); };
$("filter").onchange = () => { renderList(); const s = shown(); if (s.length && !s.find(r => r.name === cur)) open(s[0].name); };
document.onkeydown = e => {
  if (e.target.tagName === "SELECT") return;
  if (e.key === "Enter") { e.preventDefault(); step(1, "checked"); }
  else if (e.key === "ArrowRight") step(1);
  else if (e.key === "ArrowLeft") step(-1);
  else if (e.key === "x" || e.key === "X") step(1, "excluded");
  else if (e.key === "[") turnRings(-1);
  else if (e.key === "]") turnRings(1);
};
window.onresize = () => entry && render();

// ── adding photos ──
$("addFolder").onclick = () => $("pickFolder").click();
$("addFiles").onclick = () => $("pickFiles").click();
$("pickFolder").onchange = e => { addPhotos(e.target.files); e.target.value = ""; };
$("pickFiles").onchange = e => { addPhotos(e.target.files); e.target.value = ""; };
let adding = false;
async function addPhotos(files) {
  if (adding) return;
  files = [...files].filter(f => /\.(jpe?g|png|heic|heif)$/i.test(f.name));
  if (!files.length) { $("addStatus").textContent = "No JPG, PNG or HEIC photos there."; return; }
  adding = true; $("addFolder").disabled = $("addFiles").disabled = true;
  const meter = $("addMeter").value;
  let added = 0, skipped = 0, failed = 0, firstNew = null, lastError = "";
  for (let i = 0; i < files.length; i++) {
    const f = files[i], path = f.webkitRelativePath || f.name;
    $("addStatus").textContent = `Adding ${i + 1} of ${files.length}: ${f.name}`;
    try {
      const r = await fetch(`/api/add?meter=${meter}&path=${encodeURIComponent(path)}`, {method: "POST", body: f});
      if (!r.ok) throw new Error(await r.text());
      const res = await r.json();
      if (res.skipped) { skipped++; continue; }
      added++; firstNew = firstNew || res.row.name;
      rows.push(res.row); rows.sort((a, b) => a.name < b.name ? -1 : a.name > b.name ? 1 : 0);
      renderList();
    } catch (err) { failed++; lastError = String(err.message || err); }
  }
  const st = $("addStatus");
  st.textContent = `Added ${added}` + (skipped ? `, ${skipped} already here` : "") +
    (failed ? `, ${failed} failed (${lastError})` : "") + (added ? ". They are under To check." : ".");
  st.className = failed ? "bad" : "dim";
  adding = false; $("addFolder").disabled = $("addFiles").disabled = false;
  if (firstNew && (!entry || $("filter").value === "auto")) open(firstNew);
}

(async () => {
  rows = await api("/api/list"); const s = shown(); renderList();
  if (s.length) open(s[0].name); else if (rows.length) open(rows[0].name);
  else $("summary").innerHTML = `<span class="dim">No photos yet: add a folder of photos with <b>Add photos</b> on the left.</span>`;
})();
</script></body></html>
"""


# ── Command line ─────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dataset", type=Path)
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--no-browser", action="store_true")
    args = ap.parse_args()
    ann_path = args.dataset / "annotations.json"
    # A new folder: start an empty dataset in it
    if not ann_path.exists():
        (args.dataset / "images").mkdir(parents=True, exist_ok=True)
        ann_path.write_text("{}")
        print(f"Started a new dataset in {args.dataset.resolve()}: add photos with Add photos on the page.")
    # Start the server; serve_forever() answers requests until Ctrl-C
    server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(args.dataset))
    url = f"http://127.0.0.1:{args.port}"
    print(f"Annotator running at {url}  (Ctrl-C to stop)")
    if not args.no_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped. Your work is saved in annotations.json.")


if __name__ == "__main__":
    main()
