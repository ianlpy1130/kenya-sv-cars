"""One map for every country you've mapped.

Opens on the whole world with your countries highlighted. Search for a country
(or click one) and the map flies there and loads its layers: your car map, the
camera-generation map, or both, each with its own categories and notes.

    python world_map.py

Finds every "<country>-sv-cars" project next to this one (run step 5 in each
first, with and/or without --by-camera) and writes, in the folder that holds
your projects:
  sv-world-map/index.html   on Google Maps (needs GOOGLE_MAPS_API_KEY in .env)
  sv-world-map/osm.html     on OpenStreetMap, no key needed
Serve that folder's parent (e.g. ~/Downloads) with `python -m http.server 8000`
and open http://localhost:8000/sv-world-map/
"""
import json
import os
from pathlib import Path

from dotenv import load_dotenv

from step5_line_map import LABEL_FOV, LABEL_PITCH, PANEL_CSS, WIDTH_JS, natural_earth

ROOT = Path(__file__).parent
PARENT = ROOT.parent
OUT_DIR = PARENT / "sv-world-map"
KIND_NAMES = {"car": "Cars (your labels + model)", "camera": "Camera generation (Gen 3 / Gen 4)",
              "world": "Camera generation (whole world)"}


def find_layers():
    layers = []
    for f in sorted(PARENT.glob("*-sv-cars/output/*_lines.json")):   # includes world-sv-cars
        head = json.loads(f.read_text())
        layers.append({"iso3": head["iso3"], "country": head["country"], "kind": head["kind"],
                       "url": "../" + f.relative_to(PARENT).as_posix(),
                       "mb": round(f.stat().st_size / 1e6, 1)})
    return sorted(layers, key=lambda l: (l["country"], l["kind"] != "car"))     # car map first


def world_info(layers):
    world = natural_earth("ne_50m_admin_0_countries")
    if world is None:
        raise SystemExit("Need Natural Earth's country list; check your internet connection.")
    def main_bbox(geom):        # France -> mainland France, not French Guiana too
        if geom.geom_type == "MultiPolygon":
            geom = max(geom.geoms, key=lambda g: g.area)
        return [round(v, 3) for v in geom.bounds]
    countries = sorted([{"name": r.NAME, "iso3": r.ADM0_A3, "bbox": main_bbox(r.geometry)}
                        for r in world.itertuples()], key=lambda c: c["name"])
    have = {l["iso3"] for l in layers}
    mine = world[world["ADM0_A3"].isin(have)][["ADM0_A3", "geometry"]].rename(columns={"ADM0_A3": "iso3"})
    mine = mine.assign(geometry=mine.geometry.simplify(0.05))
    return countries, json.loads(mine.to_json())


PAGE = """<!doctype html>
<html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Street View cars of the world</title>
__HEAD__
<style>__PANEL_CSS__
  .panel { width: 300px; }
  .search { display: flex; gap: 6px; margin: 4px 0 6px; }
  .search input { flex: 1; font: inherit; padding: 4px 6px; border: 1px solid var(--muted); border-radius: 4px;
                  background: var(--bg); color: var(--fg); }
  .search button, .chips button, .kinds button { font: inherit; font-size: 12px; padding: 3px 8px; cursor: pointer;
                  color: var(--fg); background: transparent; border: 1px solid var(--muted); border-radius: 4px; }
  .chips { display: flex; flex-wrap: wrap; gap: 5px; margin-bottom: 6px; }
  .kinds { display: flex; gap: 5px; margin: 4px 0 8px; flex-wrap: wrap; }
  .kinds button.on, .chips button.on { background: var(--fg); color: var(--bg); }
  .panel h2 { font-size: 14px; margin: 6px 0 2px; }
  .muted { color: var(--muted); font-size: 12px; }
</style></head>
<body>
<div id="map"></div>
<div class="panel">
  <h1>Street View cars of the world</h1>
  <div class="search"><input id="q" list="countries" placeholder="Search a country..."><button id="world" type="button">World</button></div>
  <datalist id="countries"></datalist>
  <div id="country"><p class="muted">Loading...</p></div>
  <hr>
  <label class="width">Line width <input type="range" id="width" min="0.5" max="8" step="0.25" value="2"><span id="width-value">2x</span></label>
  <label id="dots-row" hidden><input type="checkbox" id="dots" checked> Dots for trekker coverage when zoomed out</label>
  <label id="rare-dots-row" hidden><input type="checkbox" id="rare-dots"> Dots for rare cameras (Gen 1, Gen 2, other)</label>
  __EXTRA_CONTROLS__
  <p>Zoom in for full detail. __CLICK_HELP__</p>
  <p class="muted" id="raster-note" hidden>Zoomed out, every road is drawn as map tiles. Notes filters and line width apply once you zoom in.</p>
</div>
<script>
const W = __WORLD__;
__WIDTH_JS__
function svLink(lat, lng) { return "https://www.google.com/maps/@?api=1&map_action=pano&viewpoint=" +
  lat.toFixed(6) + "," + lng.toFixed(6) + "&pitch=__PITCH__&fov=__FOV__"; }
const esc = s => String(s).replace(/[&<>"]/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);
const sleep = ms => new Promise(r => setTimeout(r, ms));

let A = null;               // map adapter (Google or Leaflet), set below
let cur = null;             // { D, tiles }: the layer on screen
const cache = {};           // url -> loaded layer data
let hidden = new Set();     // "category:note" keys switched off (one set per layer, kept as you move around)
let widthScale = 2, guessMode = "all", dotsOn = true, rareDotsOn = false;
const isTrekker = c => /trekker|scout/.test(c.label);
const DOTS_MAX_ZOOM = 8;    // up to this zoom, trekker coverage also gets dots so it's easy to spot
const OUTLINE_MAX_ZOOM = 5; // highlighted countries are clickable below this zoom

function levelFor(D, z) { if (D.chunks) return 0; const i = D.levels.findIndex(l => z <= l.maxZoom); return i < 0 ? D.levels.length - 1 : i; }
function onScreen(bb, v) {
  if (!v) return true;
  let [w, s, e, n] = v;
  if (e < w || e - w > 300) { w = -180; e = 180; }
  const dx = (e - w) * 0.25, dy = (n - s) * 0.25;
  return !(bb[2] < w - dx || bb[0] > e + dx || bb[3] < s - dy || bb[1] > n + dy);
}
function styleFor(p) {
  const c = cur.D.cats[p.c], w = svWidth(A.zoom()) * widthScale, f = p.f || 0;
  const visible = !hidden.has(p.c + ":" + p.s) &&
    (!f || guessMode === "all" || guessMode === (f === 1 ? "confident" : "unsure"));
  return { color: c.color, weight: w, opacity: 0.95, visible, z: c.label ? 2 : 1 };
}
function dotStyle(p) {
  const c = cur.D.cats[p.c];
  const visible = (isTrekker(c) ? dotsOn : rareDotsOn) && c.subs.some((_, si) => !hidden.has(p.c + ":" + si));
  return { color: cur.D.cats[p.c].color, visible, r: 4 + 1.5 * Math.log10(p.n + 1) };
}
// Zoomed out, lines come from pre-drawn tiles. To follow the "Line width" slider, each tile
// image is drawn into a canvas and thickened: spread sideways by r pixels, then up and down.
const RASTER_BASE_PX = 1.6;                 // tiles are drawn about this wide (screen px)
// Thickening grows with zoom, so a whole dense country (India at zoom 5) doesn't merge into one
// solid block, while a single country view (zoom 6-8) gets the full effect of the slider.
const zoomFactor = z => Math.min(1, Math.max(0.25, (z - 3) / 4));
const rasterRadius = z => Math.round(Math.max(0, widthScale - 1) * RASTER_BASE_PX * zoomFactor(z));   // tile px
// Colours that replace the ones stored in a layer (no rebuild needed): purple badcam was too
// close to Gen 4 blue, so badcam is amber and trekker moves to magenta.
const COLOR_FIX = { gen3_badcam: "#f59e0b", gen3_trekker: "#c51b7d" };
function drawThick(canvas, url, zoom, color, done) {
  const img = new Image();
  img.onload = () => {
    const r = rasterRadius(zoom), ctx = canvas.getContext("2d");
    if (!r) ctx.drawImage(img, 0, 0, canvas.width, canvas.height);
    else {
      const tmp = document.createElement("canvas"); tmp.width = canvas.width; tmp.height = canvas.height;
      const t = tmp.getContext("2d");
      for (let dx = -r; dx <= r; dx++) t.drawImage(img, dx, 0, canvas.width, canvas.height);
      for (let dy = -r; dy <= r; dy++) ctx.drawImage(tmp, 0, dy);
    }
    // repaint in the category's current colour, keeping the soft edges
    ctx.globalCompositeOperation = "source-in"; ctx.fillStyle = color;
    ctx.fillRect(0, 0, canvas.width, canvas.height); ctx.globalCompositeOperation = "source-over";
    if (done) done();
  };
  img.onerror = () => done && done();
  img.src = url;
}
function rasterFor(key) {           // map-tile layer for one "category_guess_note" key and line width
  const id = key + "@" + widthScale;
  if (!cur.rasters[id]) {
    const have = new Set(cur.D.raster.tiles[key]), base = cur.base + cur.D.raster.base + "/" + key + "/";
    const color = cur.D.cats[+key.split("_")[0]].color;
    cur.rasters[id] = A.makeRaster((x, y, z) => {
      const n = 2 ** z; x = ((x % n) + n) % n;
      const k = z + "/" + x + "/" + y; return have.has(k) ? base + k + ".png" : null; }, color);
  }
  return cur.rasters[id];
}
function updateRasters(useRaster) {
  const R = cur.D.raster; if (!R) return;
  const want = useRaster ? Object.keys(R.tiles).filter(key => {
    const [ci, fi, si] = key.split("_").map(Number);     // category, checked/guessed, note
    const on = si === undefined ? cur.D.cats[ci].subs.some((_, s) => !hidden.has(ci + ":" + s))
                                : !hidden.has(ci + ":" + si);
    return on && (!fi || guessMode === "all" || guessMode === (fi === 1 ? "confident" : "unsure"));
  }) : [];
  const sig = want.join(",") + "@" + widthScale;
  if (sig !== cur.rasterSig) { A.setRasters(want.map(rasterFor)); cur.rasterSig = sig; }
}
function update() {
  A.showOutlines(A.zoom() < OUTLINE_MAX_ZOOM);
  if (!cur) return;
  const li = levelFor(cur.D, A.zoom()), v = A.bounds();
  const useRaster = !!cur.D.raster && A.zoom() <= cur.D.raster.maxZoom;
  updateRasters(useRaster);
  let added = false;
  cur.tiles.forEach(t => {
    const want = !useRaster && t.li === li && onScreen(t.bbox, v);
    if (want) {
      if (!t.fc) {                       // world layer: this square's lines are fetched when first needed
        if (t.url && !t.loading) {
          t.loading = true;
          fetch(t.url).then(r => r.json()).then(fc => { t.fc = fc; t.loading = false; if (cur && cur.tiles.includes(t)) update(); })
                      .catch(() => { t.loading = false; });
        }
        return;
      }
      if (!t.h) t.h = A.makeTile(t.fc);
      A.style(t.h, styleFor);
      if (!t.on) { A.show(t.h, true); t.on = added = true; }
    } else if (t.on) { A.show(t.h, false); t.on = false; }
  });
  if (cur.dots) {
    const want = (dotsOn || rareDotsOn) && A.zoom() <= DOTS_MAX_ZOOM;
    A.styleDots(cur.dots, dotStyle);
    if (want && (!cur.dotsOn || added)) { A.show(cur.dots, false); A.show(cur.dots, true); }  // keep dots on top
    else if (!want && cur.dotsOn) A.show(cur.dots, false);
    cur.dotsOn = want;
  }
}
function clearLayer() {
  if (cur) { cur.tiles.forEach(t => { if (t.on) A.show(t.h, false); });
             if (cur.dots && cur.dotsOn) A.show(cur.dots, false);
             A.setRasters([]); }
  cur = null;
}

// ------------------------------------------------------------------ layers & panel
const byIso = Object.fromEntries(W.countries.map(c => [c.iso3, c]));
const worldLayer = W.layers.find(l => l.iso3 === "WORLD") || null;
const hiddenByUrl = {};
const WORLD_VIEW = [-170, -55, 180, 75];

function layersFor(iso3) {    // a country's own layers, plus the whole-world camera layer
  let own = W.layers.filter(l => l.iso3 === iso3);
  if (worldLayer) own = own.filter(l => l.kind !== "camera");   // the world layer already shows cameras
  return worldLayer ? [worldLayer, ...own] : own;
}
function fillSearch() {
  const mine = new Set(W.layers.filter(l => l.kind === "car").map(l => l.iso3));
  document.getElementById("countries").innerHTML = W.countries.map(c =>
    '<option value="' + esc(c.name) + '">' + (mine.has(c.iso3) ? "has your car map" : "") + "</option>").join("");
}
function findCountry(q) {
  q = q.trim().toLowerCase(); if (!q) return null;
  return W.countries.find(c => c.name.toLowerCase() === q) ||
         W.countries.find(c => c.name.toLowerCase().startsWith(q)) ||
         W.countries.find(c => c.name.toLowerCase().includes(q));
}
function categoryHtml(c, ci) {
  const on = si => !hidden.has(ci + ":" + si);
  const more = c.subs.length > 1 ? '<button type="button" class="more" data-c="' + ci + '">notes \\u25B8</button>' : "";
  const rows = c.subs.map((s, si) => '<label class="sub"><input type="checkbox" class="sub-box" data-c="' + ci +
    '" data-s="' + si + '"' + (on(si) ? " checked" : "") + ">" + esc(s.n) + '<span class="n">' + esc(s.k) + "</span></label>").join("");
  return '<div class="cat"><div class="row"><label><input type="checkbox" class="cat-box" data-c="' + ci + '"' +
    (c.subs.some((_, si) => on(si)) ? " checked" : "") + '><span class="sw" style="background:' + c.color + '"></span>' +
    esc(c.name) + "</label>" + more + '</div><div class="subs" data-c="' + ci + '" hidden>' + rows + "</div></div>";
}
function buildPanel(title, layers, active) {
  const D = cur.D, el = document.getElementById("country");
  const kinds = layers.length > 1 ? '<div class="kinds">' + layers.map(l => '<button type="button" data-url="' + l.url +
    '"' + (l.url === active ? ' class="on"' : "") + ">" + esc(__KIND_NAMES__[l.iso3 === "WORLD" ? "world" : l.kind] || l.kind) +
    "</button>").join("") + "</div>" : "";
  el.innerHTML = "<h2>" + esc(title) + "</h2>" + kinds +
    '<div class="all"><button type="button" id="select-all">Select all</button><button type="button" id="clear-all">Clear all</button></div>' +
    D.cats.map(categoryHtml).join("");
  el.querySelectorAll(".kinds button").forEach(b => b.addEventListener("click", () => showLayer(title, layers, b.dataset.url)));
  const catBoxes = [...el.querySelectorAll("input.cat-box")], subBoxes = [...el.querySelectorAll("input.sub-box")];
  const subsOf = c => subBoxes.filter(b => b.dataset.c === c);
  const sync = () => {
    hidden.clear();
    subBoxes.forEach(b => { if (!b.checked) hidden.add(b.dataset.c + ":" + b.dataset.s); });
    catBoxes.forEach(cb => { const m = subsOf(cb.dataset.c), on = m.filter(b => b.checked).length;
      cb.checked = on > 0; cb.indeterminate = on > 0 && on < m.length; });
    update();
  };
  catBoxes.forEach(cb => { const m = subsOf(cb.dataset.c), on = m.filter(b => b.checked).length;
    cb.indeterminate = on > 0 && on < m.length; });
  catBoxes.forEach(cb => cb.addEventListener("change", () => { subsOf(cb.dataset.c).forEach(b => b.checked = cb.checked); sync(); }));
  subBoxes.forEach(b => b.addEventListener("change", sync));
  el.querySelectorAll("button.more").forEach(btn => btn.addEventListener("click", () => {
    const box = el.querySelector('.subs[data-c="' + btn.dataset.c + '"]');
    box.hidden = !box.hidden; btn.textContent = box.hidden ? "notes \\u25B8" : "notes \\u25BE"; }));
  el.querySelector("#select-all").addEventListener("click", () => { subBoxes.forEach(b => b.checked = true); sync(); });
  el.querySelector("#clear-all").addEventListener("click", () => { subBoxes.forEach(b => b.checked = false); sync(); });
  const spotCats = new Set((D.spots ? D.spots.features : []).map(f => f.properties.c));
  document.getElementById("dots-row").hidden = ![...spotCats].some(c => isTrekker(D.cats[c]));
  document.getElementById("rare-dots-row").hidden = ![...spotCats].some(c => !isTrekker(D.cats[c]));
  document.getElementById("raster-note").hidden = !D.raster;
  const g = document.getElementById("guess-row");
  if (g) { g.hidden = !D.guesses;
    document.querySelector('#guesses option[value="confident"]').textContent = "only confident (" + D.conf + "%+)"; }
}
async function showLayer(title, layers, url) {
  if (cur && cur.url === url) { buildPanel(title, layers, url); update(); return; }   // same layer: just retitle
  const el = document.getElementById("country");
  if (!cache[url]) {
    const l = layers.find(x => x.url === url);
    el.innerHTML = "<h2>" + esc(title) + '</h2><p class="muted">Loading ' + l.mb + " MB...</p>";
    try { cache[url] = await (await fetch(url)).json(); }
    catch (e) { el.innerHTML = "<h2>" + esc(title) + '</h2><p class="muted">Couldn\\'t load ' + esc(url) +
      ". Is the server running from the folder that holds your projects?</p>"; return; }
  }
  clearLayer();
  const D = cache[url], base = url.replace(/[^/]*$/, "");
  D.cats.forEach(c => { if (COLOR_FIX[c.label]) c.color = COLOR_FIX[c.label]; });
  hidden = hiddenByUrl[url] || (hiddenByUrl[url] = new Set());
  cur = { D, url, base,
          tiles: D.chunks ? D.chunks.map(ch => ({ bbox: ch.bbox, li: 0, url: base + ch.url, fc: null, on: false, h: null }))
                          : D.levels.map((lvl, li) => lvl.tiles.map(t => ({ fc: t.fc, bbox: t.bbox, li, on: false, h: null }))).flat(),
          dots: D.spots && D.spots.features.length ? A.makeDots(D.spots) : null, dotsOn: false,
          rasters: {}, rasterSig: null };
  buildPanel(title, layers, url);
  update();
}
async function selectCountry(iso3) {
  const country = byIso[iso3]; if (!country) return;
  document.getElementById("q").value = country.name;
  const layers = layersFor(iso3), own = layers.find(l => l.iso3 === iso3);
  const bb = own && cache[own.url] ? cache[own.url].bounds : country.bbox;
  const flying = A.fly(bb);
  if (!layers.length) {
    clearLayer(); update();
    document.getElementById("country").innerHTML = "<h2>" + esc(country.name) +
      '</h2><p class="muted">No map for this country yet.</p>';
    return flying;
  }
  // stay on the layer you're looking at (e.g. the world camera map) if it covers this country
  const keep = cur && layers.some(l => l.url === cur.url) ? cur.url : (layers.find(l => l.kind === "car") || layers[0]).url;
  await Promise.all([flying, showLayer(country.name, layers, keep)]);
}
function showWorld(fly) {
  document.getElementById("q").value = "";
  if (fly) A.fly(WORLD_VIEW);
  if (worldLayer) return showLayer("Whole world", [worldLayer], worldLayer.url);
  clearLayer(); update();
  document.getElementById("country").innerHTML = '<p class="muted">Search for a country.</p>';
}
function wire() {
  fillSearch();
  const q = document.getElementById("q");
  const go = () => { const c = findCountry(q.value); if (c) selectCountry(c.iso3); };
  q.addEventListener("change", go);
  q.addEventListener("keydown", e => { if (e.key === "Enter") go(); });
  document.getElementById("world").addEventListener("click", () => showWorld(true));
  const slider = document.getElementById("width"), out = document.getElementById("width-value");
  slider.addEventListener("input", () => { widthScale = +slider.value; out.textContent = slider.value + "x"; update(); });
  const gs = document.getElementById("guesses");
  if (gs) gs.addEventListener("change", e => { guessMode = e.target.value; update(); });
  document.getElementById("dots").addEventListener("change", e => { dotsOn = e.target.checked; update(); });
  document.getElementById("rare-dots").addEventListener("change", e => { rareDotsOn = e.target.checked; update(); });
  A.addOutlines(W.outlines, iso3 => selectCountry(iso3));
  A.onIdle(update);
  showWorld(false);
  // a link like .../sv-world-map/?country=Kenya opens straight on that country
  const want = new URLSearchParams(location.search).get("country");
  if (want) { const c = findCountry(want); if (c) selectCountry(c.iso3); }
}
__ADAPTER__
</script>
__TAIL__
</body></html>
"""

GUESS_CONTROLS = """<label class="width" id="guess-row" hidden>Guesses <select id="guesses">
    <option value="all">show all</option>
    <option value="confident">only confident</option>
    <option value="unsure">only unsure: worth verifying</option>
    <option value="none">hide, my checks only</option></select></label>"""

GOOGLE_ADAPTER = """
function initMap() {
  const map = new google.maps.Map(document.getElementById("map"), {
    center: { lat: 20, lng: 15 }, zoom: 2, mapTypeId: "roadmap", streetViewControl: true });
  const outlines = new google.maps.Data();
  let outlinesOn = false;
  A = {
    zoom: () => map.getZoom(),
    bounds() { const b = map.getBounds(); if (!b) return null;
      const sw = b.getSouthWest(), ne = b.getNorthEast(); return [sw.lng(), sw.lat(), ne.lng(), ne.lat()]; },
    onIdle: f => map.addListener("idle", f),
    addOutlines(fc, onClick) {
      outlines.addGeoJson(fc);
      outlines.setStyle({ fillColor: "#1f4fd8", fillOpacity: 0.12, strokeColor: "#1f4fd8", strokeWeight: 1.5 });
      outlines.addListener("click", e => onClick(e.feature.getProperty("iso3")));
    },
    showOutlines(on) { if (on !== outlinesOn) { outlines.setMap(on ? map : null); outlinesOn = on; } },
    makeTile(fc) { const d = new google.maps.Data(); d.addGeoJson(fc);
      d.addListener("click", e => window.open(svLink(e.latLng.lat(), e.latLng.lng()), "_blank")); return d; },
    show: (d, on) => d.setMap(on ? map : null),
    makeRaster: (urlFor, color) => ({
      tileSize: new google.maps.Size(256, 256), maxZoom: 8, name: "lines",
      getTile(coord, zoom, doc) {
        const c = doc.createElement("canvas"); c.width = c.height = 512;
        c.style.width = c.style.height = "256px";
        const url = urlFor(coord.x, coord.y, zoom);
        if (url) drawThick(c, url, zoom, color);
        return c;
      },
      releaseTile() {},
    }),
    setRasters(list) { map.overlayMapTypes.clear(); list.forEach(m => map.overlayMapTypes.push(m)); },
    makeDots(fc) { const d = new google.maps.Data(); d.addGeoJson(fc);
      d.addListener("click", e => window.open(svLink(e.latLng.lat(), e.latLng.lng()), "_blank")); return d; },
    styleDots(d, fn) { d.setStyle(f => { const s = fn({ c: f.getProperty("c"), n: f.getProperty("n") });
      return { visible: s.visible, zIndex: 10, icon: { path: google.maps.SymbolPath.CIRCLE, scale: s.r,
               fillColor: s.color, fillOpacity: 1, strokeColor: "#ffffff", strokeWeight: 1.5 } }; }); },
    style(d, fn) { d.setStyle(f => { const s = fn({ c: f.getProperty("c"), s: f.getProperty("s"), f: f.getProperty("f") });
      return { strokeColor: s.color, strokeWeight: s.weight, strokeOpacity: s.opacity, visible: s.visible, zIndex: s.z }; }); },
    async fly(bb) {
      // Google's raster maps animate one zoom step at a time, so: out, across, then in.
      const div = map.getDiv(), latRad = l => Math.log(Math.tan(Math.PI / 4 + l * Math.PI / 360));
      const zx = Math.log2(div.clientWidth / 256 / Math.max((bb[2] - bb[0]) / 360, 1e-6));
      const zy = Math.log2(div.clientHeight / 256 / Math.max((latRad(bb[3]) - latRad(bb[1])) / (2 * Math.PI), 1e-6));
      const target = Math.max(2, Math.min(17, Math.floor(Math.min(zx, zy))));
      while (map.getZoom() > Math.min(target, 4)) { map.setZoom(map.getZoom() - 1); await sleep(140); }
      map.panTo({ lat: (bb[1] + bb[3]) / 2, lng: (bb[0] + bb[2]) / 2 }); await sleep(650);
      while (map.getZoom() < target) { map.setZoom(map.getZoom() + 1); await sleep(170); }
    },
  };
  const coverage = new google.maps.StreetViewCoverageLayer();
  document.getElementById("coverage").addEventListener("change", e => coverage.setMap(e.target.checked ? map : null));
  wire();
}
"""

LEAFLET_ADAPTER = """
(function () {
  const map = L.map("map", { preferCanvas: true, worldCopyJump: true }).setView([20, 15], 2);
  const esri = s => "https://server.arcgisonline.com/ArcGIS/rest/services/" + s + "/MapServer/tile/{z}/{y}/{x}";
  const bases = {
    "OpenStreetMap": L.tileLayer("https://tile.openstreetmap.org/{z}/{x}/{y}.png",
      { maxZoom: 19, attribution: "&copy; OpenStreetMap contributors" }),
    "Light gray": L.tileLayer(esri("Canvas/World_Light_Gray_Base"), { maxZoom: 16, attribution: "Tiles &copy; Esri" }),
    "Satellite": L.tileLayer(esri("World_Imagery"), { maxZoom: 18, attribution: "Tiles &copy; Esri, Maxar, Earthstar Geographics" }),
  };
  bases["OpenStreetMap"].addTo(map);
  L.control.layers(bases, null, { position: "topright" }).addTo(map);
  let outlines = null, outlinesOn = false, rasters = [];
  const EMPTY = "data:image/gif;base64,R0lGODlhAQABAIAAAAAAAP///yH5BAEAAAAALAAAAAABAAEAAAIBRAA7";
  const Thick = L.GridLayer.extend({ createTile(coords, done) {
    const c = document.createElement("canvas"); c.width = c.height = 512;
    const url = this.options.urlFor(coords.x, coords.y, coords.z);
    if (url) drawThick(c, url, coords.z, this.options.color, () => done(null, c)); else setTimeout(() => done(null, c), 0);
    return c;
  } });
  A = {
    zoom: () => map.getZoom(),
    bounds() { const b = map.getBounds(); return [b.getWest(), b.getSouth(), b.getEast(), b.getNorth()]; },
    onIdle: f => map.on("moveend zoomend", f),
    addOutlines(fc, onClick) {
      outlines = L.geoJSON(fc, { style: { color: "#1f4fd8", weight: 1.5, fillColor: "#1f4fd8", fillOpacity: 0.12 },
        onEachFeature: (f, l) => l.on("click", ev => { L.DomEvent.stopPropagation(ev); onClick(f.properties.iso3); }) });
    },
    showOutlines(on) { if (outlines && on !== outlinesOn) { on ? outlines.addTo(map) : map.removeLayer(outlines); outlinesOn = on; } },
    makeTile: fc => L.geoJSON(fc, { interactive: false }),
    show: (g, on) => on ? g.addTo(map) : map.removeLayer(g),
    makeRaster: (urlFor, color) => new Thick({ urlFor, color, maxNativeZoom: 8, maxZoom: 19, keepBuffer: 4 }),
    setRasters(list) {
      rasters.forEach(l => { if (!list.includes(l)) map.removeLayer(l); });
      list.forEach((l, i) => { if (!map.hasLayer(l)) l.addTo(map); l.setZIndex(10 + i); });
      rasters = list;
    },
    makeDots: fc => L.geoJSON(fc, { interactive: false, pointToLayer: (f, ll) =>
      L.circleMarker(ll, { radius: 5, color: "#ffffff", weight: 1.5, fillOpacity: 1 }) }),
    styleDots(g, fn) { g.eachLayer(l => { const s = fn(l.feature.properties);
      l.setStyle({ fillColor: s.color, opacity: s.visible ? 1 : 0, fillOpacity: s.visible ? 1 : 0 }); l.setRadius(s.r); }); },
    style(g, fn) { g.setStyle(f => { const s = fn(f.properties);
      return { color: s.color, weight: s.weight, opacity: s.visible ? s.opacity : 0 }; }); },
    fly(bb) { return new Promise(res => { map.once("moveend", res);
      map.flyToBounds([[bb[1], bb[0]], [bb[3], bb[2]]], { duration: 1.6, padding: [20, 20] }); }); },
  };
  map.on("click", e => { if (map.getZoom() < OUTLINE_MAX_ZOOM) return;
    L.popup().setLatLng(e.latlng).setContent('<a target="_blank" href="' + svLink(e.latlng.lat, e.latlng.lng) +
      '">Open Street View here</a>').openOn(map); });
  wire();
})();
"""


def build(layers, countries, outlines, google_key, out_dir=None):
    out_dir = out_dir or OUT_DIR
    world = {"countries": countries, "layers": layers, "outlines": outlines}
    common = (PAGE.replace("__PANEL_CSS__", PANEL_CSS.replace("__TOP__", "60"))
              .replace("__WORLD__", json.dumps(world, separators=(",", ":")))
              .replace("__WIDTH_JS__", WIDTH_JS).replace("__PITCH__", str(LABEL_PITCH)).replace("__FOV__", str(LABEL_FOV))
              .replace("__KIND_NAMES__", json.dumps(KIND_NAMES)))
    has_car = any(l["kind"] == "car" for l in layers)
    guesses = GUESS_CONTROLS if has_car else ""
    out_dir.mkdir(exist_ok=True)

    leaflet = (common.replace("__HEAD__", '<link rel="stylesheet" href="https://cdnjs.cloudflare.com/ajax/libs/leaflet/1.9.4/leaflet.min.css">\n'
                                          '<script src="https://cdnjs.cloudflare.com/ajax/libs/leaflet/1.9.4/leaflet.min.js"></script>')
               .replace("__EXTRA_CONTROLS__", guesses).replace("__CLICK_HELP__", "Click a road to open Street View there.")
               .replace("__ADAPTER__", LEAFLET_ADAPTER).replace("__TAIL__", "")
               .replace(".panel { position: absolute; top: 60px;", ".panel { position: absolute; top: 90px;"))
    (out_dir / "osm.html").write_text(leaflet, encoding="utf-8")
    print(f"Wrote {out_dir / 'osm.html'}")

    if not google_key:
        print("Skipped index.html (Google Maps): no GOOGLE_MAPS_API_KEY in .env")
        return
    google = (common.replace("__HEAD__", "")
              .replace("__EXTRA_CONTROLS__", guesses + '\n  <label><input type="checkbox" id="coverage"> '
                                                       "Google's Street View coverage (blue)</label>")
              .replace("__CLICK_HELP__", "Click a line to open Street View there in a new tab.")
              .replace("__ADAPTER__", GOOGLE_ADAPTER)
              .replace("__TAIL__", f'<script async src="https://maps.googleapis.com/maps/api/js?key={google_key}'
                                   '&loading=async&callback=initMap"></script>'))
    (out_dir / "index.html").write_text(google, encoding="utf-8")
    print(f"Wrote {out_dir / 'index.html'} (contains your API key, so don't share it)")


def main():
    layers = find_layers()
    if not layers:
        raise SystemExit("No country layers found. Run `python step5_line_map.py` (and/or --by-camera) "
                         "in each <country>-sv-cars folder first.")
    for l in layers:
        print(f"  {l['country']:<14} {l['kind']:<7} {l['mb']:>6} MB  {l['url']}")
    countries, outlines = world_info(layers)
    load_dotenv(ROOT / ".env")
    build(layers, countries, outlines, os.environ.get("GOOGLE_MAPS_API_KEY", ""))
    print(f"\nServe {PARENT} with `python -m http.server 8000` and open http://localhost:8000/sv-world-map/")


if __name__ == "__main__":
    main()
