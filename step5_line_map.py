"""Step 5: draw each car's roads as continuous lines instead of dots.

Every panorama is joined to its nearest neighbours with the same car label
(within --link-m metres). Along a road, the points are ~250 m apart, so the
links chain into lines that follow the road. Where the car changes, or where
coverage has a gap, the line breaks.

The interactive maps use levels of detail so they stay fast: zoomed out you
see simplified lines for the whole country; zoom in and the full-detail lines
load, but only for the part of the country on screen.

    python step5_line_map.py
    python step5_line_map.py --no-inferred     # only drives you checked yourself
    python step5_line_map.py --by-camera       # no labels needed: Gen 3 (red) vs Gen 4 (blue)
                                               # for all coverage -> <country>_camera_lines*

Writes to output/:
  <country>_car_lines.png          poster-style map
  <country>_car_lines.html         interactive map on open basemaps (OpenStreetMap,
                               satellite), with the country's outline and towns from
                               Natural Earth
  <country>_car_lines_google.html  the same lines on real Google Maps, with Google's
                               own blue Street View layer to compare against.
                               Only made if GOOGLE_MAPS_API_KEY is set (.env).
  <country>_car_lines.geojson      the full-detail lines, for QGIS / geojson.io
"""
import argparse
import html
import re
import json
import os
import urllib.request
from collections import defaultdict

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from dotenv import load_dotenv
from matplotlib.collections import LineCollection
from matplotlib.patches import Patch
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import minimum_spanning_tree
from shapely.geometry import LineString
from sklearn.neighbors import BallTree

from common import (grid_cell, GEN_NAMES, COUNTRY_ISO3, COUNTRY_NAME, SLUG, data_bounds, EARTH_R_M, LABEL_COLORS, LABEL_DESCRIPTIONS, LABEL_IDS, load_labels,
                    load_points, seeds_per_drive, thin, to_radians)
from config import DATA, LABEL_FOV, LABEL_PITCH, OUT, POINTS_WITH_DRIVES_CSV, UNLABELED_COLOR
import model
from step4_build_map import propagate

import config
# Line-building distances. The defaults suit ~250 m between points; countries
# set up with a bigger --spacing get scaled values in their config.py.
LINE_THIN_M = getattr(config, "LINE_THIN_M", 300)
LINE_LINK_M = getattr(config, "LINE_LINK_M", 900)
LINE_BRIDGE_M = getattr(config, "LINE_BRIDGE_M", 3000)

NE_BASE = "https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/geojson/"
M_PER_DEG = 111_320

# Levels of detail for the interactive maps. Each level is used up to max_zoom.
# tol_m: how much the lines are simplified; min_len_m: shorter bits are dropped;
# tile_deg: split into tiles of this size and only load the ones on screen.
# max_points / max_tile_points: if a level comes out bigger than this, it is
# simplified harder until it fits, so huge countries (India) stay fast too.
# tol_m is about one screen pixel at the level's top zoom, so simplifying is invisible.
# Budgets keep what's on screen at once to roughly 80k points even for India:
# the two zoomed-out levels show (nearly) the whole country, so they get a
# total budget; the zoomed-in ones get a budget per tile.
LEVELS = [
    {"max_zoom": 5,  "tol_m": 4000, "min_len_m": 8000, "tile_deg": None, "max_points": 40_000},
    {"max_zoom": 7,  "tol_m": 1000, "min_len_m": 2000, "tile_deg": 2.0,  "max_points": 80_000},
    {"max_zoom": 9,  "tol_m": 250,  "min_len_m": 500,  "tile_deg": 1.0,  "max_tile_points": 1_000},
    {"max_zoom": 99, "tol_m": 20,   "min_len_m": 0,    "tile_deg": 0.25},          # full detail, never trimmed
]

# Line width in screen pixels at a given zoom, roughly like Google's blue
# Street View lines: hairline when zoomed out, wider when zoomed in.
WIDTH_JS = "function svWidth(z) { return Math.max(1, Math.min(6, 0.5 * z - 2)); }"
SV_LINK_JS = (f"function svLink(lat, lng) {{ return 'https://www.google.com/maps/@?api=1&map_action=pano"
              f"&viewpoint=' + lat.toFixed(6) + ',' + lng.toFixed(6) + '&pitch={LABEL_PITCH}&fov={LABEL_FOV}'; }}")


# Strong, distinct colors that stay readable on Google Maps and OpenStreetMap:
# no pale tints (they vanish on light basemaps) and no light blue (that's
# Google's own Street View coverage color).
READABLE_PALETTE = ["#e6194b", "#7b2fbe", "#009e73", "#f58231", "#c51b7d",
                    "#8c510a", "#1d1d1d", "#6a8d00", "#d4a017", "#0b5394", "#00a3a3", "#911eb4"]
COLORS = {}      # filled in main(); falls back to config.py colors
UNCHECKED_CANDIDATES = ["#1d1d1d", "#ff1493", "#00bcd4", "#ffd600"]   # black, hot pink, cyan, yellow


def unchecked_web_color():
    used = {c.lower() for c in COLORS.values()}
    return next((c for c in UNCHECKED_CANDIDATES if c.lower() not in used), UNCHECKED_CANDIDATES[1])


def assign_colors(labels, use_config):
    if use_config:
        return {l: LABEL_COLORS.get(l, "#111111") for l in labels}
    ordered = sorted(labels, key=lambda l: (config_order(l), l))
    return {l: READABLE_PALETTE[i % len(READABLE_PALETTE)] for i, l in enumerate(ordered)}


KIND = "car"          # "camera" with --by-camera: file names, title, panel text
NAME_OVERRIDE = {}    # descriptions used instead of config.py's in --by-camera mode
CAMERA_COLORS = {"gen3": "#e6194b", "gen4": "#1f4fd8",    # red = Gen 3, blue = Gen 4
                 "gen3_trekker": "#f58231", "res1664": "#7b2fbe"}


def color(lab):
    if not lab:
        return UNLABELED_COLOR
    return COLORS.get(lab) or LABEL_COLORS.get(lab, "#111111")


def describe(lab):
    if lab in NAME_OVERRIDE:
        return NAME_OVERRIDE[lab]
    return LABEL_DESCRIPTIONS.get(lab, lab) if lab else "Not checked"


def config_order(lab):
    return LABEL_IDS.index(lab) if lab in LABEL_IDS else len(LABEL_IDS)


# ------------------------------------------------------------- building lines
def link_pairs(p, link_m, k, bridge_m=0):
    """Index pairs that trace the roads: link each point to its k-1 nearest
    neighbours within link_m, then keep only the minimum spanning tree of those
    links. The tree drops the little triangles between consecutive points, so
    each road becomes one clean chain that only branches at real junctions.
    Points on the same OSM road (way_id) may link across longer gaps, up to
    bridge_m, so sparse stretches of one road don't break into dashes."""
    lnglat = p[["lng", "lat"]].to_numpy()
    if len(p) < 2:
        return lnglat, np.empty((0, 2), dtype=int)
    xy = to_radians(p)
    k = min(k, len(p))
    dist, idx = BallTree(xy, metric="haversine").query(xy, k=k)
    i = np.repeat(np.arange(len(p)), k - 1)
    j = idx[:, 1:].ravel()
    d = dist[:, 1:].ravel() * EARTH_R_M
    ok = d <= link_m
    if bridge_m and "way_id" in p:
        w = p["way_id"].astype(str).to_numpy()
        same_road = (w[i] == w[j]) & ~np.isin(w[i], ["", "nan", "None"])
        ok |= same_road & (d <= bridge_m)
    graph = coo_matrix((d[ok] + 1e-3, (i[ok], j[ok])), shape=(len(p), len(p)))
    tree = minimum_spanning_tree(graph).tocoo()
    return lnglat, np.c_[tree.row, tree.col]


def lone_points(lnglat, pairs):
    """Panoramas with no neighbour close enough to make a line: kept as tiny
    two-point stubs, so a single isolated panorama still shows up on the map."""
    linked = np.zeros(len(lnglat), dtype=bool)
    if len(pairs):
        linked[pairs.ravel()] = True
    return [np.array([p, p + (1e-5, 0)]) for p in lnglat[~linked]]


def chains(lnglat, pairs):
    """Merge two-point links into long polylines: walk from every endpoint or
    junction until the next one. Far fewer, longer lines = much faster maps."""
    adj = defaultdict(list)
    for e, (a, b) in enumerate(pairs):
        adj[a].append((b, e))
        adj[b].append((a, e))
    used = np.zeros(len(pairs), dtype=bool)

    def walk(start, nxt, e):
        path, cur = [start], nxt
        used[e] = True
        while True:
            path.append(cur)
            if len(adj[cur]) != 2:
                break
            (n1, e1), (n2, e2) = adj[cur]
            nn, ne = (n2, e2) if e1 == e else (n1, e1)
            if used[ne]:
                break
            used[ne] = True
            e, cur = ne, nn
        return path

    out = []
    for v in list(adj):
        if len(adj[v]) != 2:
            out += [walk(v, u, e) for u, e in adj[v] if not used[e]]
    for v in list(adj):                       # leftover closed loops
        out += [walk(v, u, e) for u, e in adj[v] if not used[e]]
    return [lnglat[c] for c in out]


def norm_note(n):
    return " ".join(str(n).lower().split())


def assign_notes(pts, seeds):
    """Each point on a drive you checked takes the note of the nearest check
    on that drive with the same label. Filled-in and unchecked drives get none."""
    pts["note"] = ""
    seeds = seeds.assign(note=seeds["note"].fillna("").map(norm_note))
    for did, s in seeds.groupby("drive_now"):
        on_drive = pts.index[(pts["drive_id"] == did) & pts["status"].isin(["checked", "mixed"])]
        for lab, g in pts.loc[on_drive].groupby("label"):
            ss = s[s["label"] == lab]
            if ss.empty:
                continue
            if ss["note"].nunique() == 1:
                pts.loc[g.index, "note"] = ss["note"].iat[0]
            else:
                _, nn = BallTree(to_radians(ss), metric="haversine").query(to_radians(g), k=1)
                pts.loc[g.index, "note"] = ss["note"].to_numpy()[nn[:, 0]]
    # filled-in roads copy the note of the checked road they borrowed their car from
    if "fill_from" in pts:
        filled = pts.index[(pts["status"] == "inferred") & (pts["fill_from"] >= 0)]
        pts.loc[filled, "note"] = pts.loc[pts.loc[filled, "fill_from"], "note"].to_numpy()
    return pts


def simplify(lines, tol_m, min_len_m):
    out = []
    for c in lines:
        ls = LineString(c)
        if ls.length * M_PER_DEG < min_len_m:
            continue
        s = ls.simplify(tol_m / M_PER_DEG, preserve_topology=False) if tol_m else ls
        if len(s.coords) >= 2:
            out.append(np.asarray(s.coords))
    return out


def build_level(full, cats, subs, lv, tol_m, min_len_m):
    tiles = defaultdict(lambda: defaultdict(list))
    for ci, lab in enumerate(cats):
        for si, note in enumerate(subs[lab]):
            for fi in (0, 1, 2):                           # 0 checked, 1 confident guess, 2 unsure guess
                for c in simplify(full.get((lab, note, fi), []), tol_m, min_len_m):
                    if lv["tile_deg"] is None:
                        tiles["all"][(ci, si, fi)].append(c)
                        continue
                    for s in range(0, len(c) - 1, 63):    # pieces of <= 64 points
                        piece = c[s:s + 64]
                        key = tuple(np.floor(piece[0] / lv["tile_deg"]).astype(int))
                        tiles[key][(ci, si, fi)].append(piece)
    out_tiles, sizes = [], []
    for per_cat in tiles.values():
        allpts = np.vstack([p for ps in per_cat.values() for p in ps])
        bbox = [round(float(v), 4) for v in (*allpts.min(0), *allpts.max(0))]   # w, s, e, n
        feats = [{"type": "Feature", "properties": {"c": ci, "s": si, "f": fi},
                  "geometry": {"type": "MultiLineString",
                               "coordinates": [np.round(p, 4 if tol_m >= 200 else 5).tolist() for p in ps]}}
                 for (ci, si, fi), ps in sorted(per_cat.items())]
        out_tiles.append({"bbox": bbox, "fc": {"type": "FeatureCollection", "features": feats}})
        sizes.append(len(allpts))
    return out_tiles, sum(sizes), max(sizes, default=0)


def build_levels(full, cats, subs):
    """Per level: a list of tiles, each with a bbox and a FeatureCollection
    (one MultiLineString per car type and note). Levels that come out too big
    for a smooth map are simplified harder until they fit their budget."""
    levels = []
    for lv in LEVELS:
        tol, min_len = lv["tol_m"], lv["min_len_m"]
        for _ in range(10):
            out_tiles, n_pts, biggest = build_level(full, cats, subs, lv, tol, min_len)
            too_big = (n_pts > lv.get("max_points", np.inf)) or (biggest > lv.get("max_tile_points", np.inf))
            if not too_big:
                break
            # over budget: drop the shortest bits first (invisible at this zoom anyway),
            # and only bend lines a little more (at most 2x the one-pixel tolerance)
            min_len = max(min_len, 500) * 2
            tol = min(tol * 1.25, lv["tol_m"] * 2)
        levels.append({"maxZoom": lv["max_zoom"], "tiles": out_tiles})
        print(f"  zoom <= {lv['max_zoom']:>2}: {len(out_tiles):>5} tile(s), {n_pts:>9,} points"
              + (f" (hiding bits under {min_len / 1000:,.0f} km to stay fast)" if min_len != lv["min_len_m"] else ""))
    return levels


# ------------------------------------------------------------- open map data
def natural_earth(name):
    """Download a Natural Earth layer once and cache it in data/."""
    path = DATA / f"{name}.geojson"
    if not path.exists():
        try:
            print(f"Downloading {name} from Natural Earth (one time)...")
            urllib.request.urlretrieve(NE_BASE + f"{name}.geojson", path)
        except Exception as e:
            print(f"  couldn't download it ({e}); continuing without it.")
            return None
    return gpd.read_file(path)


def load_places():
    """The country's towns, with Natural Earth's own ranking of which to show first."""
    pp = natural_earth("ne_10m_populated_places_simple")
    if pp is None:
        return []
    ke = pp[pp["adm0_a3"] == COUNTRY_ISO3].sort_values("min_zoom")
    return [{"name": r.name, "lat": round(float(r.latitude), 4), "lng": round(float(r.longitude), 4),
             "major": float(r.min_zoom) <= 6.1, "capital": r.featurecla == "Admin-0 capital"}
            for r in ke.itertuples()]


def country_outline(world):
    if world is None:
        return None
    return json.loads(world[world["ADM0_A3"] == COUNTRY_ISO3][["geometry"]].simplify(0.01).to_json())


# ------------------------------------------------------------- poster
def poster(full, order, world, width, bounds, places):
    fig = plt.figure(figsize=(12, 11), dpi=200)
    ax = fig.add_axes([0.0, 0.0, 0.66, 1.0])
    if world is not None:
        world.plot(ax=ax, color="#f4f4f2", edgecolor="#cfcfcb", linewidth=0.6)
        world[world["ADM0_A3"] == COUNTRY_ISO3].plot(ax=ax, color="#e9e9e7", edgecolor="#3d3d3d", linewidth=1.2)
    if full.get(""):
        ax.add_collection(LineCollection(full[""], colors=UNLABELED_COLOR, linewidths=0.7,
                                         capstyle="round", zorder=2))
    for lab in order:   # biggest first, so small categories stay visible on top
        ax.add_collection(LineCollection(full[lab], colors=color(lab), linewidths=width,
                                         capstyle="round", joinstyle="round", zorder=3))
    for t in [p for p in places if p["major"]][:10]:
        big = t["capital"]
        ax.plot(t["lng"], t["lat"], "o", ms=9 if big else 4, color="#2f3437", zorder=5)
        ax.annotate(t["name"], (t["lng"], t["lat"]), xytext=(7, -2 if big else 3), textcoords="offset points",
                    fontsize=17 if big else 9, fontweight="bold" if big else "normal",
                    color="#2f3437", zorder=6)
    ax.set_xlim(bounds[0], bounds[2])
    ax.set_ylim(bounds[1], bounds[3])
    ax.set_aspect("equal")
    ax.axis("off")
    handles = [Patch(facecolor=color(l), edgecolor="#3d3d3d", label=describe(l))
               for l in sorted(order, key=config_order)]
    if full.get(""):
        handles.append(Patch(facecolor=UNLABELED_COLOR, edgecolor="#3d3d3d", label="Not checked"))
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.66, 0.93), frameon=False,
               fontsize=14, handlelength=1.6, handleheight=1.6, labelspacing=1.1, labelcolor="#2f3437")
    path = OUT / f"{SLUG}_{KIND}_lines.png"
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Wrote {path}")


# ------------------------------------------------------------- interactive pages
PANEL_CSS = """
  :root { --bg: #ffffff; --fg: #1d1d1d; --muted: #5f6368; }
  @media (prefers-color-scheme: dark) { :root { color-scheme: dark; --bg: #202124; --fg: #e8eaed; --muted: #a8acb1; } }
  html, body, #map { height: 100%; margin: 0; }
  .panel { position: absolute; top: __TOP__px; left: 10px; z-index: 1000; max-width: 290px;
           background: var(--bg); color: var(--fg); border-radius: 6px; padding: 12px 14px;
           font: 13px/1.5 system-ui, sans-serif; box-shadow: 0 1px 4px rgba(0,0,0,.3); }
  .panel h1 { font-size: 15px; margin: 0 0 6px; }
  .panel label { display: flex; align-items: center; gap: 7px; cursor: pointer; }
  .panel .sw { width: 12px; height: 12px; border-radius: 2px; flex: none; }
  .panel { max-height: calc(100vh - 130px); overflow-y: auto; }
  .panel .row { display: flex; align-items: center; justify-content: space-between; gap: 6px; }
  .panel .more { font: inherit; font-size: 11px; color: var(--muted); background: none; border: none;
                 cursor: pointer; padding: 0 2px; white-space: nowrap; }
  .panel .subs { margin: 1px 0 5px 25px; font-size: 12px; }
  .panel .sub .n { margin-left: auto; padding-left: 10px; color: var(--muted); font-variant-numeric: tabular-nums; }
  .panel select { font: inherit; font-size: 12px; flex: 1; }
  .panel input[type=color] { width: 18px; height: 16px; padding: 0; border: none; background: none; cursor: pointer; }
  .panel p { margin: 8px 0 0; color: var(--muted); font-size: 12px; }
  .panel hr { border: none; border-top: 1px solid var(--muted); opacity: .4; margin: 8px 0; }
  .panel .width { display: flex; align-items: center; gap: 8px; }
  .panel .all { display: flex; gap: 6px; margin: 0 0 6px; }
  .panel .all button { flex: 1; font: inherit; font-size: 12px; padding: 3px 8px; cursor: pointer;
                       color: var(--fg); background: transparent; border: 1px solid var(--muted); border-radius: 4px; }
  .panel .all button:hover { background: rgba(127,127,127,.15); }
  .panel .width input { flex: 1; }
"""

# Shared by both pages: which level to show, which tiles are on screen, styling.
SHARED_JS = """
const D = __DATA__;
__WIDTH_JS__
__SV_LINK_JS__
const hidden = new Set();                 // "category:note" keys that are switched off
let guessMode = "all";                    // "Machine-learning guesses" dropdown
let widthScale = 1.5;                    // set by the "Line width" slider
function levelFor(z) { const i = D.levels.findIndex(l => z <= l.maxZoom); return i < 0 ? D.levels.length - 1 : i; }
function onScreen(bb, w, s, e, n) {       // bb = [west, south, east, north]; pad the view by 25%
  const dx = (e - w) * 0.25, dy = (n - s) * 0.25;
  return !(bb[2] < w - dx || bb[0] > e + dx || bb[3] < s - dy || bb[1] > n + dy);
}
function lineStyle(ci, si, z, filled) {
  const c = D.cats[ci], w = svWidth(z) * widthScale;
  return { color: c.color, weight: w, opacity: 0.95,
           visible: !hidden.has(ci + ":" + si) &&
                    (!filled || guessMode === "all" || guessMode === (filled === 1 ? "confident" : "unsure")) };
}
function wirePanel(update) {
  const slider = document.getElementById("width"), out = document.getElementById("width-value");
  slider.addEventListener("input", () => { widthScale = +slider.value; out.textContent = slider.value + "x"; update(); });
  const catBoxes = [...document.querySelectorAll("input.cat-box")];
  const subBoxes = [...document.querySelectorAll("input.sub-box")];
  const subsOf = c => subBoxes.filter(b => b.dataset.c === c);
  function sync() {
    hidden.clear();
    subBoxes.forEach(b => { if (!b.checked) hidden.add(b.dataset.c + ":" + b.dataset.s); });
    catBoxes.forEach(cb => {
      const mine = subsOf(cb.dataset.c), on = mine.filter(b => b.checked).length;
      cb.checked = on > 0; cb.indeterminate = on > 0 && on < mine.length; });
    update();
  }
  catBoxes.forEach(cb => cb.addEventListener("change", () => {
    subsOf(cb.dataset.c).forEach(b => b.checked = cb.checked); sync(); }));
  subBoxes.forEach(b => b.addEventListener("change", sync));
  document.querySelectorAll("button.more").forEach(btn => btn.addEventListener("click", () => {
    const box = document.querySelector('.subs[data-c="' + btn.dataset.c + '"]');
    box.hidden = !box.hidden; btn.textContent = box.hidden ? "notes \u25B8" : "notes \u25BE"; }));
  const setAll = on => { subBoxes.forEach(b => b.checked = on); sync(); };
  const gs = document.getElementById("guesses");
  if (gs) gs.addEventListener("change", e => { guessMode = e.target.value; update(); });
  document.getElementById("select-all").addEventListener("click", () => setAll(true));
  document.getElementById("clear-all").addEventListener("click", () => setAll(false));
  const uc = document.getElementById("unchecked-color");
  if (uc) uc.addEventListener("input", () => { D.cats.forEach(c => { if (!c.label) c.color = uc.value; }); update(); });
}
"""

GOOGLE_TEMPLATE = """<!doctype html>
<html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>__TITLE__</title>
<style>__PANEL_CSS__</style></head>
<body>
<div id="map"></div>
<div class="panel">
  <h1>__TITLE__</h1>
  <div class="all"><button type="button" id="select-all">Select all</button><button type="button" id="clear-all">Clear all</button></div>
  __CHECKBOXES__
  <hr>
  <label class="width">Line width <input type="range" id="width" min="0.5" max="4" step="0.25" value="1.5"><span id="width-value">1.5x</span></label>
  <label class="width">Guesses <select id="guesses">
    <option value="all">show all</option>
    <option value="confident">only confident (__CONF__%+)</option>
    <option value="unsure">only unsure: worth verifying</option>
    <option value="none">hide, my checks only</option></select></label>
  <label><input type="checkbox" id="coverage"> Google's Street View coverage (blue)</label>
  <p>Roads you didn't check are machine-learning guesses from the ones you did. Click "notes" to filter by what you wrote. The number is how many checks. Zoom in for full detail. Click a line to open Street View there in a new tab.</p>
</div>
<script>
__SHARED_JS__
function initMap() {
  const map = new google.maps.Map(document.getElementById("map"), {
    center: { lat: (D.bounds[1] + D.bounds[3]) / 2, lng: (D.bounds[0] + D.bounds[2]) / 2 }, zoom: 6,
    mapTypeId: "roadmap", streetViewControl: true });
  map.fitBounds({ west: D.bounds[0], south: D.bounds[1], east: D.bounds[2], north: D.bounds[3] });
  const tiles = D.levels.map((lvl, li) => lvl.tiles.map(t => {
    const d = new google.maps.Data();
    d.addGeoJson(t.fc);
    d.addListener("click", e => window.open(svLink(e.latLng.lat(), e.latLng.lng()), "_blank"));
    return { d, bbox: t.bbox, li, on: false };
  })).flat();
  function update() {
    const z = map.getZoom(), li = levelFor(z), b = map.getBounds();
    if (!b) return;
    const sw = b.getSouthWest(), ne = b.getNorthEast();
    const style = f => { const s = lineStyle(f.getProperty("c"), f.getProperty("s"), z, f.getProperty("f"));
      return { strokeColor: s.color, strokeWeight: s.weight, strokeOpacity: s.opacity, visible: s.visible,
               zIndex: D.cats[f.getProperty("c")].label ? 2 : 1 }; };
    tiles.forEach(t => {
      const want = t.li === li && onScreen(t.bbox, sw.lng(), sw.lat(), ne.lng(), ne.lat());
      if (want) { t.d.setStyle(style); if (!t.on) { t.d.setMap(map); t.on = true; } }
      else if (t.on) { t.d.setMap(null); t.on = false; }
    });
  }
  map.addListener("idle", update);
  wirePanel(update);
  const coverage = new google.maps.StreetViewCoverageLayer();
  document.getElementById("coverage").addEventListener("change", e => coverage.setMap(e.target.checked ? map : null));
}
</script>
<script async src="https://maps.googleapis.com/maps/api/js?key=__KEY__&loading=async&callback=initMap"></script>
</body></html>
"""

LEAFLET_TEMPLATE = """<!doctype html>
<html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>__TITLE__</title>
<link rel="stylesheet" href="https://cdnjs.cloudflare.com/ajax/libs/leaflet/1.9.4/leaflet.min.css">
<script src="https://cdnjs.cloudflare.com/ajax/libs/leaflet/1.9.4/leaflet.min.js"></script>
<style>__PANEL_CSS__
  .town { font: 600 12px/1 system-ui, sans-serif; color: #1d1d1d; white-space: nowrap;
          text-shadow: 0 0 3px #fff, 0 0 3px #fff, 0 0 3px #fff; }
  .town.capital { font-size: 15px; }
</style></head>
<body>
<div id="map"></div>
<div class="panel">
  <h1>__TITLE__</h1>
  <div class="all"><button type="button" id="select-all">Select all</button><button type="button" id="clear-all">Clear all</button></div>
  __CHECKBOXES__
  <hr>
  <label class="width">Line width <input type="range" id="width" min="0.5" max="4" step="0.25" value="1.5"><span id="width-value">1.5x</span></label>
  <label class="width">Guesses <select id="guesses">
    <option value="all">show all</option>
    <option value="confident">only confident (__CONF__%+)</option>
    <option value="unsure">only unsure: worth verifying</option>
    <option value="none">hide, my checks only</option></select></label>
  <p>Roads you didn't check are machine-learning guesses from the ones you did. Click "notes" to filter by what you wrote. The number is how many checks. Zoom in for full detail. Click anywhere to open Street View there.</p>
</div>
<script>
__SHARED_JS__
const map = L.map("map", { preferCanvas: true });
map.fitBounds([[D.bounds[1], D.bounds[0]], [D.bounds[3], D.bounds[2]]]);
const esri = s => "https://server.arcgisonline.com/ArcGIS/rest/services/" + s + "/MapServer/tile/{z}/{y}/{x}";
const bases = {
  "OpenStreetMap": L.tileLayer("https://tile.openstreetmap.org/{z}/{x}/{y}.png",
    { maxZoom: 19, attribution: "&copy; OpenStreetMap contributors" }),
  "Light gray": L.tileLayer(esri("Canvas/World_Light_Gray_Base"), { maxZoom: 16, attribution: "Tiles &copy; Esri" }),
  "Satellite": L.tileLayer(esri("World_Imagery"), { maxZoom: 18, attribution: "Tiles &copy; Esri, Maxar, Earthstar Geographics" }),
};
bases["OpenStreetMap"].addTo(map);
L.control.layers(bases, null, { position: "topright" }).addTo(map);
if (D.outline) L.geoJSON(D.outline, { interactive: false, style: { color: "#222", weight: 2, fill: false } }).addTo(map);

const major = L.layerGroup().addTo(map), minor = L.layerGroup();
D.towns.forEach(t => {
  const g = t.major ? major : minor;
  L.circleMarker([t.lat, t.lng], { radius: t.capital ? 4 : 2.5, color: "#1d1d1d", weight: 1,
                                   fillOpacity: 1, interactive: false }).addTo(g);
  L.marker([t.lat, t.lng], { interactive: false, icon: L.divIcon({ className: "",
    html: '<div class="town' + (t.capital ? ' capital' : '') + '">' + t.name + '</div>',
    iconSize: [150, 16], iconAnchor: [-7, 8] }) }).addTo(g);
});

const tiles = D.levels.map((lvl, li) => lvl.tiles.map(t => ({
  g: L.geoJSON(t.fc, { interactive: false, style: f => lineStyle(f.properties.c, f.properties.s, map.getZoom(), f.properties.f) }),
  bbox: t.bbox, li, on: false }))).flat();
function update() {
  const z = map.getZoom(), li = levelFor(z), b = map.getBounds();
  const style = f => { const s = lineStyle(f.properties.c, f.properties.s, z, f.properties.f); return Object.assign(s, { opacity: s.visible ? s.opacity : 0 }); };
  tiles.forEach(t => {
    const want = t.li === li && onScreen(t.bbox, b.getWest(), b.getSouth(), b.getEast(), b.getNorth());
    if (want) { t.g.setStyle(style); if (!t.on) { t.g.addTo(map); t.on = true; } }
    else if (t.on) { map.removeLayer(t.g); t.on = false; }
  });
  if (z >= 8) map.addLayer(minor); else map.removeLayer(minor);
}
map.on("moveend zoomend", update);
update();
wirePanel(update);
map.on("click", e => L.popup().setLatLng(e.latlng)
  .setContent('<a target="_blank" href="' + svLink(e.latlng.lat, e.latlng.lng) + '">Open Street View here</a>')
  .openOn(map));
</script>
</body></html>
"""


CAR_HELP = ("Roads you didn't check are machine-learning guesses from the ones you did. "
            "Click \"notes\" to filter by what you wrote. The number is how many checks. ")
CAMERA_HELP = ("Colored by camera, from each panorama's image resolution and Google's trekker flag. "
               "Numbers are panoramas. ")


def page(template, levels, cats, subs, counts, top, extra, bounds):
    if KIND == "camera":
        template = re.sub(r'  <label class="width">Guesses <select id="guesses">.*?</select></label>\n', "",
                          template, flags=re.S).replace(CAR_HELP, CAMERA_HELP)
    web_color = {l: (color(l) if l else unchecked_web_color()) for l in cats}

    def swatch(l):
        if l:
            return f'<span class="sw" style="background:{web_color[l]}"></span>'
        return f'<input type="color" id="unchecked-color" value="{web_color[l]}" title="Change this color">'

    def category(ci, l):
        notes = subs[l]
        more = (f'<button type="button" class="more" data-c="{ci}">notes \u25B8</button>'
                if len(notes) > 1 else "")
        rows = "".join(
            f'<label class="sub"><input type="checkbox" class="sub-box" data-c="{ci}" data-s="{si}" checked>'
            f'{html.escape(n or "(no note)")}<span class="n">{counts.get((l, n), "")}</span></label>'
            for si, n in enumerate(notes))
        return (f'<div class="cat"><div class="row"><label><input type="checkbox" class="cat-box" data-c="{ci}" '
                f'checked>{swatch(l)}{html.escape(describe(l))}</label>{more}</div>'
                f'<div class="subs" data-c="{ci}" hidden>{rows}</div></div>')

    boxes = "\n  ".join(category(ci, l) for ci, l in enumerate(cats))
    data = {"cats": [{"label": l, "color": web_color[l]} for l in cats], "levels": levels,
            "bounds": bounds, **extra}
    shared = (SHARED_JS.replace("__DATA__", json.dumps(data, separators=(",", ":")))
              .replace("__WIDTH_JS__", WIDTH_JS).replace("__SV_LINK_JS__", SV_LINK_JS))
    template = (template.replace("__CONF__", str(round(model.CONFIDENT * 100)))
                .replace("__TITLE__", html.escape(f"{COUNTRY_NAME} Street View {KIND}s")))
    return (template.replace("__PANEL_CSS__", PANEL_CSS.replace("__TOP__", str(top)))
            .replace("__CHECKBOXES__", boxes).replace("__SHARED_JS__", shared))


def leaflet_page(levels, cats, subs, counts, outline, places, bounds):
    path = OUT / f"{SLUG}_{KIND}_lines.html"
    path.write_text(page(LEAFLET_TEMPLATE, levels, cats, subs, counts, 90,
                         {"outline": outline, "towns": places}, bounds),
                    encoding="utf-8")
    print(f"Wrote {path} ({path.stat().st_size / 1e6:.1f} MB)")


def google_page(levels, cats, subs, counts, bounds):
    load_dotenv()
    key = os.environ.get("GOOGLE_MAPS_API_KEY", "")
    if not key:
        print(f"Skipped {SLUG}_{KIND}_lines_google.html (no GOOGLE_MAPS_API_KEY in .env; see README).")
        return
    path = OUT / f"{SLUG}_{KIND}_lines_google.html"
    path.write_text(page(GOOGLE_TEMPLATE, levels, cats, subs, counts, 60, {}, bounds).replace("__KEY__", key), encoding="utf-8")
    print(f"Wrote {path} ({path.stat().st_size / 1e6:.1f} MB; contains your API key, so don't share it)")


# ------------------------------------------------------------- map tiles (zoomed out)
# Zoomed out, every road is drawn into ordinary map tiles (the way Google
# draws its own blue coverage layer), so nothing is left out, dense cities look
# dense, and the map stays fast. Zoomed in past RASTER_MAX_ZOOM, the interactive
# lines take over. One tile set per category (and per checked / guessed).
RASTER_MAX_ZOOM = 8
RASTER_MIN_ZOOM = 2
RASTER_WIDTH = {2: 1.2, 3: 1.3, 4: 1.4, 5: 1.5, 6: 1.6, 7: 1.8, 8: 2.0}   # line width in screen px
TILE_SCALE = 2        # 512 px images for 256 px tiles: sharp on Retina / high-DPI screens
SUPERSAMPLE = 2       # draw at 2x that and shrink: smooth edges without blur


def mercator_px(lnglat, z):
    scale = 256 * 2 ** z
    x = (lnglat[:, 0] + 180) / 360 * scale
    lat = np.radians(np.clip(lnglat[:, 1], -85, 85))
    y = (1 - np.log(np.tan(lat) + 1 / np.cos(lat)) / np.pi) / 2 * scale
    return np.c_[x, y]


def render_tiles(full, cats, subs, out_dir):
    """Write out_dir/<cat>_<guess>_<note>/<z>/<x>/<y>.png; returns {key: ["z/x/y", ...]} of tiles that exist."""
    import shutil
    from PIL import Image, ImageDraw
    if out_dir.exists():
        shutil.rmtree(out_dir)
    index = {}
    for ci, lab in enumerate(cats):
        rgb = tuple(int(color(lab)[i:i + 2], 16) for i in (1, 3, 5)) if lab else (150, 150, 150)
        for fi, (si, note) in [(fi, sn) for fi in (0, 1, 2) for sn in enumerate(subs[lab])]:
            lines = full.get((lab, note, fi), [])
            if not lines:
                continue
            key = f"{ci}_{fi}_{si}"
            index[key] = []
            for z in range(RASTER_MIN_ZOOM, RASTER_MAX_ZOOM + 1):
                width = RASTER_WIDTH[z]
                by_tile = defaultdict(list)
                for c in lines:
                    px = mercator_px(c, z)
                    simple = np.asarray(LineString(px).simplify(0.2).coords) if len(px) > 2 else px
                    for s in range(0, max(len(simple) - 1, 1), 63):
                        piece = simple[s:s + 64]
                        lo, hi = piece.min(0) - width, piece.max(0) + width
                        for tx in range(int(lo[0] // 256), int(hi[0] // 256) + 1):
                            for ty in range(int(lo[1] // 256), int(hi[1] // 256) + 1):
                                by_tile[(tx, ty)].append(piece)
                k = TILE_SCALE * SUPERSAMPLE
                for (tx, ty), pieces in by_tile.items():
                    img = Image.new("RGBA", (256 * k, 256 * k), (0, 0, 0, 0))
                    draw = ImageDraw.Draw(img)
                    for piece in pieces:
                        local = (piece - (tx * 256, ty * 256)) * k
                        if np.ptp(local, axis=0).max() < width * k:   # a lone panorama: draw a dot, not nothing
                            cx, cy = local.mean(0); r = width * k * 0.9
                            draw.ellipse((cx - r, cy - r, cx + r, cy + r), fill=rgb + (255,))
                        else:
                            draw.line(local.ravel().tolist(), fill=rgb + (255,), width=max(1, round(width * k)), joint="curve")
                    path = out_dir / key / str(z) / str(tx) / f"{ty}.png"
                    path.parent.mkdir(parents=True, exist_ok=True)
                    small = img.resize((256 * TILE_SCALE, 256 * TILE_SCALE), Image.BOX)   # box: crisp, no ringing
                    # one color + its edge shades: a 64-colour palette keeps edges clean, files small
                    small.quantize(colors=64, method=Image.Quantize.FASTOCTREE).save(path, optimize=True)
                    index[key].append(f"{z}/{tx}/{ty}")
    n = sum(len(v) for v in index.values())
    size = sum(f.stat().st_size for f in out_dir.rglob("*.png")) / 1e6 if n else 0
    print(f"  map tiles for zoom {RASTER_MIN_ZOOM}-{RASTER_MAX_ZOOM}: {n:,} tiles, {size:.0f} MB")
    return index


def trekker_spots(pts, cats):
    """Dots for trekker / scout coverage, which is short and easy to miss when
    zoomed out: one dot per ~15 km cell where it appears."""
    feats = []
    for ci, lab in enumerate(cats):
        if not any(w in lab for w in ("trekker", "scout")):
            continue
        g = pts[pts["label"] == lab]
        cells = g.groupby(grid_cell(g["lat"], g["lng"], 15_000)).agg(
            lat=("lat", "mean"), lng=("lng", "mean"), n=("lat", "size"))
        feats += [{"type": "Feature", "properties": {"c": ci, "n": int(r.n)},
                   "geometry": {"type": "Point", "coordinates": [round(r.lng, 4), round(r.lat, 4)]}}
                  for r in cells.itertuples()]
    return {"type": "FeatureCollection", "features": feats}


def world_data(levels, cats, subs, counts, bounds, spots=None, raster=None):
    """Everything the world map (world_map.py) needs to show this country's layer."""
    data = {
        "country": COUNTRY_NAME, "iso3": COUNTRY_ISO3, "kind": KIND, "bounds": bounds,
        "guesses": KIND == "car", "conf": round(model.CONFIDENT * 100),
        "cats": [{"label": l, "color": color(l) if l else unchecked_web_color(), "name": describe(l),
                  "subs": [{"n": n or "(no note)", "k": counts.get((l, n), "")} for n in subs[l]]}
                 for l in cats],
        # zoomed out the world map uses the tiles, so only the zoomed-in lines are needed
        "levels": [dict(levels[-1], maxZoom=99)] if raster else levels,     # zoomed in: full detail only
        "spots": spots or {"type": "FeatureCollection", "features": []},
        "raster": raster,
    }
    path = OUT / f"{SLUG}_{KIND}_lines.json"
    path.write_text(json.dumps(data, separators=(",", ":")))
    print(f"Wrote {path} (for the world map: python world_map.py)")


def export(full, order):
    feats = [{"type": "Feature", "properties": {"label": l, "description": describe(l), "color": color(l)},
              "geometry": {"type": "MultiLineString", "coordinates": [np.round(c, 6).tolist() for c in full[l]]}}
             for l in order]
    path = OUT / f"{SLUG}_{KIND}_lines.geojson"
    path.write_text(json.dumps({"type": "FeatureCollection", "features": feats}))
    print(f"Wrote {path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-inferred", action="store_true",
                    help="leave drives you didn't check yourself grey")
    ap.add_argument("--thin-m", type=float, default=LINE_THIN_M, help="keep one point per ~N m cell")
    ap.add_argument("--link-m", type=float, default=LINE_LINK_M, help="longest gap a line can bridge")
    ap.add_argument("--k", type=int, default=5, help="neighbours considered per point")
    ap.add_argument("--bridge-m", type=float, default=LINE_BRIDGE_M,
                    help="longest gap a line can bridge along the same OSM road")
    ap.add_argument("--width", type=float, default=2.0, help="line width on the PNG")
    ap.add_argument("--by-camera", action="store_true",
                    help="ignore labels: color all coverage by camera, Gen 3 red / Gen 4 blue")
    ap.add_argument("--config-colors", action="store_true",
                    help="use the colors from config.py instead of the readable palette")
    args = ap.parse_args()

    pts = load_points(POINTS_WITH_DRIVES_CSV)
    bounds = data_bounds(pts)
    if args.by_camera:
        global KIND
        KIND = "camera"
        labels = load_labels().iloc[0:0]
        rb = pts["res_bucket"].fillna("unknown")
        scout = pts["is_scout"].astype(str).str.lower().eq("true") if "is_scout" in pts else False
        no_desc = pd.to_numeric(pts["desc_len"], errors="coerce").eq(0) if "desc_len" in pts else False
        pts["label"] = rb.where(rb != "unknown", "")
        pts.loc[scout & (rb == "gen3"), "label"] = "gen3_trekker"        # Google marks these "scout"
        pts["note"] = np.where(no_desc & ~scout, "no road description", "")
        pts["status"], pts["confidence"] = "checked", 1.0
        g3 = GEN_NAMES.get("gen3", "Gen 3")
        NAME_OVERRIDE.update({"gen3": "Gen 3" + (f" (likely {g3.lower()})" if g3 != "Gen 3" else ""),
                              "gen4": "Gen 4", "gen3_trekker": "Gen 3 trekker (scout)", "": "Camera unknown"})
        for b in sorted(set(pts["label"]) - set(NAME_OVERRIDE)):         # e.g. res1664 = Gen 1
            px = b[3:]
            NAME_OVERRIDE[b] = f"Other camera ({px} px{', Gen 1' if px == '1664' else ''})"
        print("Panoramas by camera:")
        for lab, n in pts.groupby(["label", "note"]).size().items():
            print(f"  {n:>9,}  {NAME_OVERRIDE[lab[0]]}{' / ' + lab[1] if lab[1] else ''}")
    else:
        labels = load_labels()
        seeds = seeds_per_drive(pts, labels)
        pts = assign_notes(propagate(pts, seeds), seeds)
    if args.no_inferred:
        pts.loc[pts["status"] == "inferred", "label"] = ""
    # judge guesses per drive, so one road doesn't flicker between "confident" and "unsure"
    inferred = pts["status"] == "inferred"
    drive_conf = pts.loc[inferred].groupby(["drive_id", "label"])["confidence"].transform("mean")
    pts["filled"] = 0
    pts.loc[inferred, "filled"] = np.where(drive_conf >= model.CONFIDENT, 1, 2)
    share = pts["filled"].value_counts(normalize=True)
    if not args.by_camera:
        print(f"Your checks {share.get(0, 0):.0%}, confident guesses {share.get(1, 0):.0%}, "
              f"unsure guesses {share.get(2, 0):.0%} of all panoramas")
    pts = thin(pts, args.thin_m, by=["label"])

    # Link each car's points into roads first, then split the links by note and
    # checked/guessed. Splitting first would break a road into dashes wherever
    # those alternate; this way the pieces still meet end to end.
    full = defaultdict(list)
    for lab, g in pts.groupby("label"):
        lnglat, pairs = link_pairs(g, args.link_m, args.k, args.bridge_m)
        linked = np.zeros(len(g), dtype=bool)
        if len(pairs):
            linked[pairs.ravel()] = True
            e_note = g["note"].to_numpy()[pairs[:, 0]]
            e_fill = g["filled"].to_numpy()[pairs[:, 0]]
            for n, f in set(zip(e_note, e_fill)):
                full[(lab, n, int(f))] += chains(lnglat, pairs[(e_note == n) & (e_fill == f)])
        for i in np.where(~linked)[0]:                    # isolated panoramas: keep them as dots
            full[(lab, g["note"].iat[i], int(g["filled"].iat[i]))].append(np.array([lnglat[i], lnglat[i] + (1e-5, 0)]))
    by_label = defaultdict(list)
    for (lab, _, _), ch in full.items():
        by_label[lab] += ch
    counts = labels.assign(n=labels["note"].fillna("").map(norm_note)).groupby(["label", "n"]).size().to_dict()
    if args.by_camera:                       # in camera mode the numbers are panoramas, not checks
        counts = pts.groupby(["label", "note"]).size().to_dict()
    order = sorted([l for l in by_label if l and by_label[l]], key=lambda l: -sum(len(c) for c in by_label[l]))
    subs = {lab: sorted({n for (l, n, _), ch in full.items() if l == lab and ch},
                        key=lambda n: (n != "", -counts.get((lab, n), 0), n))
            for lab in [""] + order}
    for l in order:
        notes = ", ".join(n for n in subs[l] if n) or "no notes"
        print(f"  {describe(l)}: {len(by_label[l]):,} lines ({notes})")
    unknown = [l for l in order if l not in LABEL_IDS]
    if unknown and not args.by_camera:
        print(f"Note: {unknown} aren't in CAR_TYPES in config.py, so they're named by their id.")
    cats = ([""] if by_label.get("") else []) + order    # unchecked first, so it's drawn underneath
    if args.by_camera:
        extra = iter(["#7b2fbe", "#009e73", "#8c510a", "#111111"])
        COLORS.update({l: CAMERA_COLORS.get(l) or next(extra, "#111111") for l in order})
    else:
        COLORS.update(assign_colors(order, args.config_colors))
    print("Colors:")
    for l in sorted(order, key=config_order):
        print(f"  {COLORS[l]}  {describe(l)}")
    if by_label.get(""):
        print(f"  {unchecked_web_color()}  Not checked (on the website; change it with the color box)")

    world = natural_earth("ne_50m_admin_0_countries")
    places = load_places()
    poster(by_label, order, world, args.width, bounds, places)
    print("Building levels of detail:")
    levels = build_levels(full, cats, subs)
    leaflet_page(levels, cats, subs, counts, country_outline(world), places, bounds)
    google_page(levels, cats, subs, counts, bounds)
    print("Drawing map tiles for the world map (zoomed-out view):")
    tiles = render_tiles(full, cats, subs, OUT / "tiles" / KIND)
    world_data(levels, cats, subs, counts, bounds, trekker_spots(pts, cats),
               {"maxZoom": RASTER_MAX_ZOOM, "base": f"tiles/{KIND}", "tiles": tiles})
    export(by_label, order)


if __name__ == "__main__":
    main()
