"""Camera generation for the whole world: Gen 1, Gen 2, Gen 3, Gen 3 badcam, Gen 4, trekker.

    python world_cameras.py fetch          # every country, one at a time (resumable)
    python world_cameras.py fetch --only IN,KE,JP
    python world_cameras.py build          # one world layer for world_map.py
    python world_map.py                    # then rebuild the world map

fetch: for each country, Vali downloads its data, writes its locations, and the
compact result is kept in ../world-sv-cars/data/points/<CC>.csv.gz. Vali's own
download for that country is then deleted (unless --keep-vali), so only one
country's raw data is ever on disk at a time. Stop with Ctrl+C any time and run
it again: finished countries are skipped.

Nothing rare gets skipped on purpose: each country is fetched twice. A first
pass at the normal spacing; then, for trekker coverage and any camera that's
rare in that country (under 3% of its panoramas, or not seen at all), a second
pass at fine spacing (200-400 m), so small patches still come out as lines.
Single isolated panoramas are drawn as dots. (Vali's pool only covers roads in
OpenStreetMap, so footpath / indoor-only coverage isn't in it to begin with.)

How cameras are told apart (from each panorama's image height and capture date):
  8192 px                     Gen 4
  6656 px                     Gen 3, except:
     in BADCAM countries, captured in or after their year   -> Gen 3 badcam
     captured 2009 or earlier                               -> Gen 2 (same resolution as Gen 3)
     marked "scout" by Google                               -> Gen 3 trekker
  1664 px or less             Gen 1
Badcam and Gen 3 have the same resolution, so "badcam" is a rule of thumb by
country and year. Edit BADCAM below if you know a country's dates better.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

import step5_line_map as s5
from step1a_import_vali import parse_tags

ROOT = Path(__file__).parent
WORLD = ROOT.parent / "world-sv-cars"
DATA, OUT = WORLD / "data", WORLD / "output"
POINTS = DATA / "points"

# Gen 3-resolution coverage from this year on counts as badcam ("shitcam").
# From your list; years are a rule of thumb (Vali itself uses 2022 for Finland,
# 2021 for Ecuador and Nigeria). Change any year, or add/remove countries.
BADCAM = {
    "AT": 2021, "BD": 2021, "BG": 2021, "KH": 2021, "HR": 2021, "CY": 2021, "CZ": 2021, "DK": 2021,
    "EC": 2021, "EE": 2021, "FI": 2022, "FR": 2021, "GR": 2021, "IN": 2021, "IT": 2021, "LV": 2021,
    "LB": 2021, "LT": 2021, "NP": 2021, "NG": 2021, "PL": 2021, "PT": 2021, "RO": 2021, "ES": 2021,
    "LK": 2021, "SE": 2021, "ST": 2021, "GB": 2021, "US": 2021, "VN": 2021,
}
GEN2_UNTIL = 2009         # Gen 3-resolution coverage this old is most likely Gen 2

CATEGORIES = [            # id, name, color (drawn in this order: later ones on top)
    ("gen4",         "Gen 4",                       "#1f4fd8"),
    ("gen3",         "Gen 3",                       "#e6194b"),
    ("gen3_badcam",  "Gen 3 badcam (shitcam)",      "#f59e0b"),
    ("gen2",         "Gen 2 (2009 or earlier)",     "#8c510a"),
    ("gen1",         "Gen 1",                       "#009e73"),
    ("other",        "Other camera",                "#111111"),
    ("gen3_trekker", "Gen 3 trekker (scout)",       "#c51b7d"),
]
CHUNK_DEG = 1.0           # zoomed in, lines load in 1 x 1 degree squares
RARE_SHARE = 0.03         # a camera with under 3% of a country's panoramas gets a second, finer pass
RARE_DOTS = ("gen3_trekker", "gen1", "gen2", "other")   # get dots on the world map when zoomed out
VALI_DISTANCES = [200, 225, 250, 300, 350, 400, 450, 500, 600, 700, 800, 900, 1000, 2000, 3000]
# everything Vali has: also panoramas without a road description and in tunnels
ALL_COVERAGE = "DescriptionLength gt -1 and Tunnels10 gte 0"


# ------------------------------------------------------------------ fetch
def countries():
    world = s5.natural_earth("ne_50m_admin_0_countries")
    col = "ISO_A2_EH" if "ISO_A2_EH" in world else "ISO_A2"
    world = world[world[col].str.fullmatch(r"[A-Z]{2}")]
    world = world.assign(area=world.to_crs("ESRI:54009").area / 1e6)  # km2, equal-area projection
    # Some codes have several entries (Australia also has "Ashmore and Cartier Is."): Vali fetches
    # the whole country for a code, so use one entry per code, named after its biggest piece,
    # with the total area deciding the spacing.
    out = []
    for cc, g in world.groupby(col):
        out.append((cc, g.loc[g["area"].idxmax(), "NAME"], float(g["area"].sum())))
    return out


def spacing_for(area_km2):
    """Points closer together in small countries, further apart in huge ones."""
    return 500 if area_km2 < 20_000 else 1000 if area_km2 < 200_000 else 2000 if area_km2 < 2_000_000 else 3000


def vali_country_dir(cc):
    base = Path(os.environ.get("VALI_DOWNLOAD_FOLDER", Path.home() / "vali-data")).expanduser()
    return (base / "Vali" if (base / "Vali").exists() else base) / cc


def vali_pass(cc, spacing, expression, tag):
    """Run Vali once for a country; returns its locations as a DataFrame (or None)."""
    vdir = DATA / "vali"
    vdir.mkdir(parents=True, exist_ok=True)
    definition = vdir / f"{cc}-{tag}.json"
    definition.write_text(json.dumps({
        "countryCodes": [cc],
        "enableDefaultLocationFilters": False,          # Vali would otherwise drop some badcam (FI/EC/NG)
        "distributionStrategy": {"key": "EvenlyByDistanceWithinCountry", "fixedMinDistance": spacing},
        "globalLocationFilter": expression,
        "output": {"locationTags": ["YearMonth", "ResolutionHeight", "WayId", "IsScout", "DescriptionLength"]},
    }))
    out_json = vdir / f"{cc}-{tag}-locations.json"
    run = subprocess.run(["vali", "generate", "--file", str(definition)], capture_output=True, text=True)
    if run.returncode != 0 or not out_json.exists():
        msg = ((run.stdout + run.stderr).strip().splitlines() or ["no output"])[-1]
        if "disk" in msg.lower():
            raise SystemExit("The disk is full. Free some space and run fetch again.")
        return None, msg
    locs = json.loads(out_json.read_text(encoding="utf-8"))
    out_json.unlink()
    rows = []
    for loc in locs:
        t = parse_tags((loc.get("extra") or {}).get("tags") or [])
        rows.append((round(loc["lat"], 5), round(loc["lng"], 5), t["year_month"], t["res_height"],
                     bool(t["is_scout"]), t["desc_len"], t["way_id"]))
    return pd.DataFrame(rows, columns=["lat", "lng", "ym", "res", "scout", "desc", "way_id"]), ""


def camera_expression(label, cc):
    """A Vali filter that selects one of our camera categories."""
    badcam = BADCAM.get(cc)
    return {
        "gen4": "ResolutionHeight gte 8192",
        "gen3": f"ResolutionHeight eq 6656 and Year gt {GEN2_UNTIL}" + (f" and Year lt {badcam}" if badcam else ""),
        "gen3_badcam": f"ResolutionHeight eq 6656 and Year gte {badcam}" if badcam else None,
        "gen2": f"ResolutionHeight eq 6656 and Year lte {GEN2_UNTIL}",
        "gen1": "ResolutionHeight gt 0 and ResolutionHeight lte 1664",
        "other": "(ResolutionHeight gt 1664 and ResolutionHeight lt 6656) or "
                 "(ResolutionHeight gt 6656 and ResolutionHeight lt 8192)",
        "gen3_trekker": "IsScout eq true",
    }[label]


def fine_spacing(spacing):
    target = max(200, spacing / 8)
    return min(d for d in VALI_DISTANCES if d >= target)


def fetch_one(cc, name, spacing, keep_vali):
    main, msg = vali_pass(cc, spacing, ALL_COVERAGE, "all")
    if main is None or main.empty:
        (POINTS / f"{cc}.empty").write_text(msg or "no locations")
        print(f"  {cc} {name}: no locations ({(msg or '')[:80]})")
    else:
        label, _ = classify(main, cc)
        share = label.value_counts(normalize=True)
        rare = [c for c, _, _ in CATEGORIES
                if (c == "gen3_trekker" or share.get(c, 0) < RARE_SHARE) and camera_expression(c, cc)]
        fine = fine_spacing(spacing)
        expr = "(" + " or ".join(f"({camera_expression(c, cc)})" for c in rare) + ") and Tunnels10 gte 0"
        extra, _ = vali_pass(cc, fine, expr, "rare")
        n_extra = 0 if extra is None else len(extra)
        df = pd.concat([main.assign(fine=False)] + ([extra.assign(fine=True)] if n_extra else []), ignore_index=True)
        df.to_csv(POINTS / f"{cc}.csv.gz", index=False, compression="gzip")
        (POINTS / f"{cc}.meta.json").write_text(json.dumps({"spacing": spacing, "fine_spacing": fine, "rare": rare}))
        print(f"  {cc} {name}: {len(main):,} panoramas every {spacing} m, plus {n_extra:,} every {fine} m "
              f"for rare cameras ({', '.join(rare)})")
    if not keep_vali:
        shutil.rmtree(vali_country_dir(cc), ignore_errors=True)


def fetch(args):
    POINTS.mkdir(parents=True, exist_ok=True)
    if shutil.which("vali") is None:
        raise SystemExit("Can't find `vali`. Run `source ~/.zshrc` (or reopen the terminal) and try again.")
    todo = countries()
    if args.only:
        wanted = set(args.only.upper().split(","))
        todo = [c for c in todo if c[0] in wanted]
    todo.sort(key=lambda c: c[2])                                  # small countries first
    for i, (cc, name, area) in enumerate(todo, 1):
        if (POINTS / f"{cc}.csv.gz").exists() or (POINTS / f"{cc}.empty").exists():
            continue
        free_gb = shutil.disk_usage(Path.home()).free / 1e9
        if free_gb < args.min_free_gb:
            raise SystemExit(f"Only {free_gb:.1f} GB free; stopping before {name}. Free space and run fetch again.")
        print(f"[{i}/{len(todo)}] {name} ({cc})...", flush=True)
        if not args.keep_vali:                       # start clean: a download cut off earlier can be broken
            shutil.rmtree(vali_country_dir(cc), ignore_errors=True)
        t = time.time()
        fetch_one(cc, name, spacing_for(area), args.keep_vali)
        print(f"     {time.time() - t:.0f} s", flush=True)
    done = len(list(POINTS.glob("*.csv.gz")))
    print(f"\nDone: {done} countries with coverage. Next: python world_cameras.py build")


# ------------------------------------------------------------------ build
def classify(df, cc):
    res = pd.to_numeric(df["res"], errors="coerce").fillna(0)
    year = pd.to_numeric(df["ym"].astype(str).str[:4], errors="coerce").fillna(0)
    label = np.select([res >= 8192, res == 6656, (res > 0) & (res <= 1664), res > 0],
                      ["gen4", "gen3", "gen1", "other"], "")
    label = pd.Series(label, index=df.index)
    gen3 = label == "gen3"
    label[gen3 & (year > 0) & (year <= GEN2_UNTIL)] = "gen2"
    if cc in BADCAM:
        label[gen3 & (year >= BADCAM[cc])] = "gen3_badcam"
    scout = df["scout"].astype(str).str.lower().eq("true")
    label[scout & (res == 6656)] = "gen3_trekker"
    note = np.where(pd.to_numeric(df["desc"], errors="coerce").eq(0) & ~scout, "no road description", "")
    return label, note


def rare_spots(pts, cats):
    """Dots (one per ~15 km) for trekker and rare cameras, so they're findable zoomed out."""
    feats = []
    for ci, lab in enumerate(cats):
        if lab not in RARE_DOTS:
            continue
        g = pts[pts["label"] == lab]
        cells = g.groupby(s5.grid_cell(g["lat"], g["lng"], 15_000)).agg(lat=("lat", "mean"), lng=("lng", "mean"),
                                                                       n=("lat", "size"))
        feats += [{"type": "Feature", "properties": {"c": ci, "n": int(r.n)},
                   "geometry": {"type": "Point", "coordinates": [round(r.lng, 4), round(r.lat, 4)]}}
                  for r in cells.itertuples()]
    return {"type": "FeatureCollection", "features": feats}


def build(args):
    files = sorted(POINTS.glob("*.csv.gz"))
    if not files:
        raise SystemExit("No countries fetched yet. Run: python world_cameras.py fetch")
    OUT.mkdir(parents=True, exist_ok=True)
    ids = [c[0] for c in CATEGORIES]
    s5.KIND = "camera"
    s5.COLORS.update({c[0]: c[2] for c in CATEGORIES})
    s5.NAME_OVERRIDE.update({c[0]: c[1] for c in CATEGORIES})
    full, counts, trek = defaultdict(list), defaultdict(float), []
    areas = {cc: a for cc, _, a in countries()}
    print(f"Building lines for {len(files)} countries...")
    for f in files:
        cc = f.name[:2]
        df = pd.read_csv(f, dtype={"ym": str, "way_id": str})
        if df.empty:
            continue
        df = df.drop_duplicates(["lat", "lng"])             # the fine pass repeats some panoramas
        df["label"], df["note"] = classify(df, cc)
        df = df[df["label"] != ""]
        meta_file = POINTS / f"{cc}.meta.json"
        meta = json.loads(meta_file.read_text()) if meta_file.exists() else {}
        sp = meta.get("spacing", spacing_for(areas.get(cc, 1e6)))
        # road length per camera: each panorama stands for the spacing it was fetched at
        fine = df["fine"].astype(str).str.lower().eq("true") if "fine" in df else pd.Series(False, index=df.index)
        km = np.where(fine, meta.get("fine_spacing", sp), sp) / 1000
        for key, v in pd.Series(km, index=df.index).groupby([df["label"], df["note"]]).sum().items():
            counts[key] += float(v)
        for lab, g in df.groupby("label"):
            # rare cameras were fetched finer: keep that detail instead of thinning it away
            gsp = meta.get("fine_spacing", sp) if lab in meta.get("rare", []) else sp
            g = s5.thin(g, gsp / 2)
            lnglat, pairs = s5.link_pairs(g, gsp * 3, 5, gsp * 5)
            linked = np.zeros(len(g), dtype=bool)
            if len(pairs):
                linked[pairs.ravel()] = True
                notes = g["note"].to_numpy()[pairs[:, 0]]
                for n in set(notes):
                    full[(lab, n, 0)] += s5.chains(lnglat, pairs[notes == n])
            for i in np.where(~linked)[0]:                    # a lone panorama still shows, as a dot
                full[(lab, g["note"].iat[i], 0)].append(np.array([lnglat[i], lnglat[i] + (1e-5, 0)]))
            if lab in RARE_DOTS:
                trek.append(g[["lat", "lng", "label"]])
        print(f"  {cc}: {len(df):,} panoramas", flush=True)

    cats = [c for c in ids if any(k[0] == c for k in full)]
    subs = {lab: sorted({k[1] for k in full if k[0] == lab}, key=lambda n: (n != "", n)) for lab in cats}

    print("Drawing world map tiles (zoomed-out view; takes a while for the whole world):")
    tiles = s5.render_tiles(full, cats, subs, OUT / "tiles" / "world")

    print("Writing zoomed-in line squares...")
    chunk_dir = OUT / "chunks"
    shutil.rmtree(chunk_dir, ignore_errors=True)
    chunk_dir.mkdir(parents=True)
    by_chunk = defaultdict(lambda: defaultdict(list))
    for ci, lab in enumerate(cats):
        for si, note in enumerate(subs[lab]):
            for c in s5.simplify(full.get((lab, note, 0), []), 20, 0):
                for s in range(0, len(c) - 1, 63):
                    piece = c[s:s + 64]
                    by_chunk[tuple(np.floor(piece[0] / CHUNK_DEG).astype(int))][(ci, si)].append(piece)
    chunks = []
    for (x, y), per in by_chunk.items():
        allpts = np.vstack([p for ps in per.values() for p in ps])
        feats = [{"type": "Feature", "properties": {"c": ci, "s": si, "f": 0},
                  "geometry": {"type": "MultiLineString", "coordinates": [np.round(p, 5).tolist() for p in ps]}}
                 for (ci, si), ps in sorted(per.items())]
        name = f"{x}_{y}.json"
        (chunk_dir / name).write_text(json.dumps({"type": "FeatureCollection", "features": feats}, separators=(",", ":")))
        chunks.append({"bbox": [round(float(v), 4) for v in (*allpts.min(0), *allpts.max(0))], "url": f"chunks/{name}"})

    trek_pts = pd.concat(trek) if trek else pd.DataFrame(columns=["lat", "lng", "label"])
    data = {
        "country": "World", "iso3": "WORLD", "kind": "camera", "bounds": [-170, -55, 180, 75],
        "guesses": False, "conf": 80,
        "cats": [{"label": l, "color": s5.COLORS[l], "name": s5.NAME_OVERRIDE[l],
                  "subs": [{"n": n or "(no note)", "k": f"{max(1, round(counts.get((l, n), 0))):,} km"}
                           for n in subs[l]]} for l in cats],
        "levels": [], "chunks": chunks,
        "spots": rare_spots(trek_pts, cats),
        "raster": {"maxZoom": s5.RASTER_MAX_ZOOM, "base": "tiles/world", "tiles": tiles},
    }
    path = OUT / "world_camera_lines.json"
    path.write_text(json.dumps(data, separators=(",", ":")))
    size = sum(f.stat().st_size for f in OUT.rglob("*") if f.is_file()) / 1e6
    print(f"\nWrote the world layer ({len(chunks):,} line squares, {size:,.0f} MB in {OUT}).")
    print("Road with each camera (roughly):")
    for l in cats:
        print(f"  {round(sum(v for (k, _), v in counts.items() if k == l)):>12,} km  {s5.NAME_OVERRIDE[l]}")
    print("\nNext: python world_map.py")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fetch")
    f.add_argument("--only", help="comma-separated country codes, e.g. IN,KE")
    f.add_argument("--keep-vali", action="store_true", help="keep Vali's downloaded data for each country")
    f.add_argument("--min-free-gb", type=float, default=5, help="stop when less disk space than this is left")
    sub.add_parser("build")
    args = ap.parse_args()
    fetch(args) if args.cmd == "fetch" else build(args)


if __name__ == "__main__":
    main()
