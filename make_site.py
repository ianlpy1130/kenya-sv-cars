"""Put everything the world map needs into one folder you can upload to a web host.

    python make_site.py              # both versions (Google Maps needs your key set up for the site)
    python make_site.py --osm-only   # OpenStreetMap version only: no API key in the files
    python make_site.py --osm-only --only kenya   # just Kenya: small enough to put in a GitHub Pages site

Run world_map.py first. Writes ../sv-site/, which mirrors the folder layout the
map expects (sv-world-map/ next to each <country>-sv-cars/output/), and copies
only the map's own files: no labels, raw data, or Vali downloads.
"""
import argparse
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).parent
PARENT = ROOT.parent
SITE = PARENT / "sv-site"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--osm-only", action="store_true", help="leave out the Google Maps page (and your key)")
    ap.add_argument("--only", help="comma-separated countries to include, e.g. kenya or kenya,india "
                                   "(default: every layer, including the world layer)")
    args = ap.parse_args()
    world_map = PARENT / "sv-world-map"
    if not (world_map / "osm.html").exists():
        raise SystemExit("Run `python world_map.py` first.")
    if SITE.exists():
        shutil.rmtree(SITE)
    (SITE / "sv-world-map").mkdir(parents=True)

    wanted = {w.strip().lower() for w in args.only.split(",")} if args.only else None
    keep = lambda country, iso3: wanted is None or country.lower() in wanted or iso3.lower() in wanted
    if wanted:
        # build the page with just these countries' layers, so it never asks for files left out
        import os
        from dotenv import load_dotenv
        import world_map as wm
        layers = [l for l in wm.find_layers() if keep(l["country"], l["iso3"])]
        if not layers:
            raise SystemExit(f"No layers for {args.only}. Run step 5 in that country's folder first.")
        countries, outlines = wm.world_info(layers)
        load_dotenv(ROOT / ".env")
        key = "" if args.osm_only else os.environ.get("GOOGLE_MAPS_API_KEY", "")
        wm.build(layers, countries, outlines, key, out_dir=SITE / "sv-world-map")
        if args.osm_only:
            (SITE / "sv-world-map" / "osm.html").rename(SITE / "sv-world-map" / "index.html")
    elif args.osm_only:
        shutil.copy(world_map / "osm.html", SITE / "sv-world-map" / "index.html")
    else:
        for name in ("index.html", "osm.html"):
            if (world_map / name).exists():
                shutil.copy(world_map / name, SITE / "sv-world-map" / name)

    for layer in sorted(PARENT.glob("*-sv-cars/output/*_lines.json")):
        head = json.loads(layer.read_text())
        if not keep(head["country"], head["iso3"]):
            continue
        rel_dir = layer.parent.relative_to(PARENT)
        dest = SITE / rel_dir
        dest.mkdir(parents=True, exist_ok=True)
        shutil.copy(layer, dest / layer.name)
        data = json.loads(layer.read_text())
        if data.get("raster"):                                   # zoomed-out map tiles
            src = layer.parent / data["raster"]["base"]
            if src.exists():
                shutil.copytree(src, dest / data["raster"]["base"], dirs_exist_ok=True)
        for chunk in data.get("chunks", []):                     # zoomed-in line squares (world layer)
            out = dest / chunk["url"]
            out.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(layer.parent / chunk["url"], out)
        print(f"  {data['country']:<10} {data['kind']:<7} {rel_dir}/{layer.name}")

    # a landing page at the top, so the site's root opens the map
    (SITE / "index.html").write_text('<!doctype html><meta http-equiv="refresh" content="0; url=sv-world-map/">\n')

    files = [f for f in SITE.rglob("*") if f.is_file()]
    size = sum(f.stat().st_size for f in files) / 1e6
    biggest = max(files, key=lambda f: f.stat().st_size)
    print(f"\nWrote {SITE}: {len(files):,} files, {size:,.0f} MB (largest: {biggest.name}, "
          f"{biggest.stat().st_size / 1e6:.1f} MB)")
    if len(files) > 20_000:
        print("Note: Cloudflare Pages allows 20,000 files per site; use Netlify or GitHub Pages instead.")
    if biggest.stat().st_size > 25e6:
        print("Note: Cloudflare Pages allows files up to 25 MB; use Netlify or GitHub Pages instead.")
    if not args.osm_only:
        print("The Google Maps page contains your API key: add your site's address to the key's allowed "
              "websites in Google Cloud, or rebuild with --osm-only.")


if __name__ == "__main__":
    main()
