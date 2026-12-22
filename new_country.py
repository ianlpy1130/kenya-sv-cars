"""Start mapping another country: copies this project's code (not your labels or
data) into a fresh folder next to this one, set up for that country.

    python new_country.py IN India                    # makes ../india-sv-cars
    python new_country.py IN India --spacing 1000     # sparser points: good for big countries

The first argument is the 2-letter country code (what Vali uses).
"""
import argparse
import json
import re
import shutil
import urllib.request
from pathlib import Path

import geopandas as gpd

ROOT = Path(__file__).parent
NE_COUNTRIES = "https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/geojson/ne_50m_admin_0_countries.geojson"
VALI_DISTANCES = [25, 50, 75, 100, 125, 150, 175, 200, 225, 250, 300, 350, 400, 450, 500, 600, 700, 800,
                  900, 1000, 1250, 1500, 1750, 2000, 2250, 2500, 2750, 3000]

STARTER_CAR_TYPES = '''GEN_NAMES = {"gen3": "Gen 3", "gen4": "Gen 4"}   # what to call each camera on the maps
CAR_TYPES = {
    # Starter categories. Rename them to the cars you actually see BEFORE you
    # label (ids are saved in labels.csv). "{gen}" is filled in from the drive's
    # camera, so one key covers both Gen 3 and Gen 4 and you never pick the
    # generation by hand. Things that are only sometimes visible (a snorkel, a
    # mirror) work better as notes: "4 snorkel".
    "1": ("{gen}_car_a",   "{gen}: car A (describe it)",   "#1f78b4"),
    "2": ("{gen}_car_b",   "{gen}: car B (describe it)",   "#33a02c"),
    "4": ("{gen}_nothing", "{gen}: nothing visible",       "#cab2d6"),
    "k": ("trekker",       "Trekker / not a car",          "#636363"),
    "x": ("other",         "Something else (add a note)",  "#111111"),
}
'''


COUNTRY_BLOCK = '''
# ---------------------------------------------------------------- country
COUNTRY = "XX"               # 2-letter code (what Vali uses)
COUNTRY_ISO3 = "XXX"         # 3-letter code (what Natural Earth uses for outlines/towns)
COUNTRY_NAME = "Country"
SLUG = COUNTRY_NAME.lower().replace(" ", "_")     # used in file names, e.g. india_car_lines.html
'''


def iso3_for(iso2):
    cache = ROOT / "data" / "ne_50m_admin_0_countries.geojson"
    if not cache.exists():
        cache.parent.mkdir(exist_ok=True)
        urllib.request.urlretrieve(NE_COUNTRIES, cache)
    world = gpd.read_file(cache)
    col = "ISO_A2_EH" if "ISO_A2_EH" in world else "ISO_A2"      # _EH fixes France, Norway, ...
    hit = world[world[col] == iso2.upper()]
    if hit.empty:
        raise SystemExit(f"No country with code {iso2!r} in Natural Earth. Pass --iso3 yourself.")
    return hit["ADM0_A3"].iat[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("code", help="2-letter country code, e.g. IN")
    ap.add_argument("name", help="country name, e.g. India")
    ap.add_argument("--iso3", help="3-letter code, if the lookup fails")
    ap.add_argument("--spacing", type=int, default=250, help="metres between points from Vali")
    args = ap.parse_args()

    code = args.code.upper()
    slug = args.name.lower().replace(" ", "_")
    iso3 = args.iso3 or iso3_for(code)
    if args.spacing not in VALI_DISTANCES:
        raise SystemExit(f"--spacing must be one of {VALI_DISTANCES}")
    dest = ROOT.parent / f"{slug.replace('_', '-')}-sv-cars"
    if dest.exists():
        raise SystemExit(f"{dest} already exists.")

    # code, docs, extension (not data, labels or output)
    dest.mkdir()
    for f in ROOT.glob("*.py"):
        if f.name != "config.py":
            shutil.copy(f, dest)
    for name in ["README.md", "requirements.txt", ".gitignore", ".env.example", ".env"]:
        if (ROOT / name).exists():
            shutil.copy(ROOT / name, dest)
    (dest / "extension" / "data").mkdir(parents=True)
    for name in ["manifest.json", "content.js"]:
        shutil.copy(ROOT / "extension" / name, dest / "extension")
    (dest / "data").mkdir()
    for f in (ROOT / "data").glob("ne_*.geojson"):             # Natural Earth cache: skip re-download
        shutil.copy(f, dest / "data")

    # config: same settings, new country, starter categories
    cfg = (ROOT / "config.py").read_text()
    if not re.search(r'^COUNTRY = ', cfg, flags=re.M):          # older config: add the block
        cfg = cfg.replace("OUT.mkdir(exist_ok=True)\n", "OUT.mkdir(exist_ok=True)\n" + COUNTRY_BLOCK, 1)
    for key, val in [("COUNTRY", code), ("COUNTRY_ISO3", iso3), ("COUNTRY_NAME", args.name)]:
        cfg = re.sub(rf'^{key} = "[^"]*"', f'{key} = "{val}"', cfg, flags=re.M)
    cfg = re.sub(r'^VALI_LOCATIONS_JSON = .*$', 'VALI_LOCATIONS_JSON = ROOT / "vali" / f"{SLUG}-all-locations.json"',
                 cfg, flags=re.M)
    cfg = re.sub(r'^OSM_ROADS = .*$', 'OSM_ROADS = DATA / "osm" / f"{SLUG}-latest-free.shp.zip"', cfg, flags=re.M)
    if args.spacing > 300:                     # settings tuned for 250 m points, scaled up
        cfg += (f"\n# ---------------------------------------------------------------- scaled for {args.spacing} m spacing\n"
                f"DRIVE_GAP_KM = {max(4.0, round(args.spacing * 6 / 1000, 1))}   # overrides the value above (~6x spacing)\n"
                f"LINE_THIN_M = {args.spacing // 2}            # step 5 line map\n"
                f"LINE_LINK_M = {args.spacing * 3}\n"
                f"LINE_BRIDGE_M = {args.spacing * 5}\n"
                f"CHECK_REACH_KM = {args.spacing * 15 // 1000}         # a check covers this far along its drive\n")
    start = cfg.index("CAR_TYPES = {")
    end = cfg.index("\n}\n", start) + 3
    cfg = cfg[:start] + STARTER_CAR_TYPES + cfg[end:]
    (dest / "config.py").write_text(cfg)

    # Vali map definition for every location in the country
    (dest / "vali").mkdir()
    definition = {
        "countryCodes": [code],
        "distributionStrategy": {"key": "EvenlyByDistanceWithinCountry", "fixedMinDistance": args.spacing},
        "globalLocationFilter": "DescriptionLength gt -1",
        "output": {"locationTags": ["YearMonth", "ResolutionHeight", "HighwayType", "WayId", "SubdivisionCode",
                                    "IsScout", "DescriptionLength", "DrivingDirectionAngle"],
                   "panoIdCountryCodes": [code]},
    }
    (dest / "vali" / f"{slug}-all.json").write_text(json.dumps(definition, indent=2) + "\n")

    print(f"Created {dest} for {args.name} ({code}/{iso3}), points every {args.spacing} m.\n")
    print("Next:")
    print(f"  cd {dest}")
    print("  python -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt")
    print("  # edit CAR_TYPES in config.py: name the cars you see in this country")
    print(f"  vali download                              # type {code} when it asks")
    print(f"  vali generate --file vali/{slug}-all.json")
    print("  python step1a_import_vali.py && python step2_find_drives.py")
    print("  python step3_label.py --min-points 1 --browser chrome   # first ~50 biggest drives, then q")
    print("  python step3_label.py --smart --browser chrome          # then let the model pick")


if __name__ == "__main__":
    main()
