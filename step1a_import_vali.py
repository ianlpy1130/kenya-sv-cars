"""Path A, step 1: turn Vali's output into data/points.csv.

Run Vali first (see README):
    vali generate --file vali/<country>-all.json
which writes vali/<country>-all-locations.json. Then:
    python step1a_import_vali.py [path/to/locations.json]
"""
import json
import re
import sys
from pathlib import Path

import pandas as pd

from common import POINT_COLUMNS
from config import POINTS_CSV, VALI_LOCATIONS_JSON

# Vali's OSM road types, most to least important
ROAD_TYPES = ["Motorway", "Trunk", "Primary", "Secondary", "Tertiary", "Motorway_link",
              "Trunk_link", "Primary_link", "Secondary_link", "Tertiary_link",
              "Unclassified", "Residential", "Living_street", "Service", "Track", "Road"]

RE_YM = re.compile(r"^\d{4}-\d{2}$")
RE_SUBDIV = re.compile(r"^[A-Z]{2}-[A-Z0-9]+$")


def parse_tags(tags: list[str]) -> dict:
    row = {"year_month": None, "res_height": None, "highway": None, "way_id": None,
           "subdivision": None, "is_scout": None, "desc_len": None, "heading": None}
    roads = []
    for t in tags:
        if RE_YM.match(t):
            row["year_month"] = t
        elif t.startswith("ResolutionHeight-"):
            v = t.split("-", 1)[1]
            row["res_height"] = int(v) if v.isdigit() else None
        elif t.startswith("WayId-"):
            row["way_id"] = t.split("-", 1)[1].split("|")[0] or None
        elif t.startswith("DrivingDirectionAngle-"):
            v = t.split("-", 1)[1]
            row["heading"] = int(v) if v.isdigit() else None
        elif t.startswith("IsScout-"):
            row["is_scout"] = t.endswith("Yes")
        elif t.startswith("DescriptionLength-"):
            v = t.split("-", 1)[1]
            row["desc_len"] = int(v) if v.lstrip("-").isdigit() else None
        elif t in ROAD_TYPES:
            roads.append(t)
        elif RE_SUBDIV.match(t):
            row["subdivision"] = t
    if roads:
        row["highway"] = sorted(roads, key=ROAD_TYPES.index)[0].lower()
    return row


def main():
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else VALI_LOCATIONS_JSON
    raw = json.loads(path.read_text(encoding="utf-8"))
    locs = raw["customCoordinates"] if isinstance(raw, dict) else raw
    print(f"Read {len(locs):,} locations from {path}")

    rows = []
    for loc in locs:
        r = parse_tags((loc.get("extra") or {}).get("tags") or [])
        r.update(lat=loc["lat"], lng=loc["lng"], pano_id=loc.get("panoId") or "",
                 source="vali")
        rows.append(r)
    df = pd.DataFrame(rows)

    missing_date = df["year_month"].isna().sum()
    if missing_date:
        print(f"Dropping {missing_date:,} locations without a YearMonth tag "
              "(did you keep YearMonth in output.locationTags?)")
        df = df.dropna(subset=["year_month"])
    if df["res_height"].isna().all():
        print("Note: no ResolutionHeight tags found, so gen 3 vs gen 4 will rely on dates only.")

    df = df[POINT_COLUMNS + ["desc_len"]]
    df.to_csv(POINTS_CSV, index=False)
    print(f"Wrote {len(df):,} points to {POINTS_CSV}")
    print("\nCapture months (top 15):")
    print(df["year_month"].value_counts().head(15).to_string())


if __name__ == "__main__":
    main()
