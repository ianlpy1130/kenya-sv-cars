"""Step 6: export your labeled roads for the Street View badge extension.

    python step6_export_extension.py

Writes extension/data/cars.json. Then, in Chrome:
  1. go to chrome://extensions and turn on Developer mode (top right)
  2. click "Load unpacked" and pick this project's extension/ folder
  3. open Street View anywhere in the country on google.com/maps
After re-running this script, click the reload arrow on the extension's card.
"""
import json

from common import (COUNTRY_NAME, LABEL_COLORS, LABEL_DESCRIPTIONS, data_bounds, load_labels,
                    load_points, seeds_per_drive)
from config import POINTS_WITH_DRIVES_CSV, ROOT, UNLABELED_COLOR
from step4_build_map import propagate

OUT_PATH = ROOT / "extension" / "data" / "cars.json"
STATUS_TEXT = {"checked": "you checked this drive",
               "mixed": "nearest of your checks (car changes on this drive)",
               "inferred": "guess"}          # content.js shows "machine-learning guess, N% sure"


def main():
    pts = load_points(POINTS_WITH_DRIVES_CSV)
    bbox = data_bounds(pts, pad=0.01)
    pts = propagate(pts, seeds_per_drive(pts, load_labels()))
    pts = pts[pts["status"] != "unlabeled"]

    labels = sorted(pts["label"].unique())
    months = sorted(pts["year_month"].unique())
    statuses = list(STATUS_TEXT)
    data = {
        "country": COUNTRY_NAME,
        "bbox": bbox,                     # west, south, east, north: badge only shows inside
        "labels": [{"id": l, "name": LABEL_DESCRIPTIONS.get(l, l),
                    "color": LABEL_COLORS.get(l, UNLABELED_COLOR)} for l in labels],
        "months": months,
        "statuses": [STATUS_TEXT[s] for s in statuses],
        # columns, coordinates as integers (degrees x 100,000) to keep the file small
        "lat": (pts["lat"] * 1e5).round().astype(int).tolist(),
        "lng": (pts["lng"] * 1e5).round().astype(int).tolist(),
        "label": pts["label"].map(labels.index).tolist(),
        "month": pts["year_month"].map(months.index).tolist(),
        "status": pts["status"].map(statuses.index).tolist(),
        "conf": (pts["confidence"] * 100).round().astype(int).tolist(),
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(data, separators=(",", ":")))
    print(f"Wrote {len(pts):,} labeled points ({OUT_PATH.stat().st_size / 1e6:.1f} MB) to {OUT_PATH}")
    # name the extension after the country, so several can be loaded side by side
    manifest_path = OUT_PATH.parent.parent / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["name"] = f"{COUNTRY_NAME} Street View car badge"
    manifest["description"] = (f"In Google Maps Street View, shows which Google car filmed the road "
                               f"you're on in {COUNTRY_NAME}, from your own labeled map.")
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    print("Reload the extension in chrome://extensions to pick up the new data.")


if __name__ == "__main__":
    main()
