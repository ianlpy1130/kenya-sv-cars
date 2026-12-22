"""Helpers shared by every step."""
from __future__ import annotations

import re

import numpy as np
import pandas as pd
from sklearn.neighbors import BallTree

import config
from config import CAR_TYPES, LABEL_FOV, LABEL_MATCH_M, LABEL_PITCH, LABELS_CSV

COUNTRY = getattr(config, "COUNTRY", "KE")
COUNTRY_ISO3 = getattr(config, "COUNTRY_ISO3", "KEN")
COUNTRY_NAME = getattr(config, "COUNTRY_NAME", "Kenya")
SLUG = getattr(config, "SLUG", COUNTRY_NAME.lower().replace(" ", "_"))

EARTH_R_M = 6_371_008.8

# Every step-1 script writes points.csv with (at least) these columns.
POINT_COLUMNS = [
    "lat", "lng",        # where the point sits (on the road)
    "pano_id",           # Street View panorama id (may be empty)
    "year_month",        # capture month, "YYYY-MM"
    "res_height",        # panorama height in px: 8192 = gen 4, 6656 = gen 2/3 (Vali only)
    "highway",           # OSM road class
    "way_id",            # OSM way id
    "subdivision",       # region code like KE-30 (Vali only)
    "is_scout",          # gen 3 trekker flag (Vali only)
    "heading",           # direction the car was facing, degrees (Vali only)
    "source",            # "vali" or "api"
]

# A category id containing "{gen}" (like "{gen}_circle_blur") is one key in the
# labeler but two categories on the maps: the drive's camera fills in gen3/gen4.
GEN_NAMES = getattr(config, "GEN_NAMES", {"gen3": "Gen 3", "gen4": "Gen 4"})
GENS = ("gen4", "gen3")


def resolve(cat_id, gen):
    """Concrete label id for a drive's camera ('gen3'/'gen4'); None if it can't be known."""
    if "{gen}" not in cat_id:
        return cat_id
    return cat_id.replace("{gen}", gen) if gen in GENS else None


def describe_for(desc, gen):
    return desc.replace("{gen}", GEN_NAMES.get(gen, "Gen ?"))


def gen_of_drive(drive_id):
    m = re.search(r"_(gen[34])(?:_|$)", str(drive_id))
    return m.group(1) if m else None


def menu_for(gen):
    """The labeler's key list, with {gen} filled in for this drive."""
    return "\n".join(f"  {k}  {describe_for(desc, gen)}" for k, (_, desc, _) in CAR_TYPES.items())


def key_for(label, gen):
    return next((k for k, v in CAR_TYPES.items() if resolve(v[0], gen) == label), None)


_expanded = []
for _id, _desc, _color in CAR_TYPES.values():
    if "{gen}" in _id:
        _expanded += [(_id.replace("{gen}", g), describe_for(_desc, g), _color) for g in GENS]
    else:
        _expanded.append((_id, _desc, _color))
LABEL_IDS = [e[0] for e in _expanded]
LABEL_COLORS = {e[0]: e[2] for e in _expanded}
LABEL_DESCRIPTIONS = {e[0]: e[1] for e in _expanded}


def resolution_bucket(res_height) -> str:
    if pd.isna(res_height) or res_height <= 0:
        return "unknown"
    if res_height >= 8192:
        return "gen4"
    if res_height >= 6656:
        return "gen3"      # gen 2 shares this size; tell them apart by year
    return f"res{int(res_height)}"


def street_view_url(pano_id, lat, lng, heading=None) -> str:
    """Official Google Maps URL that opens Street View (no API key needed),
    tilted down toward the car and, if known, facing the car's front."""
    url = "https://www.google.com/maps/@?api=1&map_action=pano"
    if isinstance(pano_id, str) and pano_id:
        url += f"&pano={pano_id}"
    url += f"&viewpoint={lat},{lng}"          # fallback if the pano id has changed
    if heading is not None and not pd.isna(heading):
        url += f"&heading={int(heading) % 360}"
    return url + f"&pitch={LABEL_PITCH}&fov={LABEL_FOV}"


def to_radians(df: pd.DataFrame) -> np.ndarray:
    return np.radians(df[["lat", "lng"]].to_numpy(dtype=float))


def grid_cell(lat: pd.Series, lng: pd.Series, cell_m: float) -> pd.Series:
    """Cheap ~cell_m grid id (cells shrink east-west away from the equator; fine here)."""
    deg = cell_m / 111_320.0
    return (np.floor(lat / deg).astype(np.int64).astype(str) + "_"
            + np.floor(lng / deg).astype(np.int64).astype(str))


def thin(df: pd.DataFrame, cell_m: float, by: list[str] | None = None) -> pd.DataFrame:
    """Keep one row per grid cell (per group in `by`)."""
    key = grid_cell(df["lat"], df["lng"], cell_m)
    cols = [key.rename("_cell")] + [df[c] for c in (by or [])]
    keep = ~pd.concat(cols, axis=1).duplicated()
    return df[keep.to_numpy()]


def load_points(path) -> pd.DataFrame:
    df = pd.read_csv(path, dtype={"pano_id": str, "year_month": str, "way_id": str,
                                  "subdivision": str, "highway": str})
    df["pano_id"] = df["pano_id"].fillna("")
    return df


def load_labels() -> pd.DataFrame:
    cols = ["pano_id", "lat", "lng", "year_month", "label", "note", "drive_id", "labeled_at"]
    if not LABELS_CSV.exists():
        return pd.DataFrame(columns=cols)
    df = pd.read_csv(LABELS_CSV, dtype={"pano_id": str, "year_month": str, "note": str,
                                        "drive_id": str})
    unknown = set(df["label"]) - set(LABEL_IDS)
    if unknown:
        print(f"Warning: labels.csv has labels not in config.CAR_TYPES: {sorted(unknown)}")
    return df


def match_labels_to_points(points: pd.DataFrame, labels: pd.DataFrame) -> pd.Series:
    """For each label row, the index of the nearest point with the same
    capture month within LABEL_MATCH_M (or -1). Matching by location instead of
    by row number means labels survive re-running steps 1 and 2."""
    out = pd.Series(-1, index=labels.index, dtype=np.int64)
    if labels.empty:
        return out
    for ym, lab in labels.groupby("year_month"):
        pts = points[points["year_month"] == ym]
        if pts.empty:
            continue
        tree = BallTree(to_radians(pts), metric="haversine")
        dist, idx = tree.query(to_radians(lab), k=1)
        dist_m = dist[:, 0] * EARTH_R_M
        hit = dist_m <= LABEL_MATCH_M
        out.loc[lab.index[hit]] = pts.index.to_numpy()[idx[hit, 0]]
    return out


def seeds_per_drive(points: pd.DataFrame, labels: pd.DataFrame) -> pd.DataFrame:
    """Label rows annotated with the drive they fall in (current clustering)."""
    pidx = match_labels_to_points(points, labels)
    seeds = labels.assign(point_idx=pidx)
    seeds = seeds[seeds["point_idx"] >= 0].copy()
    seeds["drive_now"] = points.loc[seeds["point_idx"], "drive_id"].to_numpy()
    return seeds


def data_bounds(pts, pad=0.03):
    """[west, south, east, north] around the points (robust to a few strays)."""
    lo = pts[["lng", "lat"]].quantile(0.001).to_numpy()
    hi = pts[["lng", "lat"]].quantile(0.999).to_numpy()
    m = (hi - lo) * pad
    return [round(float(v), 4) for v in (lo[0] - m[0], lo[1] - m[1], hi[0] + m[0], hi[1] + m[1])]
