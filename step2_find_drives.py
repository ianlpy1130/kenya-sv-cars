"""Step 2: group panoramas into "drives".

Idea: Google drives a country in campaigns. Panoramas captured in the same
month, by the same camera generation, that chain together along the road
network were almost certainly taken by the same car. So instead of labeling
100k panoramas you label a few hundred drives.

    python step2_find_drives.py [--gap-km 2.0]
"""
import argparse

import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN

from common import EARTH_R_M, load_points, resolution_bucket, to_radians, grid_cell
from config import (BIG_DRIVE_POINTS, DRIVE_GAP_KM, DRIVES_CSV, POINTS_CSV,
                    POINTS_WITH_DRIVES_CSV, SPLIT_BY_RESOLUTION)


def cluster_group(g: pd.DataFrame, gap_km: float) -> np.ndarray:
    """Single-linkage chaining of points closer than gap_km. Points are first
    collapsed onto a grid ~gap/4 wide so dense cities don't blow up memory."""
    cell_m = max(100.0, gap_km * 1000 / 4)
    cells = grid_cell(g["lat"], g["lng"], cell_m)
    reps = g.groupby(cells, sort=False)[["lat", "lng"]].first()
    if len(reps) == 1:
        return np.zeros(len(g), dtype=int)
    db = DBSCAN(eps=gap_km * 1000 / EARTH_R_M, min_samples=1,
                metric="haversine", algorithm="ball_tree")
    rep_labels = pd.Series(db.fit_predict(to_radians(reps)), index=reps.index)
    return rep_labels.loc[cells].to_numpy()


def pick_checks(d: pd.DataFrame) -> list[int]:
    """Point indices to look at: the point nearest the middle, plus both far
    ends for big drives (that's where a car change would hide)."""
    xy = to_radians(d)
    mid = xy.mean(axis=0)
    picks = [d.index[np.argmin(((xy - mid) ** 2).sum(1))]]
    if len(d) >= BIG_DRIVE_POINTS:
        a = np.argmax(((xy - mid) ** 2).sum(1))
        b = np.argmax(((xy - xy[a]) ** 2).sum(1))
        picks += [d.index[a], d.index[b]]
    return list(dict.fromkeys(picks))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gap-km", type=float, default=DRIVE_GAP_KM)
    args = ap.parse_args()

    pts = load_points(POINTS_CSV)
    pts["res_bucket"] = pts["res_height"].map(resolution_bucket)
    keys = ["year_month", "res_bucket"] if SPLIT_BY_RESOLUTION else ["year_month"]
    if "is_scout" in pts and pts["is_scout"].notna().any():
        pts["scout"] = pts["is_scout"].fillna(False).astype(bool)
        keys.append("scout")

    pts["drive_id"] = ""
    for key, g in pts.groupby(keys, sort=True):
        k = dict(zip(keys, key if isinstance(key, tuple) else (key,)))
        labels = cluster_group(g, args.gap_km)
        # number clusters biggest-first so ids are readable
        order = pd.Series(labels).value_counts().index
        rank = {c: i for i, c in enumerate(order)}
        tag = k["year_month"]
        if SPLIT_BY_RESOLUTION and k["res_bucket"] != "unknown":
            tag += f"_{k['res_bucket']}"
        if k.get("scout"):
            tag += "_trekker"
        pts.loc[g.index, "drive_id"] = [f"{tag}_{rank[c]:03d}" for c in labels]

    drives = []
    for did, d in pts.groupby("drive_id"):
        checks = pick_checks(d)
        drives.append({
            "drive_id": did,
            "year_month": d["year_month"].iat[0],
            "res_bucket": d["res_bucket"].iat[0],
            "n_points": len(d),
            "lat": d["lat"].mean(), "lng": d["lng"].mean(),
            "lat_min": d["lat"].min(), "lat_max": d["lat"].max(),
            "lng_min": d["lng"].min(), "lng_max": d["lng"].max(),
            "counties": "|".join(sorted(d["subdivision"].dropna().astype(str).unique())[:6]),
            "roads": "|".join(d["highway"].dropna().value_counts().index[:3]),
            "check_points": "|".join(map(str, checks)),
        })
    drives = pd.DataFrame(drives).sort_values("n_points", ascending=False)

    pts.to_csv(POINTS_WITH_DRIVES_CSV, index=False)
    drives.to_csv(DRIVES_CSV, index=False)
    total_checks = drives["check_points"].str.count(r"\|").add(1).sum()
    print(f"{len(pts):,} points -> {len(drives):,} drives "
          f"({total_checks:,} panoramas to look at)")
    print(f"Biggest 10 drives cover {drives['n_points'].head(10).sum() / len(pts):.0%} "
          "of all points, so label those first.")
    print(drives[["drive_id", "n_points", "counties", "roads"]].head(10).to_string(index=False))


if __name__ == "__main__":
    main()
