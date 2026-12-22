"""How far along is your labeling, and how many more checks to reach a target?

    python progress.py
    python progress.py --gen gen3     # only Gen 3 drives (or gen4)
"""
import argparse

import pandas as pd

from common import load_labels, load_points, seeds_per_drive
from config import DRIVES_CSV, POINTS_WITH_DRIVES_CSV
import model
from step4_build_map import propagate

ap = argparse.ArgumentParser()
ap.add_argument("--gen", choices=["gen3", "gen4"])
args = ap.parse_args()

pts = load_points(POINTS_WITH_DRIVES_CSV)
labels = load_labels()
seeds = seeds_per_drive(pts, labels)
done = set(seeds["drive_now"])

drives = pd.read_csv(DRIVES_CSV).sort_values("n_points", ascending=False).reset_index(drop=True)
drives["done"] = drives["drive_id"].isin(done)
if args.gen:
    drives = drives[drives["res_bucket"] == args.gen].reset_index(drop=True)
    pts = pts[pts["drive_id"].isin(drives["drive_id"])]
    seeds = seeds[seeds["drive_now"].isin(drives["drive_id"])]
    print(f"Only {args.gen} drives:")
total = drives["n_points"].sum()

pred = propagate(load_points(POINTS_WITH_DRIVES_CSV), seeds_per_drive(load_points(POINTS_WITH_DRIVES_CSV), labels))
pred = pred.loc[pts.index]
guess = pred["status"] == "inferred"
sure = guess & (pred["confidence"] >= model.CONFIDENT)
print(f"{len(seeds)} answers, {drives['done'].sum()} of {len(drives)} drives checked")
print(f"Points on drives you checked:        {drives.loc[drives['done'], 'n_points'].sum() / total:.0%}")
print(f"Confident machine-learning guesses:  {sure.mean():.0%}")
print(f"Unsure guesses, worth verifying:     {(guess & ~sure).mean():.0%}")
print("To verify the unsure ones first: python step3_label.py --smart --browser chrome"
      + (f" --gen {args.gen}" if args.gen else "") + "\n")

cum = drives["n_points"].cumsum() / total
print("target  top drives  you've done  still to check  command")
for target in [0.8, 0.9, 0.95]:
    n = int((cum < target).sum()) + 1
    have = int(drives["done"].iloc[:n].sum())
    cutoff = int(drives["n_points"].iloc[n - 1])
    print(f"{target:>5.0%}  {n:>10}  {have:>11}  {n - have:>14}  "
          f"python step3_label.py --min-points {cutoff} --browser chrome"
          + (f" --gen {args.gen}" if args.gen else ""))
