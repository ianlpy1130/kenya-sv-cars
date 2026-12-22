"""How trustworthy are the machine-learning guesses? Test them on drives you checked.

5-fold cross-validation: hide a fifth of your checked drives, let the model
guess them from the rest, compare with what you actually answered, repeat.
Whole drives are held out (not single checks), because neighbouring checks on
one drive would make the test look better than it really is.

    python check_fill.py
"""
import numpy as np
import pandas as pd

import model
from common import LABEL_DESCRIPTIONS, load_labels, load_points, seeds_per_drive
from config import POINTS_WITH_DRIVES_CSV
from step4_build_map import propagate

FOLDS = 5
BINS = [(0.9, 1.01, "90-100% sure"), (model.CONFIDENT, 0.9, f"{model.CONFIDENT:.0%}-90% sure"),
        (0.6, model.CONFIDENT, f"60-{model.CONFIDENT:.0%} sure"), (0.0, 0.6, "under 60% sure")]

pts = load_points(POINTS_WITH_DRIVES_CSV)
labels = load_labels()
seeds = seeds_per_drive(pts, labels)
truth = propagate(pts, seeds)
checked = truth["status"].isin(["checked", "mixed"])

drives = np.array(seeds["drive_now"].unique(), dtype=object)
np.random.default_rng(0).shuffle(drives)
rows = []
for k, held in enumerate(np.array_split(drives, FOLDS), 1):
    keep = labels.loc[seeds.index[~seeds["drive_now"].isin(held)]]
    pred = propagate(pts, seeds_per_drive(pts, keep))
    test = checked & pts["drive_id"].isin(held) & (pred["status"] == "inferred")
    rows.append(pd.DataFrame({"truth": truth.loc[test, "label"], "pred": pred.loc[test, "label"],
                              "conf": pred.loc[test, "confidence"]}))
    print(f"  fold {k}/{FOLDS} done")
r = pd.concat(rows)
r["right"] = r["truth"] == r["pred"]

print(f"\nOn roads it had never seen, the model picked the same car as you {r['right'].mean():.0%} of the time.\n")
print("How much to trust each guess, by how sure the model said it was:")
print("  model says        share of guesses   actually right")
for lo, hi, name in BINS:
    b = r[(r["conf"] >= lo) & (r["conf"] < hi)]
    if len(b):
        print(f"  {name:<17} {len(b) / len(r):>15.0%}   {b['right'].mean():>14.0%}")

print("\nBy the car you answered:")
per = r.groupby("truth")["right"].agg(["mean", "size"]).sort_values("size", ascending=False)
for lab, row in per.iterrows():
    print(f"  {row['mean']:>5.0%} right  {LABEL_DESCRIPTIONS.get(lab, lab)}")

wrong = r[~r["right"]]
if len(wrong):
    print("\nMost common mix-ups (what you said -> what the model guessed):")
    for (t, p), n in wrong.groupby(["truth", "pred"]).size().sort_values(ascending=False).head(5).items():
        print(f"  {n / len(r):>5.1%} of guesses: {LABEL_DESCRIPTIONS.get(t, t)} -> {LABEL_DESCRIPTIONS.get(p, p)}")
