"""Machine-learning fill-in: predicts the car on every road you haven't checked.

A random forest learns from the roads you checked which car Google used where
and when. Its inputs are only location, capture month, and camera generation
(never the images), and its training labels are your own answers. For every
other panorama it predicts a car plus how sure it is (the share of trees that
voted for that car). `python check_fill.py` measures how often it's right.
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import BallTree

from common import EARTH_R_M, to_radians

CONFIDENT = 0.8              # guesses at least this sure count as "confident"
MAX_TRAIN_PER_DRIVE = 60     # cap per drive, so huge drives don't drown out small ones
NOTE_MAX_KM = 150            # guesses copy the note of a checked road this close


def month_num(ym):
    return int(ym[:4]) * 12 + int(ym[5:7])


def features(df):
    return np.c_[df["lat"].to_numpy(), df["lng"].to_numpy(),
                 df["year_month"].map(month_num).to_numpy(),
                 (df["res_bucket"] == "gen4").to_numpy(),
                 df["drive_id"].str.contains("_trekker").to_numpy()]


def allowed(classes, res_bucket):
    """A Gen 3 panorama can't get a Gen 4 car and vice versa."""
    out = np.ones((len(res_bucket), len(classes)), dtype=bool)
    rb = res_bucket.to_numpy()
    for j, c in enumerate(classes):
        for g in ("gen3", "gen4"):
            if c.startswith(g + "_"):
                out[:, j] = (rb == g) | ~np.isin(rb, ["gen3", "gen4"])
    return out


def predict(train, todo, seed=0):
    """Labels and confidences for `todo`, learned from `train` (both point tables)."""
    train = train.sample(frac=1, random_state=seed)
    train = train[train.groupby("drive_id").cumcount() < MAX_TRAIN_PER_DRIVE]
    classes = np.array(sorted(train["label"].unique()))
    if len(classes) == 1:
        return np.full(len(todo), classes[0], dtype=object), np.ones(len(todo))
    rf = RandomForestClassifier(n_estimators=150, min_samples_leaf=5, n_jobs=-1, random_state=seed)
    rf.fit(features(train), train["label"])
    p = rf.predict_proba(features(todo))
    p_ok = p * allowed(rf.classes_, todo["res_bucket"])
    empty = p_ok.sum(1) == 0                      # no class of the right generation: keep raw
    p_ok[empty] = p[empty]
    p_ok /= p_ok.sum(1, keepdims=True)
    best = p_ok.argmax(1)
    return rf.classes_[best], p_ok[np.arange(len(todo)), best]


def nearest_same_label(pts, known_idx, todo_idx):
    """For notes: the closest checked point with the same label, within NOTE_MAX_KM."""
    out = pd.Series(-1, index=todo_idx, dtype=np.int64)
    known = pts.loc[known_idx]
    todo = pts.loc[todo_idx]
    for lab, g in todo.groupby("label"):
        k = known[known["label"] == lab]
        if k.empty:
            continue
        d, nn = BallTree(to_radians(k), metric="haversine").query(to_radians(g), k=1)
        near = d[:, 0] * EARTH_R_M <= NOTE_MAX_KM * 1000
        out.loc[g.index[near]] = k.index.to_numpy()[nn[near, 0]]
    return out
