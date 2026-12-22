"""Move answers from one category to another in data/labels.csv.

    python relabel.py --list                                        # what you have
    python relabel.py gen4_nothing gen4_blur_snorkel --note snorkel # split by note
    python relabel.py gen4_front_only gen4_antenna_front            # merge two
    python relabel.py gen4_blur_snorkel gen4_nothing --add-note snorkel  # merge, keep it as a note
    python relabel.py car_b normal_blur --split-gen                  # -> gen3_/gen4_normal_blur by camera

Every change makes a timestamped backup of labels.csv first. The new category
has to exist in CAR_TYPES in config.py, so the maps know its name and color.
"""
import argparse
import shutil
from datetime import datetime

import pandas as pd

from common import LABEL_DESCRIPTIONS, LABEL_IDS, gen_of_drive
from config import LABELS_CSV


def show(d):
    descriptions = LABEL_DESCRIPTIONS
    for lab, g in d.groupby("label"):
        notes = g["note"].replace("", "(no note)").value_counts()
        note_txt = ", ".join(f"{n} {t!r}" for t, n in notes.head(6).items())
        print(f"{len(g):>5}  {lab:<28} {descriptions.get(lab, '(not in config.py)')}")
        print(f"       notes: {note_txt}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("from_label", nargs="?")
    ap.add_argument("to_label", nargs="?")
    ap.add_argument("--note", help="only move answers whose note contains this text")
    ap.add_argument("--add-note", help="give moved answers this note (if they have none), so the "
                                       "distinction survives as a note filter on the map")
    ap.add_argument("--split-gen", action="store_true",
                    help="send each answer to gen3_NEW or gen4_NEW, from its drive's camera")
    ap.add_argument("--list", action="store_true", help="show categories, counts and notes")
    args = ap.parse_args()

    d = pd.read_csv(LABELS_CSV, dtype=str, keep_default_na=False)
    if args.list or not args.to_label:
        show(d)
        return

    ids = set(LABEL_IDS)
    targets = [f"{g}_{args.to_label}" for g in ("gen3", "gen4")] if args.split_gen else [args.to_label]
    missing = [t for t in targets if t not in ids]
    if missing:
        hint = f'"{{gen}}_{args.to_label}"' if args.split_gen else f'"{args.to_label}"'
        raise SystemExit(f"{missing} not in CAR_TYPES yet. Add a line like this to config.py first:\n"
                         f'    "b": ({hint}, "Description shown on the map", "#c51b7d"),')
    m = d["label"] == args.from_label
    if args.note:
        m &= d["note"].str.contains(args.note, case=False, regex=False)
    if not m.any():
        raise SystemExit("Nothing matched. Run `python relabel.py --list` to see your labels and notes.")

    backup = LABELS_CSV.with_name(f"labels_backup_{datetime.now():%Y%m%d_%H%M%S}.csv")
    shutil.copy(LABELS_CSV, backup)
    if args.split_gen:
        gen = d["drive_id"].map(gen_of_drive)
        unknown = m & gen.isna()
        if unknown.any():
            print(f"{unknown.sum()} answers have no camera in their drive name and were left as they are.")
        m &= gen.notna()
        d.loc[m, "label"] = gen[m] + "_" + args.to_label
    else:
        d.loc[m, "label"] = args.to_label
    if args.add_note:
        d.loc[m & (d["note"].str.strip() == ""), "note"] = args.add_note
    d.to_csv(LABELS_CSV, index=False)
    moved = d.loc[m, "label"].value_counts().to_dict() if args.split_gen else {args.to_label: int(m.sum())}
    print(f"Moved {m.sum()} answers from {args.from_label}: {moved}"
          + (f", noted {args.add_note!r}" if args.add_note else "") + f". Backup: {backup.name}")


if __name__ == "__main__":
    main()
