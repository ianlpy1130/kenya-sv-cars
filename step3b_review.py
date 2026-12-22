"""Review the answers you've already given, one at a time, in Street View.

    python step3b_review.py --browser chrome              # all answers, oldest first
    python step3b_review.py --label gen4_nothing          # only one category
    python step3b_review.py --start 40                    # begin at answer #40

For each answer: Enter keeps it, a category key (+ optional note) changes it,
- deletes it (the labeler will ask about that drive again), < goes back one,
o reopens the page, q quits. Changes are saved immediately.
Don't run this while step3_label.py is running.
"""
import argparse

import pandas as pd

from common import LABEL_DESCRIPTIONS, gen_of_drive, key_for, menu_for, resolve, street_view_url
from config import CAR_TYPES, LABELS_CSV, POINTS_WITH_DRIVES_CSV
from step3_label import open_url


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", help="only review answers with this label id")
    ap.add_argument("--start", type=int, default=1, help="answer number to start at")
    ap.add_argument("--browser", choices=["default", "chrome", "safari"], default="default")
    ap.add_argument("--no-browser", action="store_true")
    args = ap.parse_args()
    browser = "none" if args.no_browser else args.browser

    if not LABELS_CSV.exists():
        raise SystemExit("No labels.csv yet, nothing to review.")
    labels = pd.read_csv(LABELS_CSV, dtype=str, keep_default_na=False)
    print(f"{len(labels)} answers saved:")
    print(labels["label"].value_counts().to_string(), "\n")

    # car heading per panorama, so pages open facing the car like in the labeler
    heading = {}
    if POINTS_WITH_DRIVES_CSV.exists():
        pts = pd.read_csv(POINTS_WITH_DRIVES_CSV, usecols=["pano_id", "heading"], dtype={"pano_id": str})
        heading = pts.dropna().drop_duplicates("pano_id").set_index("pano_id")["heading"].to_dict()

    order = [i for i in labels.index if not args.label or labels.at[i, "label"] == args.label]
    if not order:
        raise SystemExit(f"No answers with label {args.label!r}.")

    pos, shown = max(0, args.start - 1), None
    while 0 <= pos < len(order):
        i = order[pos]
        if i not in labels.index:          # deleted earlier in this session
            pos += 1
            continue
        r = labels.loc[i]
        url = street_view_url(r["pano_id"], r["lat"], r["lng"], heading.get(r["pano_id"]))
        print("-" * 72)
        print(f"[{pos + 1}/{len(order)}] {r['drive_id']}, captured {r['year_month']}")
        gen = gen_of_drive(r["drive_id"]) or (r["label"][:4] if r["label"][:4] in ("gen3", "gen4") else None)
        print(f"  current: {key_for(r['label'], gen) or '?'}  {LABEL_DESCRIPTIONS.get(r['label'], r['label'])}"
              + (f"   note: {r['note']}" if r["note"] else ""))
        if shown != (pos, i):
            open_url(url, browser)
            shown = (pos, i)
        print(menu_for(gen))
        ans = input("Enter = keep, key (+ note) = change, - = delete, < = back, o = reopen, q = quit: ").strip()

        cmd, _, note = ans.partition(" ")
        if ans == "":
            pos += 1
        elif cmd == "q":
            break
        elif cmd == "o":
            open_url(url, browser)
        elif cmd == "<":
            pos = max(0, pos - 1)
        elif cmd == "-":
            labels = labels.drop(index=i)
            labels.to_csv(LABELS_CSV, index=False)
            print("Deleted. The labeler will ask about this drive again.")
            pos += 1
        elif cmd in CAR_TYPES and resolve(CAR_TYPES[cmd][0], gen) is None:
            print("This drive has no camera info, so Gen 3 vs Gen 4 can't be filled in.")
        elif cmd in CAR_TYPES:
            labels.at[i, "label"] = resolve(CAR_TYPES[cmd][0], gen)
            if note:
                labels.at[i, "note"] = note
            labels.to_csv(LABELS_CSV, index=False)
            print(f"Changed to {labels.at[i, 'label']}.")
            pos += 1
        else:
            print(f"Unknown key {cmd!r}.")

    print("\nReview done for now. Run step4_build_map.py to see the updated map.")


if __name__ == "__main__":
    main()
