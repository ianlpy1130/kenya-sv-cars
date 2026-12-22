"""Step 3: look at one panorama per drive and say which car it is.

Opens each check point in Google Maps Street View in your browser, you type a
key. Every answer is saved immediately to data/labels.csv, so quit any time.

    python step3_label.py                  # biggest unlabeled drives first
    python step3_label.py --min-points 10  # skip tiny drives
    python step3_label.py --drive 2019-03_gen3_000   # re-check one drive
    python step3_label.py --no-browser     # just print the links
    python step3_label.py --gen gen3       # only Gen 3 drives (or gen4)
    python step3_label.py --smart          # the model picks the drives it's least sure
                                           # about; press y when its guess is right
    python step3_label.py --browser chrome # Mac: reuse one Chrome tab, keep focus
                                           # in the terminal (also: safari)

Put the terminal and the browser side by side. With --browser chrome or
safari, each new check loads in the same tab and you never have to click back
into the terminal. Type . to repeat your previous answer.
"""
import argparse
import csv
import subprocess
import sys
import webbrowser
from datetime import datetime

import pandas as pd

from common import (LABEL_DESCRIPTIONS, key_for, load_labels, load_points, match_labels_to_points, menu_for,
                    resolve, seeds_per_drive, street_view_url)
from config import CAR_TYPES, DRIVES_CSV, LABELS_CSV, POINTS_WITH_DRIVES_CSV

SMART_RETRAIN_EVERY = 20     # smart mode re-trains the model after this many answers

FIELDS = ["pano_id", "lat", "lng", "year_month", "label", "note", "drive_id", "labeled_at"]


def smart_queue(pts, drives, labels, args):
    """Active learning: unchecked drives ordered by how much road the model is
    unsure about (points x (1 - confidence)). Checking these teaches it most."""
    from step4_build_map import propagate          # imported here: it trains the model
    print("Training the model on your answers...")
    pred = propagate(pts, seeds_per_drive(pts, labels))
    guessed = pred[pred["status"] == "inferred"]
    if guessed.empty:
        return [], {}
    g = guessed.groupby("drive_id").agg(conf=("confidence", "mean"), n=("label", "size"))
    # within each drive, ask about the spot the model is least sure of
    eligible = drives[(drives["n_points"] >= args.min_points) & drives["drive_id"].isin(g.index)]
    if args.gen:
        eligible = eligible[eligible["res_bucket"] == args.gen]
    eligible = eligible.assign(conf=eligible["drive_id"].map(g["conf"]))
    # unsure road left on each drive: guessed points x (1 - confidence)
    eligible = eligible.assign(score=eligible["drive_id"].map(g["n"]) * (1 - eligible["conf"]))
    eligible = eligible.sort_values("score", ascending=False)
    pick = guessed.groupby("drive_id")["confidence"].idxmin()
    queue = [(r, int(pick[r.drive_id]), 0, 1) for r in eligible.itertuples()]
    return queue, {d: (guessed.at[pick[d], "label"], g.at[d, "conf"]) for d in eligible["drive_id"]}


def build_queue(pts, drives, labels, args):
    if args.smart and not args.drive:
        return smart_queue(pts, drives, labels, args)
    seeds = seeds_per_drive(pts, labels)
    seeded = set(seeds["drive_now"])
    done_pts = set(match_labels_to_points(pts, labels)) - {-1}

    if args.drive:
        d = drives[drives["drive_id"] == args.drive]
        if d.empty:
            raise SystemExit(f"No drive called {args.drive}")
        row = d.iloc[0]
        return [(row, int(p), i, len(row.checks)) for i, p in enumerate(row.checks)], {}

    eligible = drives[drives["n_points"] >= args.min_points]
    if args.gen:
        eligible = eligible[eligible["res_bucket"] == args.gen]
    first = [(r, r.checks[0], 0, len(r.checks)) for r in eligible.itertuples()
             if r.drive_id not in seeded]
    ends = [(r, p, i, len(r.checks)) for r in eligible.itertuples()
            for i, p in enumerate(r.checks) if i > 0 and p not in done_pts]
    return first + ends, {}


APPLESCRIPT = {
    "chrome": ('tell application "Google Chrome"\n'
               '  if (count of windows) = 0 then make new window\n'
               '  set URL of active tab of front window to "{url}"\n'
               'end tell'),
    "safari": ('tell application "Safari"\n'
               '  if (count of documents) = 0 then make new document\n'
               '  set URL of front document to "{url}"\n'
               'end tell'),
}


def open_url(url, browser):
    """Show the panorama. On a Mac with chrome/safari, reuse the current tab
    without stealing focus from the terminal; otherwise open a new tab."""
    if browser == "none":
        return
    if sys.platform == "darwin" and browser in APPLESCRIPT:
        r = subprocess.run(["osascript", "-e", APPLESCRIPT[browser].format(url=url)],
                           capture_output=True, text=True)
        if r.returncode == 0:
            return
        print(f"  (couldn't control {browser}: {r.stderr.strip()}; opening a new tab instead)")
    webbrowser.open(url)


def append_label(row):
    new = not LABELS_CSV.exists()
    with open(LABELS_CSV, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, lineterminator="\n")
        if new:
            w.writeheader()
        w.writerow(row)


def drop_last_label():
    df = pd.read_csv(LABELS_CSV, dtype=str)
    df.iloc[:-1].to_csv(LABELS_CSV, index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--min-points", type=int, default=3)
    ap.add_argument("--drive")
    ap.add_argument("--gen", choices=["gen3", "gen4"], help="only drives filmed by this camera generation")
    ap.add_argument("--smart", action="store_true", help="let the model pick what to check next")
    ap.add_argument("--no-browser", action="store_true")
    ap.add_argument("--browser", choices=["default", "chrome", "safari"], default="default")
    args = ap.parse_args()
    browser = "none" if args.no_browser else args.browser

    pts = load_points(POINTS_WITH_DRIVES_CSV)
    drives = pd.read_csv(DRIVES_CSV, dtype={"counties": str, "roads": str})
    drives[["counties", "roads"]] = drives[["counties", "roads"]].fillna("")
    drives["checks"] = drives["check_points"].astype(str).str.split("|").map(lambda xs: [int(x) for x in xs])
    labels = load_labels()
    queue, guesses = build_queue(pts, drives, labels, args)
    total_pts = len(pts)
    print(f"{len(queue)} panoramas to check. Labels so far: {len(labels)}.\n")
    answered = 0

    where = {0: "middle", 1: "one end", 2: "other end"}
    history = []    # queue positions that got a label this session
    last_key = None
    shown = None    # queue position whose page is currently open
    i = 0
    while i < len(queue):
        drive, pidx, which, n_checks = queue[i]
        p = pts.loc[pidx]
        url = street_view_url(p["pano_id"], p["lat"], p["lng"], p.get("heading"))
        print("-" * 72)
        print(f"[{i + 1}/{len(queue)}] {drive.drive_id}: {drive.n_points:,} points "
              f"({drive.n_points / total_pts:.1%} of all), captured {drive.year_month}")
        print(f"  counties: {drive.counties or '?'}   roads: {drive.roads or '?'}")
        print(f"  checking: {where.get(which, which)} ({which + 1} of {n_checks})")
        guess = guesses.get(drive.drive_id)
        if guess:
            print(f"  model's guess: {LABEL_DESCRIPTIONS.get(guess[0], guess[0])} "
                  f"({guess[1]:.0%} sure). Type y if that's right.")
        print(f"  {url}")
        if shown != i:
            open_url(url, browser)
            shown = i
        gen = getattr(drive, "res_bucket", None)
        print(menu_for(gen))
        ans = input("Key (+ optional note), " + ("y = model's right, " if guess else "") +
                    ". = same as last, o = open again, s = skip, u = undo, q = quit: ").strip()

        if not ans:
            continue
        cmd, _, note = ans.partition(" ")
        if cmd == "q":
            break
        if cmd == "o":
            open_url(url, browser)
            continue
        if cmd == ".":
            if last_key is None:
                print("No previous answer yet.")
                continue
            cmd = last_key
        if cmd == "s":
            i += 1
            continue
        if cmd == "u":
            if not history:
                print("Nothing to undo in this session.")
                continue
            drop_last_label()
            i = history.pop()
            print("Removed the last label.")
            continue
        if cmd == "y" and guess and "y" not in CAR_TYPES:
            label = guess[0]
        elif cmd not in CAR_TYPES:
            print(f"Unknown key {cmd!r}.")
            continue
        else:
            label = resolve(CAR_TYPES[cmd][0], gen)
            if label is None:
                print("This drive has no camera info, so Gen 3 vs Gen 4 can't be filled in. Use 'x' + a note.")
                continue
        append_label({
            "pano_id": p["pano_id"], "lat": p["lat"], "lng": p["lng"],
            "year_month": p["year_month"], "label": label, "note": note,
            "drive_id": drive.drive_id, "labeled_at": datetime.now().isoformat(timespec="seconds"),
        })
        print(f"Saved: {label}")
        last_key = key_for(label, gen) or last_key
        history.append(i)
        i += 1
        answered += 1
        if args.smart and not args.drive and answered % SMART_RETRAIN_EVERY == 0:
            print(f"\n{answered} answers this session: re-training so the next picks use them.")
            labels = load_labels()
            queue, guesses = build_queue(pts, drives, labels, args)
            i, shown, history = 0, None, []
            print(f"{len(queue)} drives in the queue now.")

    print(f"\nDone for now. {LABELS_CSV} has your labels; run step4_build_map.py to see the map.")


if __name__ == "__main__":
    main()
