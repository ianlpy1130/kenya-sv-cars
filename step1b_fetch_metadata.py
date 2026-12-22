"""Path B, step 2 of 2: ask Google's Street View metadata endpoint (free, no
quota used) what panorama sits at each sample point, then write points.csv.

Needs GOOGLE_MAPS_API_KEY in your environment or in a .env file.
Safe to stop with Ctrl+C and re-run: finished points are skipped.

    python step1b_fetch_metadata.py            # fetch, then convert
    python step1b_fetch_metadata.py --convert  # only rebuild points.csv
"""
import csv
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd
import requests
from dotenv import load_dotenv

from common import POINT_COLUMNS
from config import (API_RADIUS_M, API_RAW_CSV, API_WORKERS, POINTS_CSV,
                    SAMPLE_POINTS_CSV)

URL = "https://maps.googleapis.com/maps/api/streetview/metadata"
RAW_FIELDS = ["sample_id", "status", "pano_id", "date", "pano_lat", "pano_lng", "copyright"]

load_dotenv()
KEY = os.environ.get("GOOGLE_MAPS_API_KEY", "")
session = requests.Session()


class FatalApiError(RuntimeError):
    pass


def fetch_one(sample_id, lat, lng):
    params = {"location": f"{lat},{lng}", "radius": API_RADIUS_M,
              "source": "outdoor", "key": KEY}
    for attempt in range(6):
        try:
            r = session.get(URL, params=params, timeout=15)
        except requests.RequestException:
            time.sleep(2 ** attempt)
            continue
        if r.status_code in (429, 500, 502, 503, 504):
            time.sleep(2 ** attempt)
            continue
        j = r.json()
        status = j.get("status", "UNKNOWN")
        if status == "OVER_QUERY_LIMIT":
            time.sleep(2 ** attempt)
            continue
        if status == "REQUEST_DENIED":
            raise FatalApiError(j.get("error_message", "REQUEST_DENIED: check the key, "
                                      "that Street View Static API is enabled, and billing"))
        loc = j.get("location") or {}
        return {"sample_id": sample_id, "status": status, "pano_id": j.get("pano_id", ""),
                "date": j.get("date", ""), "pano_lat": loc.get("lat"),
                "pano_lng": loc.get("lng"), "copyright": j.get("copyright", "")}
    return {"sample_id": sample_id, "status": "FAILED_RETRIES"}


def fetch_all():
    if not KEY:
        sys.exit("Set GOOGLE_MAPS_API_KEY (see .env.example).")
    samples = pd.read_csv(SAMPLE_POINTS_CSV)
    done = set()
    if API_RAW_CSV.exists():
        prev = pd.read_csv(API_RAW_CSV, usecols=["sample_id", "status"])
        done = set(prev.loc[prev["status"] != "FAILED_RETRIES", "sample_id"])
    todo = samples[~samples["sample_id"].isin(done)]
    print(f"{len(done):,} already fetched, {len(todo):,} to go")
    if todo.empty:
        return

    new_file = not API_RAW_CSV.exists()
    with open(API_RAW_CSV, "a", newline="") as f, ThreadPoolExecutor(API_WORKERS) as pool:
        w = csv.DictWriter(f, fieldnames=RAW_FIELDS, lineterminator="\n")
        if new_file:
            w.writeheader()
        futures = [pool.submit(fetch_one, r.sample_id, r.lat, r.lng)
                   for r in todo.itertuples()]
        t0 = time.time()
        try:
            for i, fut in enumerate(as_completed(futures), 1):
                w.writerow(fut.result())
                if i % 1000 == 0:
                    f.flush()
                    rate = i / (time.time() - t0)
                    print(f"  {i:,}/{len(todo):,}  ({rate:.0f}/s, "
                          f"~{(len(todo) - i) / rate / 60:.0f} min left)")
        except (KeyboardInterrupt, FatalApiError) as e:
            for fut in futures:
                fut.cancel()
            f.flush()
            print(f"\nStopped: {e or 'interrupted'}. Progress saved; re-run to resume.")
            sys.exit(1)


def convert():
    samples = pd.read_csv(SAMPLE_POINTS_CSV)
    raw = pd.read_csv(API_RAW_CSV, dtype={"pano_id": str, "date": str, "copyright": str})
    raw = raw.drop_duplicates("sample_id", keep="last")
    print("Status counts:\n" + raw["status"].value_counts().to_string())

    ok = raw[(raw["status"] == "OK")
             & raw["copyright"].fillna("").str.contains("Google")]  # drop user photospheres
    df = ok.merge(samples, on="sample_id")
    df = df.sort_values(["osm_id", "seq"]).drop_duplicates("pano_id")
    df = pd.DataFrame({
        "lat": df["lat"], "lng": df["lng"], "pano_id": df["pano_id"],
        "year_month": df["date"].str[:7], "res_height": pd.NA,
        "highway": df["fclass"], "way_id": df["osm_id"].astype(str),
        "subdivision": pd.NA, "is_scout": pd.NA, "heading": pd.NA, "source": "api",
        "road_ref": df["ref"],
    })
    df = df[POINT_COLUMNS + ["road_ref"]]
    df.to_csv(POINTS_CSV, index=False)
    print(f"\nWrote {len(df):,} unique official panoramas to {POINTS_CSV}")
    print("Capture months (top 15):\n" + df["year_month"].value_counts().head(15).to_string())


if __name__ == "__main__":
    if "--convert" not in sys.argv:
        fetch_all()
    convert()
