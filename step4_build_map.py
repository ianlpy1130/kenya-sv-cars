"""Step 4: spread your labels across each drive, look for patterns, make the map.

    python step4_build_map.py

Writes to output/:
  <country>_car_map.html     open in a browser
  <country>_cars.geojson     every point with its label (QGIS, geojson.io, your own apps)
  <country>_cars_mma.json    import into map-making.app to practise / share
  summary_by_month.csv       which cars appear in which capture months
  summary_by_county.csv      which cars appear in which counties
"""
import json

import folium
import numpy as np
import pandas as pd
from sklearn.neighbors import BallTree

import config
import model

CHECK_REACH_KM = getattr(config, "CHECK_REACH_KM", None)   # None: a check covers its whole drive

from common import (COUNTRY_NAME, SLUG, data_bounds, EARTH_R_M, LABEL_COLORS, LABEL_DESCRIPTIONS, LABEL_IDS, load_labels, load_points,
                    seeds_per_drive, street_view_url, thin, to_radians)
from config import MAP_THIN_M, MMA_THIN_M, OUT, POINTS_WITH_DRIVES_CSV, UNLABELED_COLOR



def propagate(pts: pd.DataFrame, seeds: pd.DataFrame) -> pd.DataFrame:
    pts = pts.copy()
    pts["label"] = ""
    pts["status"] = "unlabeled"

    # 1) drives you checked. With CHECK_REACH_KM set (big countries, where one
    #    month's "drive" can span several states), a check only covers points
    #    within that distance; the model predicts the rest of the drive.
    for did, s in seeds.groupby("drive_now"):
        idx = pts.index[pts["drive_id"] == did]
        dist, nn = BallTree(to_radians(s), metric="haversine").query(to_radians(pts.loc[idx]), k=1)
        if CHECK_REACH_KM:
            near = dist[:, 0] * EARTH_R_M <= CHECK_REACH_KM * 1000
            idx, nn = idx[near], nn[near]
        if s["label"].nunique() == 1:
            pts.loc[idx, ["label", "status"]] = [s["label"].iat[0], "checked"]
        else:
            # car changed inside the drive: each point takes its nearest label
            pts.loc[idx, "label"] = s["label"].to_numpy()[nn[:, 0]]
            pts.loc[idx, "status"] = "mixed"

    # 2) every other panorama: the machine-learning model (model.py) predicts the
    #    car from location, capture month and camera, trained on your checks.
    pts["confidence"] = np.where(pts["status"] == "unlabeled", 0.0, 1.0)
    pts["fill_from"] = -1
    known_idx = pts.index[pts["status"] != "unlabeled"]
    todo_idx = pts.index[pts["status"] == "unlabeled"]
    if len(known_idx) == 0 or len(todo_idx) == 0:
        return pts
    lab, conf = model.predict(pts.loc[known_idx], pts.loc[todo_idx])
    pts.loc[todo_idx, "label"] = lab
    pts.loc[todo_idx, "confidence"] = conf
    pts.loc[todo_idx, "status"] = "inferred"
    pts.loc[todo_idx, "fill_from"] = model.nearest_same_label(pts, known_idx, todo_idx).to_numpy()
    return pts


def summaries(pts: pd.DataFrame):
    disp = thin(pts, MAP_THIN_M, by=["drive_id"])  # ~equal road length per row
    print("\nCoverage by status (share of road length, roughly):")
    print(disp["status"].value_counts(normalize=True).map("{:.0%}".format).to_string())

    checked = disp[disp["status"].isin(["checked", "mixed"])]
    if checked.empty:
        print("\nNo labels yet. Run step3_label.py first.")
        return
    by_month = pd.crosstab(checked["year_month"], checked["label"])
    by_month.to_csv(OUT / "summary_by_month.csv")
    print("\nCars seen per capture month (checked drives, ~400 m units):")
    print(by_month.to_string())

    # how well does "capture month" alone predict the car?
    purity = (by_month.max(axis=1).sum() / by_month.to_numpy().sum())
    print(f"\nIf you guessed the car from the capture month alone you'd be right "
          f"{purity:.0%} of the time on checked roads.")

    if pts["subdivision"].notna().any():
        by_county = pd.crosstab(checked["subdivision"], checked["label"], normalize="index")
        by_county.round(2).to_csv(OUT / "summary_by_county.csv")
        print(f"County breakdown written to {OUT / 'summary_by_county.csv'}")


def export_geojson(pts: pd.DataFrame):
    feats = [{
        "type": "Feature",
        "geometry": {"type": "Point", "coordinates": [round(r.lng, 6), round(r.lat, 6)]},
        "properties": {"label": r.label, "status": r.status, "year_month": r.year_month,
                       "drive_id": r.drive_id, "pano_id": r.pano_id,
                       "highway": None if pd.isna(r.highway) else r.highway},
    } for r in pts.itertuples()]
    path = OUT / f"{SLUG}_cars.geojson"
    path.write_text(json.dumps({"type": "FeatureCollection", "features": feats}))
    print(f"Wrote {path}")


def export_mma(pts: pd.DataFrame):
    lab = thin(pts[pts["status"] != "unlabeled"], MMA_THIN_M, by=["label"])
    locs = [{"lat": r.lat, "lng": r.lng, "heading": 0, "pitch": 0, "zoom": 0,
             "panoId": r.pano_id or None,
             "extra": {"tags": [r.label, r.year_month, r.status]}} for r in lab.itertuples()]
    path = OUT / f"{SLUG}_cars_mma.json"
    path.write_text(json.dumps(locs))
    print(f"Wrote {path} ({len(locs):,} locations)")


LEGEND_CSS = """
<style>
  :root { --lg-bg: #ffffff; --lg-fg: #1d1d1d; --lg-muted: #5f6368; --lg-edge: #d0d0d0; }
  @media (prefers-color-scheme: dark) {
    :root { color-scheme: dark; --lg-bg: #202124; --lg-fg: #e8eaed; --lg-muted: #a8acb1; --lg-edge: #3c4043; }
  }
  .car-legend { position: fixed; bottom: 24px; left: 12px; z-index: 9999; max-width: 300px;
    background: var(--lg-bg); color: var(--lg-fg); border: 1px solid var(--lg-edge);
    border-radius: 6px; padding: 12px 14px; font: 13px/1.45 system-ui, sans-serif; }
  .car-legend h2 { font-size: 15px; margin: 0 0 6px; font-weight: 600; }
  .car-legend p { margin: 8px 0 0; color: var(--lg-muted); font-size: 12px; }
  .car-legend .row { display: flex; align-items: center; gap: 8px; }
  .car-legend .sw { width: 11px; height: 11px; border-radius: 50%; flex: none; }
  .car-legend .pct { margin-left: auto; color: var(--lg-muted); font-variant-numeric: tabular-nums; }
</style>
"""


def build_map(pts: pd.DataFrame):
    disp = thin(pts, MAP_THIN_M, by=["drive_id"]).copy()
    disp["car"] = disp["label"].map(LABEL_DESCRIPTIONS).fillna("Not checked yet")
    disp["link"] = [f'<a href="{street_view_url(r.pano_id, r.lat, r.lng, getattr(r, "heading", None))}" '
                    f'target="_blank">Open in Street View</a>' for r in disp.itertuples()]

    w, s, e, n = data_bounds(pts)
    m = folium.Map(location=[(s + n) / 2, (w + e) / 2], zoom_start=6, tiles=None, prefer_canvas=True)
    m.fit_bounds([[s, w], [n, e]])
    esri = "https://server.arcgisonline.com/ArcGIS/rest/services/{}/MapServer/tile/{{z}}/{{y}}/{{x}}"
    folium.TileLayer(tiles=esri.format("Canvas/World_Light_Gray_Base"),
                     attr="Tiles &copy; Esri", name="Light gray").add_to(m)
    folium.TileLayer(tiles=esri.format("World_Imagery"),
                     attr="Tiles &copy; Esri, Maxar, Earthstar Geographics", name="Satellite").add_to(m)
    folium.TileLayer("OpenStreetMap", name="OpenStreetMap").add_to(m)

    rows, share = [], disp["label"].replace("", "unlabeled").value_counts(normalize=True)
    groups = [(lid, LABEL_DESCRIPTIONS[lid], LABEL_COLORS[lid]) for lid in LABEL_IDS]
    groups.append(("", "Not checked yet", UNLABELED_COLOR))
    for lid, desc, color in groups:
        sub = disp[disp["label"] == lid]
        if sub.empty:
            continue
        fg = folium.FeatureGroup(name=f'<span style="color:{color}">&#9679;</span> {desc}')
        for status, opacity in [("checked", 0.95), ("mixed", 0.95), ("inferred", 0.35),
                                ("unlabeled", 0.6)]:
            s = sub[sub["status"] == status]
            if s.empty:
                continue
            fc = {"type": "FeatureCollection", "features": [{
                "type": "Feature",
                "geometry": {"type": "Point", "coordinates": [r.lng, r.lat]},
                "properties": {"car": r.car, "status": r.status, "month": r.year_month,
                               "drive": r.drive_id, "link": r.link},
            } for r in s.itertuples()]}
            folium.GeoJson(
                fc,
                marker=folium.CircleMarker(radius=3, weight=0, fill=True,
                                           fill_color=color, fill_opacity=opacity),
                popup=folium.GeoJsonPopup(fields=["car", "status", "month", "drive", "link"],
                                          aliases=["Car", "Status", "Captured", "Drive", ""]),
            ).add_to(fg)
        fg.add_to(m)
        pct = share.get(lid or "unlabeled", 0)
        rows.append(f'<div class="row"><span class="sw" style="background:{color}"></span>'
                    f'{desc}<span class="pct">{pct:.0%}</span></div>')

    folium.LayerControl(collapsed=False).add_to(m)
    legend = (LEGEND_CSS + f'<div class="car-legend"><h2>{COUNTRY_NAME} Street View cars</h2>'
              + "".join(rows)
              + "<p>Percent is share of mapped road. Solid dots are drives you checked; "
                "faded dots are machine-learning guesses from your checks. "
                "Click a dot to open that spot in Street View.</p></div>")
    m.get_root().html.add_child(folium.Element(legend))
    path = OUT / f"{SLUG}_car_map.html"
    m.save(path)
    print(f"Wrote {path} ({len(disp):,} dots)")


def main():
    pts = load_points(POINTS_WITH_DRIVES_CSV)
    labels = load_labels()
    seeds = seeds_per_drive(pts, labels)
    print(f"{len(labels)} labels, {seeds['drive_now'].nunique()} drives checked "
          f"out of {pts['drive_id'].nunique()}")
    pts = propagate(pts, seeds)
    summaries(pts)
    export_geojson(pts)
    export_mma(pts)
    build_map(pts)


if __name__ == "__main__":
    main()
