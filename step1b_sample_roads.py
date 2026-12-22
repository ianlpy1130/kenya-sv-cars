"""Path B, step 1 of 2: sample points every SAMPLE_SPACING_M along OSM roads.

Download the country's "-latest-free.shp.zip" from https://download.geofabrik.de/
into data/osm/ (named as OSM_ROADS in config.py), then:
    python step1b_sample_roads.py
"""
import geopandas as gpd
import numpy as np
import pandas as pd
import shapely

from config import OSM_ROADS, ROAD_CLASSES, SAMPLE_POINTS_CSV, SAMPLE_SPACING_M



def read_roads(path):
    path = str(path)
    if path.endswith(".zip"):
        return gpd.read_file(f"zip://{path}!gis_osm_roads_free_1.shp")
    return gpd.read_file(path)


def main():
    roads = read_roads(OSM_ROADS)
    print(f"Loaded {len(roads):,} road ways")
    roads = roads[roads["fclass"].isin(ROAD_CLASSES)]
    METRIC_CRS = roads.estimate_utm_crs()      # metric UTM zone for this country
    roads = roads.explode(index_parts=False).to_crs(METRIC_CRS)
    roads = roads[~roads.geometry.is_empty].reset_index(drop=True)
    print(f"Kept {len(roads):,} ways in {ROAD_CLASSES[:5]}..., "
          f"{roads.length.sum() / 1000:,.0f} km total")

    # evenly spaced points, offset half a step from each end so junctions
    # don't get double-sampled
    lengths = roads.length.to_numpy()
    counts = np.maximum(1, np.round(lengths / SAMPLE_SPACING_M).astype(int))
    way_idx = np.repeat(np.arange(len(roads)), counts)
    seq = np.concatenate([np.arange(c) for c in counts])
    dist = (seq + 0.5) * (lengths[way_idx] / counts[way_idx])
    pts = shapely.line_interpolate_point(roads.geometry.to_numpy()[way_idx], dist)

    pts = gpd.GeoSeries(pts, crs=METRIC_CRS).to_crs("EPSG:4326")
    out = pd.DataFrame({
        "sample_id": np.arange(len(pts)),
        "lat": pts.y.round(6),
        "lng": pts.x.round(6),
        "osm_id": roads["osm_id"].to_numpy()[way_idx],
        "fclass": roads["fclass"].to_numpy()[way_idx],
        "ref": roads["ref"].to_numpy()[way_idx] if "ref" in roads else None,
        "name": roads["name"].to_numpy()[way_idx] if "name" in roads else None,
        "seq": seq,
    })
    out.to_csv(SAMPLE_POINTS_CSV, index=False)
    print(f"Wrote {len(out):,} sample points to {SAMPLE_POINTS_CSV}")
    print(out["fclass"].value_counts().to_string())


if __name__ == "__main__":
    main()
