'''

Traffic Accident Hotspot Clustering (DBSCAN)
Groups nearby Philadelphia crash coordinates into spatial hotspots using Haversine
DBSCAN, ranks the highest-risk clusters, and outputs an interactive Folium map.

'''

from pathlib import Path
import webbrowser
import folium
import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN

CSV_PATH = Path("data/raw/CRASH_PHILADELPHIA_2025.csv")
OUT_MAP = Path("outputs/hotspot_clusters.html")

PHILLY_BOUNDS = {"lat": (39.85, 40.15), "lon": (-75.30, -74.93)}
EARTH_RADIUS_METERS = 6_371_000


def load_valid_coords(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, encoding="utf-8-sig", low_memory=False)
    df.columns = df.columns.str.strip()

    lat_candidates = ["DEC_LAT", "DEC_LATITUDE", "LATITUDE", "LAT"]
    lon_candidates = ["DEC_LONG", "DEC_LONGITUDE", "LONGITUDE", "LON", "LNG"]

    lat_col = next((c for c in lat_candidates if c in df.columns), None)
    lon_col = next((c for c in lon_candidates if c in df.columns), None)

    if not lat_col or not lon_col:
        raise KeyError(f"Could not find lat/lon columns. Available columns: {list(df.columns)}")

    df = df.rename(columns={lat_col: "DEC_LAT", lon_col: "DEC_LONG"})

    cols = [
        "CRN",
        "DEC_LAT",
        "DEC_LONG",
        "FATAL_COUNT",
        "SUSP_SERIOUS_INJ_COUNT",
        "HOUR_OF_DAY",
    ]
    for c in cols:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    df = df.dropna(subset=["DEC_LAT", "DEC_LONG"])
    df = df[
        df["DEC_LAT"].between(*PHILLY_BOUNDS["lat"])
        & df["DEC_LONG"].between(*PHILLY_BOUNDS["lon"])
    ].copy()

    df["is_severe"] = (df["FATAL_COUNT"].fillna(0) > 0) | (
        df["SUSP_SERIOUS_INJ_COUNT"].fillna(0) > 0
    )
    return df



def find_hotspots(
    df: pd.DataFrame, radius_meters: float = 150.0, min_crashes: int = 15
) -> pd.DataFrame:
    coords_rad = np.radians(df[["DEC_LAT", "DEC_LONG"]].to_numpy())
    eps_rad = radius_meters / EARTH_RADIUS_METERS

    db = DBSCAN(eps=eps_rad, min_samples=min_crashes, metric="haversine")
    df["cluster"] = db.fit_predict(coords_rad)

    # Exclude noise points (-1)
    clustered = df[df["cluster"] != -1]

    summary = (
        clustered.groupby("cluster")
        .agg(
            total_crashes=("CRN", "count"),
            severe_crashes=("is_severe", "sum"),
            fatal_count=("FATAL_COUNT", "sum"),
            center_lat=("DEC_LAT", "mean"),
            center_lon=("DEC_LONG", "mean"),
        )
        .reset_index()
    )
    summary["severe_rate_pct"] = (
        summary["severe_crashes"] / summary["total_crashes"] * 100
    ).round(1)

    return summary.sort_values(
        by=["severe_crashes", "total_crashes"], ascending=False
    ).reset_index(drop=True)


def build_cluster_map(hotspots: pd.DataFrame, out_path: Path, top_n: int = 25) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)

        m = folium.Map(
        location=[39.98, -75.15],
        zoom_start=11,
        tiles="Esri.WorldStreetMap",
    )


    top_spots = hotspots.head(top_n)
    for rank, row in top_spots.iterrows():
        color = "#b10026" if row["severe_crashes"] >= 3 else "#fc4e2a"
        radius = min(8 + row["total_crashes"] * 0.4, 28)
        popup_html = (
            f"<b>Hotspot Rank #{rank + 1}</b><br>"
            f"Total crashes: {int(row['total_crashes'])}<br>"
            f"Severe crashes: {int(row['severe_crashes'])} ({row['severe_rate_pct']}%)<br>"
            f"Fatalities: {int(row['fatal_count'])}<br>"
            f"Center: ({row['center_lat']:.5f}, {row['center_lon']:.5f})"
        )
        folium.CircleMarker(
            location=[row["center_lat"], row["center_lon"]],
            radius=radius,
            color=color,
            fill=True,
            fill_color=color,
            fill_opacity=0.65,
            popup=folium.Popup(popup_html, max_width=240),
        ).add_to(m)

    m.save(out_path)
    print(f"Saved cluster map to {out_path}")



def main() -> None:
    df = load_valid_coords(CSV_PATH)
    hotspots = find_hotspots(df, radius_meters=150.0, min_crashes=15)

    print(f"Found {len(hotspots)} crash hotspot clusters.\n")
    print("=== Top 10 Highest-Risk Hotspot Clusters ===")
    print(
        hotspots[
            [
                "total_crashes",
                "severe_crashes",
                "fatal_count",
                "severe_rate_pct",
                "center_lat",
                "center_lon",
            ]
        ]
        .head(10)
        .to_string(index=True)
    )

    build_cluster_map(hotspots, OUT_MAP, top_n=25)
    webbrowser.open(OUT_MAP.resolve().as_uri())


if __name__ == "__main__":
    main()