'''

Traffic Accident Hotspot Clustering (DBSCAN)
Groups nearby Philadelphia crash coordinates into spatial hotspots using Haversine
DBSCAN, ranks the highest-risk clusters, and outputs an interactive Folium map.

Map features: switchable basemaps, toggleable layers (hotspots / individual severe
crashes), a legend, and click-for-details popups.

Run from the repo root:
    python src/hotspot_clusters.py
    python src/hotspot_clusters.py --no-open

'''

import argparse
import webbrowser
from pathlib import Path

import folium
import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN

CSV_PATH = Path("data/raw/CRASH_PHILADELPHIA_2025.csv")
OUT_MAP = Path("outputs/hotspot_clusters.html")

PHILLY_BOUNDS = {"lat": (39.85, 40.15), "lon": (-75.30, -74.93)}
EARTH_RADIUS_METERS = 6_371_000

# Basemaps: OpenStreetMap blocks local files and CARTO needs an API key, Esri works.
_ESRI = "https://server.arcgisonline.com/ArcGIS/rest/services"
BASEMAPS = {  # first one is shown by default
    "Light gray map": f"{_ESRI}/Canvas/World_Light_Gray_Base/MapServer/tile/{{z}}/{{y}}/{{x}}",
    "Street map": f"{_ESRI}/World_Street_Map/MapServer/tile/{{z}}/{{y}}/{{x}}",
    "Satellite": f"{_ESRI}/World_Imagery/MapServer/tile/{{z}}/{{y}}/{{x}}",
}
ESRI_ATTR = "Tiles &copy; Esri"

# Hotspot circles turn dark red once they contain this many severe crashes
DARK_RED_MIN_SEVERE = 3
DARK_RED, ORANGE_RED = "#b10026", "#fc4e2a"
FATAL_DOT, SERIOUS_DOT = "#d62728", "#ff7f0e"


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


def add_legend(m: folium.Map, n_hotspots: int, n_shown: int, n_fatal: int, n_serious: int) -> None:
    legend = f"""
    <div style="position: fixed; bottom: 30px; left: 30px; z-index: 9999;
                background: white; padding: 10px 14px; border: 1px solid #888;
                border-radius: 6px; font-size: 13px; font-family: sans-serif;
                line-height: 1.5;">
      <b>Crash hotspots, Philadelphia 2025</b><br>
      <span style="color:{DARK_RED}; font-size:18px;">&#9679;</span>
        Hotspot, {DARK_RED_MIN_SEVERE}+ severe crashes<br>
      <span style="color:{ORANGE_RED}; font-size:18px;">&#9679;</span>
        Hotspot, fewer than {DARK_RED_MIN_SEVERE} severe<br>
      <span style="font-size:12px;">Circle size = total crashes in hotspot</span><br>
      <span style="font-size:12px;">Number = rank (by severe crashes)</span>
      <hr style="margin:6px 0;">
      <b>Individual severe crashes</b> (toggle layer)<br>
      <span style="color:{FATAL_DOT}; font-size:16px;">&#9679;</span> Fatal ({n_fatal:,})<br>
      <span style="color:{SERIOUS_DOT}; font-size:16px;">&#9679;</span> Serious injury ({n_serious:,})
      <hr style="margin:6px 0;">
      <i>{n_hotspots} hotspots found; top {n_shown} shown</i>
    </div>"""
    m.get_root().html.add_child(folium.Element(legend))


def build_cluster_map(
    df: pd.DataFrame, hotspots: pd.DataFrame, out_path: Path, top_n: int = 25
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)

    m = folium.Map(location=[39.98, -75.15], zoom_start=11, tiles=None, control_scale=True)
    for i, (name, url) in enumerate(BASEMAPS.items()):
        folium.TileLayer(
            tiles=url, attr=ESRI_ATTR, name=name, max_zoom=19, show=(i == 0)
        ).add_to(m)

    # --- Layer 1: hotspot circles (on by default) ---
    hotspot_layer = folium.FeatureGroup(name=f"Top {top_n} hotspots", show=True)
    top_spots = hotspots.head(top_n)
    for rank, row in top_spots.iterrows():
        color = DARK_RED if row["severe_crashes"] >= DARK_RED_MIN_SEVERE else ORANGE_RED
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
            tooltip=f"Rank #{rank + 1}",
        ).add_to(hotspot_layer)
        # rank number printed on the circle
        folium.Marker(
            location=[row["center_lat"], row["center_lon"]],
            icon=folium.DivIcon(
                icon_size=(30, 20),
                icon_anchor=(15, 10),
                html=f'<div style="text-align:center; font: bold 11px sans-serif; '
                     f'color:white; text-shadow:0 0 3px black;">{rank + 1}</div>',
            ),
        ).add_to(hotspot_layer)
    hotspot_layer.add_to(m)

    # --- Layers 2 and 3: individual severe crashes (off by default) ---
    severe = df[df["is_severe"]]
    fatal_layer = folium.FeatureGroup(name="Fatal crashes (individual)", show=False)
    serious_layer = folium.FeatureGroup(name="Serious injury crashes (individual)", show=False)
    n_fatal = n_serious = 0
    for _, r in severe.iterrows():
        is_fatal = (r["FATAL_COUNT"] or 0) > 0
        n_fatal += is_fatal
        n_serious += not is_fatal
        hour = f"{int(r['HOUR_OF_DAY']):02d}:00" if 0 <= r["HOUR_OF_DAY"] <= 23 else "unknown"
        popup = (
            f"<b>CRN {int(r['CRN'])}</b><br>"
            f"Deaths: {int(r['FATAL_COUNT'] or 0)}<br>"
            f"Serious injuries: {int(r['SUSP_SERIOUS_INJ_COUNT'] or 0)}<br>"
            f"Hour: {hour}"
        )
        folium.CircleMarker(
            location=[r["DEC_LAT"], r["DEC_LONG"]],
            radius=5 if is_fatal else 4,
            color="black", weight=0.6,
            fill=True, fill_color=FATAL_DOT if is_fatal else SERIOUS_DOT, fill_opacity=0.85,
            popup=folium.Popup(popup, max_width=200),
        ).add_to(fatal_layer if is_fatal else serious_layer)
    fatal_layer.add_to(m)
    serious_layer.add_to(m)

    folium.LayerControl(collapsed=False).add_to(m)
    add_legend(m, len(hotspots), len(top_spots), int(n_fatal), int(n_serious))

    m.save(out_path)
    print(f"Saved cluster map to {out_path}")


def main() -> None:
    ap = argparse.ArgumentParser(description="DBSCAN crash hotspot map")
    ap.add_argument("--no-open", action="store_true", help="don't open the map in a browser")
    args = ap.parse_args()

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

    build_cluster_map(df, hotspots, OUT_MAP, top_n=25)
    if not args.no_open:
        webbrowser.open(OUT_MAP.resolve().as_uri())


if __name__ == "__main__":
    main()