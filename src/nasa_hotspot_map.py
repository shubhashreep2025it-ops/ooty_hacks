
import pandas as pd
import folium
from pathlib import Path

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = (
    BASE_DIR / "dataset" / "processed" /
    "nasa_tamilnadu_hotspots_cleaned.csv"
)

OUTPUT_PATH = (
    BASE_DIR / "reports" /
    "nasa_tamilnadu_hotspot_map.html"
)


def generate_hotspot_map():

    # Load NASA FIRMS data
    df = pd.read_csv(DATA_PATH)

    print("Total NASA observations:", len(df))

    # Calculate map center
    center_lat = df["latitude"].mean()
    center_lon = df["longitude"].mean()

    # Create map without default tiles
    hotspot_map = folium.Map(
        location=[center_lat, center_lon],
        zoom_start=7,
        tiles=None
    )

    # Add Esri basemap
    folium.TileLayer(
        tiles=(
            "https://server.arcgisonline.com/ArcGIS/rest/"
            "services/World_Street_Map/MapServer/tile/{z}/{y}/{x}"
        ),
        attr="Tiles © Esri",
        name="Esri World Street Map",
        overlay=False,
        control=True
    ).add_to(hotspot_map)

    # Marker groups
    nominal_group = folium.FeatureGroup(
        name="Nominal Confidence",
        show=True
    )

    low_group = folium.FeatureGroup(
        name="Low Confidence",
        show=True
    )

    # Plot NASA hotspot observations
    for _, row in df.iterrows():

        confidence = str(row["confidence"]).lower().strip()

        if confidence == "n":
            marker_color = "red"
            target_group = nominal_group
            confidence_label = "Nominal"
        else:
            marker_color = "orange"
            target_group = low_group
            confidence_label = "Low"

        popup_html = f"""
        <div style="width:250px">
            <h4>NASA VIIRS Hotspot</h4>
            <b>Latitude:</b> {row['latitude']}<br>
            <b>Longitude:</b> {row['longitude']}<br>
            <b>Brightness TI4:</b> {row['bright_ti4']} K<br>
            <b>Brightness TI5:</b> {row['bright_ti5']} K<br>
            <b>FRP:</b> {row['frp']} MW<br>
            <b>Confidence:</b> {confidence_label}<br>
            <b>Date:</b> {row['acq_date']}<br>
            <b>Time:</b> {row['acq_time']} UTC<br>
            <b>Day/Night:</b> {row['daynight']}<br>
            <b>Satellite:</b> {row['satellite']}
        </div>
        """

        folium.CircleMarker(
            location=[
                row["latitude"],
                row["longitude"]
            ],
            radius=6,
            color=marker_color,
            weight=2,
            fill=True,
            fill_color=marker_color,
            fill_opacity=0.8,
            popup=folium.Popup(
                popup_html,
                max_width=300
            ),
            tooltip=(
                f"FRP: {row['frp']} MW | "
                f"Confidence: {confidence_label}"
            )
        ).add_to(target_group)

    # Add marker groups to map
    nominal_group.add_to(hotspot_map)
    low_group.add_to(hotspot_map)

    # Add layer control
    folium.LayerControl(
        collapsed=False
    ).add_to(hotspot_map)

    # Fit map to all observations
    bounds = [
        [df["latitude"].min(), df["longitude"].min()],
        [df["latitude"].max(), df["longitude"].max()]
    ]

    hotspot_map.fit_bounds(bounds)

    # Save HTML map
    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    hotspot_map.save(str(OUTPUT_PATH))

    print("\n========== NASA HOTSPOT MAP ==========")
    print("Map generated successfully!")
    print("Total hotspots plotted:", len(df))
    print("Nominal confidence:", (df["confidence"] == "n").sum())
    print("Low confidence:", (df["confidence"] == "l").sum())
    print("Output:", OUTPUT_PATH)
    print("======================================")


if __name__ == "__main__":
    generate_hotspot_map()
