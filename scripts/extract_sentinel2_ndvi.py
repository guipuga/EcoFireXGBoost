"""Extract pre-ignition Sentinel-2 NDVI (10m) via Google Earth Engine."""

from datetime import datetime, timedelta
import os
from pathlib import Path
import ee
import pandas as pd

GEE_PROJECT = os.getenv("GEE_PROJECT_ID", "previsao-e-combate-a-incendios")
BASE_DIR = Path(__file__).resolve().parent.parent
INPUT_PATH = BASE_DIR / "dados" / "dataset_torres_vedras_limpo.csv"
OUTPUT_PATH = BASE_DIR / "dados_processados" / "DATASET_MASTER_XGBOOST.csv"


def init_earth_engine(project_id: str) -> None:
    try:
        ee.Initialize(project=project_id)
    except Exception:
        ee.Authenticate()
        ee.Initialize(project=project_id)


def fetch_pre_event_ndvi(lat: float, lon: float, date_str: str) -> float | None:
    event_date = datetime.strptime(date_str, "%Y-%m-%d")
    start_str = (event_date - timedelta(days=30)).strftime("%Y-%m-%d")
    end_str = (event_date - timedelta(days=1)).strftime("%Y-%m-%d")
    point = ee.Geometry.Point([lon, lat])

    collection = (
        ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
        .filterBounds(point)
        .filterDate(start_str, end_str)
        .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", 30))
        .sort("system:time_start", False)
    )

    if collection.size().getInfo() == 0:
        return None

    latest_img = ee.Image(collection.first())
    ndvi = latest_img.normalizedDifference(["B8", "B4"]).rename("NDVI")
    sample = ndvi.reduceRegion(reducer=ee.Reducer.first(), geometry=point, scale=10).getInfo()
    return sample.get("NDVI")


def main() -> None:
    init_earth_engine(GEE_PROJECT)

    df = pd.read_csv(INPUT_PATH, low_memory=False)
    df["Ano"] = pd.to_datetime(df["Data"], errors="coerce").dt.year
    df_s2 = df[df["Ano"] >= 2017].copy()

    df_s2["NDVI"] = [
        fetch_pre_event_ndvi(row["Lat"], row["Lon"], row["Data"])
        for _, row in df_s2.iterrows()
    ]

    output_cols = ["NDVI", "Elevacao", "Inclinacao", "Temp_Celsius", "Vento_Velocidade", "Risco"]
    master_df = df_s2.dropna(subset=["NDVI"])[output_cols]
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    master_df.to_csv(OUTPUT_PATH, index=False)
    print(f"Saved {len(master_df):,} Sentinel-2 enriched samples -> {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
