"""Build balanced Torres Vedras fire/non-fire dataset via Open-Meteo Archive API."""

from datetime import timedelta
from pathlib import Path
import time
import pandas as pd
import requests

BASE_DIR = Path(__file__).resolve().parent.parent
INPUT_PATH = BASE_DIR / "dados" / "ICNF_2013_2022_full.csv"
OUTPUT_PATH = BASE_DIR / "dados" / "dataset_torres_vedras_limpo.csv"


def fetch_historical_weather(lat: float, lon: float, date_str: str) -> tuple[float | None, float | None]:
    url = (
        "https://archive-api.open-meteo.com/v1/archive"
        f"?latitude={lat}&longitude={lon}"
        f"&start_date={date_str}&end_date={date_str}"
        "&daily=temperature_2m_max,windspeed_10m_max&timezone=Europe/Lisbon"
    )
    try:
        response = requests.get(url, timeout=10)
        response.raise_for_status()
        daily = response.json()["daily"]
        return daily["temperature_2m_max"][0], daily["windspeed_10m_max"][0]
    except Exception:
        return None, None


def main() -> None:
    if not INPUT_PATH.exists():
        raise FileNotFoundError(f"Source ICNF dataset not found: {INPUT_PATH}")

    full_df = pd.read_csv(INPUT_PATH, low_memory=False)
    tv_df = full_df[
        (full_df["CONCELHO"].str.upper() == "TORRES VEDRAS")
        & (full_df["FALSOALARME"] == 0)
        & (full_df["LAT"].notna())
    ].copy()

    positives = pd.DataFrame({
        "Local": tv_df["FREGUESIA"],
        "Data": pd.to_datetime(tv_df["DATAALERTA"], dayfirst=True, errors="coerce").dt.strftime("%Y-%m-%d"),
        "Lat": tv_df["LAT"],
        "Lon": tv_df["LON"],
        "Temp_Celsius": tv_df["TEMPERATURA"],
        "Vento_Velocidade": tv_df["VENTOINTENSIDADE"],
        "Elevacao": tv_df["ALTITUDEMEDIA"],
        "Inclinacao": tv_df["DECLIVEMEDIO"],
        "Risco": 1,
    }).dropna(subset=["Data"]).reset_index(drop=True)

    fire_lookup = set(zip(positives["Local"], positives["Data"]))
    negatives = []

    for _, row in positives.iterrows():
        fire_date = pd.to_datetime(row["Data"])
        offset_days = 180

        for _ in range(10):
            candidate_str = (fire_date - timedelta(days=offset_days)).strftime("%Y-%m-%d")
            if (row["Local"], candidate_str) in fire_lookup:
                offset_days += 5
                continue

            temp_c, wind_kmh = fetch_historical_weather(row["Lat"], row["Lon"], candidate_str)
            if temp_c is not None and wind_kmh is not None:
                negatives.append({
                    "Local": row["Local"],
                    "Data": candidate_str,
                    "Lat": row["Lat"],
                    "Lon": row["Lon"],
                    "Temp_Celsius": temp_c,
                    "Vento_Velocidade": wind_kmh,
                    "Elevacao": row["Elevacao"],
                    "Inclinacao": row["Inclinacao"],
                    "Risco": 0,
                })
                break

            offset_days += 1
            time.sleep(1.0)

        time.sleep(0.25)

    combined = pd.concat([positives, pd.DataFrame(negatives)], ignore_index=True)
    combined = combined.sample(frac=1.0, random_state=42).reset_index(drop=True)
    combined.to_csv(OUTPUT_PATH, index=False)
    print(f"Saved {len(combined):,} balanced records -> {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
