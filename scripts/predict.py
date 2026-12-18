"""CLI inference tool for single-point wildfire risk scoring with EcoFire XGBoost."""

import argparse
from pathlib import Path
import pandas as pd
import xgboost as xgb

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "modelos" / "ecofire_xgb.json"
FEATURES = ["NDVI", "Elevacao", "Inclinacao", "Temp_Celsius", "Vento_Velocidade"]


def risk_tier(prob: float) -> str:
    if prob >= 0.75:
        return "CRITICAL"
    if prob >= 0.50:
        return "HIGH"
    if prob >= 0.30:
        return "MODERATE"
    return "LOW"


def main() -> None:
    parser = argparse.ArgumentParser(description="Score wildfire ignition risk using EcoFire XGBoost.")
    parser.add_argument("--ndvi", type=float, required=True, help="Sentinel-2 NDVI [-1.0 .. 1.0]")
    parser.add_argument("--elevation", type=float, required=True, help="Terrain elevation in meters")
    parser.add_argument("--slope", type=float, required=True, help="Terrain slope in degrees")
    parser.add_argument("--temp", type=float, required=True, help="Ambient temperature in Celsius")
    parser.add_argument("--wind", type=float, required=True, help="Wind speed in km/h")
    args = parser.parse_args()

    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model not found at {MODEL_PATH}. Run scripts/train_model.py first.")

    model = xgb.XGBClassifier()
    model.load_model(MODEL_PATH)

    sample = pd.DataFrame([{
        "NDVI": args.ndvi,
        "Elevacao": args.elevation,
        "Inclinacao": args.slope,
        "Temp_Celsius": args.temp,
        "Vento_Velocidade": args.wind,
    }])[FEATURES]

    prob = float(model.predict_proba(sample)[0, 1])
    tier = risk_tier(prob)
    print(f"Wildfire Risk Probability : {prob * 100:.1f}%")
    print(f"Alert Tier                : {tier}")


if __name__ == "__main__":
    main()
