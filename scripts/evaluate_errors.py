"""Analyze False Negatives and False Positives on the EcoFire XGBoost hold-out split."""

from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split
import xgboost as xgb

from train_model import DATA_PATH, FEATURES, MODEL_PATH, RANDOM_STATE, TARGET, load_clean_dataset

BASE_DIR = Path(__file__).resolve().parent.parent
OUT_CSV = BASE_DIR / "reports" / "error_analysis.csv"


def main() -> None:
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Trained model not found at {MODEL_PATH}. Run scripts/train_model.py first."
        )

    df, _ = load_clean_dataset(DATA_PATH)
    X = df[FEATURES]
    y = df[TARGET].astype(int)

    _, X_test, _, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE
    )

    model = xgb.XGBClassifier()
    model.load_model(MODEL_PATH)

    preds = model.predict(X_test)
    probs = model.predict_proba(X_test)[:, 1]

    analysis = X_test.copy()
    analysis["actual_risk"] = y_test.values
    analysis["predicted_risk"] = preds
    analysis["fire_probability_pct"] = (probs * 100.0).round(2)

    errors = analysis[analysis["actual_risk"] != analysis["predicted_risk"]].copy()
    errors["error_type"] = errors.apply(
        lambda r: "False Negative (Missed Wildfire)"
        if r["actual_risk"] == 1 and r["predicted_risk"] == 0
        else "False Positive (False Alarm)",
        axis=1,
    )

    cols = [
        "error_type",
        "fire_probability_pct",
        "Temp_Celsius",
        "Vento_Velocidade",
        "NDVI",
        "Elevacao",
        "Inclinacao",
    ]
    errors = errors[cols].sort_values(by="fire_probability_pct", ascending=False)

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    errors.to_csv(OUT_CSV, index=False)

    fn_count = int((errors["error_type"] == "False Negative (Missed Wildfire)").sum())
    fp_count = int((errors["error_type"] == "False Positive (False Alarm)").sum())
    print(f"Hold-out errors: {len(errors)} / {len(X_test)} (FN={fn_count}, FP={fp_count})")
    print(f"Saved error report -> {OUT_CSV}")


if __name__ == "__main__":
    main()
