"""Train and evaluate the EcoFire XGBoost wildfire risk classifier.

Key engineering safeguards:
- Drops incomplete weather records before training to prevent missingness
  leakage (in raw ICNF logs, missing weather occurred exclusively in class 1).
- Evaluates with both 5-fold Stratified Cross-Validation and a held-out 20%
  stratified test split across multiple decision thresholds.
- Exports the trained model in portable XGBoost native JSON format and writes
  reproducible metrics to reports/metrics.json.
"""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
import xgboost as xgb

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "dados_processados" / "DATASET_MASTER_XGBOOST.csv"
MODEL_PATH = BASE_DIR / "modelos" / "ecofire_xgb.json"
METRICS_PATH = BASE_DIR / "reports" / "metrics.json"

FEATURES = ["NDVI", "Elevacao", "Inclinacao", "Temp_Celsius", "Vento_Velocidade"]
TARGET = "Risco"
RANDOM_STATE = 42


def load_clean_dataset(path: Path) -> tuple[pd.DataFrame, int]:
    raw = pd.read_csv(path)
    clean = raw.dropna(subset=FEATURES + [TARGET]).reset_index(drop=True)
    dropped = len(raw) - len(clean)
    return clean, dropped


def build_classifier() -> xgb.XGBClassifier:
    return xgb.XGBClassifier(
        n_estimators=150,
        learning_rate=0.06,
        max_depth=4,
        subsample=0.85,
        colsample_bytree=0.85,
        min_child_weight=3,
        reg_lambda=1.5,
        random_state=RANDOM_STATE,
        eval_metric="logloss",
    )


def evaluate_at_threshold(y_true: pd.Series, probs: np.ndarray, threshold: float) -> dict:
    preds = (probs >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, preds).ravel()
    return {
        "threshold": threshold,
        "accuracy": round(float(accuracy_score(y_true, preds)), 4),
        "precision": round(float(precision_score(y_true, preds, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, preds, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, preds, zero_division=0)), 4),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def main() -> None:
    df, dropped_rows = load_clean_dataset(DATA_PATH)
    X = df[FEATURES]
    y = df[TARGET].astype(int)

    # 1. Stratified 5-Fold Cross-Validation across full clean dataset
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    cv_scores = cross_validate(
        build_classifier(),
        X,
        y,
        cv=cv,
        scoring=("accuracy", "precision", "recall", "f1", "roc_auc", "average_precision"),
        n_jobs=-1,
    )
    cv_summary = {
        metric: {
            "mean": round(float(np.mean(cv_scores[f"test_{metric}"])), 4),
            "std": round(float(np.std(cv_scores[f"test_{metric}"])), 4),
        }
        for metric in ("accuracy", "precision", "recall", "f1", "roc_auc", "average_precision")
    }

    # 2. Stratified 80/20 Hold-Out Train / Test Evaluation
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE
    )

    model = build_classifier()
    model.fit(X_train, y_train)

    probs = model.predict_proba(X_test)[:, 1]
    preds_default = (probs >= 0.50).astype(int)

    holdout_metrics = {
        "roc_auc": round(float(roc_auc_score(y_test, probs)), 4),
        "pr_auc": round(float(average_precision_score(y_test, probs)), 4),
        "brier_score": round(float(brier_score_loss(y_test, probs)), 4),
        "threshold_0_50": evaluate_at_threshold(y_test, probs, 0.50),
        "threshold_0_35": evaluate_at_threshold(y_test, probs, 0.35),
    }

    # Feature importance (normalized gain)
    importances = {
        feat: round(float(val), 4)
        for feat, val in sorted(
            zip(FEATURES, model.feature_importances_),
            key=lambda kv: kv[1],
            reverse=True,
        )
    }

    # 3. Export portable XGBoost JSON model + reproducible metrics report
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
    model.save_model(MODEL_PATH)

    report_payload = {
        "dataset": {
            "source": str(DATA_PATH.relative_to(BASE_DIR)),
            "clean_samples": int(len(df)),
            "dropped_incomplete_rows": int(dropped_rows),
            "class_balance": {
                "no_fire_0": int((y == 0).sum()),
                "wildfire_1": int((y == 1).sum()),
            },
            "train_samples": int(len(X_train)),
            "test_samples": int(len(X_test)),
        },
        "cv_5fold": cv_summary,
        "holdout_test": holdout_metrics,
        "feature_importance": importances,
    }
    METRICS_PATH.write_text(json.dumps(report_payload, indent=2), encoding="utf-8")

    # Pretty console summary
    print(f"Dataset: {len(df)} clean samples (dropped {dropped_rows} incomplete rows)")
    print(f"Class balance -> 0 (Control): {(y == 0).sum()} | 1 (Wildfire): {(y == 1).sum()}")
    print("\n--- 5-Fold Stratified Cross-Validation ---")
    for k, v in cv_summary.items():
        print(f"  {k:18s}: {v['mean']:.4f} +/- {v['std']:.4f}")

    print("\n--- Hold-Out Test Set (20%) ---")
    print(f"  ROC-AUC     : {holdout_metrics['roc_auc']:.4f}")
    print(f"  PR-AUC      : {holdout_metrics['pr_auc']:.4f}")
    print(f"  Brier Score : {holdout_metrics['brier_score']:.4f}")
    print("\nClassification Report (threshold = 0.50):")
    print(classification_report(y_test, preds_default, target_names=["No Fire (0)", "Wildfire (1)"]))

    t35 = holdout_metrics["threshold_0_35"]
    print(
        f"Safety-oriented threshold (0.35): Recall={t35['recall']:.4f}, "
        f"Precision={t35['precision']:.4f}, F1={t35['f1']:.4f}, FN={t35['confusion_matrix']['fn']}"
    )
    print("\nFeature Importance (gain):", importances)
    print(f"\nSaved model   -> {MODEL_PATH}")
    print(f"Saved metrics -> {METRICS_PATH}")


if __name__ == "__main__":
    main()
