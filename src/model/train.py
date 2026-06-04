"""Train the calibrated XGBoost + logistic ensemble on historical series.

The model learns P(team A wins the series) from the differential feature row.
Both base learners are wrapped in isotonic calibration so the probabilities are
trustworthy (important: we feed them into a Monte Carlo simulator downstream).

Evaluation uses a forward-chaining split (train on older seasons, test on the
most recent ones) which mirrors how the model is actually used.
"""

from __future__ import annotations

import os

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import config
from src.features.engineer import FEATURE_COLUMNS, build_training_table

MODEL_PATH = os.path.join(config.MODELS_DIR, "ensemble.joblib")


def _make_models():
    """Return (xgb_clf, logreg_clf), each calibrated."""
    from xgboost import XGBClassifier

    xgb = XGBClassifier(
        n_estimators=300, max_depth=3, learning_rate=0.03,
        subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0,
        eval_metric="logloss", random_state=config.RANDOM_SEED,
    )
    logreg = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=1000, C=1.0),
    )
    xgb_cal = CalibratedClassifierCV(xgb, method="isotonic", cv=3)
    logreg_cal = CalibratedClassifierCV(logreg, method="isotonic", cv=3)
    return xgb_cal, logreg_cal


def evaluate(df: pd.DataFrame) -> None:
    """Forward-chaining evaluation: hold out the most recent seasons."""
    seasons = sorted(df["season"].unique())
    if len(seasons) < 4:
        print("Not enough seasons for a held-out evaluation; skipping.")
        return
    test_seasons = set(seasons[-3:])
    train = df[~df["season"].isin(test_seasons)]
    test = df[df["season"].isin(test_seasons)]

    xgb_cal, logreg_cal = _make_models()
    xgb_cal.fit(train[FEATURE_COLUMNS], train["label"])
    logreg_cal.fit(train[FEATURE_COLUMNS], train["label"])

    p = 0.5 * (xgb_cal.predict_proba(test[FEATURE_COLUMNS])[:, 1]
               + logreg_cal.predict_proba(test[FEATURE_COLUMNS])[:, 1])
    y = test["label"].values
    print("\n--- Held-out evaluation (last 3 seasons) ---")
    print(f"  samples : {len(y)}")
    print(f"  accuracy: {accuracy_score(y, (p > 0.5).astype(int)):.3f}")
    print(f"  log-loss: {log_loss(y, p):.3f}")
    print(f"  brier   : {brier_score_loss(y, p):.3f}")


def train_and_save() -> dict:
    """Fit on all data, persist the ensemble, return a small metadata dict."""
    df = build_training_table()
    print(f"Training table: {len(df)} rows "
          f"({df['season'].nunique()} seasons, {len(FEATURE_COLUMNS)} features).")

    evaluate(df)

    xgb_cal, logreg_cal = _make_models()
    xgb_cal.fit(df[FEATURE_COLUMNS], df["label"])
    logreg_cal.fit(df[FEATURE_COLUMNS], df["label"])

    os.makedirs(config.MODELS_DIR, exist_ok=True)
    artifact = {
        "xgb": xgb_cal,
        "logreg": logreg_cal,
        "features": FEATURE_COLUMNS,
        "n_train": len(df),
    }
    joblib.dump(artifact, MODEL_PATH)
    print(f"\nSaved ensemble -> {MODEL_PATH}")
    return artifact


def load_model() -> dict:
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"No trained model at {MODEL_PATH}. Run `python scripts/2_train_model.py` first."
        )
    return joblib.load(MODEL_PATH)


def predict_series_prob(artifact: dict, feature_row: pd.Series) -> float:
    """Ensemble P(team A wins the series) for a single differential row."""
    X = feature_row[artifact["features"]].to_frame().T
    p_xgb = artifact["xgb"].predict_proba(X)[:, 1][0]
    p_lr = artifact["logreg"].predict_proba(X)[:, 1][0]
    return float(np.clip(0.5 * (p_xgb + p_lr), 1e-4, 1 - 1e-4))
