from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import StackingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from src.features import build_match_features
from src.ingest import fetch_and_save_real_data


TARGETS: list[str] = ["btts_yes", "over_1_5", "over_2_5", "over_3_5"]


def _build_base_ensemble(feature_cols: list[str]) -> StackingClassifier:
    numeric_cols = list(feature_cols)

    linear_prep = ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline([
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler()),
                ]),
                numeric_cols,
            )
        ],
        remainder="drop",
    )

    tree_prep = ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline([
                    ("imputer", SimpleImputer(strategy="median")),
                ]),
                numeric_cols,
            )
        ],
        remainder="drop",
    )

    estimators = [
        (
            "lgbm",
            Pipeline([
                ("prep", tree_prep),
                (
                    "clf",
                    LGBMClassifier(
                        n_estimators=300,
                        learning_rate=0.03,
                        num_leaves=15,
                        min_child_samples=20,
                        subsample=0.8,
                        subsample_freq=1,
                        colsample_bytree=0.8,
                        random_state=42,
                        verbose=-1,
                    ),
                ),
            ]),
        ),
        (
            "xgb",
            Pipeline([
                ("prep", tree_prep),
                (
                    "clf",
                    XGBClassifier(
                        n_estimators=300,
                        learning_rate=0.03,
                        max_depth=3,
                        min_child_weight=5,
                        subsample=0.8,
                        colsample_bytree=0.8,
                        eval_metric="logloss",
                        random_state=42,
                    ),
                ),
            ]),
        ),
        (
            "logreg",
            Pipeline([
                ("prep", linear_prep),
                ("clf", LogisticRegression(C=0.5, max_iter=1000, random_state=42)),
            ]),
        ),
    ]

    return StackingClassifier(
        estimators=estimators,
        final_estimator=LogisticRegression(C=1.0, max_iter=1000, random_state=42),
        cv=TimeSeriesSplit(n_splits=4),
        stack_method="predict_proba",
        n_jobs=-1,
    )


def _resolve_season_ids(season_ids: list[str] | None = None) -> list[str] | None:
    if season_ids:
        return season_ids
    env_val = os.environ.get("THESTATSAPI_SEASON_IDS", "")
    parsed = [s.strip() for s in env_val.split(",") if s.strip()]
    return parsed or None


def train_models(
    data_path: Path = Path("data/raw/matches.csv"),
    models_dir: Path = Path("models"),
    season_ids: list[str] | None = None,
    refresh_from_api: bool = False,
    n_splits: int = 5,
    windows: tuple[int, ...] = (5, 10),
) -> dict[str, Any]:
    resolved_seasons = _resolve_season_ids(season_ids)

    if refresh_from_api or not data_path.exists():
        fetch_and_save_real_data(
            raw_dir=data_path.parent,
            season_ids=resolved_seasons,
        )

    models_dir.mkdir(parents=True, exist_ok=True)
    raw_df = pd.read_csv(data_path)
    if raw_df.empty:
        raise RuntimeError(f"El archivo histórico {data_path} está vacío.")

    train_df, _, feature_cols = build_match_features(raw_df, upcoming_df=None, windows=windows)
    train_df = train_df.sort_values(["date", "home_team", "away_team"]).reset_index(drop=True)

    warmup_rows = min(40, max(1, len(train_df) // 4))
    valid_df = train_df.iloc[warmup_rows:].reset_index(drop=True)
    if len(valid_df) < n_splits + 2:
        raise ValueError(
            f"Insuficientes partidos válidos ({len(valid_df)}) para {n_splits} folds temporales."
        )

    tscv = TimeSeriesSplit(n_splits=n_splits)
    report: dict[str, Any] = {
        "trained_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "seasons_requested": resolved_seasons or ["current_season"],
        "features_count": len(feature_cols),
        "total_matches_loaded": int(len(train_df)),
        "trained_matches": int(len(valid_df)),
        "date_min": str(pd.to_datetime(valid_df["date"]).min().date()),
        "date_max": str(pd.to_datetime(valid_df["date"]).max().date()),
        "markets": {},
    }

    for target in TARGETS:
        losses: list[float] = []
        briers: list[float] = []
        aucs: list[float] = []

        X_all = valid_df[feature_cols]
        y_all = valid_df[target].astype(int)

        for train_idx, val_idx in tscv.split(X_all):
            X_tr, y_tr = X_all.iloc[train_idx], y_all.iloc[train_idx]
            X_va, y_va = X_all.iloc[val_idx], y_all.iloc[val_idx]

            clf = _build_base_ensemble(feature_cols)
            clf.fit(X_tr, y_tr)
            probs = clf.predict_proba(X_va)[:, 1]

            losses.append(float(log_loss(y_va, probs)))
            briers.append(float(brier_score_loss(y_va, probs)))
            aucs.append(float(roc_auc_score(y_va, probs)))

        base_final = _build_base_ensemble(feature_cols)
        calibrated_final = CalibratedClassifierCV(
            estimator=base_final,
            method="sigmoid",
            cv=TimeSeriesSplit(n_splits=3),
        )
        calibrated_final.fit(X_all, y_all)

        artifact = {
            "model": calibrated_final,
            "feature_cols": feature_cols,
            "windows": windows,
            "target": target,
            "trained_at_utc": report["trained_at_utc"],
        }
        joblib.dump(artifact, models_dir / f"{target}_ensemble.joblib")

        market_stats = {
            "log_loss": round(float(np.mean(losses)), 4),
            "brier_score": round(float(np.mean(briers)), 4),
            "roc_auc": round(float(np.mean(aucs)), 4),
        }
        report["markets"][target] = market_stats
        print(
            f"[TRAIN {target}] LogLoss={market_stats['log_loss']:.4f} | "
            f"Brier={market_stats['brier_score']:.4f} | "
            f"AUC={market_stats['roc_auc']:.4f}"
        )

    metrics_file = models_dir / "metrics.json"
    metrics_file.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    train_models()
