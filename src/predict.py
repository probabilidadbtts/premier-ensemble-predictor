from __future__ import annotations

import os
from datetime import datetime, timezone
from pathlib import Path

import joblib
import pandas as pd

from src.features import build_match_features
from src.ingest import fetch_and_save_real_data
from src.train import TARGETS


def predict_upcoming(
    history_path: Path = Path("data/raw/matches.csv"),
    fixtures_path: Path = Path("data/upcoming/fixtures.csv"),
    models_dir: Path = Path("models"),
    output_dir: Path = Path("data/predictions"),
    refresh_from_api: bool = False,
) -> Path | None:
    if refresh_from_api or not history_path.exists() or not fixtures_path.exists():
        seasons_env = os.environ.get("THESTATSAPI_SEASON_IDS", "")
        parsed_seasons = [s.strip() for s in seasons_env.split(",") if s.strip()] or None
        fetch_and_save_real_data(
            raw_dir=history_path.parent,
            upcoming_dir=fixtures_path.parent,
            season_ids=parsed_seasons,
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    history_df = pd.read_csv(history_path)
    fixtures_df = pd.read_csv(fixtures_path)

    if fixtures_df.empty:
        print("No hay partidos programados pendientes para proyectar.")
        return None

    _, pred_features_df, _ = build_match_features(
        history_df=history_df,
        upcoming_df=fixtures_df,
        windows=(5, 10),
    )
    if pred_features_df is None or pred_features_df.empty:
        print("Sin filas de características para próximos partidos.")
        return None

    out = pd.DataFrame({
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "date": pd.to_datetime(pred_features_df["date"]).dt.strftime("%Y-%m-%d"),
        "home_team": pred_features_df["home_team"],
        "away_team": pred_features_df["away_team"],
    })

    for target in TARGETS:
        model_file = models_dir / f"{target}_ensemble.joblib"
        if not model_file.exists():
            raise FileNotFoundError(f"Falta el modelo entrenado: {model_file}")

        artifact = joblib.load(model_file)
        model = artifact["model"]
        feat_cols = artifact["feature_cols"]

        probs = model.predict_proba(pred_features_df[feat_cols])[:, 1]
        out[f"prob_{target}"] = probs.round(4)
        out[f"fair_odds_{target}"] = (1.0 / probs.clip(min=1e-4)).round(2)

    latest_file = output_dir / "latest_predictions.csv"
    stamp_file = output_dir / f"predictions_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M')}.csv"

    out.to_csv(latest_file, index=False)
    out.to_csv(stamp_file, index=False)
    print(f"Predicciones guardadas en {latest_file} y {stamp_file}")
    return latest_file


if __name__ == "__main__":
    predict_upcoming()
