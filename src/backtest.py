from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss, roc_auc_score

from src.features import build_match_features
from src.train import TARGETS, _build_base_ensemble


def run_backtest(
    data_path: Path = Path("data/raw/matches.csv"),
    output_dir: Path = Path("data/predictions"),
    report_path: Path = Path("models/backtest_report.json"),
    min_train_matches: int = 80,
    step_size: int = 20,
    windows: tuple[int, ...] = (5, 10),
) -> dict[str, Any]:
    """
    Realiza un backtest walk-forward estricto: para cada bloque de `step_size` partidos
    futuros, entrena solo con el historial anterior y evalúa fuera de muestra.
    """
    if not data_path.exists():
        raise FileNotFoundError(f"No existe el histórico en {data_path}. Ejecuta src.ingest primero.")

    raw_df = pd.read_csv(data_path)
    train_df, _, feature_cols = build_match_features(raw_df, upcoming_df=None, windows=windows)
    train_df = train_df.sort_values(["date", "home_team", "away_team"]).reset_index(drop=True)

    n_total = len(train_df)
    if n_total <= min_train_matches + step_size:
        raise ValueError(
            f"Partidos insuficientes ({n_total}) para backtest con min_train_matches={min_train_matches} y step_size={step_size}."
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)

    oos_records: list[pd.DataFrame] = []
    market_summary: dict[str, Any] = {}

    for target in TARGETS:
        y_true_all: list[int] = []
        y_prob_all: list[float] = []
        fold_records: list[pd.DataFrame] = []

        for train_end in range(min_train_matches, n_total, step_size):
            test_end = min(train_end + step_size, n_total)
            tr_df = train_df.iloc[:train_end]
            te_df = train_df.iloc[train_end:test_end]

            X_tr, y_tr = tr_df[feature_cols], tr_df[target].astype(int)
            X_te, y_te = te_df[feature_cols], te_df[target].astype(int)

            model = _build_base_ensemble(feature_cols)
            model.fit(X_tr, y_tr)
            probs = model.predict_proba(X_te)[:, 1]

            y_true_all.extend(y_te.tolist())
            y_prob_all.extend(probs.tolist())

            block_df = pd.DataFrame({
                "date": pd.to_datetime(te_df["date"]).dt.strftime("%Y-%m-%d"),
                "home_team": te_df["home_team"].values,
                "away_team": te_df["away_team"].values,
                "home_goals": te_df["home_goals"].values,
                "away_goals": te_df["away_goals"].values,
                "market": target,
                "actual": y_te.values,
                "pred_prob": np.round(probs, 4),
                "fair_odds": np.round(1.0 / np.clip(probs, 1e-4, 1.0), 2),
                "pred_class_050": (probs >= 0.50).astype(int),
                "train_window_size": int(len(tr_df)),
            })
            fold_records.append(block_df)

        y_true_arr = np.asarray(y_true_all, dtype=int)
        y_prob_arr = np.asarray(y_prob_all, dtype=float)
        pred_cls = (y_prob_arr >= 0.50).astype(int)

        auc_val = float(roc_auc_score(y_true_arr, y_prob_arr)) if len(np.unique(y_true_arr)) > 1 else None
        market_summary[target] = {
            "oos_matches": int(len(y_true_arr)),
            "actual_rate": round(float(y_true_arr.mean()), 4),
            "avg_pred_prob": round(float(y_prob_arr.mean()), 4),
            "log_loss": round(float(log_loss(y_true_arr, y_prob_arr)), 4),
            "brier_score": round(float(brier_score_loss(y_true_arr, y_prob_arr)), 4),
            "accuracy_at_050": round(float(accuracy_score(y_true_arr, pred_cls)), 4),
            "roc_auc": round(auc_val, 4) if auc_val is not None else None,
        }
        print(
            f"[BACKTEST {target}] N={market_summary[target]['oos_matches']} | "
            f"LogLoss={market_summary[target]['log_loss']:.4f} | "
            f"Brier={market_summary[target]['brier_score']:.4f} | "
            f"Acc@0.5={market_summary[target]['accuracy_at_050']:.4f} | "
            f"AUC={market_summary[target]['roc_auc']}"
        )
        oos_records.extend(fold_records)

    full_oos_df = pd.concat(oos_records, ignore_index=True)
    backtest_csv = output_dir / "backtest_history.csv"
    full_oos_df.to_csv(backtest_csv, index=False)

    report: dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source_file": str(data_path),
        "total_matches_available": int(n_total),
        "min_train_matches": int(min_train_matches),
        "step_size": int(step_size),
        "features_count": int(len(feature_cols)),
        "backtest_csv": str(backtest_csv),
        "markets": market_summary,
    }
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Reporte de backtest guardado en {report_path} y detalle OOS en {backtest_csv}")
    return report


if __name__ == "__main__":
    run_backtest()
