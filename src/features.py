from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


REQUIRED_HISTORY_COLS = {"date", "home_team", "away_team", "home_goals", "away_goals"}
REQUIRED_FIXTURE_COLS = {"date", "home_team", "away_team"}


def build_targets(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    total_goals = out["home_goals"] + out["away_goals"]
    out["btts_yes"] = ((out["home_goals"] >= 1) & (out["away_goals"] >= 1)).astype(int)
    out["over_1_5"] = (total_goals >= 2).astype(int)
    out["over_2_5"] = (total_goals >= 3).astype(int)
    out["over_3_5"] = (total_goals >= 4).astype(int)
    return out


def _team_history_table(matches: pd.DataFrame) -> pd.DataFrame:
    m = matches.copy()
    m["date"] = pd.to_datetime(m["date"])
    m = m.sort_values(["date", "home_team", "away_team"]).reset_index(drop=True)
    m["match_id"] = m.index

    has_xg = "home_xg" in m.columns and "away_xg" in m.columns
    total_goals = m["home_goals"] + m["away_goals"]

    home_rows = pd.DataFrame({
        "match_id": m["match_id"],
        "date": m["date"],
        "team": m["home_team"],
        "opponent": m["away_team"],
        "is_home": 1.0,
        "gf": m["home_goals"].astype(float),
        "ga": m["away_goals"].astype(float),
        "scored": (m["home_goals"] >= 1).astype(float),
        "conceded": (m["away_goals"] >= 1).astype(float),
        "btts": ((m["home_goals"] >= 1) & (m["away_goals"] >= 1)).astype(float),
        "over15": (total_goals >= 2).astype(float),
        "over25": (total_goals >= 3).astype(float),
        "over35": (total_goals >= 4).astype(float),
    })

    away_rows = pd.DataFrame({
        "match_id": m["match_id"],
        "date": m["date"],
        "team": m["away_team"],
        "opponent": m["home_team"],
        "is_home": 0.0,
        "gf": m["away_goals"].astype(float),
        "ga": m["home_goals"].astype(float),
        "scored": (m["away_goals"] >= 1).astype(float),
        "conceded": (m["home_goals"] >= 1).astype(float),
        "btts": ((m["home_goals"] >= 1) & (m["away_goals"] >= 1)).astype(float),
        "over15": (total_goals >= 2).astype(float),
        "over25": (total_goals >= 3).astype(float),
        "over35": (total_goals >= 4).astype(float),
    })

    if has_xg:
        home_rows["xgf"] = m["home_xg"].astype(float)
        home_rows["xga"] = m["away_xg"].astype(float)
        away_rows["xgf"] = m["away_xg"].astype(float)
        away_rows["xga"] = m["home_xg"].astype(float)

    long_df = pd.concat([home_rows, away_rows], ignore_index=True)
    return long_df.sort_values(["team", "date", "match_id"]).reset_index(drop=True)


def _compute_team_snapshots(
    long_df: pd.DataFrame,
    windows: tuple[int, ...] = (5, 10),
) -> pd.DataFrame:
    base_metrics = ["gf", "ga", "scored", "conceded", "btts", "over15", "over25", "over35"]
    if "xgf" in long_df.columns and "xga" in long_df.columns:
        base_metrics.extend(["xgf", "xga"])

    out = long_df[["match_id", "team", "is_home", "date"]].copy()
    prev_date = long_df.groupby("team")["date"].shift(1)
    out["rest_days"] = (long_df["date"] - prev_date).dt.days.clip(lower=0, upper=30).astype(float)

    for w in windows:
        for col in base_metrics:
            out[f"roll{w}_{col}"] = (
                long_df.groupby("team")[col]
                .transform(lambda s: s.shift(1).rolling(window=w, min_periods=1).mean())
            )

    return out


def add_strength_features(
    df: pd.DataFrame,
    windows: tuple[int, ...] = (5, 10),
) -> pd.DataFrame:
    out = df.copy()

    for w in windows:
        h_att = f"home_roll{w}_gf"
        h_def = f"home_roll{w}_ga"
        a_att = f"away_roll{w}_gf"
        a_def = f"away_roll{w}_ga"

        league_gf = (0.5 * (out[h_att] + out[a_att])).shift(1).expanding(min_periods=10).mean()
        league_ga = (0.5 * (out[h_def] + out[a_def])).shift(1).expanding(min_periods=10).mean()

        out[f"home_att_strength_roll{w}"] = out[h_att] / league_gf.replace(0, np.nan)
        out[f"home_def_weakness_roll{w}"] = out[h_def] / league_ga.replace(0, np.nan)
        out[f"away_att_strength_roll{w}"] = out[a_att] / league_gf.replace(0, np.nan)
        out[f"away_def_weakness_roll{w}"] = out[a_def] / league_ga.replace(0, np.nan)

        out[f"matchup_exp_goals_roll{w}"] = (
            out[f"home_att_strength_roll{w}"] * out[f"away_def_weakness_roll{w}"] * league_gf
            + out[f"away_att_strength_roll{w}"] * out[f"home_def_weakness_roll{w}"] * league_ga
        )

        out[f"sum_roll{w}_gf"] = out[h_att] + out[a_att]
        out[f"sum_roll{w}_ga"] = out[h_def] + out[a_def]
        out[f"diff_att_roll{w}"] = out[h_att] - out[a_att]
        out[f"diff_def_ga_roll{w}"] = out[h_def] - out[a_def]
        out[f"pace_roll{w}"] = out[h_att] + out[h_def] + out[a_att] + out[a_def]

        out[f"avg_roll{w}_btts"] = 0.5 * (out[f"home_roll{w}_btts"] + out[f"away_roll{w}_btts"])
        out[f"avg_roll{w}_over15"] = 0.5 * (out[f"home_roll{w}_over15"] + out[f"away_roll{w}_over15"])
        out[f"avg_roll{w}_over25"] = 0.5 * (out[f"home_roll{w}_over25"] + out[f"away_roll{w}_over25"])
        out[f"avg_roll{w}_over35"] = 0.5 * (out[f"home_roll{w}_over35"] + out[f"away_roll{w}_over35"])

        out[f"btts_propensity_roll{w}"] = 0.5 * (
            out[f"home_roll{w}_scored"] * out[f"away_roll{w}_conceded"]
            + out[f"away_roll{w}_scored"] * out[f"home_roll{w}_conceded"]
        )

        h_xgf, h_xga = f"home_roll{w}_xgf", f"home_roll{w}_xga"
        a_xgf, a_xga = f"away_roll{w}_xgf", f"away_roll{w}_xga"
        if all(c in out.columns for c in (h_xgf, h_xga, a_xgf, a_xga)):
            out[f"sum_roll{w}_xgf"] = out[h_xgf] + out[a_xgf]
            out[f"sum_roll{w}_xga"] = out[h_xga] + out[a_xga]
            out[f"pace_xg_roll{w}"] = out[h_xgf] + out[h_xga] + out[a_xgf] + out[a_xga]
            out[f"diff_xg_att_roll{w}"] = out[h_xgf] - out[a_xgf]
            out[f"diff_xg_def_roll{w}"] = out[h_xga] - out[a_xga]

    if "home_roll5_gf" in out.columns and "home_roll10_gf" in out.columns:
        out["home_gf_momentum_5_10"] = out["home_roll5_gf"] - out["home_roll10_gf"]
        out["away_gf_momentum_5_10"] = out["away_roll5_gf"] - out["away_roll10_gf"]
        out["home_ga_momentum_5_10"] = out["home_roll5_ga"] - out["home_roll10_ga"]
        out["away_ga_momentum_5_10"] = out["away_roll5_ga"] - out["away_roll10_ga"]

    out["rest_diff"] = out["home_rest_days"] - out["away_rest_days"]
    return out


def build_match_features(
    history_df: pd.DataFrame,
    upcoming_df: pd.DataFrame | None = None,
    windows: tuple[int, ...] = (5, 10),
) -> tuple[pd.DataFrame, pd.DataFrame | None, list[str]]:
    missing_hist = REQUIRED_HISTORY_COLS - set(history_df.columns)
    if missing_hist:
        raise ValueError(f"Faltan columnas requeridas en histórico: {sorted(missing_hist)}")

    hist = history_df.copy()
    hist["date"] = pd.to_datetime(hist["date"])
    hist = hist.sort_values(["date", "home_team", "away_team"]).reset_index(drop=True)
    hist["match_id"] = hist.index
    hist = build_targets(hist)

    long_df = _team_history_table(hist)
    snap_df = _compute_team_snapshots(long_df, windows=windows)
    metric_cols = [c for c in snap_df.columns if c.startswith("roll") or c == "rest_days"]

    home_snap = snap_df[snap_df["is_home"] == 1.0].set_index("match_id")[metric_cols].add_prefix("home_")
    away_snap = snap_df[snap_df["is_home"] == 0.0].set_index("match_id")[metric_cols].add_prefix("away_")

    train_df = pd.concat([hist.set_index("match_id"), home_snap, away_snap], axis=1).reset_index(drop=True)
    train_df = add_strength_features(train_df, windows=windows)

    non_feature_cols = {
        "match_id", "date", "home_team", "away_team",
        "home_goals", "away_goals", "home_xg", "away_xg",
        "btts_yes", "over_1_5", "over_2_5", "over_3_5",
    }
    feature_cols = [
        c for c in train_df.columns
        if c not in non_feature_cols and np.issubdtype(train_df[c].dtype, np.number)
    ]

    pred_df: pd.DataFrame | None = None
    if upcoming_df is not None and not upcoming_df.empty:
        missing_fix = REQUIRED_FIXTURE_COLS - set(upcoming_df.columns)
        if missing_fix:
            raise ValueError(f"Faltan columnas requeridas en próximos partidos: {sorted(missing_fix)}")

        base_metrics = ["gf", "ga", "scored", "conceded", "btts", "over15", "over25", "over35"]
        if "xgf" in long_df.columns and "xga" in long_df.columns:
            base_metrics.extend(["xgf", "xga"])

        latest_records: dict[str, dict[str, Any]] = {}
        for team, grp in long_df.groupby("team"):
            grp = grp.sort_values(["date", "match_id"])
            rec: dict[str, Any] = {"last_date": grp["date"].iloc[-1]}
            for w in windows:
                for col in base_metrics:
                    rec[f"roll{w}_{col}"] = float(grp[col].tail(w).mean())
            latest_records[str(team)] = rec

        up = upcoming_df.copy()
        up["date"] = pd.to_datetime(up["date"])
        up = up.sort_values(["date", "home_team", "away_team"]).reset_index(drop=True)

        rows: list[dict[str, Any]] = []
        for _, r in up.iterrows():
            h_team = str(r["home_team"])
            a_team = str(r["away_team"])
            h_info = latest_records.get(h_team, {})
            a_info = latest_records.get(a_team, {})

            row: dict[str, Any] = {
                "date": r["date"],
                "home_team": h_team,
                "away_team": a_team,
                "home_rest_days": float((r["date"] - h_info["last_date"]).days) if "last_date" in h_info else np.nan,
                "away_rest_days": float((r["date"] - a_info["last_date"]).days) if "last_date" in a_info else np.nan,
            }
            for w in windows:
                for col in base_metrics:
                    row[f"home_roll{w}_{col}"] = h_info.get(f"roll{w}_{col}", np.nan)
                    row[f"away_roll{w}_{col}"] = a_info.get(f"roll{w}_{col}", np.nan)

            rows.append(row)

        pred_df = add_strength_features(pd.DataFrame(rows), windows=windows)
        for col in feature_cols:
            if col not in pred_df.columns:
                pred_df[col] = np.nan

    return train_df, pred_df, feature_cols
