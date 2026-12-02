from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

REQUIRED_HISTORY_COLS = {"date", "home_team", "away_team", "home_goals", "away_goals"}
REQUIRED_FIXTURE_COLS = {"date", "home_team", "away_team"}
TEAM_METRICS = ["gf", "ga", "scored", "conceded", "btts", "over15", "over25", "over35",
                "xgf", "xga", "shots", "shots_on_target", "corners", "big_chances", "possession"]
STAT_SOURCE_COLUMNS = {
    "xgf": ("home_xg", "away_xg"), "xga": ("away_xg", "home_xg"),
    "shots": ("home_shots", "away_shots"), "shots_on_target": ("home_shots_on_target", "away_shots_on_target"),
    "corners": ("home_corners", "away_corners"), "big_chances": ("home_big_chances", "away_big_chances"),
    "possession": ("home_possession", "away_possession"),
}


def build_targets(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    total = out["home_goals"] + out["away_goals"]
    out["btts_yes"] = ((out["home_goals"] >= 1) & (out["away_goals"] >= 1)).astype(int)
    for threshold in (1, 2, 3):
        out[f"over_{threshold}_5"] = (total >= threshold + 1).astype(int)
    return out


def _team_history_table(matches: pd.DataFrame) -> pd.DataFrame:
    m = matches.copy()
    m["date"] = pd.to_datetime(m["date"])
    m = m.sort_values(["date", "home_team", "away_team"]).reset_index(drop=True)
    m["match_id"] = m.index
    total = m["home_goals"] + m["away_goals"]
    common = {
        "btts": ((m["home_goals"] >= 1) & (m["away_goals"] >= 1)).astype(float),
        "over15": (total >= 2).astype(float), "over25": (total >= 3).astype(float), "over35": (total >= 4).astype(float),
    }
    rows = []
    for side, other, is_home in (("home", "away", 1.0), ("away", "home", 0.0)):
        data: dict[str, Any] = {
            "match_id": m["match_id"], "date": m["date"], "team": m[f"{side}_team"],
            "opponent": m[f"{other}_team"], "is_home": is_home,
            "gf": m[f"{side}_goals"].astype(float), "ga": m[f"{other}_goals"].astype(float),
            "scored": (m[f"{side}_goals"] >= 1).astype(float), "conceded": (m[f"{other}_goals"] >= 1).astype(float), **common,
        }
        for metric, (home_col, away_col) in STAT_SOURCE_COLUMNS.items():
            source = home_col if side == "home" else away_col
            opponent_source = away_col if side == "home" else home_col
            if source in m:
                data[metric] = pd.to_numeric(m[source], errors="coerce")
                if metric in {"xgf", "shots", "shots_on_target", "corners", "big_chances", "possession"}:
                    data[f"against_{metric}"] = pd.to_numeric(m[opponent_source], errors="coerce") if opponent_source in m else np.nan
                elif metric == "xga":
                    data[metric] = pd.to_numeric(m[opponent_source], errors="coerce") if opponent_source in m else np.nan
        rows.append(pd.DataFrame(data))
    return pd.concat(rows, ignore_index=True).sort_values(["team", "date", "match_id"]).reset_index(drop=True)


def _compute_team_snapshots(long_df: pd.DataFrame, windows: tuple[int, ...] = (5, 10)) -> pd.DataFrame:
    metrics = [c for c in TEAM_METRICS + [f"against_{m}" for m in ("xgf", "shots", "shots_on_target", "corners", "big_chances", "possession")] if c in long_df]
    out = long_df[["match_id", "team", "is_home", "date"]].copy()
    prev_date = long_df.groupby("team")["date"].shift(1)
    out["rest_days"] = (long_df["date"] - prev_date).dt.days.clip(lower=0, upper=30).astype(float)
    for window in windows:
        for metric in metrics:
            out[f"roll{window}_{metric}"] = long_df.groupby("team")[metric].transform(
                lambda series: series.shift(1).rolling(window=window, min_periods=1).mean()
            )
    return out


def add_strength_features(df: pd.DataFrame, windows: tuple[int, ...] = (5, 10)) -> pd.DataFrame:
    out = df.copy()
    for window in windows:
        h_att, h_def = f"home_roll{window}_gf", f"home_roll{window}_ga"
        a_att, a_def = f"away_roll{window}_gf", f"away_roll{window}_ga"
        league_gf = (0.5 * (out[h_att] + out[a_att])).shift(1).expanding(min_periods=10).mean()
        league_ga = (0.5 * (out[h_def] + out[a_def])).shift(1).expanding(min_periods=10).mean()
        out[f"home_att_strength_roll{window}"] = out[h_att] / league_gf.replace(0, np.nan)
        out[f"home_def_weakness_roll{window}"] = out[h_def] / league_ga.replace(0, np.nan)
        out[f"away_att_strength_roll{window}"] = out[a_att] / league_gf.replace(0, np.nan)
        out[f"away_def_weakness_roll{window}"] = out[a_def] / league_ga.replace(0, np.nan)
        out[f"matchup_exp_goals_roll{window}"] = (
            out[f"home_att_strength_roll{window}"] * out[f"away_def_weakness_roll{window}"] * league_gf
            + out[f"away_att_strength_roll{window}"] * out[f"home_def_weakness_roll{window}"] * league_ga
        )
        for suffix, left, right in (("gf", h_att, a_att), ("ga", h_def, a_def)):
            out[f"sum_roll{window}_{suffix}"] = out[left] + out[right]
            out[f"diff_roll{window}_{suffix}"] = out[left] - out[right]
        for metric in ("btts", "over15", "over25", "over35", "xgf", "shots", "shots_on_target", "corners", "big_chances"):
            hcol, acol = f"home_roll{window}_{metric}", f"away_roll{window}_{metric}"
            if hcol in out and acol in out:
                out[f"sum_roll{window}_{metric}"] = out[hcol] + out[acol]
                out[f"diff_roll{window}_{metric}"] = out[hcol] - out[acol]
        if f"home_roll{window}_xga" in out and f"away_roll{window}_xga" in out:
            out[f"sum_roll{window}_xga"] = out[f"home_roll{window}_xga"] + out[f"away_roll{window}_xga"]
    if all(c in out for c in ("home_roll5_gf", "home_roll10_gf", "away_roll5_gf", "away_roll10_gf")):
        for side in ("home", "away"):
            for metric in ("gf", "ga", "xgf", "corners", "shots_on_target"):
                short, long = f"{side}_roll5_{metric}", f"{side}_roll10_{metric}"
                if short in out and long in out:
                    out[f"{side}_{metric}_momentum_5_10"] = out[short] - out[long]
    out["rest_diff"] = out["home_rest_days"] - out["away_rest_days"]
    return out


def _validate_columns(df: pd.DataFrame, required: set[str], label: str) -> None:
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Faltan columnas requeridas en {label}: {sorted(missing)}")


def build_match_features(history_df: pd.DataFrame, upcoming_df: pd.DataFrame | None = None,
                         windows: tuple[int, ...] = (5, 10)) -> tuple[pd.DataFrame, pd.DataFrame | None, list[str]]:
    _validate_columns(history_df, REQUIRED_HISTORY_COLS, "histórico")
    hist = history_df.copy()
    hist["date"] = pd.to_datetime(hist["date"], errors="coerce")
    hist["home_goals"] = pd.to_numeric(hist["home_goals"], errors="coerce")
    hist["away_goals"] = pd.to_numeric(hist["away_goals"], errors="coerce")
    hist = hist.dropna(subset=["date", "home_goals", "away_goals"])
    for col in STAT_SOURCE_COLUMNS.values():
        for name in col:
            if name in hist:
                hist[name] = pd.to_numeric(hist[name], errors="coerce")
    hist = hist.sort_values(["date", "home_team", "away_team"]).reset_index(drop=True)
    hist["match_id"] = np.arange(len(hist))
    hist = build_targets(hist)
    snapshots = _compute_team_snapshots(_team_history_table(hist), windows)
    metric_cols = [c for c in snapshots if c.startswith("roll") or c == "rest_days"]
    home = snapshots[snapshots.is_home == 1.0].set_index("match_id")[metric_cols].add_prefix("home_")
    away = snapshots[snapshots.is_home == 0.0].set_index("match_id")[metric_cols].add_prefix("away_")
    train = pd.concat([hist.set_index("match_id"), home, away], axis=1).reset_index(drop=True)
    train = add_strength_features(train, windows)
    excluded = {"match_id", "date", "home_team", "away_team", "home_goals", "away_goals", "btts_yes", "over_1_5", "over_2_5", "over_3_5"}
    excluded.update(c for c in train if c.endswith("_id") or c in {"season_name", "season_id", "competition_id"})
    feature_cols = [c for c in train if c not in excluded and pd.api.types.is_numeric_dtype(train[c])]

    pred: pd.DataFrame | None = None
    if upcoming_df is not None and not upcoming_df.empty:
        _validate_columns(upcoming_df, REQUIRED_FIXTURE_COLS, "fixtures")
        long_df = _team_history_table(hist)
        metrics = [c for c in TEAM_METRICS + [f"against_{m}" for m in ("xgf", "shots", "shots_on_target", "corners", "big_chances", "possession")] if c in long_df]
        latest: dict[str, dict[str, Any]] = {}
        for team, group in long_df.groupby("team"):
            group = group.sort_values(["date", "match_id"])
            record: dict[str, Any] = {"last_date": group.date.iloc[-1]}
            for window in windows:
                for metric in metrics:
                    values = group[metric].tail(window)
                    record[f"roll{window}_{metric}"] = float(values.mean()) if values.notna().any() else np.nan
            latest[str(team)] = record
        upcoming = upcoming_df.copy()
        upcoming["date"] = pd.to_datetime(upcoming["date"], errors="coerce")
        upcoming = upcoming.dropna(subset=["date"]).sort_values(["date", "home_team", "away_team"]).reset_index(drop=True)
        rows = []
        for _, fixture in upcoming.iterrows():
            home_team, away_team = str(fixture.home_team), str(fixture.away_team)
            h, a = latest.get(home_team, {}), latest.get(away_team, {})
            row: dict[str, Any] = {"date": fixture.date, "home_team": home_team, "away_team": away_team,
                                    "home_rest_days": max(0, (fixture.date - h["last_date"]).days) if "last_date" in h else np.nan,
                                    "away_rest_days": max(0, (fixture.date - a["last_date"]).days) if "last_date" in a else np.nan}
            for window in windows:
                for metric in metrics:
                    row[f"home_roll{window}_{metric}"] = h.get(f"roll{window}_{metric}", np.nan)
                    row[f"away_roll{window}_{metric}"] = a.get(f"roll{window}_{metric}", np.nan)
            rows.append(row)
        pred = add_strength_features(pd.DataFrame(rows), windows)
        for col in feature_cols:
            if col not in pred:
                pred[col] = np.nan
    return train, pred, feature_cols
