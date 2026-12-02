from __future__ import annotations

"""TheStatsAPI ingestion, catalog discovery, and optional match enrichment."""

import os
import re
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import requests

REQUEST_TIMEOUT = (10, 30)
MAX_RETRIES = 4
HISTORY_YEARS = 5
STAT_FIELDS = {
    "home_xg": ("home_xg", "home_expected_goals", "xg_home", "expected_goals_home", "expected_goals"),
    "away_xg": ("away_xg", "away_expected_goals", "xg_away", "expected_goals_away"),
    "home_non_penalty_xg": ("home_non_penalty_xg", "home_npxg", "non_penalty_xg_home"),
    "away_non_penalty_xg": ("away_non_penalty_xg", "away_npxg", "non_penalty_xg_away"),
    "home_shots": ("home_shots", "home_total_shots", "total_shots_home"),
    "away_shots": ("away_shots", "away_total_shots", "total_shots_away"),
    "home_shots_on_target": ("home_shots_on_target", "home_sot", "shots_on_target_home"),
    "away_shots_on_target": ("away_shots_on_target", "away_sot", "shots_on_target_away"),
    "home_corners": ("home_corners", "corners_home"),
    "away_corners": ("away_corners", "corners_away"),
    "home_big_chances": ("home_big_chances", "big_chances_home"),
    "away_big_chances": ("away_big_chances", "big_chances_away"),
    "home_possession": ("home_possession", "home_ball_possession", "ball_possession_home"),
    "away_possession": ("away_possession", "away_ball_possession", "ball_possession_away"),
}


class TheStatsAPIError(RuntimeError):
    """Raised when TheStatsAPI cannot provide a usable response."""


def _base_url() -> str:
    return os.environ.get("THESTATSAPI_BASE_URL", "https://api.thestatsapi.com/v1.0.0").rstrip("/")


def _get_session() -> requests.Session:
    key = os.environ.get("THESTATSAPI_KEY", "").strip()
    if not key:
        raise TheStatsAPIError("Falta la variable de entorno THESTATSAPI_KEY.")
    session = requests.Session()
    session.headers.update({"Authorization": f"Bearer {key}", "Accept": "application/json"})
    return session


def _request_json(session: requests.Session, path: str, params: dict[str, Any] | None = None) -> Any:
    url = f"{_base_url()}/{path.lstrip('/')}"
    for attempt in range(MAX_RETRIES):
        try:
            response = session.get(url, params=params, timeout=REQUEST_TIMEOUT)
        except requests.RequestException as exc:
            if attempt + 1 == MAX_RETRIES:
                raise TheStatsAPIError(f"Error de conexión en {path}: {exc}") from exc
            time.sleep(min(2**attempt, 30))
            continue
        if response.status_code == 429:
            details = (
                f"X-RateLimit-Remaining={response.headers.get('X-RateLimit-Remaining', 'n/d')}, "
                f"X-Monthly-Quota-Remaining={response.headers.get('X-Monthly-Quota-Remaining', 'n/d')}"
            )
            if attempt + 1 == MAX_RETRIES:
                raise TheStatsAPIError(f"Cuota limitada por TheStatsAPI; {details}")
            retry = response.headers.get("Retry-After", "")
            try:
                delay = min(max(float(retry), 1), 120) if retry else min(2**attempt, 30)
            except ValueError:
                delay = min(2**attempt, 30)
            print(f"HTTP 429 en {path}; {details}; reintento en {delay:g}s")
            time.sleep(delay)
            continue
        try:
            payload = response.json()
        except (requests.JSONDecodeError, ValueError):
            payload = None
        if response.status_code >= 400:
            error = payload.get("error", {}) if isinstance(payload, dict) else {}
            code = error.get("code") if isinstance(error, dict) else None
            message = error.get("message", response.text[:300]) if isinstance(error, dict) else response.text[:300]
            if code in {"STATS_NOT_AVAILABLE_AT_SOURCE", "ADDON_REQUIRED"}:
                raise TheStatsAPIError(f"OPTIONAL_DATA_UNAVAILABLE:{code}:{message}")
            raise TheStatsAPIError(f"HTTP {response.status_code} en {path}: {message}")
        if payload is None:
            raise TheStatsAPIError(f"Respuesta JSON inválida desde {path}.")
        return payload
    raise TheStatsAPIError(f"No se pudo completar la petición {path}.")


def _items(payload: Any, keys: tuple[str, ...] = ("data", "results", "items")) -> list[dict[str, Any]]:
    if isinstance(payload, list):
        return [v for v in payload if isinstance(v, dict)]
    if isinstance(payload, dict):
        for key in keys:
            value = payload.get(key)
            if isinstance(value, list):
                return [v for v in value if isinstance(v, dict)]
            if isinstance(value, dict):
                found = _items(value, keys)
                if found:
                    return found
    return []


def _first(obj: dict[str, Any], *names: str) -> Any:
    return next((obj[name] for name in names if obj.get(name) is not None), None)


def _team(value: Any) -> tuple[str | None, str | None]:
    if isinstance(value, dict):
        return (
            str(_first(value, "name", "team_name", "display_name", "short_name") or "").strip() or None,
            str(_first(value, "team_id", "id") or "").strip() or None,
        )
    return (str(value).strip() or None, None) if value is not None else (None, None)


def _score(match: dict[str, Any], side: str) -> Any:
    for key in ("score", "scores", "full_time", "result"):
        container = match.get(key)
        if isinstance(container, dict):
            value = container.get(side)
            if isinstance(value, dict):
                value = _first(value, "goals", "score", "value")
            if value is not None:
                return value
            value = _first(container, f"{side}_score", f"{side}_goals", f"{side}_team_score")
            if value is not None:
                return value
        elif isinstance(container, (list, tuple)) and len(container) >= 2:
            return container[0 if side == "home" else 1]
    return _first(match, f"{side}_score", f"{side}_goals", f"{side}_team_score")


def _parse_match(match: dict[str, Any]) -> dict[str, Any] | None:
    date_value = _first(match, "utc_date", "date", "kickoff", "start_time", "datetime")
    home_name, home_id = _team(_first(match, "home_team", "home", "homeTeam"))
    away_name, away_id = _team(_first(match, "away_team", "away", "awayTeam"))
    if not date_value or not home_name or not away_name:
        return None
    date = pd.to_datetime(date_value, errors="coerce", utc=True)
    if pd.isna(date):
        return None
    home_goals = pd.to_numeric(_score(match, "home"), errors="coerce")
    away_goals = pd.to_numeric(_score(match, "away"), errors="coerce")
    status = str(_first(match, "status", "match_status", "state") or "").lower()
    finished = status in {"finished", "complete", "completed", "ft", "full_time", "ended"}
    finished = finished or (pd.notna(home_goals) and pd.notna(away_goals))
    season = match.get("season") if isinstance(match.get("season"), dict) else {}
    competition = match.get("competition") if isinstance(match.get("competition"), dict) else {}
    return {
        "date": date.tz_convert(None), "home_team": home_name, "away_team": away_name,
        "home_team_id": home_id, "away_team_id": away_id,
        "home_goals": int(home_goals) if finished and pd.notna(home_goals) else None,
        "away_goals": int(away_goals) if finished and pd.notna(away_goals) else None,
        "match_id": _first(match, "match_id", "id", "fixture_id"),
        "season_id": _first(match, "season_id") or _first(season, "season_id", "id"),
        "season_name": _first(match, "season_name") or _first(season, "name", "display_name"),
        "competition_id": _first(match, "competition_id") or _first(competition, "competition_id", "id"),
    }


def _norm(value: Any) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(value).strip().lower()).strip("_")


def _extract_stat_values(payload: Any) -> dict[str, Any]:
    """Normalize common home/away stats; absent/add-on-only fields remain null."""
    aliases: dict[str, str] = {}
    for target, names in STAT_FIELDS.items():
        for name in names:
            aliases[_norm(name)] = target
    result: dict[str, Any] = {field: None for field in STAT_FIELDS}

    def visit(node: Any) -> None:
        if isinstance(node, dict):
            # Flat endpoint response, e.g. home_xg / away_xg.
            for key, value in node.items():
                target = aliases.get(_norm(key))
                if target and not isinstance(value, (dict, list)):
                    parsed = pd.to_numeric(value, errors="coerce")
                    result[target] = float(parsed) if pd.notna(parsed) else None
            # Stats arrays commonly use {name, home, away} records.
            label = _norm(_first(node, "name", "stat", "label", "type") or "")
            if label:
                for side in ("home", "away"):
                    target = aliases.get(_norm(f"{side}_{label}"))
                    value = _first(node, side, f"{side}_value", f"{side}_team")
                    if target and value is not None and not isinstance(value, (dict, list)):
                        parsed = pd.to_numeric(value, errors="coerce")
                        result[target] = float(parsed) if pd.notna(parsed) else None
            for child in node.values():
                visit(child)
        elif isinstance(node, list):
            for child in node:
                visit(child)
    visit(payload)
    return result


def _competition(session: requests.Session) -> dict[str, Any]:
    configured = os.environ.get("THESTATSAPI_COMPETITION_ID", "").strip()
    payload = _request_json(session, "/football/competitions", {"active_only": "true"})
    competitions = _items(payload, ("competitions", "data", "results", "items"))
    if configured:
        selected = next((c for c in competitions if str(_first(c, "competition_id", "id", "comp_id")) == configured), None)
        if selected:
            return selected
        return {"competition_id": configured, "name": os.environ.get("THESTATSAPI_COMPETITION_NAME", "Configured competition")}
    for comp in competitions:
        name = str(_first(comp, "name", "competition_name", "display_name") or "").lower()
        country = str(_first(comp, "country_code", "country", "country_name") or "").lower()
        if "premier league" in name and (not country or country in {"gb", "gb-eng", "england", "eng"}):
            return comp
    raise TheStatsAPIError("Premier League no encontrada. Configura THESTATSAPI_COMPETITION_ID con un ID comp_ válido.")


def _season_records(competition: dict[str, Any]) -> list[dict[str, Any]]:
    candidates: list[dict[str, Any]] = []
    for key in ("seasons", "season_list", "available_seasons"):
        if isinstance(competition.get(key), list):
            candidates.extend(v for v in competition[key] if isinstance(v, dict))
    for key in ("active_season", "current_season", "season"):
        value = competition.get(key)
        if isinstance(value, dict):
            candidates.append(value)
    records, seen = [], set()
    for item in candidates:
        sid = _first(item, "season_id", "id", "sn_id")
        if sid is None or str(sid) in seen:
            continue
        seen.add(str(sid))
        records.append({"season_id": str(sid), "season_name": _first(item, "name", "display_name", "label"),
                        "is_current": bool(_first(item, "is_current", "active", "current") or False)})
    return records


def _requested_seasons(competition: dict[str, Any], season_ids: list[str] | None) -> list[dict[str, Any]]:
    explicit = [s.strip() for s in (season_ids or os.environ.get("THESTATSAPI_SEASON_IDS", "").split(",")) if s.strip()]
    catalog = _season_records(competition)
    if explicit:
        known = {x["season_id"]: x for x in catalog}
        return [known.get(s, {"season_id": s, "season_name": None, "is_current": False}) for s in explicit]
    if catalog:
        catalog.sort(key=lambda x: (not x["is_current"], x["season_name"] or ""), reverse=True)
        try:
            limit = max(1, int(os.environ.get("THESTATSAPI_SEASONS_BACK", str(HISTORY_YEARS))))
        except ValueError as exc:
            raise TheStatsAPIError("THESTATSAPI_SEASONS_BACK debe ser entero positivo.") from exc
        return catalog[:limit]
    return []


def fetch_and_save_real_data(
    raw_dir: Path = Path("data/raw"),
    upcoming_dir: Path = Path("data/upcoming"),
    season_ids: list[str] | None = None,
) -> tuple[Path, Path]:
    """Discover seasons, ingest finished/upcoming fixtures, and optionally enrich stats.

    Stats calls are quota-sensitive. Set THESTATSAPI_STATS_LIMIT to a positive number
    to enrich the newest finished matches; no missing values are imputed here.
    """
    session = _get_session()
    competition = _competition(session)
    comp_id = str(_first(competition, "competition_id", "id", "comp_id") or os.environ.get("THESTATSAPI_COMPETITION_ID", ""))
    seasons = _requested_seasons(competition, season_ids)
    season_catalog = seasons or [{"season_id": None, "season_name": None, "is_current": False}]
    today = datetime.now(timezone.utc).date()
    match_rows: list[dict[str, Any]] = []
    for season in season_catalog:
        for status in ("finished", "scheduled"):
            params: dict[str, Any] = {"competition_id": comp_id, "status": status, "sort": "utc_date"}
            if season["season_id"]:
                params["season_id"] = season["season_id"]
            else:
                params.update(date_from=(today - timedelta(days=365 * HISTORY_YEARS)).isoformat(),
                              date_to=(today + timedelta(days=365)).isoformat())
            payload = _request_json(session, "/football/matches", params)
            for item in _items(payload, ("matches", "data", "results", "items")):
                row = _parse_match(item)
                if row:
                    row["competition_id"] = row["competition_id"] or comp_id
                    row["season_id"] = row["season_id"] or season["season_id"]
                    row["season_name"] = row["season_name"] or season["season_name"]
                    match_rows.append(row)
    matches = pd.DataFrame(match_rows)
    if matches.empty:
        raise TheStatsAPIError("La API no devolvió partidos parseables para la competición seleccionada.")
    dedupe = [c for c in ("match_id",) if c in matches and matches[c].notna().any()]
    matches = matches.drop_duplicates(subset=dedupe or ["date", "home_team", "away_team"], keep="last")
    history = matches.dropna(subset=["home_goals", "away_goals"]).copy()
    fixtures = matches[matches["home_goals"].isna() | matches["away_goals"].isna()].copy()
    fixtures = fixtures[fixtures["date"] >= pd.Timestamp(today)]

    try:
        stats_limit = max(0, int(os.environ.get("THESTATSAPI_STATS_LIMIT", "0")))
    except ValueError as exc:
        raise TheStatsAPIError("THESTATSAPI_STATS_LIMIT debe ser entero no negativo.") from exc
    stat_columns = list(STAT_FIELDS)
    if stats_limit:
        history = history.sort_values("date")
        recent = history.dropna(subset=["match_id"]).tail(stats_limit)
        stats_map: dict[str, dict[str, Any]] = {}
        for match_id in recent["match_id"].astype(str):
            try:
                stats_map[match_id] = _extract_stat_values(
                    _request_json(session, f"/football/matches/{match_id}/stats")
                )
            except TheStatsAPIError as exc:
                if "OPTIONAL_DATA_UNAVAILABLE:" in str(exc):
                    stats_map[match_id] = {column: None for column in stat_columns}
                else:
                    raise
        history["match_id"] = history["match_id"].astype("string")
        for column in stat_columns:
            history[column] = history["match_id"].map(lambda value: stats_map.get(str(value), {}).get(column))

    history_cols = ["date", "match_id", "competition_id", "season_id", "season_name", "home_team_id", "away_team_id",
                    "home_team", "away_team", "home_goals", "away_goals"]
    history_cols += [col for col in stat_columns if col in history.columns]
    fixture_cols = ["date", "match_id", "competition_id", "season_id", "season_name", "home_team_id", "away_team_id",
                    "home_team", "away_team"]
    history = history[[c for c in history_cols if c in history]].sort_values(["date", "home_team", "away_team"]).reset_index(drop=True)
    fixtures = fixtures[[c for c in fixture_cols if c in fixtures]].sort_values(["date", "home_team", "away_team"]).reset_index(drop=True)
    raw_dir.mkdir(parents=True, exist_ok=True)
    upcoming_dir.mkdir(parents=True, exist_ok=True)
    history_path, fixtures_path = raw_dir / "matches.csv", upcoming_dir / "fixtures.csv"
    history.to_csv(history_path, index=False, date_format="%Y-%m-%d")
    fixtures.to_csv(fixtures_path, index=False, date_format="%Y-%m-%d")

    catalog_path = raw_dir / "season_catalog.csv"
    pd.DataFrame([{**s, "competition_id": comp_id, "competition_name": _first(competition, "name", "display_name")} for s in season_catalog]).to_csv(catalog_path, index=False)
    team_rows = pd.concat([
        matches[[c for c in ("home_team_id", "home_team") if c in matches]].rename(columns={"home_team_id": "team_id", "home_team": "team_name"}),
        matches[[c for c in ("away_team_id", "away_team") if c in matches]].rename(columns={"away_team_id": "team_id", "away_team": "team_name"}),
    ], ignore_index=True).drop_duplicates()
    if not team_rows.empty:
        team_rows.to_csv(raw_dir / "team_catalog.csv", index=False)
    print(f"TheStatsAPI: {len(history)} resultados, {len(fixtures)} fixtures, {len(season_catalog)} temporadas; competición {comp_id}.")
    print(f"Catálogos guardados en {catalog_path} y {raw_dir / 'team_catalog.csv'}; stats enriquecidos={min(stats_limit, len(history))}.")
    return history_path, fixtures_path


if __name__ == "__main__":
    fetch_and_save_real_data()
