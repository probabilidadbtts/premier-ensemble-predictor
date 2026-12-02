from __future__ import annotations

import json
import os
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import requests

API_BASE_URL = os.environ.get("THESTATSAPI_BASE_URL", "https://api.thestatsapi.com/v1.0.0").rstrip("/")
API_KEY_ENV = "THESTATSAPI_KEY"
REQUEST_TIMEOUT = (10, 30)
MAX_RETRIES = 3
HISTORY_YEARS = 5


class TheStatsAPIError(RuntimeError):
    """Raised when TheStatsAPI returns an unusable response."""


def _get_session() -> requests.Session:
    api_key = os.environ.get(API_KEY_ENV, "").strip()
    if not api_key:
        raise TheStatsAPIError(f"Falta la variable de entorno {API_KEY_ENV}.")
    session = requests.Session()
    session.headers.update({"Authorization": f"Bearer {api_key}", "Accept": "application/json"})
    return session


def _request_json(session: requests.Session, path: str, params: dict[str, Any] | None = None) -> Any:
    url = f"{API_BASE_URL}/{path.lstrip('/')}"
    for attempt in range(MAX_RETRIES):
        try:
            response = session.get(url, params=params, timeout=REQUEST_TIMEOUT)
        except requests.RequestException as exc:
            if attempt + 1 == MAX_RETRIES:
                raise TheStatsAPIError(f"Error de conexión con TheStatsAPI ({path}): {exc}") from exc
            time.sleep(2**attempt)
            continue

        if response.status_code == 429 and attempt + 1 < MAX_RETRIES:
            retry_after = response.headers.get("Retry-After", "1")
            try:
                wait_seconds = max(1, min(int(float(retry_after)), 60))
            except (TypeError, ValueError):
                wait_seconds = 2**attempt
            print(
                "Límite de TheStatsAPI alcanzado; "
                f"X-RateLimit-Remaining={response.headers.get('X-RateLimit-Remaining', 'n/d')}, "
                f"X-Monthly-Quota-Remaining={response.headers.get('X-Monthly-Quota-Remaining', 'n/d')}. "
                f"Reintento en {wait_seconds}s."
            )
            time.sleep(wait_seconds)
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
                raise TheStatsAPIError(f"Campo no disponible ({code}); se dejará como None. {message}")
            if response.status_code == 429:
                raise TheStatsAPIError(
                    "TheStatsAPI mantiene el límite de cuota tras varios reintentos. "
                    f"Retry-After={response.headers.get('Retry-After', 'n/d')}, "
                    f"X-RateLimit-Remaining={response.headers.get('X-RateLimit-Remaining', 'n/d')}, "
                    f"X-Monthly-Quota-Remaining={response.headers.get('X-Monthly-Quota-Remaining', 'n/d')}"
                )
            raise TheStatsAPIError(f"TheStatsAPI devolvió HTTP {response.status_code} en {path}: {message}")

        if payload is None:
            raise TheStatsAPIError(f"Respuesta JSON inválida desde TheStatsAPI ({path}).")
        return payload

    raise TheStatsAPIError(f"No se pudo completar la petición a TheStatsAPI ({path}).")


def _items(payload: Any, keys: tuple[str, ...]) -> list[dict[str, Any]]:
    if isinstance(payload, list):
        return [item for item in payload if isinstance(item, dict)]
    if isinstance(payload, dict):
        for key in keys:
            value = payload.get(key)
            if isinstance(value, list):
                return [item for item in value if isinstance(item, dict)]
            if isinstance(value, dict):
                nested = _items(value, keys)
                if nested:
                    return nested
    return []


def _first(obj: dict[str, Any], *names: str) -> Any:
    for name in names:
        value = obj.get(name)
        if value is not None:
            return value
    return None


def _team_name(value: Any) -> str | None:
    if isinstance(value, dict):
        value = _first(value, "name", "team_name", "display_name", "short_name")
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _score(match: dict[str, Any], side: str) -> Any:
    side_aliases = (side, "home" if side == "home" else "away")
    for container_name in ("score", "scores", "full_time", "result"):
        container = match.get(container_name)
        if isinstance(container, dict):
            for side_name in side_aliases:
                side_score = container.get(side_name)
                if isinstance(side_score, dict):
                    side_score = _first(side_score, "goals", "score", "value")
                if side_score is not None:
                    return side_score
            for key in (f"{side}_score", f"{side}_goals", f"{side}_team_score"):
                if container.get(key) is not None:
                    return container[key]
        if isinstance(container, (list, tuple)) and len(container) >= 2:
            return container[0 if side == "home" else 1]
    return _first(match, f"{side}_score", f"{side}_goals", f"{side}_team_score")


def _parse_match(match: dict[str, Any]) -> dict[str, Any] | None:
    date_value = _first(match, "utc_date", "date", "kickoff", "start_time", "datetime")
    home_team = _team_name(_first(match, "home_team", "home", "homeTeam"))
    away_team = _team_name(_first(match, "away_team", "away", "awayTeam"))
    if not date_value or not home_team or not away_team:
        return None
    date = pd.to_datetime(date_value, errors="coerce", utc=True)
    if pd.isna(date):
        return None

    home_goals = pd.to_numeric(_score(match, "home"), errors="coerce")
    away_goals = pd.to_numeric(_score(match, "away"), errors="coerce")
    status = str(_first(match, "status", "match_status", "state") or "").lower()
    finished = status in {"finished", "complete", "completed", "ft", "full_time", "ended"}
    # Some feeds omit status but provide both final scores.
    finished = finished or (pd.notna(home_goals) and pd.notna(away_goals))
    row: dict[str, Any] = {
        "date": date.tz_convert(None),
        "home_team": home_team,
        "away_team": away_team,
        "home_goals": int(home_goals) if finished and pd.notna(home_goals) else None,
        "away_goals": int(away_goals) if finished and pd.notna(away_goals) else None,
        "match_id": _first(match, "match_id", "id", "fixture_id"),
    }
    return row


def _extract_stat_values(payload: Any) -> dict[str, Any]:
    """Extract common home/away xG fields without fabricating absent statistics."""
    if not isinstance(payload, dict):
        return {}
    values: dict[str, Any] = {}
    sources = [payload]
    for key in ("stats", "statistics", "data", "match_stats"):
        nested = payload.get(key)
        if isinstance(nested, dict):
            sources.append(nested)
    aliases = {
        "home_xg": ("home_xg", "home_expected_goals", "xg_home"),
        "away_xg": ("away_xg", "away_expected_goals", "xg_away"),
    }
    for source in sources:
        for target, names in aliases.items():
            value = _first(source, *names)
            if value is not None and not isinstance(value, (dict, list)):
                parsed = pd.to_numeric(value, errors="coerce")
                values[target] = float(parsed) if pd.notna(parsed) else None
    return values


def _competition_id(session: requests.Session) -> str:
    configured = os.environ.get("THESTATSAPI_COMPETITION_ID", "").strip()
    if configured:
        return configured
    payload = _request_json(session, "/football/competitions", {"active_only": "true"})
    competitions = _items(payload, ("competitions", "data", "results", "items"))
    for competition in competitions:
        name = str(_first(competition, "name", "competition_name", "display_name") or "").lower()
        country = str(_first(competition, "country_code", "country", "country_name") or "").lower()
        if "premier league" in name and (not country or country in {"gb", "gb-eng", "england", "eng"}):
            identifier = _first(competition, "competition_id", "id", "comp_id")
            if identifier is not None:
                return str(identifier)
    raise TheStatsAPIError(
        "No se encontró la Premier League entre las competiciones activas. "
        "Configura THESTATSAPI_COMPETITION_ID con el ID comp_... correcto."
    )


def fetch_and_save_real_data(
    raw_dir: Path = Path("data/raw"),
    upcoming_dir: Path = Path("data/upcoming"),
    season_ids: list[str] | None = None,
) -> tuple[Path, Path]:
    """Fetch Premier League results and fixtures from TheStatsAPI.

    Optional xG enrichment is controlled by THESTATSAPI_STATS_LIMIT (default 0 to
    avoid unexpectedly consuming per-match statistics quota). Missing/add-on-only
    values remain null. The API base can be overridden with THESTATSAPI_BASE_URL.
    """
    session = _get_session()
    competition_id = _competition_id(session)
    today = datetime.now(timezone.utc).date()
    history_start = today - timedelta(days=365 * HISTORY_YEARS)
    common: dict[str, Any] = {
        "competition_id": competition_id,
        "date_from": history_start.isoformat(),
        "date_to": (today + timedelta(days=365)).isoformat(),
        "sort": "utc_date",
    }
    season_values = [value.strip() for value in (season_ids or []) if value.strip()]
    if not season_values:
        season_values = [value.strip() for value in os.environ.get("THESTATSAPI_SEASON_IDS", "").split(",") if value.strip()]

    match_rows: list[dict[str, Any]] = []
    for status in ("finished", "scheduled"):
        params = {**common, "status": status}
        if season_values:
            # The API's match endpoint accepts season_id; each requested season is fetched separately.
            for season_id in season_values:
                payload = _request_json(session, "/football/matches", {**params, "season_id": season_id})
                match_rows.extend(row for item in _items(payload, ("matches", "data", "results", "items")) if (row := _parse_match(item)))
        else:
            payload = _request_json(session, "/football/matches", params)
            match_rows.extend(row for item in _items(payload, ("matches", "data", "results", "items")) if (row := _parse_match(item)))

    matches = pd.DataFrame(match_rows)
    if matches.empty:
        raise TheStatsAPIError("TheStatsAPI no devolvió partidos parseables para la Premier League.")
    matches = matches.drop_duplicates(subset=["date", "home_team", "away_team"], keep="last")
    history = matches.dropna(subset=["home_goals", "away_goals"]).copy()
    fixtures = matches[matches["home_goals"].isna() | matches["away_goals"].isna()].copy()
    fixtures = fixtures[fixtures["date"] >= pd.Timestamp(today)]

    try:
        stats_limit = max(0, int(os.environ.get("THESTATSAPI_STATS_LIMIT", "0")))
    except ValueError as exc:
        raise TheStatsAPIError("THESTATSAPI_STATS_LIMIT debe ser un entero no negativo.") from exc
    if stats_limit:
        recent = history.sort_values("date").tail(stats_limit)
        stats_by_id: dict[str, dict[str, Any]] = {}
        for match_id in recent["match_id"].dropna().astype(str):
            try:
                payload = _request_json(session, f"/football/matches/{match_id}/stats")
                stats_by_id[match_id] = _extract_stat_values(payload)
            except TheStatsAPIError as exc:
                message = str(exc)
                if "STATS_NOT_AVAILABLE_AT_SOURCE" in message or "ADDON_REQUIRED" in message:
                    stats_by_id[match_id] = {"home_xg": None, "away_xg": None}
                    continue
                raise
        history["match_id"] = history["match_id"].astype("string")
        for column in ("home_xg", "away_xg"):
            history[column] = history["match_id"].map(
                lambda match_id: stats_by_id.get(str(match_id), {}).get(column)
            )

    columns = ["date", "home_team", "away_team", "home_goals", "away_goals"]
    columns.extend(column for column in ("home_xg", "away_xg") if column in history.columns)
    history = history[columns].sort_values(["date", "home_team", "away_team"]).reset_index(drop=True)
    fixtures = fixtures[["date", "home_team", "away_team"]].sort_values(
        ["date", "home_team", "away_team"]
    ).reset_index(drop=True)

    raw_dir.mkdir(parents=True, exist_ok=True)
    upcoming_dir.mkdir(parents=True, exist_ok=True)
    history_path = raw_dir / "matches.csv"
    fixtures_path = upcoming_dir / "fixtures.csv"
    history.to_csv(history_path, index=False, date_format="%Y-%m-%d")
    fixtures.to_csv(fixtures_path, index=False, date_format="%Y-%m-%d")
    print(f"TheStatsAPI: guardados {len(history)} resultados y {len(fixtures)} próximos partidos ({competition_id}).")
    return history_path, fixtures_path


if __name__ == "__main__":
    fetch_and_save_real_data()
