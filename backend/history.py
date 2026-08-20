"""
Historical results ingestion for Dixon-Coles fitting.

Uses football-data.org (https://www.football-data.org) — a free-tier API
(10 req/min on the free plan) that returns finished match results with
scores. Requires a free API key (X-Auth-Token header), separate from
ODDS_API_KEY.

This feeds fit_dixon_coles() in poisson.py, which needs a list of dicts:
    {"home_team": str, "away_team": str, "home_goals": int,
     "away_goals": int, "days_ago": int}
"""
import logging
from datetime import datetime, timezone
from typing import Optional

import httpx

logger = logging.getLogger(__name__)

FD_ORG_BASE = "https://api.football-data.org/v4"

# football-data.org competition codes for the leagues this app covers.
# (UCL omitted from fitting — Champions League fixtures mix teams from
#  many different domestic leagues, so pooling them into one attack/
#  defence scale isn't meaningful without cross-league calibration.)
LEAGUE_TO_FD_CODE = {
    "EPL": "PL",
    "LaLiga": "PD",
    "Bundesliga": "BL1",
    "SerieA": "SA",
    "Ligue1": "FL1",
}


async def fetch_finished_matches(
    competition_code: str,
    api_key: str,
    seasons: Optional[list[int]] = None,
) -> list[dict]:
    """
    Fetch all FINISHED matches for a competition, across the given season
    start-years (e.g. [2024, 2025] for 2024/25 + 2025/26). Defaults to
    the current + previous season if not specified.

    Free tier note: only the last ~5 seasons are available, and requests
    are rate-limited to 10/minute — fetch_all_leagues() below spaces
    calls out to respect that.
    """
    if seasons is None:
        # Default to the last FULLY COMPLETED season, not the current
        # one — early in a new season (e.g. calling this in August,
        # right after a season starts) there are ~0 FINISHED matches
        # yet, which silently produced empty fits (fetched 0 matches ->
        # below the 30-match threshold -> nothing fit, nothing saved).
        # A football season starting in year S runs S (Aug) -> S+1 (May).
        # So: if we're in the back half of the year (Jul-Dec), the most
        # recently *completed* season started last year. If we're in
        # the front half (Jan-Jun), the current season (started the
        # previous year) is likely still wrapping up, so the safely
        # complete one started two years ago.
        now = datetime.now(timezone.utc)
        last_completed_start = now.year - 1 if now.month >= 7 else now.year - 2
        seasons = [last_completed_start]

    headers = {"X-Auth-Token": api_key}
    all_matches: list[dict] = []

    async with httpx.AsyncClient(timeout=20.0) as client:
        for season in seasons:
            url = f"{FD_ORG_BASE}/competitions/{competition_code}/matches"
            params = {"season": season, "status": "FINISHED"}
            r = await client.get(url, headers=headers, params=params)

            if r.status_code == 429:
                logger.error(f"football-data.org rate limited for {competition_code} season {season}")
                continue
            if r.status_code == 403:
                raise ValueError(
                    f"football-data.org: season {season} for {competition_code} "
                    "not available on this API plan (free tier covers recent seasons only)"
                )
            if r.status_code != 200:
                logger.error(f"football-data.org error {r.status_code} for {competition_code}/{season}: {r.text[:200]}")
                continue

            data = r.json()
            all_matches.extend(data.get("matches", []))

    return all_matches


def to_fit_format(raw_matches: list[dict], reference_date: Optional[datetime] = None) -> list[dict]:
    """
    Convert football-data.org match JSON into the format fit_dixon_coles()
    expects: {home_team, away_team, home_goals, away_goals, days_ago,
    match_date}.

    match_date is the fixture's REAL date (kept for storage/dedup) —
    days_ago is derived from it at call time for the fit itself. Keeping
    only days_ago (dropping the real date) was a bug: since days_ago is
    relative to "now", recomputing it on every fit run made every match
    look like a brand-new timestamp, so re-running the fit repeatedly
    kept inserting duplicate copies of the same fixtures into storage
    instead of updating/skipping them.
    """
    ref = reference_date or datetime.now(timezone.utc)
    out = []
    for m in raw_matches:
        score = m.get("score", {}).get("fullTime", {})
        hg, ag = score.get("home"), score.get("away")
        if hg is None or ag is None:
            continue
        try:
            match_date = datetime.fromisoformat(m["utcDate"].replace("Z", "+00:00"))
        except (KeyError, ValueError):
            continue
        days_ago = max(0, (ref - match_date).days)
        out.append({
            "home_team": m["homeTeam"]["name"],
            "away_team": m["awayTeam"]["name"],
            "home_goals": int(hg),
            "away_goals": int(ag),
            "days_ago": days_ago,
            "match_date": match_date.isoformat(),
        })
    return out


async def fetch_all_leagues(
    api_key: str,
    seasons: Optional[list[int]] = None,
    league_map: Optional[dict[str, str]] = None,
) -> dict[str, list[dict]]:
    """
    Fetch + convert historical results for every league in league_map
    (defaults to LEAGUE_TO_FD_CODE). Returns {league_key: fit-ready matches}.

    Sequential with a small delay between leagues to stay under the free
    tier's 10 req/min cap — 5 leagues x 2 seasons = 10 calls, so this
    takes roughly a minute end-to-end.
    """
    import asyncio

    lm = league_map or LEAGUE_TO_FD_CODE
    result: dict[str, list[dict]] = {}
    for i, (league_key, code) in enumerate(lm.items()):
        if i > 0:
            await asyncio.sleep(6.5)  # ~9 req/min, safely under the 10/min cap
        try:
            raw = await fetch_finished_matches(code, api_key, seasons)
            result[league_key] = to_fit_format(raw)
            logger.info(f"Fetched {len(result[league_key])} historical matches for {league_key}")
        except Exception as e:
            logger.error(f"Failed to fetch history for {league_key}: {e}")
            result[league_key] = []
    return result