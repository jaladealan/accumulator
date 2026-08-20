"""
Accumulator Builder — FastAPI backend
"""
import os
import asyncio
import math
import logging
from datetime import datetime, timezone
from typing import Optional
import json
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from dotenv import load_dotenv
import anthropic

from models import (
    Match, MatchMarkets, AnalyzeRequest, AnalyzeAccuRequest, KellyRequest
)
from odds import LEAGUES, fetch_league_fixtures, build_markets, _extract_all_outcomes, _match_team
from history import fetch_all_leagues, LEAGUE_TO_FD_CODE
from poisson import fit_dixon_coles

logger = logging.getLogger(__name__)

# FIX: Load .env from the same directory as this file, not CWD
load_dotenv(Path(__file__).parent / ".env")

ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY", "")
ODDS_API_KEY = os.getenv("ODDS_API_KEY", "")
FOOTBALL_DATA_ORG_KEY = os.getenv("FOOTBALL_DATA_ORG_KEY", "")
FRONTEND_ORIGIN = os.getenv("FRONTEND_ORIGIN", "http://localhost:5173")
FRONTEND_ORIGIN_2 = os.getenv("FRONTEND_ORIGIN_2", "")

app = FastAPI(title="Accumulator Builder API", version="1.0.0")

origins = [o for o in [FRONTEND_ORIGIN, FRONTEND_ORIGIN_2] if o]
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_origin_regex=r"https://.*\.vercel\.app",
    allow_methods=["*"],
    allow_headers=["*"],
)

ai_client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY) if ANTHROPIC_API_KEY else None

# ── In-memory cache ────────────────────────────────────────────────────────────
_fixtures_cache: dict[str, dict] = {}  # league_key → {matches, raw_games, fetched_at}
_odds_timestamp: Optional[datetime] = None
_dc_fits_cache: dict[str, dict] = {}  # league_key → fit_dixon_coles() result
_dc_fits_timestamp: Optional[datetime] = None

# ── Dixon-Coles fit persistence ──────────────────────────────────────────────
# Backend of record: Supabase (Postgres via PostgREST). Chosen over plain
# KV so the fitted models AND the raw historical match results are both
# queryable/reviewable directly (e.g. via the Supabase dashboard or SQL),
# not just an opaque JSON blob. Falls back to a local JSON file if
# SUPABASE_URL / SUPABASE_SERVICE_ROLE_KEY aren't set (local dev, or
# non-Supabase deploys).
SUPABASE_URL = os.getenv("SUPABASE_URL", "")
SUPABASE_SERVICE_ROLE_KEY = os.getenv("SUPABASE_SERVICE_ROLE_KEY", "")

DC_FIT_CACHE_PATH = Path(os.getenv("DC_FIT_CACHE_PATH", str(Path(__file__).parent / "dc_fits_cache.json")))


def _supabase_configured() -> bool:
    return bool(SUPABASE_URL and SUPABASE_SERVICE_ROLE_KEY)


def _supabase_headers() -> dict:
    return {
        "apikey": SUPABASE_SERVICE_ROLE_KEY,
        "Authorization": f"Bearer {SUPABASE_SERVICE_ROLE_KEY}",
        "Content-Type": "application/json",
    }


async def _save_dc_fits():
    """Persist the current fit cache. Prefers Supabase; falls back to disk."""
    if _supabase_configured():
        try:
            import httpx as _httpx
            rows = []
            for league_key, fit in _dc_fits_cache.items():
                rows.append({
                    "league_key": league_key,
                    "attack": fit.get("attack", {}),
                    "defence": fit.get("defence", {}),
                    "home_adv": fit.get("home_adv", 0.0),
                    "teams": fit.get("teams", []),
                    "converged": fit.get("converged", False),
                    "n_matches": fit.get("n_matches", 0),
                    "matches_played": fit.get("matches_played", {}),
                    "reliable": fit.get("reliable", {}),
                    "fitted_at": _dc_fits_timestamp.isoformat() if _dc_fits_timestamp else datetime.now(timezone.utc).isoformat(),
                })
            if rows:
                async with _httpx.AsyncClient(timeout=15.0) as client:
                    r = await client.post(
                        f"{SUPABASE_URL}/rest/v1/dc_fits?on_conflict=league_key",
                        headers={**_supabase_headers(), "Prefer": "resolution=merge-duplicates"},
                        json=rows,
                    )
                    r.raise_for_status()
            logger.info(f"Saved Dixon-Coles fits for {list(_dc_fits_cache.keys())} to Supabase")
            return
        except Exception as e:
            logger.error(f"Supabase save failed, falling back to disk: {e}")

    try:
        payload = {
            "fits": _dc_fits_cache,
            "timestamp": _dc_fits_timestamp.isoformat() if _dc_fits_timestamp else None,
        }
        DC_FIT_CACHE_PATH.write_text(json.dumps(payload))
        logger.info(f"Saved Dixon-Coles fits to {DC_FIT_CACHE_PATH}")
    except Exception as e:
        # Non-fatal — worst case we just re-fit next time /api/history/fit is called.
        logger.error(f"Failed to persist Dixon-Coles fits to disk: {e}")


async def _load_dc_fits():
    """Load previously-saved fits. Prefers Supabase; falls back to disk."""
    global _dc_fits_cache, _dc_fits_timestamp

    if _supabase_configured():
        try:
            import httpx as _httpx
            async with _httpx.AsyncClient(timeout=15.0) as client:
                r = await client.get(
                    f"{SUPABASE_URL}/rest/v1/dc_fits?select=*",
                    headers=_supabase_headers(),
                )
                r.raise_for_status()
                rows = r.json()
                if rows:
                    _dc_fits_cache = {
                        row["league_key"]: {
                            "attack": row["attack"],
                            "defence": row["defence"],
                            "home_adv": row["home_adv"],
                            "teams": row["teams"],
                            "converged": row["converged"],
                            "n_matches": row.get("n_matches", 0),
                            "matches_played": row.get("matches_played", {}),
                            "reliable": row.get("reliable", {}),
                        }
                        for row in rows
                    }
                    latest = max((row["fitted_at"] for row in rows), default=None)
                    _dc_fits_timestamp = datetime.fromisoformat(latest.replace("Z", "+00:00")) if latest else None
                    logger.info(f"Loaded Dixon-Coles fits for {list(_dc_fits_cache.keys())} from Supabase (fitted {latest})")
                    return
        except Exception as e:
            logger.error(f"Supabase load failed, falling back to disk: {e}")

    if DC_FIT_CACHE_PATH.exists():
        try:
            payload = json.loads(DC_FIT_CACHE_PATH.read_text())
            _dc_fits_cache = payload.get("fits", {})
            ts = payload.get("timestamp")
            _dc_fits_timestamp = datetime.fromisoformat(ts) if ts else None
            logger.info(f"Loaded Dixon-Coles fits for {list(_dc_fits_cache.keys())} from disk (fitted {ts})")
        except Exception as e:
            logger.error(f"Failed to load Dixon-Coles fits from disk: {e}")


async def _save_historical_matches(league_key: str, matches: list[dict]):
    """
    Upsert raw historical match results into Supabase for review/audit —
    separate from the fitted parameters, so you (or I, via the Supabase
    connector) can query actual match-by-match history directly.
    No-op if Supabase isn't configured (history review is a Supabase-only
    feature; the disk fallback only stores the fit, not raw matches).

    Uses each match's real fixture date (from history.py's
    to_fit_format), not one derived from days_ago at save time — using
    the latter caused every re-run of /api/history/fit to insert fresh
    duplicate rows for the same fixtures, since "now - days_ago" changes
    every time "now" does.
    """
    if not _supabase_configured() or not matches:
        return
    try:
        import httpx as _httpx
        rows = [{
            "league_key": league_key,
            "home_team": m["home_team"],
            "away_team": m["away_team"],
            "home_goals": m["home_goals"],
            "away_goals": m["away_goals"],
            "match_date": m["match_date"],
        } for m in matches if "match_date" in m]
        async with _httpx.AsyncClient(timeout=30.0) as client:
            # Batch in chunks to stay well under any request-size limits.
            # merge-duplicates (not ignore) so re-fetching the same
            # fixture (e.g. a score correction) updates rather than
            # silently no-ops.
            for i in range(0, len(rows), 200):
                chunk = rows[i:i + 200]
                r = await client.post(
                    f"{SUPABASE_URL}/rest/v1/historical_matches?on_conflict=league_key,home_team,away_team,match_date",
                    headers={**_supabase_headers(), "Prefer": "resolution=merge-duplicates"},
                    json=chunk,
                )
                r.raise_for_status()
        logger.info(f"Upserted {len(rows)} historical matches for {league_key} to Supabase")
    except Exception as e:
        logger.error(f"Failed to save historical matches for {league_key} to Supabase: {e}")


async def _dedupe_historical_matches(league_key: Optional[str] = None) -> dict:
    """
    Remove duplicate historical_matches rows sharing the same
    (league_key, home_team, away_team, home_goals, away_goals) but
    different match_date — the signature left by the reinsert-
    duplication bug fixed 2026-08-19 (see history.py's match_date
    handling), and a safety net against similar bugs recurring.
    Keeps the earliest-inserted row of each duplicate group.

    Calls the dedupe_historical_matches() Postgres function (created
    via a Supabase migration) rather than attempting a raw window-
    function DELETE through PostgREST directly, which doesn't support
    that pattern. Runs automatically at the start of /api/history/fit.
    """
    if not _supabase_configured():
        return {"deleted": 0, "skipped": "supabase not configured"}
    try:
        import httpx as _httpx
        async with _httpx.AsyncClient(timeout=30.0) as client:
            r = await client.post(
                f"{SUPABASE_URL}/rest/v1/rpc/dedupe_historical_matches",
                headers=_supabase_headers(),
                json={"p_league_key": league_key},
            )
            r.raise_for_status()
            deleted = r.json()
            if deleted:
                logger.info(f"Deduped {deleted} duplicate historical_matches rows (league={league_key or 'all'})")
            return {"deleted": deleted}
    except Exception as e:
        logger.error(f"Dedupe failed (non-fatal, fit continues): {e}")
        return {"deleted": 0, "error": str(e)}


@app.on_event("startup")
async def _startup_load_fits():
    await _load_dc_fits()

# ── Helpers ───────────────────────────────────────────────────────────────────
def _id_for(league: str, home: str, away: str) -> str:
    return f"{league}:{home.lower().replace(' ','')}:{away.lower().replace(' ','')}"

def _parse_date(iso: Optional[str]) -> str:
    if not iso:
        return "—"
    try:
        dt = datetime.fromisoformat(iso.replace("Z", "+00:00"))
        return dt.strftime("%a %d %b")
    except Exception:
        return iso[:10]

# ── Routes ────────────────────────────────────────────────────────────────────
@app.get("/api/health")
async def health():
    return {
        "status": "ok",
        "ai_configured": bool(ANTHROPIC_API_KEY),
        "odds_configured": bool(ODDS_API_KEY),
        "history_configured": bool(FOOTBALL_DATA_ORG_KEY),
        "odds_updated": _odds_timestamp.isoformat() if _odds_timestamp else None,
    }

@app.get("/api/fixtures", response_model=list[Match])
async def get_fixtures(
    leagues: str = Query(default=",".join(LEAGUES.keys())),
):
    """
    Fetch fixtures from the odds API for all requested leagues in parallel.
    Falls back to empty list per league on error.
    """
    global _odds_timestamp

    league_keys = [k.strip() for k in leagues.split(",") if k.strip() in LEAGUES]
    if not league_keys:
        raise HTTPException(400, "No valid leagues specified")

    if not ODDS_API_KEY:
        raise HTTPException(503, "ODDS_API_KEY not configured on server")

    async def fetch_one(lk: str):
        meta = LEAGUES[lk]
        try:
            games = await fetch_league_fixtures(meta["sport"], ODDS_API_KEY)
            _fixtures_cache[lk] = {
                "games": games,
                "fetched_at": datetime.now(timezone.utc),
            }
            return lk, games
        except Exception as e:
            logger.error(f"Failed to fetch {lk}: {e}")
            if lk in _fixtures_cache:
                return lk, _fixtures_cache[lk]["games"]
            return lk, []

    results = await asyncio.gather(*[fetch_one(lk) for lk in league_keys])

    matches: list[Match] = []
    for lk, games in results:
        meta = LEAGUES[lk]
        for g in games:
            match_id = _id_for(lk, g["home_team"], g["away_team"])
            matches.append(Match(
                id=match_id,
                home=g["home_team"],
                away=g["away_team"],
                league=lk,
                league_label=meta["label"],
                date=_parse_date(g.get("commence_time")),
                commence_time=g.get("commence_time"),
            ))

    _odds_timestamp = datetime.now(timezone.utc)
    return matches

async def _run_history_fit(league_keys: list[str]) -> dict:
    """
    Shared implementation behind both /api/history/fit (manual, POST)
    and /api/cron/history-fit (scheduled, GET — see vercel.json crons).
    Vercel's native cron scheduler only issues GET requests, so the
    POST endpoint couldn't be triggered by it directly; this helper
    lets both routes share one implementation instead of duplicating it.
    """
    global _dc_fits_timestamp

    if not FOOTBALL_DATA_ORG_KEY:
        raise HTTPException(503, "FOOTBALL_DATA_ORG_KEY not configured on server")
    if not league_keys:
        raise HTTPException(400, "No valid leagues specified")

    # Clean up any duplicate rows from a prior run before doing anything
    # else — cheap, and means a re-fit is always safe to call even if a
    # previous run left drift behind (see _dedupe_historical_matches).
    dedupe_results = {}
    for lk in league_keys:
        dedupe_results[lk] = await _dedupe_historical_matches(lk)

    league_map = {k: LEAGUE_TO_FD_CODE[k] for k in league_keys}
    try:
        history = await fetch_all_leagues(FOOTBALL_DATA_ORG_KEY, league_map=league_map)
    except Exception as e:
        raise HTTPException(502, f"football-data.org fetch failed: {e}")

    fitted = {}
    for lk, matches in history.items():
        if len(matches) < 30:
            logger.warning(f"Skipping fit for {lk}: only {len(matches)} historical matches (need 30+)")
            continue
        try:
            fit = fit_dixon_coles(matches)
            fit["n_matches"] = len(matches)
            _dc_fits_cache[lk] = fit
            fitted[lk] = {
                "n_matches": len(matches),
                "n_teams": len(fit["teams"]),
                "home_adv": fit["home_adv"],
                "converged": fit["converged"],
                "unreliable_teams": [t for t, ok in fit.get("reliable", {}).items() if not ok],
                "deduped_before_fetch": dedupe_results.get(lk, {}).get("deleted", 0),
            }
            await _save_historical_matches(lk, matches)
        except Exception as e:
            logger.error(f"Fit failed for {lk}: {e}")

    _dc_fits_timestamp = datetime.now(timezone.utc)
    await _save_dc_fits()
    return {"fitted": fitted, "timestamp": _dc_fits_timestamp.isoformat()}


@app.post("/api/history/fit")
async def fit_history(leagues: str = Query(default=",".join(LEAGUE_TO_FD_CODE.keys()))):
    """
    Fetch historical results (football-data.org) and fit Dixon-Coles
    team attack/defence + home-advantage parameters for each league.
    Cached in memory; call again to refresh (e.g. weekly, as results
    come in). Takes ~1 min for 5 leagues due to free-tier rate limits.

    For manual/on-demand refreshes. See /api/cron/history-fit for the
    scheduled equivalent Vercel Cron calls automatically.
    """
    league_keys = [k.strip() for k in leagues.split(",") if k.strip() in LEAGUE_TO_FD_CODE]
    return await _run_history_fit(league_keys)


@app.get("/api/cron/history-fit")
async def cron_history_fit(request: Request):
    """
    Scheduled equivalent of POST /api/history/fit, triggered weekly by
    Vercel Cron (see the "crons" entry in vercel.json). Vercel's cron
    scheduler only sends GET requests, hence this separate route rather
    than reusing the POST endpoint directly.

    Vercel automatically attaches "Authorization: Bearer {CRON_SECRET}"
    to cron-triggered requests when a CRON_SECRET env var is set on the
    project — this checks that header so the endpoint can't be
    triggered by anyone who simply finds the URL. If CRON_SECRET isn't
    configured, the check is skipped (useful for local testing) but you
    should set one before relying on this in production.
    """
    cron_secret = os.getenv("CRON_SECRET", "")
    if cron_secret:
        auth_header = request.headers.get("authorization", "")
        if auth_header != f"Bearer {cron_secret}":
            raise HTTPException(401, "Unauthorized")

    all_leagues = list(LEAGUE_TO_FD_CODE.keys())
    logger.info(f"Scheduled history fit triggered for {all_leagues}")
    return await _run_history_fit(all_leagues)


@app.get("/api/history/status")
async def history_status():
    """Show which leagues currently have a fitted Dixon-Coles model."""
    age_hours = None
    if _dc_fits_timestamp:
        age_hours = round((datetime.now(timezone.utc) - _dc_fits_timestamp).total_seconds() / 3600, 1)
    return {
        "fitted_leagues": list(_dc_fits_cache.keys()),
        "fitted_at": _dc_fits_timestamp.isoformat() if _dc_fits_timestamp else None,
        "age_hours": age_hours,
        "stale": age_hours is not None and age_hours > 24 * 7,  # nudge a refresh after a week
        "fd_org_configured": bool(FOOTBALL_DATA_ORG_KEY),
        "storage_backend": "supabase" if _supabase_configured() else "disk",
    }


@app.get("/api/markets/{match_id}", response_model=MatchMarkets)
async def get_markets(
    match_id: str,
    league: str = Query(...),
    home: str = Query(...),
    away: str = Query(...),
):
    """
    Return all markets for a match, merging live odds + Poisson model.
    """
    if league not in LEAGUES:
        raise HTTPException(400, f"Unknown league: {league}")

    # Find raw game data in cache
    cached = _fixtures_cache.get(league, {})
    games = cached.get("games", [])
    raw_game = next(
        (g for g in games
         if _match_team(g["home_team"], home) and _match_team(g["away_team"], away)),
        None,
    )

    live_outcomes = _extract_all_outcomes(raw_game) if raw_game else {}

    from odds import build_markets
    from models import Match as MatchModel
    match = MatchModel(
        id=match_id, home=home, away=away,
        league=league, league_label=LEAGUES[league]["label"],
        date="",
    )
    markets, model_source = build_markets(match, live_outcomes, dc_fit=_dc_fits_cache.get(league))

    return MatchMarkets(match_id=match_id, markets=markets, model_source=model_source)

@app.get("/api/export")
async def export_games(
    leagues: str = Query(default=",".join(LEAGUES.keys())),
):
    """
    Bundle fixtures + markets for the requested leagues into one JSON
    payload, for offline/manual analysis (e.g. pasting into a chat) instead
    of calling the AI analysis endpoints.
    """
    league_keys = [k.strip() for k in leagues.split(",") if k.strip() in LEAGUES]
    if not league_keys:
        raise HTTPException(400, "No valid leagues specified")

    export: dict = {
        "exported_at": datetime.now(timezone.utc).isoformat(),
        "leagues": [],
    }

    for lk in league_keys:
        meta = LEAGUES[lk]
        cached = _fixtures_cache.get(lk, {})
        games = cached.get("games", [])

        if not games:
            if not ODDS_API_KEY:
                raise HTTPException(503, "ODDS_API_KEY not configured on server")
            try:
                games = await fetch_league_fixtures(meta["sport"], ODDS_API_KEY)
                _fixtures_cache[lk] = {"games": games, "fetched_at": datetime.now(timezone.utc)}
                cached = _fixtures_cache[lk]
            except Exception as e:
                logger.error(f"Failed to fetch {lk} for export: {e}")
                games = []

        league_entry: dict = {
            "league_key": lk,
            "league_label": meta["label"],
            "fetched_at": cached.get("fetched_at").isoformat() if cached.get("fetched_at") else None,
            "dc_fit": _dc_fits_cache.get(lk),
            "dc_fitted_at": _dc_fits_timestamp.isoformat() if _dc_fits_timestamp else None,
            "games": [],
        }

        for g in games:
            match_id = _id_for(lk, g["home_team"], g["away_team"])
            match = Match(
                id=match_id,
                home=g["home_team"],
                away=g["away_team"],
                league=lk,
                league_label=meta["label"],
                date=_parse_date(g.get("commence_time")),
                commence_time=g.get("commence_time"),
            )
            live_outcomes = _extract_all_outcomes(g)
            markets, model_source = build_markets(match, live_outcomes, dc_fit=_dc_fits_cache.get(lk))

            league_entry["games"].append({
                "id": match_id,
                "home": g["home_team"],
                "away": g["away_team"],
                "commence_time": g.get("commence_time"),
                "model_source": model_source,
                "markets": [m.dict() if hasattr(m, "dict") else m for m in markets],
            })

        export["leagues"].append(league_entry)

    return export

@app.post("/api/odds/refresh")
async def refresh_odds(leagues: str = Query(default=",".join(LEAGUES.keys()))):
    """Re-fetch odds for specified leagues in parallel."""
    global _odds_timestamp

    league_keys = [k.strip() for k in leagues.split(",") if k.strip() in LEAGUES]

    async def refresh_one(lk: str):
        meta = LEAGUES[lk]
        try:
            games = await fetch_league_fixtures(meta["sport"], ODDS_API_KEY)
            _fixtures_cache[lk] = {"games": games, "fetched_at": datetime.now(timezone.utc)}
        except Exception as e:
            logger.error(f"Refresh failed for {lk}: {e}")

    await asyncio.gather(*[refresh_one(lk) for lk in league_keys])
    _odds_timestamp = datetime.now(timezone.utc)
    return {"refreshed": _odds_timestamp.isoformat(), "leagues": league_keys}

@app.post("/api/analyze/match")
async def analyze_match(req: AnalyzeRequest):
    """
    AI confidence rating for a specific market + selection.
    Anthropic key stays server-side only.
    """
    if not ai_client:
        raise HTTPException(503, "AI not configured — set ANTHROPIC_API_KEY on server")

    prompt = f"""Football betting analyst. Evaluate this exact selection.

Match: {req.home} vs {req.away} ({req.league})
Market: {req.market}
Selection: {req.selection}
Odds: {req.odds} ({'live bookmaker' if req.is_live else 'model estimate'})
Bookmaker implied probability: {req.implied_prob * 100:.1f}%
Poisson model probability: {req.model_prob * 100:.1f}% (Poisson model, not calibrated)

Rate your confidence in this specific selection landing. Consider:
- The selection, not just the match result
- Whether the odds represent value (model vs implied)
- The inherent uncertainty in football outcomes

Respond ONLY with JSON, no markdown, no extra text:
{{"rating": <int>, "level": "hi"|"md"|"lo", "reason": "<string>"}}

level: hi>=70, md=50-69, lo<50"""

    try:
        msg = ai_client.messages.create(
            model="claude-sonnet-4-6",
            max_tokens=120,
            messages=[{"role": "user", "content": prompt}],
        )
        import json
        text = msg.content[0].text.strip()
        data = json.loads(text)
        return {
            "rating": int(data["rating"]),
            "level": str(data["level"]),
            "reason": str(data["reason"]),
        }
    except Exception as e:
        raise HTTPException(500, f"AI error: {str(e)}")

@app.post("/api/analyze/accumulator")
async def analyze_accumulator(req: AnalyzeAccuRequest):
    """
    AI analysis of the full accumulator — risk, weak legs, correlations, verdict.
    """
    if not ai_client:
        raise HTTPException(503, "AI not configured — set ANTHROPIC_API_KEY on server")

    legs_text = "\n".join([
        f"{i+1}. {l.home} vs {l.away} ({l.league}): {l.market} — {l.selection} "
        f"@ {l.odds} ({'live' if l.is_live else 'model'}), "
        f"implied {l.implied_prob*100:.1f}%, model {l.model_prob*100:.1f}%, "
        f"edge {f'+{l.edge_pct:.1f}%' if l.edge_pct and l.edge_pct > 0 else f'{l.edge_pct:.1f}%' if l.edge_pct else 'n/a'}"
        for i, l in enumerate(req.legs)
    ])

    prompt = f"""Sharp accumulator analyst. Review this {len(req.legs)}-leg accumulator.

Combined odds: {req.combined_odds:.2f}x
Stake: ₦{req.stake:,.0f}
Potential return: ₦{req.stake * req.combined_odds:,.0f}
Net profit: ₦{req.stake * req.combined_odds - req.stake:,.0f}

Legs:
{legs_text}

Provide honest analysis in 4 sentences:
1. Overall risk assessment and why
2. The weakest leg and specific reason
3. Any correlation concerns between legs
4. Final verdict — is this a reasonable accumulator?

Be direct and specific. No generic football clichés."""

    try:
        msg = ai_client.messages.create(
            model="claude-sonnet-4-6",
            max_tokens=350,
            messages=[{"role": "user", "content": prompt}],
        )
        return {"analysis": msg.content[0].text.strip()}
    except Exception as e:
        raise HTTPException(500, f"AI error: {str(e)}")

@app.post("/api/kelly")
async def kelly_criterion(req: KellyRequest):
    """
    Fractional Kelly criterion stake sizing.
    """
    b = req.odds - 1  # net odds (profit per unit staked)
    p = req.model_prob
    q = 1 - p
    kelly_full = (b * p - q) / b
    kelly_frac = kelly_full * req.fraction
    kelly_frac = max(0.0, min(0.25, kelly_frac))  # cap at 25% bankroll
    suggested_stake = round(kelly_frac * req.bankroll, 2)
    return {
        "full_kelly_pct": round(kelly_full * 100, 2),
        "fractional_kelly_pct": round(kelly_frac * 100, 2),
        "suggested_stake": suggested_stake,
        "fraction_used": req.fraction,
        "edge_pct": round((p - 1/req.odds) * 100, 2),
    }