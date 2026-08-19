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

from fastapi import FastAPI, HTTPException, Query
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
# Two backends, auto-selected by what's configured:
#
# 1. Vercel KV / Upstash Redis (preferred for serverless deploys — this is
#    what actually survives on Vercel, since function instances are
#    stateless and disk writes don't persist across invocations). Attach
#    a KV store to the Vercel project and it auto-injects KV_REST_API_URL
#    + KV_REST_API_TOKEN — no extra setup needed beyond that.
# 2. Local JSON file — fallback for Fly.io / any always-on VM, or local
#    dev without a KV store attached.
KV_REST_API_URL = os.getenv("KV_REST_API_URL", "")
KV_REST_API_TOKEN = os.getenv("KV_REST_API_TOKEN", "")
KV_KEY = "dc_fits_cache"

DC_FIT_CACHE_PATH = Path(os.getenv("DC_FIT_CACHE_PATH", str(Path(__file__).parent / "dc_fits_cache.json")))


async def _save_dc_fits(client: Optional["httpx.AsyncClient"] = None):
    """Persist the current fit cache. Prefers KV; falls back to disk."""
    payload = {
        "fits": _dc_fits_cache,
        "timestamp": _dc_fits_timestamp.isoformat() if _dc_fits_timestamp else None,
    }
    body = json.dumps(payload)

    if KV_REST_API_URL and KV_REST_API_TOKEN:
        try:
            import httpx as _httpx
            owns_client = client is None
            client = client or _httpx.AsyncClient(timeout=10.0)
            try:
                # Upstash REST API: POST /set/{key} with the value as the raw body
                r = await client.post(
                    f"{KV_REST_API_URL}/set/{KV_KEY}",
                    headers={"Authorization": f"Bearer {KV_REST_API_TOKEN}"},
                    content=body,
                )
                r.raise_for_status()
                logger.info("Saved Dixon-Coles fits to KV")
                return
            finally:
                if owns_client:
                    await client.aclose()
        except Exception as e:
            logger.error(f"KV save failed, falling back to disk: {e}")

    try:
        DC_FIT_CACHE_PATH.write_text(body)
        logger.info(f"Saved Dixon-Coles fits to {DC_FIT_CACHE_PATH}")
    except Exception as e:
        # Non-fatal — worst case we just re-fit next time /api/history/fit is called.
        logger.error(f"Failed to persist Dixon-Coles fits to disk: {e}")


async def _load_dc_fits():
    """Load a previously-saved fit cache. Prefers KV; falls back to disk."""
    global _dc_fits_cache, _dc_fits_timestamp

    if KV_REST_API_URL and KV_REST_API_TOKEN:
        try:
            import httpx as _httpx
            async with _httpx.AsyncClient(timeout=10.0) as client:
                r = await client.get(
                    f"{KV_REST_API_URL}/get/{KV_KEY}",
                    headers={"Authorization": f"Bearer {KV_REST_API_TOKEN}"},
                )
                r.raise_for_status()
                result = r.json().get("result")
                if result:
                    payload = json.loads(result)
                    _dc_fits_cache = payload.get("fits", {})
                    ts = payload.get("timestamp")
                    _dc_fits_timestamp = datetime.fromisoformat(ts) if ts else None
                    logger.info(f"Loaded Dixon-Coles fits for {list(_dc_fits_cache.keys())} from KV (fitted {ts})")
                    return
        except Exception as e:
            logger.error(f"KV load failed, falling back to disk: {e}")

    if DC_FIT_CACHE_PATH.exists():
        try:
            payload = json.loads(DC_FIT_CACHE_PATH.read_text())
            _dc_fits_cache = payload.get("fits", {})
            ts = payload.get("timestamp")
            _dc_fits_timestamp = datetime.fromisoformat(ts) if ts else None
            logger.info(f"Loaded Dixon-Coles fits for {list(_dc_fits_cache.keys())} from disk (fitted {ts})")
        except Exception as e:
            logger.error(f"Failed to load Dixon-Coles fits from disk: {e}")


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

@app.post("/api/history/fit")
async def fit_history(leagues: str = Query(default=",".join(LEAGUE_TO_FD_CODE.keys()))):
    """
    Fetch historical results (football-data.org) and fit Dixon-Coles
    team attack/defence + home-advantage parameters for each league.
    Cached in memory; call again to refresh (e.g. weekly, as results
    come in). Takes ~1 min for 5 leagues due to free-tier rate limits.
    """
    global _dc_fits_timestamp

    if not FOOTBALL_DATA_ORG_KEY:
        raise HTTPException(503, "FOOTBALL_DATA_ORG_KEY not configured on server")

    league_keys = [k.strip() for k in leagues.split(",") if k.strip() in LEAGUE_TO_FD_CODE]
    if not league_keys:
        raise HTTPException(400, "No valid leagues specified")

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
            _dc_fits_cache[lk] = fit_dixon_coles(matches)
            fitted[lk] = {
                "n_matches": len(matches),
                "n_teams": len(_dc_fits_cache[lk]["teams"]),
                "home_adv": _dc_fits_cache[lk]["home_adv"],
                "converged": _dc_fits_cache[lk]["converged"],
            }
        except Exception as e:
            logger.error(f"Fit failed for {lk}: {e}")

    _dc_fits_timestamp = datetime.now(timezone.utc)
    await _save_dc_fits()
    return {"fitted": fitted, "timestamp": _dc_fits_timestamp.isoformat()}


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
        "storage_backend": "kv" if (KV_REST_API_URL and KV_REST_API_TOKEN) else "disk",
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
    markets = build_markets(match, live_outcomes, dc_fit=_dc_fits_cache.get(league))

    return MatchMarkets(match_id=match_id, markets=markets)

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
