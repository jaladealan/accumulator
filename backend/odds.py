"""
Odds fetching, normalization, and market construction.
Combines live bookmaker odds with Poisson model probabilities.
"""
import httpx
import re
import logging
from typing import Optional
from models import Match, Market, Outcome, MatchMarkets
from poisson import PoissonModel, lambdas_from_strength, lambdas_from_h2h_odds, lambdas_from_fit, fair_odds, edge_pct

logger = logging.getLogger(__name__)

LEAGUES = {
    "EPL": {"label": "Premier League", "sport": "soccer_epl"},
    "LaLiga": {"label": "La Liga", "sport": "soccer_spain_la_liga"},
    "Bundesliga": {"label": "Bundesliga", "sport": "soccer_germany_bundesliga"},
    "SerieA": {"label": "Serie A", "sport": "soccer_italy_serie_a"},
    "Ligue1": {"label": "Ligue 1", "sport": "soccer_france_ligue_one"},
    "UCL": {"label": "Champions League", "sport": "soccer_uefa_champs_league"},
}

ODDS_API_BASE = "https://api.the-odds-api.com/v4"
REGIONS = "uk,eu"

# FIX: btts is NOT valid on the bulk /odds endpoint. Use h2h + totals + spreads.
# BTTS will still display via the Poisson model fallback.
MARKETS = "h2h,totals,spreads"


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", s.lower())


def _match_team(api_name: str, local_name: str) -> bool:
    a, b = _norm(api_name), _norm(local_name)
    if a == b:
        return True
    if a in b or b in a:
        return True
    aw = re.split(r"[^a-z]", a)[0]
    bw = re.split(r"[^a-z]", b)[0]
    return len(aw) > 3 and aw == bw


async def fetch_league_fixtures(sport_key: str, api_key: str) -> list[dict]:
    url = f"{ODDS_API_BASE}/sports/{sport_key}/odds/"
    params = {
        "apiKey": api_key,
        "regions": REGIONS,
        "markets": MARKETS,
        "oddsFormat": "decimal",
    }
    async with httpx.AsyncClient(timeout=15.0) as client:
        r = await client.get(url, params=params)

        # ADDED: Log non-200s so Vercel logs show the real error
        if r.status_code != 200:
            logger.error(
                f"Odds API error for {sport_key}: {r.status_code} — {r.text[:300]}"
            )

        if r.status_code == 401:
            raise ValueError("Invalid odds API key")
        if r.status_code == 422:
            raise ValueError(f"Odds API 422 — likely invalid market or quota exceeded: {r.text[:200]}")
        if r.status_code == 429:
            raise ValueError("Odds API rate limited")
        r.raise_for_status()
        return r.json()


def _best_price(outcomes: list[dict], label_norm: str) -> Optional[tuple[float, str]]:
    """Find best (highest) price for a label across all entries."""
    # FIX: Normalize the lookup key too so spaces/dots/signs don't break matching
    target = _norm(label_norm)
    best_price = 0.0
    best_bk = ""
    for o in outcomes:
        if _norm(o.get("label", "")) == target and o["price"] > best_price:
            best_price = o["price"]
            best_bk = o.get("bookmaker", "")
    return (best_price, best_bk) if best_price > 0 else None


def _extract_all_outcomes(game: dict) -> dict[str, list[dict]]:
    """
    Returns { market_key: [ {label, price, bookmaker} ] }
    Flattened across all bookmakers so we can find best price.
    """
    result: dict[str, list] = {}
    home, away = game["home_team"], game["away_team"]

    for bk in game.get("bookmakers", []):
        bk_name = bk.get("title", "")
        for mkt in bk.get("markets", []):
            key = mkt["key"]
            if key not in result:
                result[key] = []
            for out in mkt.get("outcomes", []):
                name = out["name"]
                price = out["price"]
                point = out.get("point")

                # Normalise label
                if key == "h2h":
                    if _match_team(name, home):
                        label = "Home win"
                    elif _match_team(name, away):
                        label = "Away win"
                    else:
                        label = "Draw"
                elif key == "totals":
                    direction = "Over" if name == "Over" else "Under"
                    label = f"{direction} {point}"
                elif key == "btts":
                    label = "BTTS yes" if name.lower() in ("yes", "btts yes") else "BTTS no"
                elif key == "spreads":
                    if _match_team(name, home):
                        label = f"Home {'+' if point >= 0 else ''}{point}"
                    else:
                        label = f"Away {'+' if point >= 0 else ''}{point}"
                else:
                    label = name

                result[key].append({"label": label, "price": price, "bookmaker": bk_name})
    return result


def build_markets(
    match: Match,
    live_outcomes: dict[str, list[dict]],
    home_str: float = 60,
    away_str: float = 60,
    dc_fit: Optional[dict] = None,
) -> tuple[list[Market], str]:
    """
    Build full market list, merging live odds + Poisson model.
    Live odds take priority for display; the Poisson model provides the
    "true" probability used for edge %.

    Priority for expected-goals source (best to worst):
      1. dc_fit — a fit_dixon_coles() result for this league, if the
         caller has one cached (see /api/history/fit). This is the only
         source that's NOT derived from the same odds it's compared
         against, so it's the only one that can show genuine value
         rather than the model just agreeing with the market.
      2. live h2h odds, backed out via lambdas_from_h2h_odds (old
         behaviour — circular, kept as a fallback).
      3. crude team-strength heuristic (lambdas_from_strength).

    Returns (markets, model_source) — model_source tells the caller
    (and ultimately the frontend, via MatchMarkets.model_source) which
    of the three actually backed the probabilities in this response, so
    it's never silently ambiguous whether a given match's numbers came
    from real historical form or a fallback.
    """
    h2h = live_outcomes.get("h2h", [])
    home_live = _best_price(h2h, "homewin")
    draw_live = _best_price(h2h, "draw")
    away_live = _best_price(h2h, "awaywin")

    if dc_fit is not None:
        home_lam, away_lam = lambdas_from_fit(dc_fit, match.home, match.away)
        model_source = "historical_fit"
    elif home_live and draw_live and away_live:
        home_lam, away_lam = lambdas_from_h2h_odds(
            home_live[0], draw_live[0], away_live[0], match.league
        )
        model_source = "odds_derived"
    else:
        home_lam, away_lam = lambdas_from_strength(home_str, away_str, match.league)
        model_source = "heuristic"

    pm = PoissonModel(home_lam, away_lam)

    def make_outcome(
        label: str,
        model_p: float,
        live_key: str,
        live_label_norm: str,
        correlated: bool = False,
        corr_note: Optional[str] = None,
    ) -> Outcome:
        model_o = fair_odds(model_p)
        live = _best_price(live_outcomes.get(live_key, []), live_label_norm)
        if live:
            odds = round(live[0], 2)
            bookmaker = live[1]
            is_live = True
        else:
            odds = model_o
            bookmaker = None
            is_live = False
        implied = round(1 / odds, 4) if odds > 0 else 0
        ep = edge_pct(model_p, odds) if odds > 0 else None
        return Outcome(
            label=label,
            odds=odds,
            bookmaker=bookmaker,
            is_live=is_live,
            model_odds=model_o,
            model_prob=round(model_p, 4),
            implied_prob=implied,
            edge_pct=ep,
            correlated=correlated,
            corr_note=corr_note,
        )

    markets: list[Market] = []

    # ── Result ────────────────────────────────────────────────────────────────
    markets.append(Market(key="result", label="Result", outcomes=[
        make_outcome("Home win", pm.p_home, "h2h", "homewin"),
        make_outcome("Draw", pm.p_draw, "h2h", "draw"),
        make_outcome("Away win", pm.p_away, "h2h", "awaywin"),
    ]))

    # ── BTTS (model-only on bulk endpoint, but keep the market) ────────────────
    markets.append(Market(key="btts", label="BTTS", outcomes=[
        make_outcome("BTTS yes", pm.p_btts_yes, "btts", "bttsyes"),
        make_outcome("BTTS no", pm.p_btts_no, "btts", "bttsno"),
    ]))

    # ── Goals ─────────────────────────────────────────────────────────────────
    goal_lines = [1.5, 2.5, 3.5, 4.5]
    goals_outcomes = []
    for line in goal_lines:
        label_norm_over = f"over{line}"
        label_norm_under = f"under{line}"
        goals_outcomes.append(make_outcome(f"Over {line}", pm.p_over(line), "totals", label_norm_over))
        goals_outcomes.append(make_outcome(f"Under {line}", pm.p_under(line), "totals", label_norm_under))
    markets.append(Market(key="goals", label="Goals", outcomes=goals_outcomes))

    # ── Handicap ──────────────────────────────────────────────────────────────
    hc_outcomes = []
    for line in [-1, -2]:
        hc_outcomes.append(make_outcome(
            f"Home {line}", pm.p_home_handicap(line), "spreads", f"home{'+' if line>=0 else ''}{line}"
        ))
        hc_outcomes.append(make_outcome(
            f"Away {line}", pm.p_away_handicap(line), "spreads", f"away{'+' if line>=0 else ''}{line}"
        ))
    markets.append(Market(key="handicap", label="Handicap", outcomes=hc_outcomes))

    # ── Corners / Offsides (model only — not in odds API free tier) ───────────
    avg_corners = 10.5
    avg_offsides = 3.2
    from scipy.stats import poisson as sp_poisson
    def p_over_line(lam, line):
        return 1 - sp_poisson.cdf(int(line), lam)

    markets.append(Market(key="corners", label="Corners", outcomes=[
        Outcome(label="Over 10", odds=fair_odds(p_over_line(avg_corners, 10)), model_odds=fair_odds(p_over_line(avg_corners, 10)), model_prob=round(p_over_line(avg_corners, 10), 4), implied_prob=round(1/fair_odds(p_over_line(avg_corners, 10)), 4), is_live=False),
        Outcome(label="Under 10", odds=fair_odds(1-p_over_line(avg_corners, 10)), model_odds=fair_odds(1-p_over_line(avg_corners, 10)), model_prob=round(1-p_over_line(avg_corners, 10), 4), implied_prob=round(1/fair_odds(1-p_over_line(avg_corners, 10)), 4), is_live=False),
        Outcome(label="Over 11", odds=fair_odds(p_over_line(avg_corners, 11)), model_odds=fair_odds(p_over_line(avg_corners, 11)), model_prob=round(p_over_line(avg_corners, 11), 4), implied_prob=round(1/fair_odds(p_over_line(avg_corners, 11)), 4), is_live=False),
        Outcome(label="Under 11", odds=fair_odds(1-p_over_line(avg_corners, 11)), model_odds=fair_odds(1-p_over_line(avg_corners, 11)), model_prob=round(1-p_over_line(avg_corners, 11), 4), implied_prob=round(1/fair_odds(1-p_over_line(avg_corners, 11)), 4), is_live=False),
    ]))
    markets.append(Market(key="offsides", label="Offsides", outcomes=[
        Outcome(label="Over 3", odds=fair_odds(p_over_line(avg_offsides, 3)), model_odds=fair_odds(p_over_line(avg_offsides, 3)), model_prob=round(p_over_line(avg_offsides, 3), 4), implied_prob=round(1/fair_odds(p_over_line(avg_offsides, 3)), 4), is_live=False),
        Outcome(label="Under 3", odds=fair_odds(1-p_over_line(avg_offsides, 3)), model_odds=fair_odds(1-p_over_line(avg_offsides, 3)), model_prob=round(1-p_over_line(avg_offsides, 3), 4), implied_prob=round(1/fair_odds(1-p_over_line(avg_offsides, 3)), 4), is_live=False),
    ]))

    # ── Combos (correlated — use joint Poisson) ───────────────────────────────
    markets.append(Market(key="combos", label="Combos", outcomes=[
        make_outcome("Home or draw", pm.p_home + pm.p_draw, "h2h", "homewin", correlated=True, corr_note="Double chance — negatively correlated with away win"),
        make_outcome("Away or draw", pm.p_away + pm.p_draw, "h2h", "awaywin", correlated=True, corr_note="Double chance — negatively correlated with home win"),
        Outcome(label="Home + O2.5", odds=fair_odds(pm.p_home_and_over(2.5)), model_odds=fair_odds(pm.p_home_and_over(2.5)), model_prob=round(pm.p_home_and_over(2.5), 4), implied_prob=round(pm.p_home_and_over(2.5), 4), is_live=False, correlated=True, corr_note="Mild positive correlation — home wins tend to have more goals"),
        Outcome(label="Away + O2.5", odds=fair_odds(pm.p_away_and_over(2.5)), model_odds=fair_odds(pm.p_away_and_over(2.5)), model_prob=round(pm.p_away_and_over(2.5), 4), implied_prob=round(pm.p_away_and_over(2.5), 4), is_live=False, correlated=True, corr_note="Mild positive correlation"),
        Outcome(label="Home + BTTS", odds=fair_odds(pm.p_home_and_btts()), model_odds=fair_odds(pm.p_home_and_btts()), model_prob=round(pm.p_home_and_btts(), 4), implied_prob=round(pm.p_home_and_btts(), 4), is_live=False, correlated=True, corr_note="Mild positive correlation"),
        Outcome(label="Away + BTTS", odds=fair_odds(pm.p_away_and_btts()), model_odds=fair_odds(pm.p_away_and_btts()), model_prob=round(pm.p_away_and_btts(), 4), implied_prob=round(pm.p_away_and_btts(), 4), is_live=False, correlated=True, corr_note="Mild positive correlation"),
        Outcome(label="Draw + U2.5", odds=fair_odds(pm.p_draw_and_under(2.5)), model_odds=fair_odds(pm.p_draw_and_under(2.5)), model_prob=round(pm.p_draw_and_under(2.5), 4), implied_prob=round(pm.p_draw_and_under(2.5), 4), is_live=False, correlated=True, corr_note="Strong positive correlation — draws are low-scoring games"),
    ]))

    return markets, model_source