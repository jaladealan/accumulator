"""
Dixon-Coles inspired Poisson goal model.

Without historical match data we can't fit team attack/defence parameters
properly, so we use league-average attack rates and team-strength proxies
derived from bookmaker h2h odds (when available) or heuristic defaults.

All probabilities returned are clearly labelled as model estimates.
"""
import math
from scipy.stats import poisson
from scipy.optimize import brentq
import numpy as np
from typing import Optional


# League average goals per team per game (approximate, 2023/24 season)
LEAGUE_AVG_GOALS = {
    "EPL":        {"home": 1.53, "away": 1.21},
    "LaLiga":     {"home": 1.57, "away": 1.12},
    "Bundesliga": {"home": 1.71, "away": 1.30},
    "SerieA":     {"home": 1.45, "away": 1.10},
    "Ligue1":     {"home": 1.52, "away": 1.15},
    "UCL":        {"home": 1.60, "away": 1.25},
    "default":    {"home": 1.52, "away": 1.18},
}

MAX_GOALS = 10   # truncate Poisson sum at 10 goals per team


def _poisson_pmf(lam: float, k: int) -> float:
    return poisson.pmf(k, lam)


def _dc_tau(i: int, j: int, home_lam: float, away_lam: float, rho: float) -> float:
    """
    Dixon-Coles low-score correction factor.
    Adjusts the independence assumption for the 0-0/1-0/0-1/1-1 cells,
    where empirically home wins are slightly under-counted and draws
    slightly over/under-counted vs. plain independent Poisson.
    rho is typically in [-0.15, 0] for football; -0.10 is a common
    default when it hasn't been fit from historical data.
    """
    if i == 0 and j == 0:
        return 1 - (home_lam * away_lam * rho)
    elif i == 0 and j == 1:
        return 1 + (home_lam * rho)
    elif i == 1 and j == 0:
        return 1 + (away_lam * rho)
    elif i == 1 and j == 1:
        return 1 - rho
    return 1.0


def score_matrix(home_lam: float, away_lam: float, rho: float = -0.10) -> np.ndarray:
    """
    Returns MAX_GOALS x MAX_GOALS matrix of P(home=i, away=j).

    Uses the Dixon-Coles correction (tau) on top of independent Poisson
    for the low-scoring cells (0-0, 1-0, 0-1, 1-1), where two teams'
    goalscoring is empirically not quite independent — mainly because
    a team already leading tends to sit back, suppressing further
    scoring more than plain Poisson predicts.

    rho=0 recovers plain independent Poisson (old behaviour).
    Without fitted historical data we use rho=-0.10, a commonly cited
    league-average value from the original Dixon-Coles (1997) paper —
    NOT fit to these specific teams, so treat it as a rough correction
    rather than a calibrated parameter.
    """
    m = np.zeros((MAX_GOALS + 1, MAX_GOALS + 1))
    for i in range(MAX_GOALS + 1):
        for j in range(MAX_GOALS + 1):
            base = _poisson_pmf(home_lam, i) * _poisson_pmf(away_lam, j)
            tau = _dc_tau(i, j, home_lam, away_lam, rho) if (i <= 1 and j <= 1) else 1.0
            m[i, j] = base * tau
    # Renormalize — tau adjustments can push the matrix slightly off summing to 1
    total = m.sum()
    if total > 0:
        m /= total
    return m


def lambdas_from_strength(
    home_str: float,
    away_str: float,
    league: str,
) -> tuple[float, float]:
    """
    Derive expected goals from strength scores (0–100).
    Strength is a relative proxy — not a calibrated parameter.
    """
    avg = LEAGUE_AVG_GOALS.get(league, LEAGUE_AVG_GOALS["default"])
    ratio = (home_str + 1) / (away_str + 1)
    # Home expected goals: higher ratio → stronger home team → more goals
    home_lam = avg["home"] * math.sqrt(ratio)
    away_lam = avg["away"] / math.sqrt(ratio)
    # Clamp to reasonable range
    home_lam = max(0.3, min(4.0, home_lam))
    away_lam = max(0.3, min(4.0, away_lam))
    return home_lam, away_lam


def lambdas_from_h2h_odds(
    home_odds: float,
    draw_odds: float,
    away_odds: float,
    league: str,
) -> tuple[float, float]:
    """
    Back out expected goals from 1X2 odds using Poisson model.
    Removes bookmaker margin first (Shin method approximation).
    """
    # Remove overround (simple normalization)
    raw = [1/home_odds, 1/draw_odds, 1/away_odds]
    total = sum(raw)
    ph, pd, pa = [x/total for x in raw]

    avg = LEAGUE_AVG_GOALS.get(league, LEAGUE_AVG_GOALS["default"])
    # Use total goals as anchor, split by implied probs
    total_goals = avg["home"] + avg["away"]
    home_lam = total_goals * ph / (ph + pa) * 1.1   # home advantage
    away_lam = total_goals * pa / (ph + pa) * 0.9
    home_lam = max(0.3, min(4.0, home_lam))
    away_lam = max(0.3, min(4.0, away_lam))
    return home_lam, away_lam


class PoissonModel:
    def __init__(self, home_lam: float, away_lam: float, rho: float = -0.10):
        self.home_lam = home_lam
        self.away_lam = away_lam
        self.rho = rho
        self._matrix = score_matrix(home_lam, away_lam, rho)

    # ── 1X2 ──────────────────────────────────────────────────────────────────
    @property
    def p_home(self) -> float:
        return float(np.sum(np.tril(self._matrix, -1)))

    @property
    def p_draw(self) -> float:
        return float(np.sum(np.diag(self._matrix)))

    @property
    def p_away(self) -> float:
        return float(np.sum(np.triu(self._matrix, 1)))

    # ── Goals ─────────────────────────────────────────────────────────────────
    def p_over(self, line: float) -> float:
        total = self.home_lam + self.away_lam
        # P(X + Y > line) where X~Poisson(home_lam), Y~Poisson(away_lam)
        # X+Y ~ Poisson(total) approximately (independent)
        k = math.floor(line)
        return 1 - poisson.cdf(k, total)

    def p_under(self, line: float) -> float:
        return 1 - self.p_over(line)

    # ── BTTS ──────────────────────────────────────────────────────────────────
    @property
    def p_btts_yes(self) -> float:
        p_home_scores = 1 - _poisson_pmf(self.home_lam, 0)
        p_away_scores = 1 - _poisson_pmf(self.away_lam, 0)
        return p_home_scores * p_away_scores

    @property
    def p_btts_no(self) -> float:
        return 1 - self.p_btts_yes

    # ── Asian handicap (approximate) ──────────────────────────────────────────
    def p_home_handicap(self, line: float) -> float:
        """P(home wins by > |line| goals) for negative line (e.g. -1)."""
        # line is negative for home favourite (e.g. -1 means home must win by 2+)
        margin = int(abs(line))
        total = 0.0
        for i in range(MAX_GOALS + 1):
            for j in range(MAX_GOALS + 1):
                if i - j > margin:
                    total += self._matrix[i, j]
        return total

    def p_away_handicap(self, line: float) -> float:
        margin = int(abs(line))
        total = 0.0
        for i in range(MAX_GOALS + 1):
            for j in range(MAX_GOALS + 1):
                if j - i > margin:
                    total += self._matrix[i, j]
        return total

    # ── Combo correlations ────────────────────────────────────────────────────
    def p_home_and_over(self, line: float) -> float:
        """Correlated — use joint probability from score matrix."""
        total = 0.0
        for i in range(MAX_GOALS + 1):
            for j in range(MAX_GOALS + 1):
                if i > j and (i + j) > line:
                    total += self._matrix[i, j]
        return total

    def p_away_and_over(self, line: float) -> float:
        total = 0.0
        for i in range(MAX_GOALS + 1):
            for j in range(MAX_GOALS + 1):
                if j > i and (i + j) > line:
                    total += self._matrix[i, j]
        return total

    def p_home_and_btts(self) -> float:
        total = 0.0
        for i in range(1, MAX_GOALS + 1):
            for j in range(1, MAX_GOALS + 1):
                if i > j:
                    total += self._matrix[i, j]
        return total

    def p_away_and_btts(self) -> float:
        total = 0.0
        for i in range(1, MAX_GOALS + 1):
            for j in range(1, MAX_GOALS + 1):
                if j > i:
                    total += self._matrix[i, j]
        return total

    def p_draw_and_under(self, line: float) -> float:
        total = 0.0
        for i in range(MAX_GOALS + 1):
            if (2 * i) <= line:
                total += self._matrix[i, i]
        return total


def fit_dixon_coles(
    matches: list[dict],
    xi: float = 0.0018,
    min_matches_played: int = 5,
) -> dict:
    """
    Fit team-specific attack/defence strengths and a global home advantage
    from historical match results, using the Dixon-Coles (1997) MLE
    approach with exponential time-decay weighting.

    matches: list of dicts, each with:
        'home_team': str, 'away_team': str,
        'home_goals': int, 'away_goals': int,
        'days_ago': int   (0 = most recent, larger = older)

    xi: time-decay rate. Weight of a match = exp(-xi * days_ago).
        xi=0.0018 gives a match from a year ago (365 days) roughly
        half the weight of today's match — a standard Dixon-Coles
        setting from the original paper, not fit to any specific
        league here.

    min_matches_played: teams with fewer than this many matches in the
        dataset are still included in the MLE fit (excluding them
        outright would bias the *other* teams' parameters, since every
        match involves two teams), but are flagged as "reliable": False
        in the output. A team with 1-2 matches has almost no signal
        constraining its own attack/defence values, and the fit can
        assign it an extreme, meaningless number (seen in practice:
        an attack rating of -12 for a team with a single match, versus
        a normal range of roughly -0.6 to +1.2). Callers (see
        lambdas_from_fit) should not trust unreliable teams' numbers.

    Returns dict: {
        'attack': {team: attack_strength},
        'defence': {team: defence_strength},
        'home_adv': float,
        'teams': [team names],
        'matches_played': {team: int},
        'reliable': {team: bool},   -- True if matches_played >= min_matches_played
    }

    Model: lambda_home = exp(attack[home] + defence[away] + home_adv)
           lambda_away = exp(attack[away] + defence[home])
    Attack/defence are centred (mean attack ~0) so they're only
    meaningful relative to each other within this fit.
    """
    from scipy.optimize import minimize
    from collections import Counter

    teams = sorted({m["home_team"] for m in matches} | {m["away_team"] for m in matches})
    n = len(teams)
    idx = {t: i for i, t in enumerate(teams)}

    matches_played = Counter()
    for m in matches:
        matches_played[m["home_team"]] += 1
        matches_played[m["away_team"]] += 1

    weights = [math.exp(-xi * m["days_ago"]) for m in matches]

    def unpack(params):
        attack = params[:n]
        defence = params[n:2 * n]
        home_adv = params[2 * n]
        return attack, defence, home_adv

    def neg_log_likelihood(params):
        attack, defence, home_adv = unpack(params)
        ll = 0.0
        for m, w in zip(matches, weights):
            i, j = idx[m["home_team"]], idx[m["away_team"]]
            lam_h = math.exp(attack[i] + defence[j] + home_adv)
            lam_a = math.exp(attack[j] + defence[i])
            lam_h = min(lam_h, 15)
            lam_a = min(lam_a, 15)
            ll += w * (poisson.logpmf(m["home_goals"], lam_h) + poisson.logpmf(m["away_goals"], lam_a))
        return -ll

    x0 = np.zeros(2 * n + 1)
    x0[2 * n] = 0.25  # initial home advantage guess

    # Constrain mean attack to 0 to avoid an unidentified degree of freedom
    constraints = [{"type": "eq", "fun": lambda p: np.sum(p[:n])}]
    res = minimize(neg_log_likelihood, x0, constraints=constraints, method="SLSQP",
                    options={"maxiter": 300, "ftol": 1e-8})

    attack, defence, home_adv = unpack(res.x)
    return {
        "attack": {t: round(float(attack[idx[t]]), 4) for t in teams},
        "defence": {t: round(float(defence[idx[t]]), 4) for t in teams},
        "home_adv": round(float(home_adv), 4),
        "teams": teams,
        "converged": bool(res.success),
        "matches_played": dict(matches_played),
        "reliable": {t: matches_played[t] >= min_matches_played for t in teams},
    }


def lambdas_from_fit(fit: dict, home_team: str, away_team: str) -> tuple[float, float]:
    """
    Use a fit_dixon_coles() result to get expected goals for a specific
    upcoming fixture. Falls back to league-average (attack=defence=0)
    for any team not seen in the historical fit (e.g. a promoted side)
    OR any team flagged unreliable (too few matches played for the fit
    to have meaningful signal on that team specifically) — using the
    fitted-but-unreliable number would silently produce a bad
    probability that looks just as confident as a well-supported one.
    """
    a = fit["attack"]
    d = fit["defence"]
    home_adv = fit["home_adv"]
    reliable = fit.get("reliable", {})

    ah = a.get(home_team, 0.0) if reliable.get(home_team, False) else 0.0
    dh = d.get(home_team, 0.0) if reliable.get(home_team, False) else 0.0
    aa = a.get(away_team, 0.0) if reliable.get(away_team, False) else 0.0
    da = d.get(away_team, 0.0) if reliable.get(away_team, False) else 0.0

    home_lam = math.exp(ah + da + home_adv)
    away_lam = math.exp(aa + dh)
    home_lam = max(0.3, min(4.0, home_lam))
    away_lam = max(0.3, min(4.0, away_lam))
    return home_lam, away_lam


def fair_odds(p: float) -> float:
    """Convert probability to fair odds (no margin)."""
    if p <= 0:
        return 99.0
    return round(1 / p, 3)


def edge_pct(model_prob: float, bookmaker_odds: float) -> float:
    """
    Edge = model probability - bookmaker implied probability.
    Positive = value bet. Expressed as percentage points.
    """
    implied = 1 / bookmaker_odds
    return round((model_prob - implied) * 100, 2)


def lambdas_from_market_consensus(
    outcome_odds: "dict[str, list[float]]",
    league: str,
) -> tuple[float, float]:
    """
    Build lambdas from a *consensus* (median/average) of several books'
    odds rather than a single book's line. This breaks the circularity
    of "derive lambda from Pinnacle, then compare to Pinnacle" — instead
    the model represents the market's collective view, and edge is then
    measured against whichever single book is currently mispriced
    relative to that consensus.

    outcome_odds: {"home": [list of odds from each book],
                   "draw": [...], "away": [...]}
    """
    def med(xs):
        xs = sorted(xs)
        n = len(xs)
        if n == 0:
            return None
        mid = n // 2
        return xs[mid] if n % 2 else (xs[mid - 1] + xs[mid]) / 2

    h, d, a = med(outcome_odds.get("home", [])), med(outcome_odds.get("draw", [])), med(outcome_odds.get("away", []))
    if not (h and d and a):
        raise ValueError("Need at least one odds entry for each of home/draw/away")
    return lambdas_from_h2h_odds(h, d, a, league)


def find_value_legs(
    matches: list[dict],
    league_map: dict,
    min_model_prob: float = 0.55,
    min_edge_pct: float = 2.0,
    rho: float = -0.10,
) -> list[dict]:
    """
    Scans a list of matches (each with 'home_team', 'away_team',
    'sport_title', 'bookmakers') and returns legs where:
      1. Lambdas are derived from the CONSENSUS of all books (not one
         sharp book), avoiding circularity, and
      2. The model probability beats min_model_prob (safety filter), and
      3. At least one book's price offers >= min_edge_pct edge over the
         model's fair probability (genuine value filter, not just
         "model agrees with the favorite").

    Returns list of dicts: match, pick, model_prob, best_price, book, edge_pct
    """
    results = []
    for m in matches:
        home, away = m["home_team"], m["away_team"]
        league = league_map.get(m["sport_title"], "default")

        outcome_odds = {"home": [], "draw": [], "away": []}
        best = {}  # outcome name -> (best_price, book)
        for bk in m.get("bookmakers", []):
            for mk in bk.get("markets", []):
                if mk["key"] != "h2h":
                    continue
                for o in mk["outcomes"]:
                    price = o["price"]
                    if o["name"] == home:
                        outcome_odds["home"].append(price)
                    elif o["name"] == away:
                        outcome_odds["away"].append(price)
                    elif o["name"] == "Draw":
                        outcome_odds["draw"].append(price)
                    if o["name"] not in best or price > best[o["name"]][0]:
                        best[o["name"]] = (price, bk["title"])

        if not (outcome_odds["home"] and outcome_odds["draw"] and outcome_odds["away"]):
            continue

        try:
            home_lam, away_lam = lambdas_from_market_consensus(outcome_odds, league)
        except ValueError:
            continue

        model = PoissonModel(home_lam, away_lam, rho=rho)
        outcomes = [(home, model.p_home), (away, model.p_away), ("Draw", model.p_draw)]

        for name, prob in outcomes:
            if name not in best:
                continue
            price, book = best[name]
            edge = edge_pct(prob, price)
            if prob >= min_model_prob and edge >= min_edge_pct:
                results.append({
                    "league": m["sport_title"],
                    "match": f"{home} vs {away}",
                    "date": m.get("commence_time", "")[:10],
                    "pick": f"{name} to win" if name != "Draw" else "Draw",
                    "model_prob": prob,
                    "best_price": price,
                    "book": book,
                    "edge_pct": edge,
                })
    results.sort(key=lambda r: -r["edge_pct"])
    return results