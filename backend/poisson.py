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


def score_matrix(home_lam: float, away_lam: float) -> np.ndarray:
    """Returns MAX_GOALS x MAX_GOALS matrix of P(home=i, away=j)."""
    m = np.zeros((MAX_GOALS + 1, MAX_GOALS + 1))
    for i in range(MAX_GOALS + 1):
        for j in range(MAX_GOALS + 1):
            m[i, j] = _poisson_pmf(home_lam, i) * _poisson_pmf(away_lam, j)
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
    def __init__(self, home_lam: float, away_lam: float):
        self.home_lam = home_lam
        self.away_lam = away_lam
        self._matrix = score_matrix(home_lam, away_lam)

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
