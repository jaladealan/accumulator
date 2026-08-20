from pydantic import BaseModel
from typing import Optional


class Match(BaseModel):
    id: str
    home: str
    away: str
    league: str
    league_label: str
    date: str
    commence_time: Optional[str] = None


class Outcome(BaseModel):
    label: str
    odds: float
    bookmaker: Optional[str] = None
    is_live: bool = False
    model_odds: float
    model_prob: float        # Poisson / Dixon-Coles estimate
    implied_prob: float      # 1 / odds (bookmaker)
    edge_pct: Optional[float] = None   # model_prob - implied_prob (as %)
    point: Optional[float] = None      # for totals (e.g. 2.5)
    correlated: bool = False
    corr_note: Optional[str] = None


class Market(BaseModel):
    key: str
    label: str
    outcomes: list[Outcome]


class MatchMarkets(BaseModel):
    match_id: str
    markets: list[Market]
    model_source: str = "heuristic"   # "historical_fit" | "odds_derived" | "heuristic"


class AnalyzeRequest(BaseModel):
    match_id: str
    home: str
    away: str
    league: str
    market: str
    selection: str
    odds: float
    is_live: bool
    model_prob: float
    implied_prob: float


class AccumulatorLeg(BaseModel):
    home: str
    away: str
    league: str
    market: str
    selection: str
    odds: float
    is_live: bool
    implied_prob: float
    model_prob: float
    edge_pct: Optional[float]


class AnalyzeAccuRequest(BaseModel):
    legs: list[AccumulatorLeg]
    combined_odds: float
    stake: float


class KellyRequest(BaseModel):
    model_prob: float
    odds: float
    bankroll: float
    fraction: float = 0.25   # fractional Kelly (safer)