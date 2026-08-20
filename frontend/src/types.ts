export interface Match {
  id: string;
  home: string;
  away: string;
  league: string;
  league_label: string;
  date: string;
  commence_time?: string;
}

export interface Outcome {
  label: string;
  odds: number;
  bookmaker?: string;
  is_live: boolean;
  model_odds: number;
  model_prob: number;
  implied_prob: number;
  edge_pct?: number;
  point?: number;
  correlated: boolean;
  corr_note?: string;
}

export interface Market {
  key: string;
  label: string;
  outcomes: Outcome[];
}

export interface MatchMarkets {
  match_id: string;
  markets: Market[];
  model_source: 'historical_fit' | 'odds_derived' | 'heuristic';
}

export interface Pick {
  match: Match;
  market: Market;
  outcome: Outcome;
  outcome_index: number;
}

export interface ConfidenceResult {
  rating: number;
  level: 'hi' | 'md' | 'lo';
  reason: string;
}

export interface KellyResult {
  full_kelly_pct: number;
  fractional_kelly_pct: number;
  suggested_stake: number;
  fraction_used: number;
  edge_pct: number;
}

export type LeagueKey = 'EPL' | 'LaLiga' | 'Bundesliga' | 'SerieA' | 'Ligue1' | 'UCL';

export const LEAGUE_LABELS: Record<string, string> = {
  EPL: 'Premier League',
  LaLiga: 'La Liga',
  Bundesliga: 'Bundesliga',
  SerieA: 'Serie A',
  Ligue1: 'Ligue 1',
  UCL: 'Champions League',
};

export const MARKET_ORDER = ['result', 'btts', 'goals', 'corners', 'offsides', 'handicap', 'combos'];
