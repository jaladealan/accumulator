import axios from 'axios';
import type { Match, MatchMarkets, ConfidenceResult, KellyResult } from './types';

const BASE = import.meta.env.VITE_API_URL ?? '';

const client = axios.create({ baseURL: BASE });

export const api = {
  health: () => client.get('/api/health').then(r => r.data),

  fixtures: (leagues?: string[]) =>
    client.get<Match[]>('/api/fixtures', {
      params: leagues?.length ? { leagues: leagues.join(',') } : {},
    }).then(r => r.data),

  markets: (matchId: string, league: string, home: string, away: string) =>
    client.get<MatchMarkets>(`/api/markets/${encodeURIComponent(matchId)}`, {
      params: { league, home, away },
    }).then(r => r.data),

  refreshOdds: (leagues?: string[]) =>
    client.post('/api/odds/refresh', null, {
      params: leagues?.length ? { leagues: leagues.join(',') } : {},
    }).then(r => r.data),

  analyzeMatch: (payload: {
    match_id: string; home: string; away: string; league: string;
    market: string; selection: string; odds: number; is_live: boolean;
    model_prob: number; implied_prob: number;
  }): Promise<ConfidenceResult> =>
    client.post('/api/analyze/match', payload).then(r => r.data),

  analyzeAccumulator: (payload: {
    legs: Array<{
      home: string; away: string; league: string; market: string;
      selection: string; odds: number; is_live: boolean;
      implied_prob: number; model_prob: number; edge_pct?: number;
    }>;
    combined_odds: number;
    stake: number;
  }): Promise<{ analysis: string }> =>
    client.post('/api/analyze/accumulator', payload).then(r => r.data),

  kelly: (model_prob: number, odds: number, bankroll: number, fraction = 0.25): Promise<KellyResult> =>
    client.post('/api/kelly', { model_prob, odds, bankroll, fraction }).then(r => r.data),
};
