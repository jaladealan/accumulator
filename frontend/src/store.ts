import { create } from 'zustand';
import type { Pick, Match, ConfidenceResult } from './types';

interface AccuStore {
  picks: Record<string, Pick>;          // match_id → Pick
  stake: number;
  target: number;
  maxLegs: number;
  minConfidence: number;
  mode: 'manual' | 'safe' | 'value' | 'target';
  leagueFilter: string;
  marketFilter: string;
  confidence: Record<string, ConfidenceResult>; // `${matchId}:${mktKey}:${oi}` → result
  oddsTimestamp: Date | null;

  setPick: (match: Match, market: { key: string; label: string; outcomes: any[] }, outcome: any, oi: number) => void;
  removePick: (matchId: string) => void;
  clearAll: () => void;
  setStake: (v: number) => void;
  setTarget: (v: number) => void;
  setMaxLegs: (v: number) => void;
  setMinConfidence: (v: number) => void;
  setMode: (v: AccuStore['mode']) => void;
  setLeagueFilter: (v: string) => void;
  setMarketFilter: (v: string) => void;
  setConfidence: (key: string, result: ConfidenceResult) => void;
  clearConfidence: () => void;
  setOddsTimestamp: (d: Date) => void;

  combinedOdds: () => number;
  totalReturn: () => number;
  netProfit: () => number;
  weakestLegId: () => string | null;
}

export const useStore = create<AccuStore>((set, get) => ({
  picks: {},
  stake: 1000,
  target: 5,
  maxLegs: 15,
  minConfidence: 0,
  mode: 'manual',
  leagueFilter: 'All',
  marketFilter: 'result',
  confidence: {},
  oddsTimestamp: null,

  setPick: (match, market, outcome, oi) => {
    const existing = get().picks[match.id];
    set(s => {
      const next = { ...s.picks };
      if (existing && existing.market.key === market.key && existing.outcome_index === oi) {
        delete next[match.id];
      } else {
        next[match.id] = { match, market, outcome, outcome_index: oi };
      }
      return { picks: next };
    });
  },

  removePick: (matchId) =>
    set(s => { const p = { ...s.picks }; delete p[matchId]; return { picks: p }; }),

  clearAll: () => set({ picks: {}, confidence: {} }),

  setStake: (v) => set({ stake: v }),
  setTarget: (v) => set({ target: v }),
  setMaxLegs: (v) => set({ maxLegs: v }),
  setMinConfidence: (v) => set({ minConfidence: v }),
  setMode: (v) => set({ mode: v }),
  setLeagueFilter: (v) => set({ leagueFilter: v }),
  setMarketFilter: (v) => set({ marketFilter: v }),
  setConfidence: (key, result) =>
    set(s => ({ confidence: { ...s.confidence, [key]: result } })),
  clearConfidence: () => set({ confidence: {} }),
  setOddsTimestamp: (d) => set({ oddsTimestamp: d }),

  combinedOdds: () =>
    Object.values(get().picks).reduce((a, p) => a * p.outcome.odds, 1),

  totalReturn: () => get().stake * get().combinedOdds(),

  netProfit: () => get().totalReturn() - get().stake,

  weakestLegId: () => {
    const ps = Object.values(get().picks);
    if (ps.length < 2) return null;
    return ps.reduce((w, p) => p.outcome.odds > w.outcome.odds ? p : w, ps[0]).match.id;
  },
}));
