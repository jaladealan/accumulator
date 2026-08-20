import { useState, useEffect } from 'react';
import { useQuery, useMutation } from '@tanstack/react-query';
import { RefreshCw, Zap } from 'lucide-react';
import { api } from './api';
import { useStore } from './store';
import { MatchCard } from './components/MatchCard';
import { Accumulator } from './components/Accumulator';
import { LEAGUE_LABELS, MARKET_ORDER } from './types';
import type { Match, MatchMarkets } from './types';

const LEAGUES = ['All', 'EPL', 'LaLiga', 'Bundesliga', 'SerieA', 'Ligue1', 'UCL'];
const MKT_LABELS: Record<string, string> = {
  result: 'Result', btts: 'BTTS', goals: 'Goals',
  corners: 'Corners', offsides: 'Offsides', handicap: 'Handicap', combos: 'Combos',
};

export default function App() {
  const {
    leagueFilter, setLeagueFilter,
    marketFilter, setMarketFilter,
    target, setTarget,
    maxLegs, setMaxLegs,
    minConfidence, setMinConfidence,
    mode, setMode,
    oddsTimestamp, setOddsTimestamp,
    picks, setPick, clearConfidence,
  } = useStore();

  const [marketsCache, setMarketsCache] = useState<Record<string, MatchMarkets>>({});
  const [health, setHealth] = useState<{ ai_configured: boolean; odds_configured: boolean } | null>(null);

  useEffect(() => {
    api.health().then(setHealth).catch(() => {});
  }, []);

  const {
    data: fixtures = [],
    isLoading: fixturesLoading,
    isError: fixturesError,
    refetch: refetchFixtures,
    error: fixturesErr,
  } = useQuery({
    queryKey: ['fixtures'],
    queryFn: () => api.fixtures(),
    staleTime: 5 * 60 * 1000,
    retry: 1,
  });

  const refreshMutation = useMutation({
    mutationFn: () => api.refreshOdds(),
    onSuccess: () => {
      setMarketsCache({});
      clearConfidence();
      setOddsTimestamp(new Date());
      refetchFixtures();
    },
  });

  const visibleMatches = leagueFilter === 'All'
    ? fixtures
    : fixtures.filter((m: Match) => m.league === leagueFilter);

  async function ensureMarkets(match: Match) {
    if (marketsCache[match.id]) return marketsCache[match.id];
    try {
      const data = await api.markets(match.id, match.league, match.home, match.away);
      setMarketsCache(c => ({ ...c, [match.id]: data }));
      return data;
    } catch { return null; }
  }

  useEffect(() => {
    visibleMatches.slice(0, 20).forEach(ensureMarkets);
  }, [visibleMatches.map((m: Match) => m.id).join(','), leagueFilter]);

  function autoFill() {
    const allOutcomes: Array<{ match: Match; mkt: any; outcome: any; oi: number }> = [];
    for (const [mid, mm] of Object.entries(marketsCache)) {
      const match = fixtures.find((m: Match) => m.id === mid);
      if (!match || picks[mid]) continue;
      for (const mkt of mm.markets) {
        for (let i = 0; i < mkt.outcomes.length; i++) {
          const o = mkt.outcomes[i];
          if (o.odds < 1.05 || o.odds > 20) continue;
          if (mode === 'safe' && o.odds > 2.0) continue;
          if (mode === 'value' && (!o.edge_pct || o.edge_pct < 5)) continue;
          allOutcomes.push({ match, mkt, outcome: o, oi: i });
        }
      }
    }
    const currentPicks = Object.values(picks);
    let combined = currentPicks.reduce((a, p) => a * p.outcome.odds, 1);
    let legs = currentPicks.length;
    const targetLegOdds = Math.pow(target / combined, 1 / 3);
    allOutcomes.sort((a, b) =>
      Math.abs(Math.log(a.outcome.odds) - Math.log(targetLegOdds))
      - Math.abs(Math.log(b.outcome.odds) - Math.log(targetLegOdds))
    );
    const used = new Set(Object.keys(picks));
    for (const { match, mkt, outcome, oi } of allOutcomes) {
      if (used.has(match.id) || legs >= maxLegs) continue;
      const newCombined = combined * outcome.odds;
      if (newCombined <= target * 1.2) {
        setPick(match, mkt, outcome, oi);
        combined = newCombined;
        used.add(match.id);
        legs++;
      }
      if (combined >= target * 0.9) break;
    }
  }

  return (
    <div className="app">
      <header className="app-header">
        <div>
          <h1>Accumulator Builder</h1>
          <p className="app-sub">Poisson model · Live odds · AI analysis · 6 leagues</p>
        </div>
        <div className="header-badges">
          {health && (
            <>
              <span className={`badge ${health.odds_configured ? 'badge--success' : 'badge--warning'}`}>
                {health.odds_configured ? <><Zap size={10} /> Live odds</> : 'Demo odds'}
              </span>
              <span className={`badge ${health.ai_configured ? 'badge--success' : 'badge--warning'}`}>
                {health.ai_configured ? '✦ AI ready' : 'AI not set up'}
              </span>
            </>
          )}
        </div>
      </header>

      <div className="controls">
        <div className="ctrl">
          <div className="ctrl-label">Target odds</div>
          <div className="ctrl-val">{target.toFixed(2)}</div>
          <input type="range" min={2} max={100} step={0.5} value={target}
            onChange={e => setTarget(parseFloat(e.target.value))} />
        </div>
        <div className="ctrl">
          <div className="ctrl-label">Min confidence</div>
          <div className="ctrl-val">{minConfidence > 0 ? `${minConfidence}%` : '—'}</div>
          <input type="range" min={0} max={90} step={5} value={minConfidence}
            onChange={e => setMinConfidence(parseInt(e.target.value))} />
        </div>
        <div className="ctrl">
          <div className="ctrl-label">Max legs</div>
          <div className="ctrl-val">{maxLegs >= 15 ? '∞' : maxLegs}</div>
          <input type="range" min={1} max={15} step={1} value={maxLegs}
            onChange={e => setMaxLegs(parseInt(e.target.value))} />
        </div>
        <div className="ctrl">
          <div className="ctrl-label">Mode</div>
          <select value={mode} onChange={e => setMode(e.target.value as any)} className="ctrl-select">
            <option value="manual">Manual</option>
            <option value="safe">Safe picks</option>
            <option value="value">Value picks</option>
            <option value="target">Build to target</option>
          </select>
        </div>
      </div>

      <div className="odds-bar">
        {oddsTimestamp && (
          <span className="odds-ts"><Zap size={10} /> Odds updated {oddsTimestamp.toLocaleTimeString()}</span>
        )}
        <button className="btn btn--sm" onClick={() => refreshMutation.mutate()} disabled={refreshMutation.isPending}>
          {refreshMutation.isPending ? <><span className="spin" /> Refreshing…</> : <><RefreshCw size={11} /> Refresh odds</>}
        </button>
        {!health?.odds_configured && (
          <span className="badge badge--warning">Set ODDS_API_KEY on server for live fixtures</span>
        )}
      </div>

      <div className="filter-row">
        {LEAGUES.map(l => (
          <button key={l} className={`chip ${l === leagueFilter ? 'chip--on' : ''}`} onClick={() => setLeagueFilter(l)}>
            {l === 'All' ? 'All leagues' : LEAGUE_LABELS[l] || l}
          </button>
        ))}
      </div>

      <div className="filter-row">
        {MARKET_ORDER.map(k => (
          <button key={k} className={`chip chip--mkt ${k === marketFilter ? 'chip--mkt-on' : ''}`} onClick={() => setMarketFilter(k)}>
            {MKT_LABELS[k]}
          </button>
        ))}
      </div>

      <div className="autofill-row">
        <button className="btn btn--sm" onClick={autoFill}>Auto-fill to target ↗</button>
        <span className="autofill-note">{Object.keys(picks).length} picks selected</span>
      </div>

      <div className="matches">
        {fixturesLoading && <div className="loading-msg"><span className="spin" /> Loading fixtures…</div>}
        {fixturesError && <div className="err-box">Failed to load: {(fixturesErr as any)?.response?.data?.detail || 'Check backend is running on :8000'}</div>}
        {!fixturesLoading && !fixturesError && visibleMatches.length === 0 && (
          <div className="loading-msg">No fixtures. Start backend + set ODDS_API_KEY.</div>
        )}
        {visibleMatches.map((m: Match) => {
          const mm = marketsCache[m.id];
          if (!mm) return (
            <div key={m.id} className="mc mc--loading">
              <div className="mc-top">
                <div>
                  <div className="mc-teams">{m.home} <span className="mc-vs">vs</span> {m.away}</div>
                  <div className="mc-meta">{m.league_label} · {m.date}</div>
                </div>
              </div>
              <div className="pills-loading"><span className="spin" /> Loading markets…</div>
            </div>
          );
          return <MatchCard key={m.id} match={m} markets={mm.markets} activeMarketKey={marketFilter} modelSource={mm.model_source} />;
        })}
      </div>

      <div className="accu-section-label">Your accumulator</div>
      <Accumulator />
    </div>
  );
}
