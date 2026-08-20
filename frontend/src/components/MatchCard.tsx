import { useState } from 'react';
import { Zap, Brain, AlertTriangle } from 'lucide-react';
import { useStore } from '../store';
import { api } from '../api';
import type { Match, Market, Outcome } from '../types';

interface Props {
  match: Match;
  markets: Market[];
  activeMarketKey: string;
  modelSource?: 'historical_fit' | 'odds_derived' | 'heuristic';
}

const MODEL_SOURCE_LABEL: Record<string, { text: string; title: string; className: string }> = {
  historical_fit: {
    text: 'Historical fit',
    title: 'Probabilities from a Dixon-Coles model fit on real match results for this league — independent of the displayed odds.',
    className: 'bg-emerald-900/40 text-emerald-300 border-emerald-700',
  },
  odds_derived: {
    text: 'Odds-derived',
    title: 'No historical fit available for this league yet — probabilities are backed out from live bookmaker odds, so "edge" here mostly reflects the model agreeing with the market rather than independent signal.',
    className: 'bg-amber-900/40 text-amber-300 border-amber-700',
  },
  heuristic: {
    text: 'Heuristic',
    title: 'No historical fit or live odds available — probabilities use a crude team-strength placeholder. Treat these as rough estimates only.',
    className: 'bg-red-900/40 text-red-300 border-red-700',
  },
};

function confKeyFor(matchId: string, mktKey: string, oi: number) {
  return `${matchId}:${mktKey}:${oi}`;
}

export function MatchCard({ match, markets, activeMarketKey, modelSource }: Props) {
  const { picks, setPick, confidence, setConfidence, mode, minConfidence } = useStore();
  const [analyzing, setAnalyzing] = useState<string | null>(null);

  const pick = picks[match.id];
  const hasPick = !!pick;

  const market = markets.find(m => m.key === activeMarketKey);
  if (!market) return null;

  const sourceBadge = modelSource ? MODEL_SOURCE_LABEL[modelSource] : null;

  async function analyze(outcome: Outcome, oi: number) {
    const ck = confKeyFor(match.id, market!.key, oi);
    setAnalyzing(ck);
    try {
      const result = await api.analyzeMatch({
        match_id: match.id,
        home: match.home,
        away: match.away,
        league: match.league,
        market: market!.label,
        selection: outcome.label,
        odds: outcome.odds,
        is_live: outcome.is_live,
        model_prob: outcome.model_prob,
        implied_prob: outcome.implied_prob,
      });
      setConfidence(ck, result);
    } catch {
      // silent — button stays
    }
    setAnalyzing(null);
  }

  function shouldDim(o: Outcome): boolean {
    if (mode === 'safe' && o.odds > 2.0) return true;
    if (mode === 'value' && (!o.edge_pct || o.edge_pct < 5)) return true;
    return false;
  }

  return (
    <div className={`mc ${hasPick ? 'mc--picked' : ''}`}>
      <div className="mc-top">
        <div>
          <div className="mc-teams">
            {match.home} <span className="mc-vs">vs</span> {match.away}
          </div>
          <div className="mc-meta">
            {match.league_label} · {match.date}
            {sourceBadge && (
              <span
                title={sourceBadge.title}
                className={`ml-2 inline-block px-1.5 py-0.5 rounded text-[10px] font-medium border ${sourceBadge.className}`}
              >
                {sourceBadge.text}
              </span>
            )}
          </div>
        </div>
        {hasPick && (
          <span className="badge badge--success">
            ✓ {pick.outcome.label}
          </span>
        )}
      </div>

      <div className="pills">
        {market.outcomes.map((o, i) => {
          const ck = confKeyFor(match.id, market.key, i);
          const conf = confidence[ck];
          const isSelected = hasPick && pick.market.key === market.key && pick.outcome_index === i;
          const dim = shouldDim(o);
          const confRating = conf?.rating ?? 0;
          if (minConfidence > 0 && conf && confRating < minConfidence) return null;

          return (
            <button
              key={i}
              className={`pill ${isSelected ? 'pill--on' : ''} ${o.correlated ? 'pill--corr' : ''}`}
              style={{ opacity: dim ? 0.4 : 1 }}
              onClick={() => setPick(match, market, o, i)}
            >
              <span className="pill-odds">
                {o.odds.toFixed(2)}
                <span className={`odds-tag odds-tag--${o.is_live ? 'live' : 'model'}`}>
                  {o.is_live ? 'LIVE' : 'MODEL'}
                </span>
              </span>
              <span className="pill-label">{o.label}</span>
              <span className="pill-source">
                {o.is_live ? o.bookmaker : 'model estimate'}
                {o.edge_pct != null && (
                  <span className={o.edge_pct > 0 ? 'edge-pos' : 'edge-neg'}>
                    {' '}· {o.edge_pct > 0 ? '+' : ''}{o.edge_pct.toFixed(1)}%
                  </span>
                )}
              </span>
            </button>
          );
        })}
      </div>

      {/* Correlation warning for combos */}
      {activeMarketKey === 'combos' && (
        <div className="corr-warn">
          <AlertTriangle size={11} />
          Combo odds don't capture all correlations — see individual notes
        </div>
      )}

      {/* AI confidence row */}
      <div className="conf-row">
        {market.outcomes.map((o, i) => {
          const ck = confKeyFor(match.id, market.key, i);
          const conf = confidence[ck];
          const isSelected = hasPick && pick.market.key === market.key && pick.outcome_index === i;
          if (!isSelected && !conf) return null;

          return (
            <div key={i} className="conf-cell">
              {conf ? (
                <>
                  <span className={`conf-badge conf-badge--${conf.level}`}>
                    {conf.rating}% confidence
                  </span>
                  <span className="conf-text">{conf.reason}</span>
                </>
              ) : (
                <button
                  className="conf-btn"
                  disabled={analyzing === ck}
                  onClick={e => { e.stopPropagation(); analyze(o, i); }}
                >
                  {analyzing === ck
                    ? <span className="spin" />
                    : <Brain size={11} />}
                  {' '}AI confidence
                </button>
              )}
            </div>
          );
        })}
      </div>

      {/* Live odds indicator */}
      {market.outcomes.some(o => o.is_live) && (
        <div className="live-indicator">
          <Zap size={10} /> Live odds from {[...new Set(market.outcomes.filter(o => o.is_live).map(o => o.bookmaker))].join(', ')}
        </div>
      )}
    </div>
  );
}
