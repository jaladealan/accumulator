import { useState } from 'react';
import { Sparkles, X, AlertTriangle, TrendingUp } from 'lucide-react';
import { useStore } from '../store';
import { api } from '../api';
import { LEAGUE_LABELS } from '../types';

export function Accumulator() {
  const {
    picks, stake, target, setStake, removePick, clearAll,
    combinedOdds, totalReturn, netProfit, weakestLegId,
    confidence,
  } = useStore();

  const [analysis, setAnalysis] = useState<string | null>(null);
  const [analyzing, setAnalyzing] = useState(false);
  const [kelly, setKelly] = useState<Record<string, number>>({});

  const ps = Object.values(picks);
  const combined = combinedOdds();
  const diff = combined - target;
  const pct = Math.min(combined / target, 1) * 100;
  const weakId = weakestLegId();

  const statusClass =
    Math.abs(diff) < 0.5 ? 'ok'
    : combined < target ? 'low'
    : 'over';

  const statusText =
    Math.abs(diff) < 0.5 ? 'On target'
    : combined < target ? `Need ×${(target / combined).toFixed(2)}`
    : `${((combined / target - 1) * 100).toFixed(0)}% over target`;

  async function analyze() {
    if (!ps.length) return;
    setAnalyzing(true);
    setAnalysis(null);
    try {
      const { analysis } = await api.analyzeAccumulator({
        legs: ps.map(p => ({
          home: p.match.home,
          away: p.match.away,
          league: LEAGUE_LABELS[p.match.league] || p.match.league,
          market: p.market.label,
          selection: p.outcome.label,
          odds: p.outcome.odds,
          is_live: p.outcome.is_live,
          implied_prob: p.outcome.implied_prob,
          model_prob: p.outcome.model_prob,
          edge_pct: p.outcome.edge_pct ?? undefined,
        })),
        combined_odds: combined,
        stake,
      });
      setAnalysis(analysis);
    } catch (e: any) {
      setAnalysis(`Error: ${e?.response?.data?.detail || e.message}`);
    }
    setAnalyzing(false);
  }

  async function getKelly(matchId: string, p: typeof ps[0]) {
    try {
      const res = await api.kelly(p.outcome.model_prob, p.outcome.odds, stake * 10);
      setKelly(k => ({ ...k, [matchId]: res.suggested_stake }));
    } catch {}
  }

  if (!ps.length) {
    return (
      <div className="accu-wrap">
        <div className="accu-empty">
          No picks yet — tap any outcome above to add it
        </div>
      </div>
    );
  }

  return (
    <div>
      <div className="accu-wrap">
        {ps.map(p => {
          const ck = `${p.match.id}:${p.market.key}:${p.outcome_index}`;
          const conf = confidence[ck];
          const isWeak = p.match.id === weakId;
          const legRisk = p.outcome.odds < 1.5 ? 'low' : p.outcome.odds < 2.5 ? 'med' : 'high';

          return (
            <div key={p.match.id} className="arow">
              <div className="arow-l">
                <div className="arow-team">
                  {p.match.home} vs {p.match.away}
                </div>
                <div className="arow-mkt">
                  {p.market.label}: {p.outcome.label}{' '}
                  <span className={`odds-tag odds-tag--${p.outcome.is_live ? 'live' : 'model'}`}>
                    {p.outcome.is_live ? `LIVE · ${p.outcome.bookmaker}` : 'MODEL'}
                  </span>
                </div>
                <div className="arow-meta">
                  Implied {(p.outcome.implied_prob * 100).toFixed(1)}%
                  · Model {(p.outcome.model_prob * 100).toFixed(1)}%
                  {p.outcome.edge_pct != null && (
                    <span className={p.outcome.edge_pct > 0 ? 'edge-pos' : 'edge-neg'}>
                      {' '}· edge {p.outcome.edge_pct > 0 ? '+' : ''}{p.outcome.edge_pct.toFixed(1)}%
                    </span>
                  )}
                </div>
                {p.outcome.corr_note && (
                  <div className="corr-warn" style={{ marginTop: 3 }}>
                    <AlertTriangle size={10} /> {p.outcome.corr_note}
                  </div>
                )}
                <div className="arow-badges">
                  {conf && (
                    <span className={`conf-badge conf-badge--${conf.level}`}>
                      {conf.rating}%
                    </span>
                  )}
                  {isWeak && <span className="badge badge--danger">Weakest leg</span>}
                  <span className={`badge badge--risk-${legRisk}`}>Leg risk: {legRisk}</span>
                  {kelly[p.match.id] != null && (
                    <span className="badge badge--kelly">
                      Kelly: ₦{kelly[p.match.id].toLocaleString()}
                    </span>
                  )}
                  <button
                    className="conf-btn"
                    onClick={() => getKelly(p.match.id, p)}
                    title="Calculate Kelly stake"
                  >
                    <TrendingUp size={10} /> Kelly
                  </button>
                </div>
              </div>
              <div className="arow-r">
                <div className="arow-odds">{p.outcome.odds.toFixed(2)}</div>
                <button className="arow-rem" onClick={() => removePick(p.match.id)}>
                  <X size={11} /> Remove
                </button>
              </div>
            </div>
          );
        })}

        {/* Footer */}
        <div className="accu-foot">
          <div>
            <div className="foot-label">Combined odds</div>
            <span className={`status-badge status-badge--${statusClass}`}>{statusText}</span>
          </div>
          <div className={`combined combined--${statusClass}`}>{combined.toFixed(2)}</div>
        </div>

        {/* Progress bar */}
        <div className="pbar">
          <div
            className={`pfill pfill--${statusClass}`}
            style={{ width: `${pct}%` }}
          />
        </div>

        {/* Stake breakdown */}
        <div className="stake-grid">
          <div className="stake-cell">
            <div className="stake-cell-label">Stake</div>
            <div className="stake-cell-val">
              ₦<input
                type="number"
                value={stake}
                min={100}
                step={100}
                onChange={e => setStake(Number(e.target.value))}
                className="stake-input"
              />
            </div>
          </div>
          <div className="stake-cell">
            <div className="stake-cell-label">Total return</div>
            <div className="stake-cell-val">₦{Math.round(totalReturn()).toLocaleString('en-NG')}</div>
          </div>
          <div className="stake-cell">
            <div className="stake-cell-label">Net profit</div>
            <div className="stake-cell-val stake-cell-val--profit">
              ₦{Math.round(netProfit()).toLocaleString('en-NG')}
            </div>
          </div>
        </div>
      </div>

      <div className="action-row">
        <button className="btn" onClick={analyze} disabled={analyzing}>
          {analyzing ? <><span className="spin" /> Analysing…</> : <><Sparkles size={13} /> Analyse picks</>}
        </button>
        <button className="btn" onClick={clearAll}>Clear all</button>
      </div>

      {analysis && (
        <div className="ai-result">
          <div className="ai-result-label"><Sparkles size={11} /> Accumulator analysis</div>
          <div className="ai-result-body">{analysis}</div>
        </div>
      )}
    </div>
  );
}
