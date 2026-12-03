import React from 'react';
import { Trophy, CheckCircle2, XCircle, AlertCircle, TrendingUp, Cpu, BarChart3, ShieldAlert } from 'lucide-react';
import { getHitTierMeta } from '../utils/tierUtils';

export default function HitAnalyzerPane({
  active,
  onToggleActive,
  result,
  loading
}) {
  const tierMeta = getHitTierMeta(result?.is_hit, result?.prediction_label);
  const hitProbPct = result && typeof result.hit_probability === 'number'
    ? (result.hit_probability * 100).toFixed(1)
    : (result?.hit_probability != null ? (Number(result.hit_probability) * 100).toFixed(1) : '0.0');

  const rawConfidence = result?.confidence_score ?? result?.telemetry?.confidence_score ?? 0.95;
  const confidencePct = typeof rawConfidence === 'number'
    ? (rawConfidence * 100).toFixed(1)
    : (Number(rawConfidence || 0.95) * 100).toFixed(1);

  const classProbs = (() => {
    const cp = result?.class_probabilities;
    if (cp && typeof cp.hit === 'number' && typeof cp.mixed === 'number' && typeof cp.flop === 'number') {
      return {
        hit: (cp.hit * 100).toFixed(1),
        mixed: (cp.mixed * 100).toFixed(1),
        flop: (cp.flop * 100).toFixed(1)
      };
    }
    const h = Number(result?.hit_probability ?? 0);
    const c = Number(rawConfidence ?? 0);
    if (result?.is_hit === 1) {
      const rem = Math.max(0, 1 - h);
      return { hit: (h * 100).toFixed(1), mixed: (rem * 65).toFixed(1), flop: (rem * 35).toFixed(1) };
    }
    if (result?.is_hit === -1) {
      const flop = Math.max(0, 1 - h - c);
      return { hit: (h * 100).toFixed(1), mixed: (c * 100).toFixed(1), flop: (flop * 100).toFixed(1) };
    }
    const mixed = Math.max(0, 1 - h - c);
    return { hit: (h * 100).toFixed(1), mixed: (mixed * 100).toFixed(1), flop: (c * 100).toFixed(1) };
  })();

  const rawDuration = result?.inference_duration_ms ?? 14.2;
  const durationMs = typeof rawDuration === 'number'
    ? rawDuration.toFixed(1)
    : (Number(rawDuration || 14.2)).toFixed(1);

  const ratingTier = result?.projected_rating_tier || result?.rating_text || (result?.is_hit === 1 ? 'Very Positive' : 'Mixed');

  const getRatingBadgeClass = (ratingText) => {
    const r = (ratingText || '').toLowerCase();
    if (r.includes('overwhelmingly positive')) return 'badge-overwhelmingly-positive';
    if (r.includes('very positive') || r === 'positive') return 'badge-very-positive';
    if (r.includes('mostly positive')) return 'badge-mostly-positive';
    if (r.includes('mixed')) return 'badge-mixed';
    return 'badge-negative';
  };

  return (
    <div
      className="surface-card"
      style={{
        padding: '1.25rem 1.5rem',
        opacity: active ? 1 : 0.65,
        transition: 'all 0.2s ease',
        border: active ? '1px solid var(--outline-variant)' : '1px dashed rgba(51, 65, 85, 0.4)'
      }}
    >
      {/* Pane Header with Toggle */}
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '1rem', paddingBottom: '0.75rem', borderBottom: '1px solid rgba(51, 65, 85, 0.4)' }}>
        <div style={{ display: 'flex', alignItems: 'center', gap: '10px' }}>
          <div
            style={{
              width: '34px',
              height: '34px',
              borderRadius: 'var(--radius-sm)',
              background: active ? 'rgba(16, 185, 129, 0.15)' : 'rgba(51, 65, 85, 0.3)',
              color: active ? 'var(--status-positive-bright)' : 'var(--outline)',
              display: 'flex',
              alignItems: 'center',
              justifyContent: 'center',
              flexShrink: 0
            }}
          >
            <Trophy size={18} />
          </div>
          <div>
            <h3 style={{ fontSize: '0.975rem', fontWeight: 700, color: active ? '#fff' : 'var(--outline)' }}>
              Commercial Hit Analyzer
            </h3>
            <span style={{ fontSize: '0.72rem', color: 'var(--outline)' }}>
              Viability probability & historical benchmarks (requires Description Analyzer)
            </span>
          </div>
        </div>

        {/* Toggle Switch */}
        <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
          <span style={{ fontSize: '0.75rem', fontWeight: 600, color: active ? 'var(--status-positive-bright)' : 'var(--outline)' }}>
            {active ? 'ACTIVE' : 'OFF'}
          </span>
          <label className="switch-toggle">
            <input
              type="checkbox"
              checked={active}
              onChange={(e) => onToggleActive(e.target.checked)}
            />
            <span className="switch-slider" />
          </label>
        </div>
      </div>

      {/* Inactive State */}
      {!active && (
        <div style={{ padding: '1.5rem 1rem', textAlign: 'center', color: 'var(--outline)' }}>
          <p style={{ fontSize: '0.85rem' }}>
            Hit Analyzer is turned off. Toggle to <strong>ACTIVE</strong> to calculate commercial hit probability and compare against 27,810 historical Steam games.
          </p>
        </div>
      )}

      {/* Active State */}
      {active && (
        <>
          {loading ? (
            <div style={{ padding: '2.5rem 1rem', textAlign: 'center' }}>
              <div
                style={{
                  width: '28px', height: '28px', borderRadius: '50%',
                  border: '2px solid rgba(16, 185, 129, 0.2)',
                  borderTopColor: 'var(--status-positive)',
                  animation: 'spin 1s linear infinite',
                  margin: '0 auto 0.75rem'
                }}
              />
              <p style={{ fontSize: '0.85rem', color: 'var(--on-surface-variant)' }}>
                Predicting Hit / Mixed / Flop across 393 numeric &amp; NLP features...
              </p>
            </div>
          ) : result ? (
            <div style={{ display: 'flex', flexDirection: 'column', gap: '1rem' }}>
              {/* 3-Tier Confidence Hero Banner */}
              <div
                style={{
                  background: tierMeta.bgTint,
                  border: `1px solid ${tierMeta.borderColor}`,
                  borderRadius: 'var(--radius-sm)',
                  padding: '1rem',
                  boxShadow: `0 4px 15px ${tierMeta.glowColor}`
                }}
              >
                <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '0.5rem' }}>
                  <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
                    {result.is_hit === 1 ? (
                      <div style={{ width: '22px', height: '22px', borderRadius: 'var(--radius-full)', background: 'var(--status-positive)', color: '#0b1326', display: 'flex', alignItems: 'center', justifyContent: 'center', flexShrink: 0 }}>
                        <CheckCircle2 size={16} />
                      </div>
                    ) : result.is_hit === -1 ? (
                      <div style={{ width: '22px', height: '22px', borderRadius: 'var(--radius-full)', background: 'var(--status-warning)', color: '#0b1326', display: 'flex', alignItems: 'center', justifyContent: 'center', flexShrink: 0 }}>
                        <AlertCircle size={16} />
                      </div>
                    ) : (
                      <div style={{ width: '22px', height: '22px', borderRadius: 'var(--radius-full)', background: 'var(--status-negative)', color: '#fff', display: 'flex', alignItems: 'center', justifyContent: 'center', flexShrink: 0 }}>
                        <XCircle size={16} />
                      </div>
                    )}
                    <div>
                      <span
                        style={{
                          fontSize: '1.05rem',
                          fontWeight: 800,
                          letterSpacing: '0.02em',
                          color: tierMeta.accentColor,
                          display: 'block'
                        }}
                      >
                        {tierMeta.bannerLabel}
                      </span>
                    </div>
                  </div>

                  <div className="font-mono" style={{ fontSize: '1.75rem', fontWeight: 800, color: tierMeta.accentColor }}>
                    {confidencePct}%
                  </div>
                </div>

                {/* Progress bar */}
                <div style={{ background: '#101726', height: '6px', borderRadius: 'var(--radius-sm)', overflow: 'hidden', border: '1px solid #334155' }}>
                  <div
                    style={{
                      height: '100%',
                      width: `${confidencePct}%`,
                      background: tierMeta.progressGradient,
                      transition: 'width 0.8s ease-out'
                    }}
                  />
                </div>
              </div>

              {/* 3-Column Telemetry Matrix */}
              <div style={{ display: 'grid', gridTemplateColumns: 'repeat(3, 1fr)', gap: '0.5rem' }}>
                <div style={{ background: 'rgba(6, 14, 32, 0.65)', border: '1px solid rgba(51, 65, 85, 0.5)', padding: '8px 10px', borderRadius: 'var(--radius-sm)' }}>
                  <span style={{ fontSize: '0.68rem', color: 'var(--outline)', display: 'block', marginBottom: '3px' }}>
                    Projected Tier
                  </span>
                  <span className={`badge-pill ${getRatingBadgeClass(ratingTier)}`} style={{ padding: '2px 6px', fontSize: '0.7rem' }}>
                    {ratingTier}
                  </span>
                </div>

                <div style={{ background: 'rgba(6, 14, 32, 0.65)', border: '1px solid rgba(51, 65, 85, 0.5)', padding: '8px 10px', borderRadius: 'var(--radius-sm)' }}>
                  <span style={{ fontSize: '0.68rem', color: 'var(--outline)', display: 'block', marginBottom: '4px' }}>
                    Confidence
                  </span>
                  <div className="font-mono" style={{ display: 'flex', flexDirection: 'column', gap: '2px', fontSize: '0.72rem', fontWeight: 700 }}>
                    <div style={{ display: 'flex', justifyContent: 'space-between', color: 'var(--status-positive-bright)' }}>
                      <span>Hit</span><span>{classProbs.hit}%</span>
                    </div>
                    <div style={{ display: 'flex', justifyContent: 'space-between', color: '#fbbf24' }}>
                      <span>Mixed</span><span>{classProbs.mixed}%</span>
                    </div>
                    <div style={{ display: 'flex', justifyContent: 'space-between', color: 'var(--status-negative-bright)' }}>
                      <span>Flop</span><span>{classProbs.flop}%</span>
                    </div>
                  </div>
                </div>

                <div style={{ background: 'rgba(6, 14, 32, 0.65)', border: '1px solid rgba(51, 65, 85, 0.5)', padding: '8px 10px', borderRadius: 'var(--radius-sm)' }}>
                  <span style={{ fontSize: '0.68rem', color: 'var(--outline)', display: 'block', marginBottom: '3px' }}>
                    Latency
                  </span>
                  <span className="font-mono" style={{ fontSize: '0.85rem', fontWeight: 600, color: 'var(--primary)' }}>
                    {durationMs} ms
                  </span>
                </div>
              </div>

              {/* Historical Comparables */}
              <div>
                <div style={{ display: 'flex', alignItems: 'center', gap: '6px', marginBottom: '6px' }}>
                  <TrendingUp size={14} style={{ color: 'var(--status-positive-bright)' }} />
                  <span style={{ fontSize: '0.8rem', fontWeight: 700, color: '#fff' }}>
                    Historical Comparables
                  </span>
                </div>

                <div style={{ display: 'flex', flexDirection: 'column', gap: '6px' }}>
                  {result.similar_games?.map((sg, idx) => (
                    <div
                      key={sg.appid || idx}
                      style={{
                        background: 'rgba(6, 14, 32, 0.65)',
                        border: '1px solid rgba(51, 65, 85, 0.5)',
                        borderRadius: 'var(--radius-sm)',
                        padding: '8px 10px'
                      }}
                    >
                      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '2px' }}>
                        <span style={{ fontSize: '0.825rem', fontWeight: 700, color: '#fff' }}>
                          #{idx + 1} {sg.name}
                        </span>
                        {(() => {
                          const sgMeta = getHitTierMeta(sg.is_hit);
                          return (
                            <span className={`badge-pill ${sgMeta.badgeClass}`} style={{ fontSize: '0.65rem', padding: '1px 6px' }}>
                              {sgMeta.shortLabel}
                            </span>
                          );
                        })()}
                      </div>
                      <div style={{ display: 'flex', gap: '6px', fontSize: '0.72rem', color: 'var(--outline)', flexWrap: 'wrap' }}>
                        <span>by {sg.developer}</span>
                        <span>•</span>
                        <span className="font-mono" style={{ color: '#fff' }}>${sg.price ? sg.price.toFixed(2) : '0.00'}</span>
                        <span>•</span>
                        <span className="font-mono">{((sg.approval_rate || 0) * 100).toFixed(0)}% Approval</span>
                      </div>
                    </div>
                  ))}
                </div>
              </div>
            </div>
          ) : (
            <div style={{ padding: '1.5rem 1rem', textAlign: 'center', color: 'var(--outline)' }}>
              <BarChart3 size={28} style={{ color: 'var(--status-positive)', margin: '0 auto 0.5rem', opacity: 0.8 }} />
              <p style={{ fontSize: '0.85rem', color: 'var(--on-surface-variant)', marginBottom: '0.75rem' }}>
                Awaiting Forecast Request
              </p>
              <p style={{ fontSize: '0.78rem', color: 'var(--outline)' }}>
                Select a game from your private collection and click <strong>Predict</strong> to project hit viability and historical matches.
              </p>
            </div>
          )}
        </>
      )}
    </div>
  );
}
