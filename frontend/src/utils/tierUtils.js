/**
 * Shared 3-tier confidence classification helpers for GameMetrics UI.
 * Maps is_hit:
 *   1  -> Clear Hit ("COMMERCIAL HIT" / emerald)
 *  -1  -> Borderline gray zone / uncertain confidence ("BORDERLINE" / amber)
 *   0  -> Clear Flop ("MARKET UNDERPERFORMER" / rose)
 */
export function getHitTierMeta(isHit, fallbackLabel = '') {
  if (isHit === 1) {
    return {
      tier: 'Hit',
      shortLabel: 'HIT',
      bannerLabel: 'COMMERCIAL HIT',
      badgeClass: 'badge-overwhelmingly-positive',
      accentColor: 'var(--status-positive-bright)',
      dotColor: 'var(--status-positive)',
      bgTint: 'rgba(16, 185, 129, 0.08)',
      borderColor: 'var(--status-positive-border)',
      glowColor: 'var(--status-positive-glow)',
      progressGradient: 'linear-gradient(90deg, #10b981 0%, #4ade80 100%)'
    };
  }

  if (isHit === -1 || ['mixed', 'borderline'].includes(String(fallbackLabel || '').toLowerCase())) {
    return {
      tier: 'Mixed',
      shortLabel: 'MIXED',
      bannerLabel: 'MIXED RECEPTION',
      badgeClass: 'badge-mixed',
      accentColor: '#fbbf24',
      dotColor: 'var(--status-warning)',
      bgTint: 'rgba(245, 158, 11, 0.08)',
      borderColor: 'var(--status-warning-border)',
      glowColor: 'var(--status-warning-glow)',
      progressGradient: 'linear-gradient(90deg, #d97706 0%, #fbbf24 100%)'
    };
  }

  return {
    tier: 'Flop',
    shortLabel: 'FLOP',
    bannerLabel: 'MARKET UNDERPERFORMER',
    badgeClass: 'badge-negative',
    accentColor: 'var(--status-negative-bright)',
    dotColor: 'var(--status-negative)',
    bgTint: 'rgba(244, 63, 94, 0.08)',
    borderColor: 'var(--status-negative-border)',
    glowColor: 'var(--status-negative-glow)',
    progressGradient: 'linear-gradient(90deg, #e11d48 0%, #f43f5e 100%)'
  };
}
