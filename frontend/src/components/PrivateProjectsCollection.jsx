import React, { useState, useEffect, useMemo } from 'react';
import {
  Plus, Search, Play, Edit3, Trash2, Database, Clock,
  CheckCircle2, XCircle, Monitor, Apple, Terminal, RefreshCw,
  Sparkles, AlertCircle
} from 'lucide-react';
import { getHitTierMeta } from '../utils/tierUtils';

const API_BASE = 'http://127.0.0.1:8000';

export default function PrivateProjectsCollection({
  currentUser,
  selectedGameId,
  onSelectGame,
  onPredictGame,
  loadingPrediction,
  onAddNewGame,
  onEditGame,
  descriptionAnalyzerActive,
  hitAnalyzerActive
}) {
  const [games, setGames] = useState([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);

  // Filters & Search
  const [searchQuery, setSearchQuery] = useState('');
  const [statusFilter, setStatusFilter] = useState('all'); // 'all' | 'analyzed' | 'unanalyzed'
  const [sortBy, setSortBy] = useState('newest'); // 'newest' | 'hit_desc' | 'name_asc' | 'price_desc'

  const fetchGames = async (targetSelectId = null) => {
    setLoading(true);
    setError(null);
    try {
      const username = currentUser?.username || 'guest';
      const res = await fetch(`${API_BASE}/api/private-games?username=${encodeURIComponent(username)}`);
      if (!res.ok) throw new Error(`HTTP ${res.status}: Failed to fetch private games.`);
      const data = await res.json();
      setGames(data);

      if (data.length > 0) {
        if (targetSelectId) {
          const match = data.find((g) => g.id === targetSelectId);
          if (match) onSelectGame(match);
        } else if (!selectedGameId) {
          onSelectGame(data[0]);
        } else {
          const current = data.find((g) => g.id === selectedGameId);
          if (current) onSelectGame(current);
        }
      }
    } catch (err) {
      console.warn('Private games fetch error:', err);
      setError('Could not connect to database. Ensure backend server is running.');
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    fetchGames();
  }, [currentUser]);

  // When prediction completes in parent, refresh list to pick up updated `latest_prediction`
  useEffect(() => {
    if (!loadingPrediction && selectedGameId) {
      // Re-fetch to get fresh prediction stored in SQLite
      fetch(`${API_BASE}/api/private-games?username=${encodeURIComponent(currentUser?.username || 'guest')}`)
        .then((res) => res.json())
        .then((data) => {
          setGames(data);
          const current = data.find((g) => g.id === selectedGameId);
          if (current) onSelectGame(current);
        })
        .catch(() => { });
    }
  }, [loadingPrediction]);

  const handleDeleteGame = async (e, gameId, gameName) => {
    e.stopPropagation();
    if (!window.confirm(`Delete "${gameName}" from your private database?`)) return;

    try {
      const res = await fetch(`${API_BASE}/api/private-games/${gameId}`, {
        method: 'DELETE'
      });
      if (!res.ok) throw new Error('Failed to delete game.');
      await fetchGames();
    } catch (err) {
      alert(err.message || 'Error deleting game.');
    }
  };

  // Filtered & Sorted Games List
  const filteredGames = useMemo(() => {
    return games
      .filter((g) => {
        // Search filter
        if (searchQuery.trim()) {
          const q = searchQuery.toLowerCase();
          const matchName = (g.name || '').toLowerCase().includes(q);
          const matchDev = (g.developer || '').toLowerCase().includes(q);
          const matchGenre = (g.primary_genre || '').toLowerCase().includes(q);
          if (!matchName && !matchDev && !matchGenre) return false;
        }

        // Status filter
        if (statusFilter === 'analyzed' && !g.latest_prediction) return false;
        if (statusFilter === 'unanalyzed' && g.latest_prediction) return false;

        return true;
      })
      .sort((a, b) => {
        if (sortBy === 'newest') return (b.id || 0) - (a.id || 0);
        if (sortBy === 'name_asc') return (a.name || '').localeCompare(b.name || '');
        if (sortBy === 'price_desc') return (b.price || 0) - (a.price || 0);
        if (sortBy === 'hit_desc') {
          const probA = a.latest_prediction?.hit_probability || 0;
          const probB = b.latest_prediction?.hit_probability || 0;
          return probB - probA;
        }
        return 0;
      });
  }, [games, searchQuery, statusFilter, sortBy]);

  const getRatingBadgeClass = (ratingText) => {
    const r = (ratingText || '').toLowerCase();
    if (r.includes('overwhelmingly positive')) return 'badge-overwhelmingly-positive';
    if (r.includes('very positive') || r === 'positive') return 'badge-very-positive';
    if (r.includes('mostly positive')) return 'badge-mostly-positive';
    if (r.includes('mixed')) return 'badge-mixed';
    return 'badge-negative';
  };

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: '1.25rem' }}>
      {/* Top Header Card (Styled identical to Dataset Explorer header) */}
      <div className="surface-card" style={{ padding: '1.25rem 1.5rem' }}>
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: '1rem', marginBottom: '1.25rem' }}>
          <div style={{ display: 'flex', alignItems: 'center', gap: '10px' }}>
            <div
              style={{
                width: '38px',
                height: '38px',
                borderRadius: 'var(--radius-sm)',
                background: 'rgba(102, 192, 244, 0.15)',
                color: 'var(--primary)',
                display: 'flex',
                alignItems: 'center',
                justifyContent: 'center',
                flexShrink: 0
              }}
            >
              <Database size={20} />
            </div>
            <div>
              <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
                <h2 style={{ fontSize: '1.25rem', fontWeight: 800, color: '#fff', letterSpacing: '-0.01em' }}>
                  My Private Projects
                </h2>
              </div>
              <p style={{ fontSize: '0.8rem', color: 'var(--on-surface-variant)', marginTop: '2px' }}>
                Manage custom game concepts, edit metadata, and execute model forecasts
              </p>
            </div>
          </div>

          {/* Add New Game CTA Button */}
          <button
            type="button"
            onClick={onAddNewGame}
            className="btn-primary"
            style={{ padding: '8px 16px', fontSize: '0.85rem' }}
          >
            <Plus size={16} />
            <span>Add New Game</span>
          </button>
        </div>

        {/* Grouped Controls (Search, Status Filter, Sort) */}
        <div style={{ background: 'var(--surface-container-lowest)', padding: '1rem', borderRadius: 'var(--radius-sm)', border: '1px solid rgba(51, 65, 85, 0.5)', display: 'flex', flexDirection: 'column', gap: '0.85rem' }}>
          {/* Top Row: Status Tabs + Search Input */}
          <div style={{ display: 'flex', gap: '1rem', flexWrap: 'wrap', alignItems: 'center' }}>
            {/* Status Tabs */}
            <div className="segmented-nav" style={{ flexShrink: 0 }}>
              <button
                type="button"
                onClick={() => setStatusFilter('all')}
                className={`segmented-tab ${statusFilter === 'all' ? 'active' : ''}`}
                style={{ fontSize: '0.78rem', padding: '6px 12px' }}
              >
                All ({games.length})
              </button>
              <button
                type="button"
                onClick={() => setStatusFilter('analyzed')}
                className={`segmented-tab ${statusFilter === 'analyzed' ? 'active' : ''}`}
                style={{ fontSize: '0.78rem', padding: '6px 12px' }}
              >
                <span className="pulsating-dot" style={{ backgroundColor: 'var(--status-positive-bright)', width: '5px', height: '5px' }} />
                Analyzed ({games.filter((g) => g.latest_prediction).length})
              </button>
              <button
                type="button"
                onClick={() => setStatusFilter('unanalyzed')}
                className={`segmented-tab ${statusFilter === 'unanalyzed' ? 'active' : ''}`}
                style={{ fontSize: '0.78rem', padding: '6px 12px' }}
              >
                <span className="pulsating-dot" style={{ backgroundColor: 'var(--status-warning)', width: '5px', height: '5px' }} />
                Awaiting ({games.filter((g) => !g.latest_prediction).length})
              </button>
            </div>

            {/* Keyword Search */}
            <div style={{ position: 'relative', flex: 1, minWidth: '180px' }}>
              <Search
                size={15}
                style={{
                  position: 'absolute',
                  left: '12px',
                  top: '50%',
                  transform: 'translateY(-50%)',
                  color: 'var(--outline)',
                  pointerEvents: 'none'
                }}
              />
              <input
                type="text"
                placeholder="Search private games by title, developer, genre..."
                value={searchQuery}
                onChange={(e) => setSearchQuery(e.target.value)}
                style={{ paddingLeft: '34px', height: '34px', fontSize: '0.825rem' }}
              />
            </div>
          </div>
        </div>
      </div>

      {/* Error state */}
      {error && (
        <div style={{ background: 'var(--status-negative-bg)', border: '1px solid var(--status-negative-border)', padding: '12px 16px', borderRadius: 'var(--radius-sm)', display: 'flex', alignItems: 'center', gap: '10px', color: '#ffb4ab' }}>
          <AlertCircle size={18} />
          <span style={{ fontSize: '0.85rem' }}>{error}</span>
          <button onClick={() => fetchGames()} className="btn-secondary" style={{ marginLeft: 'auto', padding: '4px 10px', fontSize: '0.75rem' }}>
            Retry
          </button>
        </div>
      )}

      {/* Loading State */}
      {loading ? (
        <div style={{ textAlign: 'center', padding: '3.5rem 1rem' }}>
          <RefreshCw className="animate-spin" size={28} style={{ color: 'var(--primary)', margin: '0 auto 0.75rem' }} />
          <p style={{ color: 'var(--on-surface-variant)', fontSize: '0.85rem' }}>Loading private studio projects from SQLite...</p>
        </div>
      ) : games.length === 0 ? (
        /* When db is empty, do not show repetitive adding panel since '+ Add New Game' is already in header */
        null
      ) : filteredGames.length === 0 ? (
        /* Only shown if user has saved games but an active search query matches nothing */
        <div className="surface-card" style={{ padding: '2.5rem 1.5rem', textAlign: 'center', display: 'flex', flexDirection: 'column', alignItems: 'center', gap: '0.75rem' }}>
          <p style={{ fontSize: '0.85rem', color: 'var(--outline)' }}>
            No private projects match your search filter.
          </p>
          <button
            type="button"
            onClick={() => { setSearchQuery(''); setStatusFilter('all'); }}
            className="btn-secondary"
            style={{ padding: '6px 14px', fontSize: '0.78rem' }}
          >
            Reset Filters
          </button>
        </div>
      ) : (
        /* Games Grid (Modeled directly after Dataset Explorer card style) */
        <div
          style={{
            display: 'grid',
            gridTemplateColumns: 'repeat(auto-fill, minmax(290px, 1fr))',
            gap: '1rem'
          }}
        >
          {filteredGames.map((g) => {
            const isSelected = selectedGameId === g.id;
            const pred = g.latest_prediction;
            const isHit = pred ? pred.is_hit === 1 : null;
            const hitProbPct = pred ? ((pred.confidence_score ?? pred.hit_probability) * 100).toFixed(0) : null;
            const vibe = pred?.vibe_scores;

            // Platform support detection
            const rawPlats = g.platforms || 'windows';
            const plats = Array.isArray(rawPlats) ? rawPlats.join(';').toLowerCase() : String(rawPlats).toLowerCase();
            const hasWin = plats.includes('windows') || plats.includes('win');
            const hasMac = plats.includes('mac');
            const hasLinux = plats.includes('linux');

            return (
              <div
                key={g.id}
                onClick={() => onSelectGame(g)}
                className="surface-card surface-card-hover"
                style={{
                  padding: '1.15rem',
                  display: 'flex',
                  flexDirection: 'column',
                  justifyContent: 'space-between',
                  cursor: 'pointer',
                  borderColor: isSelected ? 'var(--primary)' : 'var(--outline-variant)',
                  boxShadow: isSelected
                    ? '0 0 20px rgba(102, 192, 244, 0.35), inset 0 0 0 1px var(--primary)'
                    : undefined,
                  transition: 'all 0.2s ease',
                  position: 'relative'
                }}
              >
                <div>
                  {/* Top Header: Title + Status Badge */}
                  <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-start', gap: '0.5rem', marginBottom: '0.5rem' }}>
                    <div>
                      {isSelected && (
                        <div style={{ marginBottom: '3px' }}>
                          <span style={{ fontSize: '0.62rem', background: 'var(--primary)', color: '#0b1326', padding: '1px 5px', borderRadius: '2px', fontWeight: 800 }}>
                            SELECTED
                          </span>
                        </div>
                      )}
                      <h3 style={{ fontSize: '1rem', fontWeight: 800, color: '#fff', lineHeight: 1.3, marginTop: '2px' }}>
                        {g.name}
                      </h3>
                    </div>

                    {/* 3-Tier Commercial Viability Badge */}
                    {pred ? (() => {
                      const tierMeta = getHitTierMeta(pred.is_hit, pred.prediction_label);
                      const TierIcon = pred.is_hit === 1 ? CheckCircle2 : (pred.is_hit === -1 ? AlertCircle : XCircle);
                      return (
                        <span
                          className={`badge-pill ${tierMeta.badgeClass}`}
                          style={{ fontSize: '0.68rem', padding: '2px 8px' }}
                        >
                          <TierIcon size={11} />
                          <span>{tierMeta.shortLabel} ({hitProbPct}%)</span>
                        </span>
                      );
                    })() : (
                      <span className="badge-pill badge-mixed" style={{ fontSize: '0.65rem', padding: '2px 7px' }}>
                        <Clock size={11} />
                        <span>UNANALYZED</span>
                      </span>
                    )}
                  </div>

                  {/* Metadata: Developer & Primary Genre */}
                  <p style={{ fontSize: '0.78rem', color: 'var(--outline)', marginBottom: '0.65rem' }}>
                    by <span style={{ color: 'var(--on-surface-variant)' }}>{g.developer}</span> • {g.primary_genre}
                  </p>

                  {/* Price & Rating & Platform Row */}
                  <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem', flexWrap: 'wrap', marginBottom: '0.65rem' }}>
                    {pred?.rating_tier && (
                      <span className={`badge-pill ${getRatingBadgeClass(pred.rating_tier)}`} style={{ padding: '2px 8px' }}>
                        {pred.rating_tier}
                      </span>
                    )}

                    {/* Price */}
                    <span className="font-mono" style={{ fontSize: '0.825rem', fontWeight: 700, color: g.price === 0 ? 'var(--status-positive-bright)' : '#fff' }}>
                      {g.price === 0 ? 'FREE' : `$${parseFloat(g.price).toFixed(2)}`}
                    </span>

                    {/* Platforms Icons */}
                    <div style={{ marginLeft: 'auto', display: 'flex', gap: '4px', color: 'var(--outline)' }}>
                      {hasWin && <Monitor size={13} title="Windows" style={{ color: 'var(--on-surface-variant)' }} />}
                      {hasMac && <Apple size={13} title="macOS" style={{ color: 'var(--on-surface-variant)' }} />}
                      {hasLinux && <Terminal size={13} title="Linux" style={{ color: 'var(--on-surface-variant)' }} />}
                    </div>
                  </div>

                  {/* Pitch description excerpt */}
                  {g.description && (
                    <p style={{ fontSize: '0.78rem', color: 'var(--on-surface-variant)', lineHeight: 1.4, marginBottom: '0.85rem', display: '-webkit-box', WebkitLineClamp: 2, WebkitBoxOrient: 'vertical', overflow: 'hidden' }}>
                      {g.description}
                    </p>
                  )}

                  {/* Narrative Signals Progress Bars (Modeled after Dataset Explorer) */}
                  {vibe ? (
                    <div style={{ background: '#0a0f1d', padding: '6px 8px', borderRadius: 'var(--radius-sm)', marginBottom: '0.85rem', border: '1px solid rgba(51, 65, 85, 0.6)' }}>
                      <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '0.7rem', color: 'var(--outline)', marginBottom: '4px' }}>
                        <span style={{ fontWeight: 600, color: 'var(--on-surface-variant)' }}>Narrative Signals:</span>
                        <span className="font-mono" style={{ color: '#fff', fontSize: '0.7rem' }}>
                          H {Number(vibe.hype_score ?? 0).toFixed(1)} • S {Number(vibe.story_score ?? 0).toFixed(1)} • N {Number(vibe.nostalgia_score ?? 0).toFixed(1)}
                        </span>
                      </div>

                      <div style={{ display: 'grid', gridTemplateColumns: 'repeat(3, 1fr)', gap: '5px' }}>
                        {/* Hype */}
                        <div style={{ height: '5px', background: '#1e293b', border: '1px solid #334155', borderRadius: '2px', overflow: 'hidden' }}>
                          <div
                            style={{
                              height: '100%',
                              width: `${Math.min(100, Math.max(0, (Number(vibe.hype_score ?? 0) / 10) * 100))}%`,
                              background: 'linear-gradient(90deg, #38bdf8 0%, #66c0f4 100%)',
                              boxShadow: '0 0 6px rgba(102, 192, 244, 0.4)'
                            }}
                          />
                        </div>

                        {/* Story */}
                        <div style={{ height: '5px', background: '#1e293b', border: '1px solid #334155', borderRadius: '2px', overflow: 'hidden' }}>
                          <div
                            style={{
                              height: '100%',
                              width: `${Math.min(100, Math.max(0, (Number(vibe.story_score ?? 0) / 10) * 100))}%`,
                              background: 'linear-gradient(90deg, #9333ea 0%, #c084fc 100%)',
                              boxShadow: '0 0 6px rgba(192, 132, 252, 0.4)'
                            }}
                          />
                        </div>

                        {/* Nostalgia */}
                        <div style={{ height: '5px', background: '#1e293b', border: '1px solid #334155', borderRadius: '2px', overflow: 'hidden' }}>
                          <div
                            style={{
                              height: '100%',
                              width: `${Math.min(100, Math.max(0, (Number(vibe.nostalgia_score ?? 0) / 10) * 100))}%`,
                              background: 'linear-gradient(90deg, #f59e0b 0%, #fbbf24 100%)',
                              boxShadow: '0 0 6px rgba(245, 158, 11, 0.4)'
                            }}
                          />
                        </div>
                      </div>
                    </div>
                  ) : (
                    <div style={{ background: '#0a0f1d', padding: '6px 8px', borderRadius: 'var(--radius-sm)', marginBottom: '0.85rem', border: '1px dashed rgba(51, 65, 85, 0.5)', textAlign: 'center' }}>
                      <span style={{ fontSize: '0.7rem', color: 'var(--outline)' }}>
                        Select & press Predict to evaluate narrative sentiment
                      </span>
                    </div>
                  )}
                </div>

                {/* Card Action Footer */}
                <div style={{ display: 'flex', gap: '8px', alignItems: 'center', borderTop: '1px solid rgba(51, 65, 85, 0.4)', paddingTop: '0.75rem', marginTop: '0.25rem' }}>
                  <button
                    type="button"
                    disabled={loadingPrediction}
                    onClick={(e) => {
                      e.stopPropagation();
                      onSelectGame(g);
                      onPredictGame(g.id);
                    }}
                    className={isSelected ? 'btn-primary' : 'btn-secondary'}
                    style={{ flex: 1, height: '32px', padding: '0 12px', fontSize: '0.8rem', display: 'flex', alignItems: 'center', justifyContent: 'center', gap: '6px' }}
                  >
                    {loadingPrediction && isSelected ? (
                      <RefreshCw size={13} className="animate-spin" />
                    ) : (
                      <Play size={13} />
                    )}
                    <span>{isSelected && loadingPrediction ? 'Forecasting...' : 'Predict'}</span>
                  </button>

                  <button
                    type="button"
                    onClick={(e) => {
                      e.stopPropagation();
                      onEditGame(g);
                    }}
                    className="btn-secondary"
                    style={{ width: '32px', height: '32px', padding: 0, display: 'flex', alignItems: 'center', justifyContent: 'center', flexShrink: 0 }}
                    title="Edit Game Details"
                  >
                    <Edit3 size={14} />
                  </button>

                  <button
                    type="button"
                    onClick={(e) => handleDeleteGame(e, g.id, g.name)}
                    className="btn-secondary"
                    style={{ width: '32px', height: '32px', padding: 0, display: 'flex', alignItems: 'center', justifyContent: 'center', flexShrink: 0, color: '#fb7185', borderColor: 'rgba(244, 63, 94, 0.3)' }}
                    title="Delete Project"
                  >
                    <Trash2 size={14} />
                  </button>
                </div>
              </div>
            );
          })}
        </div>
      )}
    </div>
  );
}