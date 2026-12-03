import React, { useState, useEffect } from 'react';
import {
  Search, Filter, Database, ArrowRight, RefreshCw, AlertCircle,
  ChevronLeft, ChevronRight, RotateCcw, X, Monitor, Apple, Terminal,
  CheckCircle2, XCircle, Tag, Sliders, BarChart2, BookOpen, Layers
} from 'lucide-react';
import { getHitTierMeta } from '../utils/tierUtils';

const API_BASE = import.meta.env.DEV ? 'http://127.0.0.1:8000' : '';

export default function DatasetExplorer({ onSelectGameForStudio }) {
  const [games, setGames] = useState([]);
  const [totalGames, setTotalGames] = useState(0);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);

  // Selected game for the inspection detail pane
  const [selectedGameForDetails, setSelectedGameForDetails] = useState(null);

  // Filters & Controls
  const [selectedSplit, setSelectedSplit] = useState('all'); // 'all' | 'train' | 'valid' | 'test'
  const [hitFilter, setHitFilter] = useState(''); // '' | '1' | '0'
  const [searchQuery, setSearchQuery] = useState('');
  const [selectedGenre, setSelectedGenre] = useState('');
  const [selectedRating, setSelectedRating] = useState('');
  const [selectedPriceBracket, setSelectedPriceBracket] = useState('');
  const [sortBy, setSortBy] = useState('reviews_desc');
  const [page, setPage] = useState(0);
  const pageSize = 12;

  // Metadata options & split counts
  const [genresList, setGenresList] = useState([]);
  const [splitCounts, setSplitCounts] = useState({
    all: 27810,
    train: 22248,
    valid: 2781,
    test: 2781
  });

  useEffect(() => {
    fetch(`${API_BASE}/metadata`)
      .then((res) => res.json())
      .then((data) => {
        if (data.primary_genres) {
          setGenresList(data.primary_genres);
        }
        if (data.split_counts) {
          setSplitCounts(data.split_counts);
        }
      })
      .catch((err) => console.warn('Metadata fetch notice:', err));
  }, []);

  // Listen for Escape key to close the inspection detail pane
  useEffect(() => {
    const handleKeyDown = (e) => {
      if (e.key === 'Escape' && selectedGameForDetails) {
        setSelectedGameForDetails(null);
      }
    };
    window.addEventListener('keydown', handleKeyDown);
    return () => window.removeEventListener('keydown', handleKeyDown);
  }, [selectedGameForDetails]);

  const fetchGames = () => {
    setLoading(true);
    setError(null);

    const params = new URLSearchParams({
      skip: (page * pageSize).toString(),
      limit: pageSize.toString()
    });

    if (searchQuery.trim()) params.append('query', searchQuery.trim());
    if (selectedGenre) params.append('genre', selectedGenre);
    if (selectedRating) params.append('rating_text', selectedRating);
    if (hitFilter !== '') params.append('is_hit', hitFilter);
    if (selectedSplit && selectedSplit !== 'all') params.append('split', selectedSplit);
    if (selectedPriceBracket) params.append('price_bracket', selectedPriceBracket);
    if (sortBy) params.append('sort_by', sortBy);

    fetch(`${API_BASE}/games?${params.toString()}`)
      .then((res) => {
        if (!res.ok) throw new Error(`HTTP error ${res.status}`);
        return res.json();
      })
      .then((data) => {
        setGames(data.games || []);
        setTotalGames(data.total || 0);
        setLoading(false);
      })
      .catch((err) => {
        console.error('Dataset fetch error:', err);
        setError(`Could not connect to FastAPI server at ${API_BASE}. Ensure backend is running.`);
        setLoading(false);
      });
  };

  useEffect(() => {
    fetchGames();
  }, [page, selectedSplit, hitFilter, selectedGenre, selectedRating, selectedPriceBracket, sortBy]);

  const handleSearchSubmit = (e) => {
    if (e) e.preventDefault();
    setPage(0);
    fetchGames();
  };

  const handleResetFilters = () => {
    setSelectedSplit('all');
    setHitFilter('');
    setSearchQuery('');
    setSelectedGenre('');
    setSelectedRating('');
    setSelectedPriceBracket('');
    setSortBy('reviews_desc');
    setPage(0);
  };

  const getRatingBadgeClass = (ratingText) => {
    const r = (ratingText || '').toLowerCase();
    if (r.includes('overwhelmingly positive')) return 'badge-overwhelmingly-positive';
    if (r.includes('very positive') || r === 'positive') return 'badge-very-positive';
    if (r.includes('mostly positive')) return 'badge-mostly-positive';
    if (r.includes('mixed')) return 'badge-mixed';
    return 'badge-negative';
  };

  const totalPages = Math.ceil(totalGames / pageSize);

  // Platform helpers for the inspection pane
  const getPlatformsList = (game) => {
    const raw = game.platforms || 'windows';
    const p = Array.isArray(raw) ? raw.join(';').toLowerCase() : String(raw).toLowerCase();
    return {
      windows: p.includes('win'),
      mac: p.includes('mac'),
      linux: p.includes('linux')
    };
  };

  const parseDelimited = (str) => {
    if (!str) return [];
    if (Array.isArray(str)) return str;
    return String(str).split(/[;,]/).map((s) => s.trim()).filter(Boolean);
  };

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: '1.25rem' }}>
      {/* Header Banner */}
      <div className="surface-card" style={{ padding: '1.25rem 1.5rem' }}>
        <div style={{ display: 'flex', alignItems: 'center', gap: '12px', marginBottom: '1.25rem' }}>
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
            <h2 style={{ fontSize: '1.25rem', fontWeight: 800, color: '#fff', letterSpacing: '-0.01em' }}>
              Games Database
            </h2>
            <p style={{ fontSize: '0.825rem', color: 'var(--on-surface-variant)' }}>
              Exploring <span className="font-mono" style={{ color: '#fff', fontWeight: 700 }}>{totalGames.toLocaleString()}</span> verified games releases across different platforms
            </p>
          </div>
        </div>

        {/* Grouped Controls Container */}
        <div
          style={{
            background: 'var(--surface-container-lowest)',
            padding: '1.25rem',
            borderRadius: 'var(--radius-sm)',
            border: '1px solid rgba(51, 65, 85, 0.5)',
            display: 'flex',
            flexDirection: 'column',
            gap: '1rem'
          }}
        >
          {/* Segmented Controls Row: Split Selector + Target Status */}
          <div style={{ display: 'flex', flexWrap: 'wrap', gap: '1.25rem', alignItems: 'center' }}>
            {/* Split Filter Segmented Tabs */}
            <div style={{ display: 'flex', alignItems: 'center', gap: '8px', flexWrap: 'wrap' }}>
              <span style={{ fontSize: '0.72rem', fontWeight: 700, color: 'var(--outline)', textTransform: 'uppercase', letterSpacing: '0.05em' }}>
                Split:
              </span>
              <div className="segmented-nav" style={{ flexShrink: 0 }}>
                <button
                  type="button"
                  onClick={() => { setSelectedSplit('all'); setPage(0); }}
                  className={`segmented-tab ${selectedSplit === 'all' ? 'active' : ''}`}
                  style={{ fontSize: '0.76rem', padding: '5px 12px' }}
                >
                  All Splits ({splitCounts.all ? splitCounts.all.toLocaleString() : '27,810'})
                </button>
                <button
                  type="button"
                  onClick={() => { setSelectedSplit('train'); setPage(0); }}
                  className={`segmented-tab ${selectedSplit === 'train' ? 'active' : ''}`}
                  style={{ fontSize: '0.76rem', padding: '5px 12px' }}
                >
                  <span className="pulsating-dot" style={{ backgroundColor: '#38bdf8', width: '5px', height: '5px' }} />
                  Training ({splitCounts.train ? splitCounts.train.toLocaleString() : '22,248'})
                </button>
                <button
                  type="button"
                  onClick={() => { setSelectedSplit('valid'); setPage(0); }}
                  className={`segmented-tab ${selectedSplit === 'valid' ? 'active' : ''}`}
                  style={{ fontSize: '0.76rem', padding: '5px 12px' }}
                >
                  <span className="pulsating-dot" style={{ backgroundColor: '#c084fc', width: '5px', height: '5px' }} />
                  Validation ({splitCounts.valid ? splitCounts.valid.toLocaleString() : '2,781'})
                </button>
                <button
                  type="button"
                  onClick={() => { setSelectedSplit('test'); setPage(0); }}
                  className={`segmented-tab ${selectedSplit === 'test' ? 'active' : ''}`}
                  style={{ fontSize: '0.76rem', padding: '5px 12px' }}
                >
                  <span className="pulsating-dot" style={{ backgroundColor: '#fbbf24', width: '5px', height: '5px' }} />
                  Testing ({splitCounts.test ? splitCounts.test.toLocaleString() : '2,781'})
                </button>
              </div>
            </div>

            {/* Hit/Flop Segmented Controls */}
            <div style={{ display: 'flex', alignItems: 'center', gap: '8px', flexWrap: 'wrap' }}>
              <span style={{ fontSize: '0.72rem', fontWeight: 700, color: 'var(--outline)', textTransform: 'uppercase', letterSpacing: '0.05em' }}>
                Target:
              </span>
              <div className="segmented-nav" style={{ flexShrink: 0 }}>
                <button
                  type="button"
                  onClick={() => { setHitFilter(''); setPage(0); }}
                  className={`segmented-tab ${hitFilter === '' ? 'active' : ''}`}
                  style={{ fontSize: '0.76rem', padding: '5px 12px' }}
                >
                  All Releases
                </button>
                <button
                  type="button"
                  onClick={() => { setHitFilter('1'); setPage(0); }}
                  className={`segmented-tab ${hitFilter === '1' ? 'active' : ''}`}
                  style={{ fontSize: '0.76rem', padding: '5px 12px' }}
                >
                  <span className="pulsating-dot" style={{ backgroundColor: 'var(--status-positive-bright)', width: '5px', height: '5px' }} />
                  Hits (≥80%)
                </button>
                <button
                  type="button"
                  onClick={() => { setHitFilter('-1'); setPage(0); }}
                  className={`segmented-tab ${hitFilter === '-1' ? 'active' : ''}`}
                  style={{ fontSize: '0.76rem', padding: '5px 12px' }}
                >
                  <span className="pulsating-dot" style={{ backgroundColor: '#fbbf24', width: '5px', height: '5px' }} />
                  Mixed (60–79%)
                </button>
                <button
                  type="button"
                  onClick={() => { setHitFilter('0'); setPage(0); }}
                  className={`segmented-tab ${hitFilter === '0' ? 'active' : ''}`}
                  style={{ fontSize: '0.76rem', padding: '5px 12px' }}
                >
                  <span className="pulsating-dot" style={{ backgroundColor: 'var(--status-negative-bright)', width: '5px', height: '5px' }} />
                  Flops (&lt;60%)
                </button>
              </div>
            </div>
          </div>

          {/* Search Row */}
          <div style={{ display: 'flex', gap: '0.75rem', flexWrap: 'wrap', alignItems: 'center' }}>
            <div style={{ position: 'relative', flex: 1, minWidth: '220px' }}>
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
                placeholder="Search releases by title, developer, publisher..."
                value={searchQuery}
                onChange={(e) => setSearchQuery(e.target.value)}
                onKeyDown={(e) => { if (e.key === 'Enter') handleSearchSubmit(e); }}
                style={{ paddingLeft: '34px', height: '36px' }}
              />
            </div>

            <button
              type="button"
              onClick={handleSearchSubmit}
              className="btn-primary"
              style={{ height: '36px', padding: '0 16px', fontSize: '0.85rem' }}
            >
              <Search size={14} /> Filter
            </button>
          </div>

          {/* Dropdown Filters Grid */}
          <div
            style={{
              display: 'grid',
              gridTemplateColumns: 'repeat(auto-fit, minmax(160px, 1fr))',
              gap: '0.75rem',
              alignItems: 'end'
            }}
          >
            {/* Genre Filter */}
            <div>
              <label style={{ fontSize: '0.72rem', color: 'var(--outline)', fontWeight: 600, display: 'block', marginBottom: '3px' }}>
                Primary Genre
              </label>
              <select
                value={selectedGenre}
                onChange={(e) => { setSelectedGenre(e.target.value); setPage(0); }}
                style={{ height: '34px', fontSize: '0.8rem', padding: '4px 10px' }}
              >
                <option value="">All Genres</option>
                {genresList.map((g) => (
                  <option key={g} value={g}>{g}</option>
                ))}
              </select>
            </div>

            {/* Rating Tier Filter */}
            <div>
              <label style={{ fontSize: '0.72rem', color: 'var(--outline)', fontWeight: 600, display: 'block', marginBottom: '3px' }}>
                Community Tier
              </label>
              <select
                value={selectedRating}
                onChange={(e) => { setSelectedRating(e.target.value); setPage(0); }}
                style={{ height: '34px', fontSize: '0.8rem', padding: '4px 10px' }}
              >
                <option value="">All Rating Tiers</option>
                <option value="Overwhelmingly Positive">Overwhelmingly Positive (95%+)</option>
                <option value="Very Positive">Very Positive (80-94%)</option>
                <option value="Positive">Positive</option>
                <option value="Mostly Positive">Mostly Positive (70-79%)</option>
                <option value="Mixed">Mixed (40-69%)</option>
                <option value="Mostly Negative">Mostly Negative (20-39%)</option>
                <option value="Overwhelmingly Negative">Overwhelmingly Negative (&lt;20%)</option>
              </select>
            </div>

            {/* Price Bracket Filter */}
            <div>
              <label style={{ fontSize: '0.72rem', color: 'var(--outline)', fontWeight: 600, display: 'block', marginBottom: '3px' }}>
                Price Bracket
              </label>
              <select
                value={selectedPriceBracket}
                onChange={(e) => { setSelectedPriceBracket(e.target.value); setPage(0); }}
                style={{ height: '34px', fontSize: '0.8rem', padding: '4px 10px' }}
              >
                <option value="">All Price Tiers</option>
                <option value="free">Free to Play ($0.00)</option>
                <option value="budget">Budget (&lt;$10.00)</option>
                <option value="mid">Mid-Tier ($10.00 - $29.99)</option>
                <option value="premium">Premium ($30.00+)</option>
              </select>
            </div>

            {/* Sort Filter */}
            <div>
              <label style={{ fontSize: '0.72rem', color: 'var(--outline)', fontWeight: 600, display: 'block', marginBottom: '3px' }}>
                Sort By
              </label>
              <select
                value={sortBy}
                onChange={(e) => { setSortBy(e.target.value); setPage(0); }}
                style={{ height: '34px', fontSize: '0.8rem', padding: '4px 10px' }}
              >
                <option value="reviews_desc">Most Community Reviews</option>
                <option value="approval_desc">Highest Approval %</option>
                <option value="approval_asc">Lowest Approval %</option>
                <option value="price_desc">Price: High to Low</option>
                <option value="price_asc">Price: Low to High</option>
                <option value="hype_desc">Highest Hype Signal</option>
                <option value="story_desc">Highest Story Depth</option>
                <option value="nostalgia_desc">Highest Nostalgia</option>
                <option value="appid_asc">AppID (Ascending)</option>
              </select>
            </div>

            {/* Reset Filter Button */}
            <div>
              <button
                type="button"
                onClick={handleResetFilters}
                className="btn-secondary"
                style={{ height: '34px', width: '100%', fontSize: '0.8rem', padding: '0 12px' }}
                title="Reset all filters to defaults"
              >
                <RotateCcw size={13} />
                <span>Reset Filters</span>
              </button>
            </div>
          </div>
        </div>
      </div>

      {/* Error state */}
      {error && (
        <div style={{ background: 'var(--status-negative-bg)', border: '1px solid var(--status-negative-border)', padding: '1rem', borderRadius: 'var(--radius-sm)', display: 'flex', alignItems: 'center', gap: '0.75rem', color: '#ffb4ab' }}>
          <AlertCircle size={18} />
          <span style={{ fontSize: '0.85rem' }}>{error}</span>
          <button onClick={fetchGames} className="btn-secondary" style={{ marginLeft: 'auto', padding: '4px 10px', fontSize: '0.75rem' }}>
            Retry
          </button>
        </div>
      )}

      {/* Loading state */}
      {loading ? (
        <div style={{ textAlign: 'center', padding: '4rem 1rem' }}>
          <RefreshCw className="animate-spin" size={30} style={{ color: 'var(--primary)', margin: '0 auto 1rem' }} />
          <p style={{ color: 'var(--on-surface-variant)', fontSize: '0.9rem' }}>Loading releases from dataset archive...</p>
        </div>
      ) : games.length === 0 ? (
        <div className="surface-card" style={{ padding: '3.5rem 1.5rem', textAlign: 'center', display: 'flex', flexDirection: 'column', alignItems: 'center', gap: '1rem' }}>
          <Database size={36} style={{ color: 'var(--outline)' }} />
          <div>
            <h3 style={{ fontSize: '1.1rem', fontWeight: 700, color: '#fff', marginBottom: '4px' }}>
              No Releases Found
            </h3>
            <p style={{ fontSize: '0.85rem', color: 'var(--outline)' }}>
              No games matched your current filter criteria across the {selectedSplit === 'all' ? '27,810' : selectedSplit} records.
            </p>
          </div>
          <button
            type="button"
            onClick={handleResetFilters}
            className="btn-primary"
            style={{ padding: '8px 16px', fontSize: '0.85rem' }}
          >
            <RotateCcw size={14} /> Reset All Filters
          </button>
        </div>
      ) : (
        <>
          {/* Games Grid (Clicking a card opens the Game Information Pane) */}
          <div className="grid-cards">
            {games.map((g) => {
              const isSelected = selectedGameForDetails?.appid === g.appid;
              return (
                <div
                  key={g.appid}
                  onClick={() => setSelectedGameForDetails(g)}
                  className="surface-card surface-card-hover"
                  style={{
                    padding: '1.25rem',
                    display: 'flex',
                    flexDirection: 'column',
                    justifyContent: 'space-between',
                    cursor: 'pointer',
                    transition: 'all 0.2s ease',
                    borderColor: isSelected ? 'var(--primary)' : undefined,
                    boxShadow: isSelected ? '0 0 20px rgba(102, 192, 244, 0.35)' : undefined
                  }}
                >
                  <div>
                    {/* Header: AppID + Hit Badge */}
                    <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-start', gap: '0.5rem', marginBottom: '0.5rem' }}>
                      <div>
                        <div style={{ display: 'flex', alignItems: 'center', gap: '6px', marginBottom: '2px' }}>
                          <span className="font-mono" style={{ fontSize: '0.68rem', color: isSelected ? 'var(--primary)' : 'var(--outline)', fontWeight: 600 }}>
                            APPID: {g.appid}
                          </span>
                        </div>
                        <h3 style={{ fontSize: '1rem', fontWeight: 700, color: '#fff', lineHeight: 1.3 }}>
                          {g.name}
                        </h3>
                      </div>
                      {(() => {
                        const meta = getHitTierMeta(g.is_hit);
                        return (
                          <span
                            className={`badge-pill ${meta.badgeClass}`}
                            style={{ fontSize: '0.68rem', padding: '2px 8px', flexShrink: 0 }}
                          >
                            {meta.shortLabel}
                          </span>
                        );
                      })()}
                    </div>

                    <p style={{ fontSize: '0.78rem', color: 'var(--outline)', marginBottom: '0.75rem' }}>
                      by <span style={{ color: 'var(--on-surface-variant)' }}>{g.developer}</span> • {g.primary_genre}
                    </p>

                    <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem', flexWrap: 'wrap', marginBottom: '0.75rem' }}>
                      <span className={`badge-pill ${getRatingBadgeClass(g.rating_text)}`} style={{ padding: '2px 8px' }}>
                        {g.rating_text}
                      </span>
                      <span className="font-mono" style={{ fontSize: '0.78rem', color: 'var(--on-surface-variant)' }}>
                        {(g.approval_rate * 100).toFixed(1)}% ({g.total_reviews.toLocaleString()} revs)
                      </span>
                      <span className="font-mono" style={{ marginLeft: 'auto', fontSize: '0.85rem', fontWeight: 700, color: g.price === 0 ? 'var(--status-positive-bright)' : '#fff' }}>
                        {g.price === 0 ? 'FREE' : `$${parseFloat(g.price).toFixed(2)}`}
                      </span>
                    </div>

                    {g.short_description && (
                      <p style={{ fontSize: '0.8rem', color: 'var(--on-surface-variant)', lineHeight: 1.4, marginBottom: '1rem', display: '-webkit-box', WebkitLineClamp: 3, WebkitBoxOrient: 'vertical', overflow: 'hidden' }}>
                        {g.short_description}
                      </p>
                    )}

                    {/* High-Contrast Clear Progress Bars for Narrative Signals */}
                    <div style={{ background: '#0a0f1d', padding: '8px 10px', borderRadius: 'var(--radius-sm)', marginBottom: '1rem', border: '1px solid rgba(51, 65, 85, 0.6)' }}>
                      <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '0.72rem', color: 'var(--outline)', marginBottom: '6px' }}>
                        <span style={{ fontWeight: 600, color: 'var(--on-surface-variant)' }}>Narrative Signals:</span>
                        <span className="font-mono" style={{ color: '#fff', fontSize: '0.72rem' }}>
                          H {g.hype_score.toFixed(1)} • S {g.story_score.toFixed(1)} • N {g.nostalgia_score.toFixed(1)}
                        </span>
                      </div>

                      <div style={{ display: 'grid', gridTemplateColumns: 'repeat(3, 1fr)', gap: '6px' }}>
                        {/* Hype Meter */}
                        <div>
                          <div style={{ height: '6px', background: '#1e293b', border: '1px solid #334155', borderRadius: '3px', overflow: 'hidden' }}>
                            <div
                              style={{
                                height: '100%',
                                width: `${(g.hype_score / 10) * 100}%`,
                                background: 'linear-gradient(90deg, #38bdf8 0%, #66c0f4 100%)',
                                borderRadius: '2px',
                                boxShadow: '0 0 6px rgba(102, 192, 244, 0.4)'
                              }}
                              title={`Hype: ${g.hype_score.toFixed(1)} / 10.0`}
                            />
                          </div>
                        </div>

                        {/* Story Meter */}
                        <div>
                          <div style={{ height: '6px', background: '#1e293b', border: '1px solid #334155', borderRadius: '3px', overflow: 'hidden' }}>
                            <div
                              style={{
                                height: '100%',
                                width: `${(g.story_score / 10) * 100}%`,
                                background: 'linear-gradient(90deg, #9333ea 0%, #c084fc 100%)',
                                borderRadius: '2px',
                                boxShadow: '0 0 6px rgba(192, 132, 252, 0.4)'
                              }}
                              title={`Story: ${g.story_score.toFixed(1)} / 10.0`}
                            />
                          </div>
                        </div>

                        {/* Nostalgia Meter */}
                        <div>
                          <div style={{ height: '6px', background: '#1e293b', border: '1px solid #334155', borderRadius: '3px', overflow: 'hidden' }}>
                            <div
                              style={{
                                height: '100%',
                                width: `${(g.nostalgia_score / 10) * 100}%`,
                                background: 'linear-gradient(90deg, #d97706 0%, #fbbf24 100%)',
                                borderRadius: '2px',
                                boxShadow: '0 0 6px rgba(251, 191, 36, 0.4)'
                              }}
                              title={`Nostalgia: ${g.nostalgia_score.toFixed(1)} / 10.0`}
                            />
                          </div>
                        </div>
                      </div>
                    </div>
                  </div>

                  <div style={{ display: 'flex', gap: '8px', alignItems: 'center' }}>
                    <button
                      type="button"
                      onClick={(e) => {
                        e.stopPropagation();
                        setSelectedGameForDetails(g);
                      }}
                      className="btn-secondary"
                      style={{ flex: 1, fontSize: '0.8rem', padding: '7px 10px', justifyContent: 'center' }}
                    >
                      <BookOpen size={13} />
                      <span>View Details</span>
                    </button>

                    {onSelectGameForStudio && (
                      <button
                        type="button"
                        onClick={(e) => {
                          e.stopPropagation();
                          onSelectGameForStudio(g);
                        }}
                        className="btn-primary"
                        style={{ fontSize: '0.8rem', padding: '7px 12px', justifyContent: 'center' }}
                        title="Load into Developer Studio"
                      >
                        <ArrowRight size={13} />
                      </button>
                    )}
                  </div>
                </div>
              );
            })}
          </div>

          {/* Pagination Footer */}
          {totalPages > 1 && (
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginTop: '1rem', padding: '0.85rem 1.25rem', background: 'var(--surface-container-low)', borderRadius: 'var(--radius-sm)', border: '1px solid var(--outline-variant)' }}>
              <p className="font-mono" style={{ fontSize: '0.8rem', color: 'var(--on-surface-variant)' }}>
                Page <span style={{ color: '#fff', fontWeight: 600 }}>{page + 1}</span> of <span style={{ color: '#fff', fontWeight: 600 }}>{totalPages}</span> ({totalGames.toLocaleString()} releases)
              </p>
              <div style={{ display: 'flex', gap: '0.5rem' }}>
                <button
                  disabled={page === 0}
                  onClick={() => setPage(p => Math.max(0, p - 1))}
                  className="btn-secondary"
                  style={{ opacity: page === 0 ? 0.4 : 1, cursor: page === 0 ? 'not-allowed' : 'pointer', padding: '5px 10px', fontSize: '0.78rem' }}
                >
                  <ChevronLeft size={14} /> Previous
                </button>
                <button
                  disabled={page >= totalPages - 1}
                  onClick={() => setPage(p => p + 1)}
                  className="btn-secondary"
                  style={{ opacity: page >= totalPages - 1 ? 0.4 : 1, cursor: page >= totalPages - 1 ? 'not-allowed' : 'pointer', padding: '5px 10px', fontSize: '0.78rem' }}
                >
                  Next <ChevronRight size={14} />
                </button>
              </div>
            </div>
          )}
        </>
      )}

      {/* =========================================================================
          Detailed Game Inspection Pane (Slide-over Drawer with Backdrop Blur)
          ========================================================================= */}
      {selectedGameForDetails && (() => {
        const d = selectedGameForDetails;
        const plats = getPlatformsList(d);
        const genres = parseDelimited(d.genres);
        const categories = parseDelimited(d.categories);
        const tags = parseDelimited(d.steamspy_tags);
        const descriptionText = d.clean_description || d.short_description || 'No detailed store pitch description available.';

        return (
          <>
            {/* Backdrop Overlay */}
            <div
              onClick={() => setSelectedGameForDetails(null)}
              style={{
                position: 'fixed',
                inset: 0,
                background: 'rgba(11, 19, 38, 0.75)',
                backdropFilter: 'blur(8px)',
                zIndex: 90,
                transition: 'opacity 0.2s ease'
              }}
            />

            {/* Slide-over Inspection Pane */}
            <aside
              role="dialog"
              aria-modal="true"
              aria-labelledby="game-detail-title"
              style={{
                position: 'fixed',
                top: 0,
                right: 0,
                width: 'min(580px, 100vw)',
                height: '100vh',
                background: '#0b1326',
                borderLeft: '1px solid rgba(102, 192, 244, 0.35)',
                boxShadow: '-12px 0 40px rgba(0, 0, 0, 0.7)',
                zIndex: 100,
                display: 'flex',
                flexDirection: 'column',
                overflowY: 'auto'
              }}
            >
              {/* Pane Sticky Header */}
              <div
                style={{
                  padding: '1.5rem',
                  borderBottom: '1px solid rgba(51, 65, 85, 0.5)',
                  background: 'linear-gradient(180deg, #131b2e 0%, #0b1326 100%)',
                  position: 'sticky',
                  top: 0,
                  zIndex: 20
                }}
              >
                <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '0.85rem' }}>
                  <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
                    <span className="font-mono" style={{ fontSize: '0.75rem', color: 'var(--primary)', fontWeight: 700, letterSpacing: '0.04em' }}>
                      APPID: {d.appid}
                    </span>
                    {(() => {
                      const dMeta = getHitTierMeta(d.is_hit);
                      const Icon = d.is_hit === 1 ? CheckCircle2 : (d.is_hit === -1 ? AlertCircle : XCircle);
                      return (
                        <span
                          className={`badge-pill ${dMeta.badgeClass}`}
                          style={{ fontSize: '0.7rem', padding: '2px 8px' }}
                        >
                          <Icon size={12} />
                          <span>{dMeta.bannerLabel}</span>
                        </span>
                      );
                    })()}
                  </div>

                  <button
                    type="button"
                    onClick={() => setSelectedGameForDetails(null)}
                    className="btn-secondary"
                    style={{ width: '32px', height: '32px', padding: 0, display: 'flex', alignItems: 'center', justifyContent: 'center' }}
                    title="Close details (Esc)"
                  >
                    <X size={16} />
                  </button>
                </div>

                <h2 id="game-detail-title" style={{ fontSize: '1.45rem', fontWeight: 800, color: '#fff', lineHeight: 1.25, marginBottom: '6px' }}>
                  {d.name}
                </h2>

                <p style={{ fontSize: '0.825rem', color: 'var(--outline)', lineHeight: 1.4 }}>
                  by <span style={{ color: '#fff', fontWeight: 600 }}>{d.developer}</span>
                  {d.publisher && d.publisher !== d.developer && (
                    <span> • Published by <span style={{ color: 'var(--on-surface-variant)' }}>{d.publisher}</span></span>
                  )}
                  {d.release_date && (
                    <span> • {d.release_date}</span>
                  )}
                </p>
              </div>

              {/* Pane Scrollable Content */}
              <div style={{ padding: '1.5rem', display: 'flex', flexDirection: 'column', gap: '1.5rem', flex: 1 }}>
                {/* 1. Commercial Performance & Reception Strip */}
                <div style={{ background: '#101726', padding: '1.15rem', borderRadius: 'var(--radius-sm)', border: '1px solid rgba(51, 65, 85, 0.5)' }}>
                  <h4 style={{ fontSize: '0.78rem', fontWeight: 700, color: 'var(--outline)', textTransform: 'uppercase', letterSpacing: '0.05em', marginBottom: '0.85rem', display: 'flex', alignItems: 'center', gap: '6px' }}>
                    <BarChart2 size={14} style={{ color: 'var(--primary)' }} />
                    <span>Game Overview</span>
                  </h4>

                  <div style={{ display: 'grid', gridTemplateColumns: 'repeat(2, 1fr)', gap: '1rem' }}>
                    {/* Launch Price */}
                    <div>
                      <span style={{ fontSize: '0.7rem', color: 'var(--outline)', display: 'block', marginBottom: '2px' }}>
                        Base Retail Price
                      </span>
                      <span className="font-mono" style={{ fontSize: '1.15rem', fontWeight: 800, color: d.price === 0 ? 'var(--status-positive-bright)' : '#fff' }}>
                        {d.price === 0 ? 'FREE TO PLAY' : `$${parseFloat(d.price).toFixed(2)} USD`}
                      </span>
                    </div>

                    {/* Community Rating Tier */}
                    <div>
                      <span style={{ fontSize: '0.7rem', color: 'var(--outline)', display: 'block', marginBottom: '4px' }}>
                        Steam Community Tier
                      </span>
                      <span className={`badge-pill ${getRatingBadgeClass(d.rating_text)}`} style={{ padding: '3px 8px', fontSize: '0.75rem' }}>
                        {d.rating_text}
                      </span>
                    </div>

                    {/* Approval Rate */}
                    <div>
                      <span style={{ fontSize: '0.7rem', color: 'var(--outline)', display: 'block', marginBottom: '2px' }}>
                        Approval Rate
                      </span>
                      <span className="font-mono" style={{ fontSize: '1.1rem', fontWeight: 800, color: 'var(--primary)' }}>
                        {(d.approval_rate * 100).toFixed(1)}%
                      </span>
                      <span style={{ fontSize: '0.7rem', color: 'var(--outline)', display: 'block' }}>
                        ({d.total_reviews.toLocaleString()} total reviews)
                      </span>
                    </div>

                    {/* Platform Support */}
                    <div>
                      <span style={{ fontSize: '0.7rem', color: 'var(--outline)', display: 'block', marginBottom: '4px' }}>
                        Operating Systems
                      </span>
                      <div style={{ display: 'flex', gap: '6px', alignItems: 'center', color: '#fff' }}>
                        {plats.windows && (
                          <span style={{ display: 'inline-flex', alignItems: 'center', gap: '4px', fontSize: '0.75rem', background: '#1e293b', padding: '3px 7px', borderRadius: '3px', color: '#38bdf8' }}>
                            <Monitor size={12} /> Win
                          </span>
                        )}
                        {plats.mac && (
                          <span style={{ display: 'inline-flex', alignItems: 'center', gap: '4px', fontSize: '0.75rem', background: '#1e293b', padding: '3px 7px', borderRadius: '3px', color: '#e2e8f0' }}>
                            <Apple size={12} /> Mac
                          </span>
                        )}
                        {plats.linux && (
                          <span style={{ display: 'inline-flex', alignItems: 'center', gap: '4px', fontSize: '0.75rem', background: '#1e293b', padding: '3px 7px', borderRadius: '3px', color: '#fbbf24' }}>
                            <Terminal size={12} /> Linux
                          </span>
                        )}
                      </div>
                    </div>
                  </div>

                  {/* Reviews Ratio Visual Bar */}
                  {d.positive_ratings !== undefined && (
                    <div style={{ marginTop: '1rem', borderTop: '1px solid rgba(51, 65, 85, 0.4)', paddingTop: '0.85rem' }}>
                      <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '0.72rem', color: 'var(--outline)', marginBottom: '5px' }}>
                        <span style={{ color: 'var(--status-positive-bright)' }}>
                          Positive: {d.positive_ratings ? d.positive_ratings.toLocaleString() : 'N/A'}
                        </span>
                        <span style={{ color: '#fb7185' }}>
                          Negative: {d.negative_ratings !== undefined ? d.negative_ratings.toLocaleString() : (d.total_reviews - d.positive_ratings).toLocaleString()}
                        </span>
                      </div>
                      <div style={{ height: '6px', background: '#f43f5e', borderRadius: '3px', overflow: 'hidden' }}>
                        <div
                          style={{
                            height: '100%',
                            width: `${(d.approval_rate || 0) * 100}%`,
                            background: '#10b981'
                          }}
                        />
                      </div>
                    </div>
                  )}
                </div>

                {/* 2. Qualitative Narrative Signals */}
                <div style={{ background: '#101726', padding: '1.15rem', borderRadius: 'var(--radius-sm)', border: '1px solid rgba(51, 65, 85, 0.5)' }}>
                  <h4 style={{ fontSize: '0.78rem', fontWeight: 700, color: 'var(--outline)', textTransform: 'uppercase', letterSpacing: '0.05em', marginBottom: '0.85rem', display: 'flex', alignItems: 'center', gap: '6px' }}>
                    <Sliders size={14} style={{ color: 'var(--primary)' }} />
                    <span>Description Sentiment</span>
                  </h4>

                  <div style={{ display: 'flex', flexDirection: 'column', gap: '0.85rem' }}>
                    {/* Hype Score */}
                    <div>
                      <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '0.78rem', marginBottom: '4px' }}>
                        <span style={{ fontWeight: 600, color: '#fff' }}>Hype Score (Viral & Community Excitement)</span>
                        <span className="font-mono" style={{ color: '#38bdf8', fontWeight: 700 }}>
                          {d.hype_score.toFixed(1)} / 10.0
                        </span>
                      </div>
                      <div style={{ height: '7px', background: '#1e293b', border: '1px solid #334155', borderRadius: '3px', overflow: 'hidden' }}>
                        <div
                          style={{
                            height: '100%',
                            width: `${(d.hype_score / 10) * 100}%`,
                            background: 'linear-gradient(90deg, #38bdf8 0%, #66c0f4 100%)',
                            boxShadow: '0 0 6px rgba(102, 192, 244, 0.4)'
                          }}
                        />
                      </div>
                    </div>

                    {/* Story Score */}
                    <div>
                      <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '0.78rem', marginBottom: '4px' }}>
                        <span style={{ fontWeight: 600, color: '#fff' }}>Story Score (Narrative Depth & Lore)</span>
                        <span className="font-mono" style={{ color: '#c084fc', fontWeight: 700 }}>
                          {d.story_score.toFixed(1)} / 10.0
                        </span>
                      </div>
                      <div style={{ height: '7px', background: '#1e293b', border: '1px solid #334155', borderRadius: '3px', overflow: 'hidden' }}>
                        <div
                          style={{
                            height: '100%',
                            width: `${(d.story_score / 10) * 100}%`,
                            background: 'linear-gradient(90deg, #9333ea 0%, #c084fc 100%)',
                            boxShadow: '0 0 6px rgba(192, 132, 252, 0.4)'
                          }}
                        />
                      </div>
                    </div>

                    {/* Nostalgia Score */}
                    <div>
                      <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '0.78rem', marginBottom: '4px' }}>
                        <span style={{ fontWeight: 600, color: '#fff' }}>Nostalgia Score (Retro & Classic Heritage)</span>
                        <span className="font-mono" style={{ color: '#fbbf24', fontWeight: 700 }}>
                          {d.nostalgia_score.toFixed(1)} / 10.0
                        </span>
                      </div>
                      <div style={{ height: '7px', background: '#1e293b', border: '1px solid #334155', borderRadius: '3px', overflow: 'hidden' }}>
                        <div
                          style={{
                            height: '100%',
                            width: `${(d.nostalgia_score / 10) * 100}%`,
                            background: 'linear-gradient(90deg, #d97706 0%, #fbbf24 100%)',
                            boxShadow: '0 0 6px rgba(251, 191, 36, 0.4)'
                          }}
                        />
                      </div>
                    </div>
                  </div>
                </div>

                {/* 3. Taxonomy & Classifications */}
                <div style={{ background: '#101726', padding: '1.15rem', borderRadius: 'var(--radius-sm)', border: '1px solid rgba(51, 65, 85, 0.5)' }}>
                  <h4 style={{ fontSize: '0.78rem', fontWeight: 700, color: 'var(--outline)', textTransform: 'uppercase', letterSpacing: '0.05em', marginBottom: '0.85rem', display: 'flex', alignItems: 'center', gap: '6px' }}>
                    <Tag size={14} style={{ color: 'var(--primary)' }} />
                    <span>Features</span>
                  </h4>

                  {/* Genres */}
                  <div style={{ marginBottom: '1rem' }}>
                    <span style={{ fontSize: '0.72rem', color: 'var(--outline)', display: 'block', marginBottom: '6px' }}>
                      Primary & Sub-Genres:
                    </span>
                    <div style={{ display: 'flex', flexWrap: 'wrap', gap: '6px' }}>
                      <span className="tag-chip active" style={{ padding: '3px 8px', fontSize: '0.75rem', fontWeight: 700 }}>
                        {d.primary_genre} (PRIMARY)
                      </span>
                      {genres.filter(g => g.toLowerCase() !== d.primary_genre.toLowerCase()).map(g => (
                        <span key={g} className="tag-chip" style={{ padding: '3px 8px', fontSize: '0.75rem' }}>
                          {g}
                        </span>
                      ))}
                    </div>
                  </div>

                  {/* Categories / Features */}
                  {categories.length > 0 && (
                    <div style={{ marginBottom: '1rem' }}>
                      <span style={{ fontSize: '0.72rem', color: 'var(--outline)', display: 'block', marginBottom: '6px' }}>
                        Steam Supported Features ({categories.length}):
                      </span>
                      <div style={{ display: 'flex', flexWrap: 'wrap', gap: '5px' }}>
                        {categories.map(c => (
                          <span key={c} style={{ background: '#1e293b', color: '#c7d5e0', padding: '3px 8px', borderRadius: '3px', fontSize: '0.72rem', border: '1px solid #334155' }}>
                            {c}
                          </span>
                        ))}
                      </div>
                    </div>
                  )}

                  {/* Tags */}
                  {tags.length > 0 && (
                    <div>
                      <span style={{ fontSize: '0.72rem', color: 'var(--outline)', display: 'block', marginBottom: '6px' }}>
                        Community SteamSpy Tags ({tags.length}):
                      </span>
                      <div style={{ display: 'flex', flexWrap: 'wrap', gap: '4px' }}>
                        {tags.map(t => (
                          <span key={t} style={{ background: 'rgba(102, 192, 244, 0.1)', color: 'var(--primary)', padding: '2px 7px', borderRadius: '3px', fontSize: '0.7rem', border: '1px solid rgba(102, 192, 244, 0.25)' }}>
                            #{t}
                          </span>
                        ))}
                      </div>
                    </div>
                  )}
                </div>

                {/* 4. Full Steam Store Pitch / Clean Description */}
                <div style={{ background: '#101726', padding: '1.15rem', borderRadius: 'var(--radius-sm)', border: '1px solid rgba(51, 65, 85, 0.5)' }}>
                  <h4 style={{ fontSize: '0.78rem', fontWeight: 700, color: 'var(--outline)', textTransform: 'uppercase', letterSpacing: '0.05em', marginBottom: '0.75rem', display: 'flex', alignItems: 'center', gap: '6px' }}>
                    <BookOpen size={14} style={{ color: 'var(--primary)' }} />
                    <span>Game Description</span>
                  </h4>
                  <div style={{ fontSize: '0.85rem', color: '#e2e8f0', lineHeight: 1.6, maxHeight: '240px', overflowY: 'auto', paddingRight: '8px' }}>
                    {descriptionText}
                  </div>
                </div>
              </div>

              {/* Pane Sticky Footer Actions */}
              <div
                style={{
                  padding: '1.25rem 1.5rem',
                  borderTop: '1px solid rgba(51, 65, 85, 0.5)',
                  background: 'linear-gradient(180deg, #101726 0%, #0b1326 100%)',
                  position: 'sticky',
                  bottom: 0,
                  display: 'flex',
                  gap: '10px',
                  alignItems: 'center'
                }}
              >
                {onSelectGameForStudio && (
                  <button
                    type="button"
                    onClick={() => {
                      onSelectGameForStudio(d);
                      setSelectedGameForDetails(null);
                    }}
                    className="btn-primary"
                    style={{ flex: 1, padding: '10px 18px', fontSize: '0.875rem', justifyContent: 'center' }}
                  >
                    <span>Save to Developer Studio</span>
                    <ArrowRight size={15} />
                  </button>
                )}

                <button
                  type="button"
                  onClick={() => setSelectedGameForDetails(null)}
                  className="btn-secondary"
                  style={{ padding: '10px 18px', fontSize: '0.875rem' }}
                >
                  Close
                </button>
              </div>
            </aside>
          </>
        );
      })()}
    </div>
  );
}
