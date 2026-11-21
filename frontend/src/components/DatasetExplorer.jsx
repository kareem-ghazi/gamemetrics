import React, { useState, useEffect } from 'react';
import {
  Search, Filter, Database, ArrowRight, RefreshCw, AlertCircle,
  ChevronLeft, ChevronRight, RotateCcw, Layers, Sparkles
} from 'lucide-react';

const API_BASE = 'http://127.0.0.1:8000';

export default function DatasetExplorer({ onSelectGameForStudio }) {
  const [games, setGames] = useState([]);
  const [totalGames, setTotalGames] = useState(0);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);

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

  const getSplitBadgeStyle = (split) => {
    const s = (split || 'train').toLowerCase();
    if (s === 'train' || s === 'training') {
      return {
        bg: 'rgba(56, 189, 248, 0.12)',
        color: '#38bdf8',
        border: '1px solid rgba(56, 189, 248, 0.35)',
        label: 'TRAINING'
      };
    }
    if (s === 'valid' || s === 'validation') {
      return {
        bg: 'rgba(192, 132, 252, 0.12)',
        color: '#c084fc',
        border: '1px solid rgba(192, 132, 252, 0.35)',
        label: 'VALIDATION'
      };
    }
    return {
      bg: 'rgba(251, 191, 36, 0.12)',
      color: '#fbbf24',
      border: '1px solid rgba(251, 191, 36, 0.35)',
      label: 'TESTING'
    };
  };

  const totalPages = Math.ceil(totalGames / pageSize);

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
              Dataset Explorer
            </h2>
            <p style={{ fontSize: '0.825rem', color: 'var(--on-surface-variant)' }}>
              Exploring <span className="font-mono" style={{ color: '#fff', fontWeight: 700 }}>{totalGames.toLocaleString()}</span> verified Steam releases across stratified splits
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
                  onClick={() => { setHitFilter('0'); setPage(0); }}
                  className={`segmented-tab ${hitFilter === '0' ? 'active' : ''}`}
                  style={{ fontSize: '0.76rem', padding: '5px 12px' }}
                >
                  <span className="pulsating-dot" style={{ backgroundColor: 'var(--status-negative-bright)', width: '5px', height: '5px' }} />
                  Flops (&lt;80%)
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
            {/* Split Filter Dropdown */}
            <div>
              <label style={{ fontSize: '0.72rem', color: 'var(--outline)', fontWeight: 600, display: 'block', marginBottom: '3px' }}>
                Dataset Partition
              </label>
              <select
                value={selectedSplit}
                onChange={(e) => { setSelectedSplit(e.target.value); setPage(0); }}
                style={{ height: '34px', fontSize: '0.8rem', padding: '4px 10px' }}
              >
                <option value="all">All Splits ({splitCounts.all ? splitCounts.all.toLocaleString() : '27,810'})</option>
                <option value="train">Training Split ({splitCounts.train ? splitCounts.train.toLocaleString() : '22,248'} • 80%)</option>
                <option value="valid">Validation Split ({splitCounts.valid ? splitCounts.valid.toLocaleString() : '2,781'} • 10%)</option>
                <option value="test">Testing Split ({splitCounts.test ? splitCounts.test.toLocaleString() : '2,781'} • 10%)</option>
              </select>
            </div>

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
          {/* Games Grid */}
          <div className="grid-cards">
            {games.map((g) => {
              const splitStyle = getSplitBadgeStyle(g.split);
              return (
                <div
                  key={g.appid}
                  className="surface-card surface-card-hover"
                  style={{ padding: '1.25rem', display: 'flex', flexDirection: 'column', justifyContent: 'space-between' }}
                >
                  <div>
                    {/* Header: AppID + Split Pill + Hit Badge */}
                    <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-start', gap: '0.5rem', marginBottom: '0.5rem' }}>
                      <div>
                        <div style={{ display: 'flex', alignItems: 'center', gap: '6px', marginBottom: '2px' }}>
                          <span className="font-mono" style={{ fontSize: '0.68rem', color: 'var(--outline)' }}>
                            APPID: {g.appid}
                          </span>
                          <span
                            className="badge-pill"
                            style={{
                              fontSize: '0.6rem',
                              padding: '1px 5px',
                              fontWeight: 700,
                              letterSpacing: '0.04em',
                              background: splitStyle.bg,
                              color: splitStyle.color,
                              border: splitStyle.border
                            }}
                          >
                            {splitStyle.label}
                          </span>
                        </div>
                        <h3 style={{ fontSize: '1rem', fontWeight: 700, color: '#fff', lineHeight: 1.3 }}>
                          {g.name}
                        </h3>
                      </div>
                      <span
                        className={`badge-pill ${g.is_hit === 1 ? 'badge-overwhelmingly-positive' : 'badge-negative'}`}
                        style={{ fontSize: '0.68rem', padding: '2px 8px', flexShrink: 0 }}
                      >
                        {g.is_hit === 1 ? 'HIT' : 'FLOP'}
                      </span>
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

                  {onSelectGameForStudio && (
                    <button
                      onClick={() => onSelectGameForStudio(g)}
                      className="btn-secondary"
                      style={{ width: '100%', fontSize: '0.8rem', padding: '7px 10px' }}
                    >
                      <span>Load into Developer Studio</span>
                      <ArrowRight size={13} />
                    </button>
                  )}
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
    </div>
  );
}
