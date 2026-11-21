import React, { useState, useEffect } from 'react';
import {
  ArrowLeft, Save, Play, Trash2, Check, Plus, X,
  Monitor, Apple, Terminal, DollarSign, Sparkles, AlertCircle, CheckCircle2
} from 'lucide-react';

const API_BASE = 'http://127.0.0.1:8000';

const AVAILABLE_GENRES = [
  'Action', 'Adventure', 'RPG', 'Strategy', 'Simulation', 'Indie',
  'Casual', 'Massively Multiplayer', 'Racing', 'Sports', 'Early Access'
];

const AVAILABLE_CATEGORIES = [
  'Single-player', 'Multi-player', 'Online PvP', 'Co-op', 'Online Co-op',
  'Steam Achievements', 'Full controller support', 'Steam Cloud',
  'Steam Trading Cards', 'Steam Workshop', 'Cross-Platform Multiplayer',
  'In-App Purchases', 'Remote Play Together'
];

const POPULAR_TAGS = [
  'Roguelike', 'Souls-like', 'Metroidvania', 'Deckbuilder', 'Open World',
  'Crafting', 'Survival', 'Horror', 'Atmospheric', '2D', 'Pixel Art',
  'FPS', 'Boomer Shooter', 'Story Rich', 'Cozy', 'Difficult', 'Turn-Based',
  'Sci-fi', 'Fantasy', 'Cyberpunk', 'Space', 'Puzzle'
];

export default function GameEditorPage({
  mode = 'create', // 'create' | 'edit'
  initialGame = null,
  currentUser = null,
  onCancel,
  onSaveSuccess
}) {
  const [formData, setFormData] = useState({
    name: 'Chronicles of Eldoria',
    description: 'An atmospheric dark-fantasy roguelike deckbuilder featuring deep branching narrative choices, procedural dungeons, hand-crafted pixel art, and deeply tactical turn-based card combat.',
    developer: currentUser?.displayName || 'Mythic Forge Studios',
    publisher: currentUser?.displayName || 'Indie Publisher Co.',
    primary_genre: 'RPG',
    genres: ['RPG', 'Strategy', 'Indie'],
    categories: ['Single-player', 'Steam Achievements', 'Steam Cloud'],
    steamspy_tags: ['Roguelike', 'Deckbuilder', 'Dark Fantasy', 'Turn-Based', 'Pixel Art'],
    platforms: ['windows', 'mac'],
    price: 19.99,
    english: 1,
    required_age: 0,
    achievements: 25
  });

  const [customTagInput, setCustomTagInput] = useState('');
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState(null);

  // Initialize data if editing or importing
  useEffect(() => {
    if (initialGame) {
      const parsedGenres = (initialGame.genres || 'Action;Indie')
        .split(';')
        .map((s) => s.trim())
        .filter(Boolean);
      const parsedCats = (initialGame.categories || 'Single-player')
        .split(';')
        .map((s) => s.trim())
        .filter(Boolean);
      const parsedTags = (initialGame.steamspy_tags || '')
        .split(';')
        .map((s) => s.trim())
        .filter(Boolean);
      const parsedPlats = (initialGame.platforms || 'windows')
        .split(';')
        .map((s) => s.trim().toLowerCase())
        .filter(Boolean);

      setFormData({
        name: mode === 'create' && initialGame.appid
          ? `${initialGame.name} (Custom Project)`
          : (initialGame.name || 'Untitled Game'),
        description: initialGame.description || initialGame.short_description || '',
        developer: initialGame.developer || currentUser?.displayName || 'Independent Studio',
        publisher: initialGame.publisher || currentUser?.displayName || 'Independent Studio',
        primary_genre: initialGame.primary_genre || parsedGenres[0] || 'Action',
        genres: parsedGenres.length > 0 ? parsedGenres : ['Action', 'Indie'],
        categories: parsedCats.length > 0 ? parsedCats : ['Single-player'],
        steamspy_tags: parsedTags.length > 0 ? parsedTags : ['Action', 'Indie'],
        platforms: parsedPlats.length > 0 ? parsedPlats : ['windows'],
        price: initialGame.price !== undefined ? initialGame.price : 19.99,
        english: initialGame.english !== undefined ? initialGame.english : 1,
        required_age: initialGame.required_age || 0,
        achievements: initialGame.achievements || 20
      });
    }
  }, [initialGame, mode, currentUser]);

  const handleInputChange = (e) => {
    const { name, value, type, checked } = e.target;
    setFormData((prev) => ({
      ...prev,
      [name]: type === 'checkbox' ? (checked ? 1 : 0) : value
    }));
  };

  const toggleGenre = (genre) => {
    setFormData((prev) => {
      const exists = prev.genres.includes(genre);
      const updated = exists ? prev.genres.filter((g) => g !== genre) : [...prev.genres, genre];
      let newPrimary = prev.primary_genre;
      if (!updated.includes(newPrimary)) {
        newPrimary = updated[0] || 'Indie';
      }
      return { ...prev, genres: updated, primary_genre: newPrimary };
    });
  };

  const toggleCategory = (category) => {
    setFormData((prev) => {
      const exists = prev.categories.includes(category);
      const updated = exists ? prev.categories.filter((c) => c !== category) : [...prev.categories, category];
      return { ...prev, categories: updated };
    });
  };

  const toggleTag = (tag) => {
    setFormData((prev) => {
      const exists = prev.steamspy_tags.includes(tag);
      const updated = exists ? prev.steamspy_tags.filter((t) => t !== tag) : [...prev.steamspy_tags, tag];
      return { ...prev, steamspy_tags: updated };
    });
  };

  const handleAddCustomTag = (e) => {
    if (e.key === 'Enter' || e.type === 'click') {
      e.preventDefault();
      const tag = customTagInput.trim();
      if (tag && !formData.steamspy_tags.includes(tag)) {
        setFormData((prev) => ({
          ...prev,
          steamspy_tags: [...prev.steamspy_tags, tag]
        }));
        setCustomTagInput('');
      }
    }
  };

  const removeTag = (tagToRemove) => {
    setFormData((prev) => ({
      ...prev,
      steamspy_tags: prev.steamspy_tags.filter((t) => t !== tagToRemove)
    }));
  };

  const togglePlatform = (plat) => {
    setFormData((prev) => {
      const exists = prev.platforms.includes(plat);
      if (exists && prev.platforms.length === 1) return prev;
      const updated = exists ? prev.platforms.filter((p) => p !== plat) : [...prev.platforms, plat];
      return { ...prev, platforms: updated };
    });
  };

  const handlePriceSet = (p) => {
    setFormData((prev) => ({ ...prev, price: p }));
  };

  const handleSave = async (andPredict = false) => {
    if (!formData.name.trim()) {
      setError('Game Title is required.');
      return;
    }
    if (!formData.description.trim()) {
      setError('Store Pitch / Description is required.');
      return;
    }

    setSaving(true);
    setError(null);

    const payload = {
      name: formData.name.trim(),
      description: formData.description.trim(),
      developer: formData.developer.trim() || 'Independent Studio',
      publisher: formData.publisher.trim() || 'Independent Studio',
      primary_genre: formData.primary_genre || 'Action',
      genres: formData.genres.join(';'),
      categories: formData.categories.join(';'),
      steamspy_tags: formData.steamspy_tags.join(';'),
      platforms: formData.platforms.join(';'),
      price: parseFloat(formData.price) || 0.0,
      english: parseInt(formData.english, 10),
      required_age: parseInt(formData.required_age, 10) || 0,
      achievements: parseInt(formData.achievements, 10) || 0,
      username: currentUser?.username || 'guest'
    };

    try {
      let savedGame = null;
      if (mode === 'edit' && initialGame?.id) {
        // PUT update
        const res = await fetch(`${API_BASE}/api/private-games/${initialGame.id}`, {
          method: 'PUT',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(payload)
        });
        if (!res.ok) throw new Error('Failed to update private game.');
        savedGame = await res.json();
      } else {
        // POST create
        const res = await fetch(`${API_BASE}/api/private-games`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(payload)
        });
        if (!res.ok) throw new Error('Failed to create private game in database.');
        savedGame = await res.json();
      }

      onSaveSuccess(savedGame, andPredict);
    } catch (err) {
      setError(err.message || 'Error saving private game.');
      setSaving(false);
    }
  };

  return (
    <div style={{ maxWidth: '1200px', margin: '0 auto', display: 'flex', flexDirection: 'column', gap: '1.5rem' }}>
      {/* Top Navigation & Action Header */}
      <div
        className="surface-card"
        style={{
          padding: '1.25rem 1.75rem',
          display: 'flex',
          justifyContent: 'space-between',
          alignItems: 'center',
          flexWrap: 'wrap',
          gap: '1rem',
          background: 'linear-gradient(180deg, #171f33 0%, #101726 100%)',
          border: '1px solid rgba(102, 192, 244, 0.3)'
        }}
      >
        <div style={{ display: 'flex', alignItems: 'center', gap: '1rem' }}>
          <button
            type="button"
            onClick={onCancel}
            className="btn-secondary"
            style={{ padding: '8px 14px', fontSize: '0.85rem' }}
          >
            <ArrowLeft size={16} />
            <span>Back to My Projects</span>
          </button>

          <div>
            <span className="font-mono" style={{ fontSize: '0.72rem', color: 'var(--primary)', fontWeight: 700, letterSpacing: '0.04em' }}>
              {mode === 'edit' ? `EDIT PROJECT #${initialGame?.id}` : 'NEW PROJECT CREATION'}
            </span>
            <h2 style={{ fontSize: '1.35rem', fontWeight: 800, color: '#fff', letterSpacing: '-0.01em', marginTop: '2px' }}>
              {mode === 'edit' ? `Edit "${formData.name}"` : 'Create Private Game Project'}
            </h2>
          </div>
        </div>

        {/* Action Buttons in Header */}
        <div style={{ display: 'flex', gap: '10px', alignItems: 'center' }}>
          <button
            type="button"
            onClick={onCancel}
            className="btn-secondary"
            style={{ padding: '9px 16px', fontSize: '0.875rem' }}
          >
            Cancel
          </button>

          <button
            type="button"
            disabled={saving}
            onClick={() => handleSave(false)}
            className="btn-secondary"
            style={{
              padding: '9px 16px',
              fontSize: '0.875rem',
              color: 'var(--primary)',
              borderColor: 'rgba(102, 192, 244, 0.4)'
            }}
          >
            <Save size={15} />
            <span>Save to Database</span>
          </button>

          <button
            type="button"
            disabled={saving}
            onClick={() => handleSave(true)}
            className="btn-primary"
            style={{ padding: '9px 18px', fontSize: '0.875rem' }}
          >
            <Play size={15} />
            <span>Save & Predict</span>
          </button>
        </div>
      </div>

      {error && (
        <div style={{ background: 'var(--status-negative-bg)', border: '1px solid var(--status-negative-border)', padding: '12px 16px', borderRadius: 'var(--radius-sm)', display: 'flex', alignItems: 'center', gap: '10px', color: '#ffb4ab' }}>
          <AlertCircle size={18} />
          <span style={{ fontSize: '0.875rem', fontWeight: 500 }}>{error}</span>
        </div>
      )}

      {/* Main Details Form Card */}
      <div className="surface-card" style={{ padding: '2rem', display: 'flex', flexDirection: 'column', gap: '1.75rem' }}>
        {/* Section 1: Title and Pitch */}
        <div style={{ display: 'flex', flexDirection: 'column', gap: '1.25rem' }}>
          <div>
            <label style={{ fontSize: '0.825rem', fontWeight: 700, color: '#fff', display: 'block', marginBottom: '6px' }}>
              Game Title *
            </label>
            <input
              type="text"
              name="name"
              required
              value={formData.name}
              onChange={handleInputChange}
              placeholder="e.g. Chronicles of Eldoria, Hollow Knight, Hades"
              style={{ fontSize: '0.95rem', padding: '10px 14px' }}
            />
          </div>

          <div>
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '6px' }}>
              <label style={{ fontSize: '0.825rem', fontWeight: 700, color: '#fff' }}>
                Steam Store Pitch / Description *
              </label>
              <span style={{ fontSize: '0.75rem', color: 'var(--outline)' }}>
                Evaluated for qualitative narrative sentiment signals
              </span>
            </div>
            <textarea
              name="description"
              rows="4"
              required
              value={formData.description}
              onChange={handleInputChange}
              placeholder="Describe core gameplay loop, atmospheric world setting, aesthetic choices, unique hook, and story elements..."
              style={{ fontSize: '0.9rem', lineHeight: 1.5, padding: '12px 14px' }}
            />
          </div>
        </div>

        {/* Section 2: Genres & Primary Genre */}
        <div style={{ background: 'var(--surface-container-lowest)', padding: '1.25rem', borderRadius: 'var(--radius-sm)', border: '1px solid rgba(51, 65, 85, 0.5)' }}>
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '10px', flexWrap: 'wrap', gap: '10px' }}>
            <div>
              <label style={{ fontSize: '0.825rem', fontWeight: 700, color: '#fff', display: 'block' }}>
                Select Genres ({formData.genres.length} active)
              </label>
              <span style={{ fontSize: '0.72rem', color: 'var(--outline)' }}>
                Click to toggle genres. At least one genre is required.
              </span>
            </div>

            <div style={{ display: 'flex', alignItems: 'center', gap: '10px' }}>
              <span style={{ fontSize: '0.8rem', color: 'var(--on-surface-variant)', fontWeight: 600 }}>
                Primary Genre:
              </span>
              <select
                name="primary_genre"
                value={formData.primary_genre}
                onChange={handleInputChange}
                style={{ width: 'auto', padding: '6px 12px', fontSize: '0.825rem', height: '34px', background: '#0d1527' }}
              >
                {formData.genres.map((g) => (
                  <option key={g} value={g}>{g}</option>
                ))}
                {AVAILABLE_GENRES.filter((g) => !formData.genres.includes(g)).map((g) => (
                  <option key={g} value={g}>{g}</option>
                ))}
              </select>
            </div>
          </div>

          <div style={{ display: 'flex', flexWrap: 'wrap', gap: '8px' }}>
            {AVAILABLE_GENRES.map((g) => {
              const active = formData.genres.includes(g);
              const isPrimary = formData.primary_genre === g;
              return (
                <button
                  type="button"
                  key={g}
                  onClick={() => toggleGenre(g)}
                  className={`tag-chip ${active ? 'active' : ''}`}
                  style={{ padding: '7px 14px', fontSize: '0.825rem' }}
                >
                  {active && <Check size={13} style={{ color: 'var(--primary)' }} />}
                  <span>{g}</span>
                  {isPrimary && (
                    <span style={{ fontSize: '0.65rem', background: 'var(--primary)', color: '#0b1326', padding: '1px 6px', borderRadius: '2px', fontWeight: 800 }}>
                      PRIMARY
                    </span>
                  )}
                </button>
              );
            })}
          </div>
        </div>

        {/* Section 3: Categories & Features */}
        <div>
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '8px' }}>
            <label style={{ fontSize: '0.825rem', fontWeight: 700, color: '#fff' }}>
              Game Modes & Steam Features ({formData.categories.length} active)
            </label>
            <span style={{ fontSize: '0.75rem', color: 'var(--outline)' }}>
              Select all intended Steam platform capabilities
            </span>
          </div>

          <div style={{ display: 'flex', flexWrap: 'wrap', gap: '7px' }}>
            {AVAILABLE_CATEGORIES.map((c) => {
              const active = formData.categories.includes(c);
              return (
                <button
                  type="button"
                  key={c}
                  onClick={() => toggleCategory(c)}
                  className={`tag-chip ${active ? 'active' : ''}`}
                  style={{ padding: '6px 12px', fontSize: '0.8rem' }}
                >
                  {active && <Check size={12} style={{ color: 'var(--primary)' }} />}
                  <span>{c}</span>
                </button>
              );
            })}
          </div>
        </div>

        {/* Section 4: SteamSpy Tags & Descriptors */}
        <div>
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '8px' }}>
            <label style={{ fontSize: '0.825rem', fontWeight: 700, color: '#fff' }}>
              Steam Tags & Descriptors ({formData.steamspy_tags.length} selected)
            </label>
            <span style={{ fontSize: '0.75rem', color: 'var(--outline)' }}>
              Sub-genre and theme classification
            </span>
          </div>

          {formData.steamspy_tags.length > 0 && (
            <div style={{ display: 'flex', flexWrap: 'wrap', gap: '6px', marginBottom: '10px' }}>
              {formData.steamspy_tags.map((t) => (
                <span
                  key={t}
                  style={{
                    background: 'rgba(102, 192, 244, 0.15)',
                    color: 'var(--primary)',
                    border: '1px solid rgba(102, 192, 244, 0.35)',
                    borderRadius: 'var(--radius-sm)',
                    padding: '4px 10px',
                    fontSize: '0.8rem',
                    fontWeight: 600,
                    display: 'inline-flex',
                    alignItems: 'center',
                    gap: '6px'
                  }}
                >
                  {t}
                  <X
                    size={14}
                    style={{ cursor: 'pointer', opacity: 0.8 }}
                    onClick={() => removeTag(t)}
                  />
                </span>
              ))}
            </div>
          )}

          <div style={{ display: 'flex', flexWrap: 'wrap', gap: '6px', marginBottom: '10px' }}>
            {POPULAR_TAGS.filter((t) => !formData.steamspy_tags.includes(t)).slice(0, 14).map((t) => (
              <button
                type="button"
                key={t}
                onClick={() => toggleTag(t)}
                className="tag-chip"
                style={{ fontSize: '0.76rem', padding: '4px 9px' }}
              >
                <Plus size={11} /> {t}
              </button>
            ))}
          </div>

          <div style={{ display: 'flex', gap: '8px', maxWidth: '480px' }}>
            <input
              type="text"
              placeholder="Type custom tag and press Enter..."
              value={customTagInput}
              onChange={(e) => setCustomTagInput(e.target.value)}
              onKeyDown={handleAddCustomTag}
              style={{ fontSize: '0.85rem', padding: '8px 12px' }}
            />
            <button
              type="button"
              onClick={handleAddCustomTag}
              className="btn-secondary"
              style={{ padding: '8px 16px', whiteSpace: 'nowrap' }}
            >
              Add Tag
            </button>
          </div>
        </div>

        {/* Section 5: Developer Studio & Publisher */}
        <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(260px, 1fr))', gap: '1.25rem' }}>
          <div>
            <label style={{ fontSize: '0.825rem', fontWeight: 700, color: '#fff', display: 'block', marginBottom: '6px' }}>
              Developer Studio
            </label>
            <input
              type="text"
              name="developer"
              value={formData.developer}
              onChange={handleInputChange}
              placeholder="e.g. Mythic Forge Studios, Supergiant Games"
            />
          </div>

          <div>
            <label style={{ fontSize: '0.825rem', fontWeight: 700, color: '#fff', display: 'block', marginBottom: '6px' }}>
              Publisher
            </label>
            <input
              type="text"
              name="publisher"
              value={formData.publisher}
              onChange={handleInputChange}
              placeholder="e.g. Indie Publisher Co., Devolver Digital"
            />
          </div>
        </div>

        {/* Section 6: Launch Pricing */}
        <div>
          <label style={{ fontSize: '0.825rem', fontWeight: 700, color: '#fff', display: 'flex', justifyContent: 'space-between', marginBottom: '6px' }}>
            <span>Launch Price ($ USD)</span>
            <span style={{ color: 'var(--outline)', fontSize: '0.75rem', fontWeight: 500 }}>
              Continuous signal calibrated with historical Steam sales data
            </span>
          </label>
          <div style={{ display: 'flex', gap: '10px', alignItems: 'center', flexWrap: 'wrap' }}>
            <div style={{ position: 'relative', width: '130px', flexShrink: 0 }}>
              <span style={{ position: 'absolute', left: '12px', top: '10px', color: 'var(--outline)', fontWeight: 600 }}>$</span>
              <input
                type="number"
                step="0.01"
                min="0"
                name="price"
                value={formData.price}
                onChange={handleInputChange}
                className="font-mono"
                style={{ paddingLeft: '26px', fontWeight: 700, fontSize: '0.95rem' }}
              />
            </div>

            <div style={{ display: 'flex', gap: '6px', flexWrap: 'wrap' }}>
              {[0, 4.99, 9.99, 14.99, 19.99, 29.99, 39.99, 59.99].map((p) => (
                <button
                  type="button"
                  key={p}
                  onClick={() => handlePriceSet(p)}
                  className="tag-chip font-mono"
                  style={{
                    background: formData.price === p ? 'var(--primary)' : 'rgba(19, 27, 46, 0.85)',
                    color: formData.price === p ? '#0b1326' : 'var(--on-surface-variant)',
                    borderColor: formData.price === p ? 'var(--primary)' : 'rgba(51, 65, 85, 0.6)',
                    fontWeight: 700,
                    padding: '7px 12px'
                  }}
                >
                  {p === 0 ? 'FREE' : `$${p}`}
                </button>
              ))}
            </div>
          </div>
        </div>

        {/* Section 7: Target Platforms & Steam Achievements */}
        <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(260px, 1fr))', gap: '1.25rem', alignItems: 'center' }}>
          <div>
            <label style={{ fontSize: '0.825rem', fontWeight: 700, color: '#fff', display: 'block', marginBottom: '6px' }}>
              Target Platforms
            </label>
            <div style={{ display: 'flex', gap: '8px' }}>
              {[
                { id: 'windows', label: 'Windows', icon: Monitor },
                { id: 'mac', label: 'macOS', icon: Apple },
                { id: 'linux', label: 'Linux', icon: Terminal }
              ].map((plat) => {
                const active = formData.platforms.includes(plat.id);
                const IconComponent = plat.icon;
                return (
                  <button
                    type="button"
                    key={plat.id}
                    onClick={() => togglePlatform(plat.id)}
                    className={`tag-chip ${active ? 'active' : ''}`}
                    style={{ flex: 1, justifyContent: 'center', padding: '9px 12px' }}
                  >
                    <IconComponent size={15} />
                    <span>{plat.label}</span>
                  </button>
                );
              })}
            </div>
          </div>

          <div>
            <label style={{ fontSize: '0.825rem', fontWeight: 700, color: '#fff', display: 'block', marginBottom: '6px' }}>
              Steam Achievements Planned
            </label>
            <input
              type="number"
              min="0"
              name="achievements"
              value={formData.achievements}
              onChange={handleInputChange}
              className="font-mono"
              placeholder="e.g. 25"
              style={{ fontSize: '0.9rem' }}
            />
          </div>
        </div>

        {/* Bottom Action Footer */}
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', borderTop: '1px solid rgba(51, 65, 85, 0.5)', paddingTop: '1.5rem', marginTop: '0.5rem', flexWrap: 'wrap', gap: '1rem' }}>
          <button
            type="button"
            onClick={onCancel}
            className="btn-secondary"
            style={{ padding: '10px 18px', fontSize: '0.875rem' }}
          >
            <ArrowLeft size={16} />
            <span>Back to My Projects</span>
          </button>

          <div style={{ display: 'flex', gap: '10px' }}>
            <button
              type="button"
              disabled={saving}
              onClick={() => handleSave(false)}
              className="btn-secondary"
              style={{ padding: '10px 20px', fontSize: '0.875rem', color: 'var(--primary)', borderColor: 'rgba(102, 192, 244, 0.4)' }}
            >
              <Save size={16} />
              <span>{saving ? 'Saving...' : 'Save to Database'}</span>
            </button>

            <button
              type="button"
              disabled={saving}
              onClick={() => handleSave(true)}
              className="btn-primary"
              style={{ padding: '10px 22px', fontSize: '0.925rem' }}
            >
              <Play size={16} />
              <span>{saving ? 'Saving & Analyzing...' : 'Save & Predict'}</span>
            </button>
          </div>
        </div>
      </div>
    </div>
  );
}