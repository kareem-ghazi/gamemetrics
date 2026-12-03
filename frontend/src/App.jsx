import React, { useState, useEffect, useRef } from 'react';
import {
  Gamepad2, Database, Sparkles, Activity, ShieldCheck, AlertCircle,
  Home, Compass, Layers, Github, LogIn, LogOut, User, CheckCircle2, X
} from 'lucide-react';
import LandingPage from './components/LandingPage';
import PrivateProjectsCollection from './components/PrivateProjectsCollection';
import GameEditorPage from './components/GameEditorPage';
import DescriptionAnalyzerPane from './components/DescriptionAnalyzerPane';
import HitAnalyzerPane from './components/HitAnalyzerPane';
import DatasetExplorer from './components/DatasetExplorer';
import LoginPage from './components/LoginPage';

const API_BASE = import.meta.env.DEV ? 'http://127.0.0.1:8000' : '';

const ROUTES = {
  overview: '/',
  studio: '/studio',
  studioCreate: '/studio/new',
  explorer: '/database',
  login: '/login'
};

function parseRoute(pathname) {
  const path = (pathname || '/').replace(/\/+$/, '') || '/';
  if (path === '/studio/new') {
    return { tab: 'studio', mode: 'create', editId: null };
  }
  const editMatch = path.match(/^\/studio\/edit\/(\d+)$/);
  if (editMatch) {
    return { tab: 'studio', mode: 'edit', editId: Number(editMatch[1]) };
  }
  if (path === '/studio') {
    return { tab: 'studio', mode: 'collection', editId: null };
  }
  if (path === '/database' || path === '/explorer') {
    return { tab: 'explorer', mode: 'collection', editId: null };
  }
  if (path === '/login') {
    return { tab: 'login', mode: 'collection', editId: null };
  }
  return { tab: 'overview', mode: 'collection', editId: null };
}

class ErrorBoundary extends React.Component {
  constructor(props) {
    super(props);
    this.state = { hasError: false, error: null };
  }
  static getDerivedStateFromError(error) {
    return { hasError: true, error };
  }
  componentDidCatch(error, errorInfo) {
    console.error('ErrorBoundary caught:', error, errorInfo);
  }
  render() {
    if (this.state.hasError) {
      return (
        <div style={{ padding: '3rem 2rem', maxWidth: '750px', margin: '3rem auto', background: '#101726', border: '1px solid rgba(244, 63, 94, 0.4)', borderRadius: '8px', color: '#fff', textAlign: 'center' }}>
          <h2 style={{ fontSize: '1.25rem', color: '#f43f5e', marginBottom: '0.75rem' }}>An error occurred rendering this view</h2>
          <p style={{ fontSize: '0.85rem', color: 'var(--outline)', marginBottom: '1.25rem' }}>
            {this.state.error?.message || 'Unexpected application error.'}
          </p>
          <button
            onClick={() => {
              this.setState({ hasError: false, error: null });
              window.location.reload();
            }}
            className="btn-primary"
            style={{ padding: '8px 16px', fontSize: '0.85rem' }}
          >
            Reload View
          </button>
        </div>
      );
    }
    return this.props.children;
  }
}

export default function App() {
  const initialRoute = parseRoute(window.location.pathname);
  const [activeTab, setActiveTab] = useState(initialRoute.tab); // 'overview' | 'studio' | 'explorer' | 'login'
  const [studioMode, setStudioMode] = useState(initialRoute.mode); // 'collection' | 'create' | 'edit'
  const [predictionsByGameId, setPredictionsByGameId] = useState({});
  const [analyzingGameIds, setAnalyzingGameIds] = useState({});
  const [selectedGameId, setSelectedGameId] = useState(null);
  const [selectedGame, setSelectedGame] = useState(null);
  const [editingGame, setEditingGame] = useState(null);
  const [importedGame, setImportedGame] = useState(null);
  const [toast, setToast] = useState(null);

  const selectedGameIdRef = useRef(selectedGameId);
  selectedGameIdRef.current = selectedGameId;
  const toastTimerRef = useRef(null);

  const showToast = (message, type = 'success') => {
    if (toastTimerRef.current) clearTimeout(toastTimerRef.current);
    setToast({ message, type });
    toastTimerRef.current = setTimeout(() => setToast(null), 3800);
  };

  const navigateTo = (path) => {
    const parsed = parseRoute(path);
    if (window.location.pathname !== path) {
      window.history.pushState({}, '', path);
    }
    setActiveTab(parsed.tab);
    setStudioMode(parsed.mode);
  };

  const handleLinkClick = (e, path) => {
    if (e.metaKey || e.ctrlKey || e.shiftKey || e.altKey || e.button !== 0) {
      return; // Allow opening in a new browser tab/window natively
    }
    e.preventDefault();
    navigateTo(path);
  };

  useEffect(() => {
    const handlePopState = () => {
      const parsed = parseRoute(window.location.pathname);
      setActiveTab(parsed.tab);
      setStudioMode(parsed.mode);
    };
    window.addEventListener('popstate', handlePopState);
    return () => window.removeEventListener('popstate', handlePopState);
  }, []);

  // Load editing game if user opens /studio/edit/:id directly or in a new tab
  useEffect(() => {
    const parsed = parseRoute(window.location.pathname);
    if (parsed.tab === 'studio' && parsed.mode === 'edit' && parsed.editId && (!editingGame || editingGame.id !== parsed.editId)) {
      fetch(`${API_BASE}/api/private-games/${parsed.editId}`)
        .then((res) => (res.ok ? res.json() : null))
        .then((data) => {
          if (data) setEditingGame(data);
        })
        .catch(() => {});
    }
  }, [activeTab, studioMode]);

  // Dynamic page title based on active tab and studio mode
  useEffect(() => {
    if (activeTab === 'overview') {
      document.title = 'GameMetrics';
    } else if (activeTab === 'studio') {
      if (studioMode === 'create') {
        document.title = 'Create Game Project | GameMetrics';
      } else if (studioMode === 'edit') {
        document.title = 'Edit Game Project | GameMetrics';
      } else {
        document.title = 'Developer Studio | GameMetrics';
      }
    } else if (activeTab === 'explorer') {
      document.title = 'Games Database | GameMetrics';
    } else if (activeTab === 'login') {
      document.title = 'Login | GameMetrics';
    } else {
      document.title = 'GameMetrics';
    }
  }, [activeTab, studioMode]);

  // User Auth State
  const [user, setUser] = useState(null);

  useEffect(() => {
    try {
      const savedUser = localStorage.getItem('gamemetrics_user');
      if (savedUser) {
        setUser(JSON.parse(savedUser));
      }
    } catch (e) {
      console.warn('Auth state read note:', e);
    }
  }, []);

  const handleLoginSuccess = (userObj) => {
    setUser(userObj);
    navigateTo(ROUTES.studio); // Redirect to studio upon login
  };

  const handleLogout = () => {
    localStorage.removeItem('gamemetrics_user');
    setUser(null);
  };

  // Dual-Pane Toggles in Developer Studio
  const [descriptionAnalyzerActive, setDescriptionAnalyzerActive] = useState(true);
  const [hitAnalyzerActive, setHitAnalyzerActive] = useState(true);

  // Backend health state
  const [backendStatus, setBackendStatus] = useState('checking'); // 'connected' | 'disconnected' | 'checking'
  const [backendMeta, setBackendMeta] = useState(null);

  const checkHealth = () => {
    fetch(`${API_BASE}/health`)
      .then((res) => {
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        return res.json();
      })
      .then((data) => {
        setBackendStatus('connected');
        setBackendMeta(data);
      })
      .catch((err) => {
        console.warn('Backend connection note:', err);
        setBackendStatus('disconnected');
      });
  };

  useEffect(() => {
    checkHealth();
    const interval = setInterval(checkHealth, 15000);
    return () => clearInterval(interval);
  }, []);

  // Enforce rule: if Hit Analyzer is activated, Game Description Analyzer MUST be activated too!
  const handleToggleDescriptionAnalyzer = (active) => {
    setDescriptionAnalyzerActive(active);
    if (!active && hitAnalyzerActive) {
      setHitAnalyzerActive(false); // Hit analyzer depends on description analyzer
    }
  };

  const handleToggleHitAnalyzer = (active) => {
    setHitAnalyzerActive(active);
    if (active && !descriptionAnalyzerActive) {
      setDescriptionAnalyzerActive(true); // Auto-activate description analyzer
    }
  };

  const handleSelectGame = (game) => {
    setSelectedGame(game);
    setSelectedGameId(game?.id || null);
  };

  const handlePredictGame = async (gameId) => {
    if (!gameId) return;
    setAnalyzingGameIds((prev) => ({ ...prev, [gameId]: true }));
    try {
      const res = await fetch(`${API_BASE}/api/private-games/${gameId}/analyze`, {
        method: 'POST'
      });
      if (!res.ok) {
        const errorData = await res.json().catch(() => ({}));
        throw new Error(errorData.detail || `Prediction failed with status ${res.status}`);
      }
      const data = await res.json();
      setPredictionsByGameId((prev) => ({ ...prev, [gameId]: data }));
      if (selectedGameIdRef.current === gameId) {
        setSelectedGame((prev) => (prev && prev.id === gameId ? { ...prev, latest_prediction: data, status: 'analyzed' } : prev));
      }
    } catch (err) {
      console.error('Prediction error:', err);
      showToast(err.message || 'Could not communicate with prediction engine.', 'error');
    } finally {
      setAnalyzingGameIds((prev) => {
        const next = { ...prev };
        delete next[gameId];
        return next;
      });
    }
  };

  const handleGameSelectFromExplorer = async (game) => {
    try {
      const payload = {
        name: game.name || 'Untitled Project',
        description: game.clean_description || game.short_description || 'No description provided.',
        developer: game.developer || 'Independent Studio',
        publisher: game.publisher || 'Independent Studio',
        primary_genre: game.primary_genre || 'Action',
        genres: game.genres || game.primary_genre || 'Action;Indie',
        categories: game.categories || 'Single-player',
        steamspy_tags: game.steamspy_tags || '',
        platforms: game.platforms || 'windows',
        price: game.price !== undefined && game.price !== null ? Number(game.price) : 19.99,
        english: 1,
        required_age: 0,
        achievements: game.achievements || 0,
        username: user?.username || 'guest'
      };
      const res = await fetch(`${API_BASE}/api/private-games`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload)
      });
      if (!res.ok) {
        const errorData = await res.json().catch(() => ({}));
        throw new Error(errorData.detail || 'Could not save game to Developer Studio.');
      }
      navigateTo(ROUTES.explorer);
      showToast(`Saved "${payload.name}" to Developer Studio!`, 'success');
    } catch (err) {
      console.error('Save from database error:', err);
      showToast(err.message || 'Failed to save game to Developer Studio.', 'error');
    }
  };

  const activePredictionResult = selectedGameId
    ? (predictionsByGameId[selectedGameId] || selectedGame?.latest_prediction || null)
    : null;
  const isSelectedGameAnalyzing = Boolean(selectedGameId && analyzingGameIds[selectedGameId]);

  return (
    <div style={{ minHeight: '100vh', display: 'flex', flexDirection: 'column' }}>
      {/* Surface Tier 3: Glass Header (DESIGN.md 64px, sticky top, backdrop blur) */}
      <header
        className="glass-header"
        style={{
          position: 'sticky',
          top: 0,
          zIndex: 50,
          display: 'flex',
          alignItems: 'center',
          padding: '0 2rem'
        }}
      >
        <div style={{ maxWidth: '1600px', width: '100%', margin: '0 auto', display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
          {/* Brand & Logo */}
          <a
            href={ROUTES.overview}
            onClick={(e) => handleLinkClick(e, ROUTES.overview)}
            style={{ display: 'flex', alignItems: 'center', gap: '0.85rem', cursor: 'pointer', textDecoration: 'none' }}
          >
            <div
              style={{
                width: '36px',
                height: '36px',
                borderRadius: 'var(--radius-sm)',
                background: 'linear-gradient(135deg, #1a9fff 0%, #0077cc 100%)',
                color: '#fff',
                display: 'flex',
                alignItems: 'center',
                justifyContent: 'center',
                boxShadow: '0 0 14px var(--primary-glow)',
                flexShrink: 0
              }}
            >
              <Gamepad2 size={22} />
            </div>
            <div>
              <div style={{ display: 'flex', alignItems: 'center', gap: '6px' }}>
                <h1 style={{ fontSize: '1.15rem', fontWeight: 800, color: '#fff', letterSpacing: '0.04em', lineHeight: 1, margin: 0 }} className="font-mono">
                  GAMEMETRICS
                </h1>
              </div>
              <p style={{ fontSize: '0.72rem', color: 'var(--on-surface-variant)', marginTop: '2px' }}>
                Data-driven insights for successful launches
              </p>
            </div>
          </a>

          {/* Segmented Navigation Tabs (Real URL Links for Multi-Tab Workflow) */}
          <div className="segmented-nav">
            <a
              href={ROUTES.overview}
              onClick={(e) => handleLinkClick(e, ROUTES.overview)}
              className={`segmented-tab ${activeTab === 'overview' ? 'active' : ''}`}
              style={{ textDecoration: 'none' }}
            >
              <Home size={15} style={{ color: activeTab === 'overview' ? 'var(--primary)' : 'inherit' }} />
              <span>Overview</span>
            </a>

            <a
              href={ROUTES.studio}
              onClick={(e) => handleLinkClick(e, ROUTES.studio)}
              className={`segmented-tab ${activeTab === 'studio' ? 'active' : ''}`}
              style={{ textDecoration: 'none' }}
            >
              <Sparkles size={15} style={{ color: activeTab === 'studio' ? 'var(--primary)' : 'inherit' }} />
              <span>Developer Studio</span>
            </a>

            <a
              href={ROUTES.explorer}
              onClick={(e) => handleLinkClick(e, ROUTES.explorer)}
              className={`segmented-tab ${activeTab === 'explorer' ? 'active' : ''}`}
              style={{ textDecoration: 'none' }}
            >
              <Database size={15} style={{ color: activeTab === 'explorer' ? 'var(--primary)' : 'inherit' }} />
              <span>Games Database</span>
            </a>
          </div>

          {/* User Auth & Engine Status */}
          <div style={{ display: 'flex', alignItems: 'center', gap: '1rem' }}>
            {/* Minimal Engine Status Badge ("Online" or "Offline") */}
            <span
              className={`badge-pill ${backendStatus === 'connected' ? 'badge-overwhelmingly-positive' : 'badge-negative'}`}
              style={{ padding: '4px 12px', fontSize: '0.75rem' }}
            >
              <span
                className="pulsating-dot"
                style={{
                  backgroundColor: backendStatus === 'connected' ? 'var(--status-positive-bright)' : 'var(--status-negative-bright)'
                }}
              />
              <span>{backendStatus === 'connected' ? 'Online' : 'Offline'}</span>
            </span>

            {/* Auth Button or User Badge */}
            {user ? (
              <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
                <div style={{ display: 'flex', alignItems: 'center', gap: '6px', background: 'var(--surface-container-high)', padding: '3px 10px 3px 5px', borderRadius: 'var(--radius-full)', border: '1px solid rgba(102, 192, 244, 0.3)' }}>
                  <img
                    src={user.avatarUrl}
                    alt={user.displayName}
                    style={{ width: '22px', height: '22px', borderRadius: '50%' }}
                  />
                  <span style={{ fontSize: '0.78rem', fontWeight: 600, color: '#fff' }}>
                    {user.displayName}
                  </span>
                </div>
                <button
                  onClick={handleLogout}
                  className="btn-secondary"
                  style={{ padding: '4px 8px', fontSize: '0.75rem' }}
                  title="Sign Out"
                >
                  <LogOut size={13} />
                </button>
              </div>
            ) : (
              <a
                href={ROUTES.login}
                onClick={(e) => handleLinkClick(e, ROUTES.login)}
                className="btn-secondary"
                style={{ padding: '5px 12px', fontSize: '0.78rem', textDecoration: 'none' }}
              >
                <LogIn size={13} />
                <span>Sign In</span>
              </a>
            )}
          </div>
        </div>
      </header>

      {/* Main Content Area */}
      <main style={{ flex: 1, maxWidth: '1600px', width: '100%', margin: '0 auto', padding: '1.75rem 2rem' }}>
        <ErrorBoundary key={`${activeTab}:${studioMode}`}>
          {activeTab === 'overview' && (
            <LandingPage
              onNavigateToStudio={() => navigateTo(ROUTES.studio)}
              onNavigateToExplorer={() => navigateTo(ROUTES.explorer)}
            />
          )}

          {activeTab === 'login' && (
            <LoginPage
              onLogin={handleLoginSuccess}
              onCancel={() => navigateTo(ROUTES.studio)}
            />
          )}

          {activeTab === 'studio' && (
            studioMode === 'collection' ? (
              <div style={{ display: 'grid', gridTemplateColumns: 'minmax(0, 1.25fr) minmax(0, 0.95fr)', gap: '1.75rem', alignItems: 'start' }}>
                {/* Left Column: Private Projects Collection */}
                <PrivateProjectsCollection
                  currentUser={user}
                  selectedGameId={selectedGameId}
                  onSelectGame={handleSelectGame}
                  onPredictGame={handlePredictGame}
                  analyzingGameIds={analyzingGameIds}
                  predictionsByGameId={predictionsByGameId}
                  onAddNewGame={() => navigateTo(ROUTES.studioCreate)}
                  onEditGame={(game) => {
                    setEditingGame(game);
                    navigateTo(`/studio/edit/${game.id}`);
                  }}
                  descriptionAnalyzerActive={descriptionAnalyzerActive}
                  hitAnalyzerActive={hitAnalyzerActive}
                />

                {/* Right Column: TWO Panes Stacked on Top of Each Other */}
                <div style={{ display: 'flex', flexDirection: 'column', gap: '1.25rem' }}>
                  {/* Top Pane: Game Description Analyzer */}
                  <DescriptionAnalyzerPane
                    active={descriptionAnalyzerActive}
                    onToggleActive={handleToggleDescriptionAnalyzer}
                    result={activePredictionResult}
                    loading={isSelectedGameAnalyzing}
                  />

                  {/* Bottom Pane: Commercial Hit Analyzer */}
                  <HitAnalyzerPane
                    active={hitAnalyzerActive}
                    onToggleActive={handleToggleHitAnalyzer}
                    result={activePredictionResult}
                    loading={isSelectedGameAnalyzing}
                  />
                </div>
              </div>
            ) : (
              <GameEditorPage
                mode={studioMode}
                initialGame={studioMode === 'edit' ? editingGame : importedGame}
                currentUser={user}
                onCancel={() => {
                  setImportedGame(null);
                  setEditingGame(null);
                  navigateTo(ROUTES.studio);
                }}
                onSaveSuccess={(savedGame, andPredict) => {
                  setSelectedGameId(savedGame.id);
                  setSelectedGame(savedGame);
                  setImportedGame(null);
                  setEditingGame(null);
                  navigateTo(ROUTES.studio);
                  if (andPredict) {
                    handlePredictGame(savedGame.id);
                  }
                }}
              />
            )
          )}

          {activeTab === 'explorer' && (
            <DatasetExplorer
              onSelectGameForStudio={handleGameSelectFromExplorer}
            />
          )}
        </ErrorBoundary>
      </main>

      {/* Professional SaaS Footer */}
      <footer
        style={{
          borderTop: '1px solid rgba(51, 65, 85, 0.5)',
          padding: '2.5rem 2rem 1.75rem',
          background: 'var(--surface-container-lowest)'
        }}
      >
        <div style={{ maxWidth: '1600px', margin: '0 auto', display: 'flex', flexDirection: 'column', gap: '2rem' }}>
          {/* Top Footer Grid */}
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-start', flexWrap: 'wrap', gap: '2rem' }}>
            {/* Column 1: Brand & Identity */}
            <div style={{ maxWidth: '460px' }}>
              <div style={{ display: 'flex', alignItems: 'center', gap: '8px', marginBottom: '0.75rem' }}>
                <div style={{ width: '28px', height: '28px', borderRadius: 'var(--radius-sm)', background: 'var(--primary)', color: '#0b1326', display: 'flex', alignItems: 'center', justifyContent: 'center', flexShrink: 0 }}>
                  <Gamepad2 size={16} />
                </div>
                <span className="font-mono" style={{ fontSize: '0.95rem', fontWeight: 800, color: '#fff', letterSpacing: '0.04em' }}>
                  GAMEMETRICS
                </span>
              </div>
              <p style={{ fontSize: '0.8rem', color: 'var(--outline)', lineHeight: 1.5 }}>
                Data-driven insights for successful launches.
              </p>
            </div>

            {/* Column 2: Platform Navigation */}
            <div>
              <h4 style={{ fontSize: '0.85rem', fontWeight: 700, color: '#fff', marginBottom: '0.75rem' }}>
                Platform Navigation
              </h4>
              <div style={{ display: 'flex', flexDirection: 'column', gap: '6px', fontSize: '0.78rem' }}>
                <a
                  href={ROUTES.overview}
                  onClick={(e) => handleLinkClick(e, ROUTES.overview)}
                  style={{ color: 'var(--primary)', cursor: 'pointer', display: 'inline-block', textDecoration: 'none' }}
                >
                  Overview
                </a>
                <a
                  href={ROUTES.studio}
                  onClick={(e) => handleLinkClick(e, ROUTES.studio)}
                  style={{ color: 'var(--primary)', cursor: 'pointer', display: 'inline-block', textDecoration: 'none' }}
                >
                  Developer Studio
                </a>
                <a
                  href={ROUTES.explorer}
                  onClick={(e) => handleLinkClick(e, ROUTES.explorer)}
                  style={{ color: 'var(--primary)', cursor: 'pointer', display: 'inline-block', textDecoration: 'none' }}
                >
                  Games Database
                </a>
              </div>
            </div>
          </div>

          {/* Bottom Copyright Strip */}
          <div style={{ borderTop: '1px solid rgba(51, 65, 85, 0.4)', paddingTop: '1.25rem', display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: '1rem', fontSize: '0.75rem', color: 'var(--outline)' }}>
            <div>
              © 2026 GameMetrics. Built for game developers, analysts & publishers.
            </div>
          </div>
        </div>
      </footer>

      {/* Toast Notification */}
      {toast && (
        <div
          role="status"
          style={{
            position: 'fixed',
            bottom: '1.5rem',
            right: '1.5rem',
            zIndex: 100,
            display: 'flex',
            alignItems: 'center',
            gap: '10px',
            padding: '12px 16px',
            borderRadius: 'var(--radius-sm)',
            background: '#101726',
            border: toast.type === 'error'
              ? '1px solid rgba(244, 63, 94, 0.5)'
              : '1px solid rgba(16, 185, 129, 0.5)',
            boxShadow: toast.type === 'error'
              ? '0 8px 25px rgba(244, 63, 94, 0.2)'
              : '0 8px 25px rgba(16, 185, 129, 0.22)',
            color: '#fff',
            fontSize: '0.85rem',
            fontWeight: 600,
            maxWidth: '420px'
          }}
        >
          {toast.type === 'error' ? (
            <AlertCircle size={18} style={{ color: 'var(--status-negative-bright)', flexShrink: 0 }} />
          ) : (
            <CheckCircle2 size={18} style={{ color: 'var(--status-positive-bright)', flexShrink: 0 }} />
          )}
          <span style={{ flex: 1 }}>{toast.message}</span>
          <button
            type="button"
            onClick={() => setToast(null)}
            style={{ background: 'transparent', border: 'none', color: 'var(--outline)', cursor: 'pointer', padding: '2px', display: 'flex' }}
            aria-label="Dismiss notification"
          >
            <X size={15} />
          </button>
        </div>
      )}
    </div>
  );
}
