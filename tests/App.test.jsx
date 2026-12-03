import React from 'react';
import { describe, it, expect, vi, beforeEach } from 'vitest';
import { render, screen, fireEvent, waitFor } from '@testing-library/react';
import '@testing-library/jest-dom/vitest';

import App from '../frontend/src/App.jsx';
import HitAnalyzerPane from '../frontend/src/components/HitAnalyzerPane.jsx';
import { getHitTierMeta } from '../frontend/src/utils/tierUtils.js';

describe('tierUtils', () => {
  it('maps 3-class labels to Hit, Mixed, and Flop metadata', () => {
    expect(getHitTierMeta(1).bannerLabel).toBe('COMMERCIAL HIT');
    expect(getHitTierMeta(-1).bannerLabel).toBe('MIXED RECEPTION');
    expect(getHitTierMeta(0).bannerLabel).toBe('MARKET UNDERPERFORMER');
  });
});

describe('HitAnalyzerPane', () => {
  it('displays predicted class confidence and 3-class probability distribution', () => {
    const prediction = {
      is_hit: 1,
      prediction_label: 'Hit',
      confidence_score: 0.72,
      class_probabilities: { hit: 0.72, mixed: 0.21, flop: 0.07 },
      projected_rating_tier: 'Very Positive',
      features_used_count: 408,
      inference_duration_ms: 12.4,
      vibe_scores_source: 'lora_adapter',
      similar_games: []
    };

    render(<HitAnalyzerPane result={prediction} active={true} loading={false} onToggleActive={() => {}} />);

    expect(screen.getByText('COMMERCIAL HIT')).toBeInTheDocument();
    expect(screen.getAllByText('72.0%').length).toBeGreaterThanOrEqual(2);
    expect(screen.getByText('Hit')).toBeInTheDocument();
    expect(screen.getByText('Mixed')).toBeInTheDocument();
    expect(screen.getByText('21.0%')).toBeInTheDocument();
    expect(screen.getByText('Flop')).toBeInTheDocument();
    expect(screen.getByText('7.0%')).toBeInTheDocument();
  });
});

describe('App Navigation & Overview', () => {
  beforeEach(() => {
    window.history.pushState({}, '', '/');
    localStorage.clear();
    globalThis.fetch = vi.fn((url) => {
      if (String(url).includes('/health')) {
        return Promise.resolve({
          ok: true,
          json: () => Promise.resolve({ status: 'ok', llm_status: 'ready' })
        });
      }
      if (String(url).includes('/api/private-games')) {
        return Promise.resolve({
          ok: true,
          json: () => Promise.resolve([])
        });
      }
      if (String(url).includes('/games')) {
        return Promise.resolve({
          ok: true,
          json: () => Promise.resolve({ total: 0, games: [] })
        });
      }
      if (String(url).includes('/metadata')) {
        return Promise.resolve({
          ok: true,
          json: () => Promise.resolve({ primary_genres: ['Action', 'Indie'], split_counts: { all: 27810 } })
        });
      }
      return Promise.resolve({ ok: true, json: () => Promise.resolve({}) });
    });
  });

  it('renders LandingPage metrics and navigates to Developer Studio', async () => {
    render(<App />);

    expect(await screen.findByRole('heading', { name: 'GAMEMETRICS' })).toBeInTheDocument();
    expect(screen.getByText('27,810')).toBeInTheDocument();
    expect(screen.getByText('64.6%')).toBeInTheDocument();
    expect(screen.getByText('408')).toBeInTheDocument();

    fireEvent.click(screen.getByText('Launch Developer Studio'));

    await waitFor(() => {
      expect(window.location.pathname).toBe('/studio');
      expect(screen.getByText('My Private Projects')).toBeInTheDocument();
    });
  });
});
