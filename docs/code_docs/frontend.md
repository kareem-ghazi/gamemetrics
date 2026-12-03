# Frontend Dashboard (`frontend/` & `frontend-static/`)

GameMetrics provides a React + Vite dashboard (`frontend/`) connected to FastAPI via Vite `/api` proxy, plus a zero-backend static prototype (`frontend-static/`) powered by `mockService.js` and `placeholder_games.json` (130 curated Steam releases).

## URL Routing (`App.jsx`)

- `/` — `LandingPage.jsx`: Platform overview and live telemetry strip (`27,810` releases, `64.6%` 3-class accuracy, `0.769` ROC-AUC, `408` features).
- `/studio` — `PrivateProjectsCollection.jsx`: Saved studio projects grid with search, status filters (`All`, `Analyzed`, `Awaiting`), per-game async forecasting state (`analyzingGameIds`, `predictionsByGameId`), and stacked analysis panes (`DescriptionAnalyzerPane.jsx`, `HitAnalyzerPane.jsx`).
- `/studio/new` & `/studio/edit/:id` — `GameEditorPage.jsx`: 11-parameter studio form with `Save to Database` and `Save & Predict` actions.
- `/database` — `DatasetExplorer.jsx`: Paginated explorer over all 27,810 Steam releases with split tabs, 3-class outcome filters (`Hit`, `Mixed`, `Flop`), price brackets, sorting, slide-over inspection drawer, and `Load into Developer Studio` import with toast notification.
- `/login` — `LoginPage.jsx`: Studio credentials and social sign-in persisted in `localStorage` (`gamemetrics_user`).

## Forecast Visualization (`HitAnalyzerPane.jsx` & `tierUtils.js`)

- **3-Class Banner:** Maps `is_hit` via `getHitTierMeta` to `COMMERCIAL HIT` (`1`), `MIXED RECEPTION` (`-1`), or `MARKET UNDERPERFORMER` (`0`) alongside the predicted class `confidence_score` percentage.
- **Confidence Card:** Displays the full 3-class probability distribution (`Hit`, `Mixed`, `Flop`) and 3 nearest historical Steam comparables.
