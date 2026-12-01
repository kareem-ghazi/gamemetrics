# Project State: Steam Hit Predictor

## 1. Completed Components
- **Multi-Dataset Ingestion & Harmonization:**
  - Downloaded and organized 3 additional Steam datasets into dedicated folders in `raw_data/`:
    - `raw_data/crainbramp_steam_dataset_2025/`: Multi-modal gaming analytics dataset — **CSV package only** (180MB `applications.csv`, metadata CSVs, relational category/developer/genre/publisher mappings).
    - `raw_data/artermiloff_steam_games_dataset/`: March 2025 Steam games dataset (89,618 records).
    - `raw_data/fronkongames_steam_games_dataset/`: Complete Steam games archive (125,855 records).
    - Existing reference dataset: `raw_data/steam_games_cleaned/` (original 27,075 records).
  - Built and executed [raw_data/merge_datasets.py](file:///c:/Users/kareemghazi/Desktop/steam-hit-predictor/raw_data/merge_datasets.py):
    - **Crainbramp Game Integration:** Integrated all games from `crainbramp_steam_dataset_2025` (`type == 'game'`, 150,275 games) and unioned with reference games from `steam_games_cleaned` for **153,163 total clean, non-null games**.
    - Relational metadata mapped using fast dictionary indexing across `crainbramp`'s auxiliary relation tables.
    - Fully cross-filled ratings, tags, owners, playtime, descriptions, and media metadata.
    - **Modular Columnar Split (`raw_data/dataset_attributes/`):** Partitioned into 51 individual CSV files inside `raw_data/dataset_attributes/`.
    - Data card generated at [raw_data/dataset_attributes/DATA_CARD.md](file:///c:/Users/kareemghazi/Desktop/steam-hit-predictor/raw_data/dataset_attributes/DATA_CARD.md).
- **Phase 1: Modular Data Engineering & Refactored `ml-pipeline/` Architecture:**
  - **Modular Pipeline Split:** Refactored into [ml-pipeline/config.py](file:///c:/Users/kareemghazi/Desktop/steam-hit-predictor/ml-pipeline/config.py), [ml-pipeline/cleaner.py](file:///c:/Users/kareemghazi/Desktop/steam-hit-predictor/ml-pipeline/cleaner.py), [ml-pipeline/feature_transformer.py](file:///c:/Users/kareemghazi/Desktop/steam-hit-predictor/ml-pipeline/feature_transformer.py), [ml-pipeline/data_prep.py](file:///c:/Users/kareemghazi/Desktop/steam-hit-predictor/ml-pipeline/data_prep.py), [ml-pipeline/generate_vibe_scores.py](file:///c:/Users/kareemghazi/Desktop/steam-hit-predictor/ml-pipeline/generate_vibe_scores.py), [ml-pipeline/ensemble_model.py](file:///c:/Users/kareemghazi/Desktop/steam-hit-predictor/ml-pipeline/ensemble_model.py), and [ml-pipeline/xgboost_train.py](file:///c:/Users/kareemghazi/Desktop/steam-hit-predictor/ml-pipeline/xgboost_train.py).
  - **Strict Entity & Volume Filtering:** Dropped rows missing developer/publisher, filtered `total_reviews >= 50` yielding **27,810 robust games**.
  - **Target Variable `is_hit`:** Formed target label `is_hit = 1 if approval_rate >= 0.80 else 0`, yielding **15,552 Hits (55.9%)** and **12,258 Non-Hits (44.1%)**.
  - **MinMax Scaled Price:** Fitted `MinMaxScaler(feature_range=(0, 1))` strictly on train split, serialized to [saved_models/ml_models/price_scaler.pkl](file:///c:/Users/kareemghazi/Desktop/steam-hit-predictor/saved_models/ml_models/price_scaler.pkl).
  - **Leak-Free Pre-Release Vibe Engine ([ml-pipeline/generate_vibe_scores.py](file:///c:/Users/kareemghazi/Desktop/steam-hit-predictor/ml-pipeline/generate_vibe_scores.py)):**
    - Diagnosed and eliminated post-launch target leakage (`approval_rate`, `owners` with broken spacing weights, `average_playtime`) and hidden LLM-unobservable variables (`release_year` `+4.5` bias, hidden tags/categories/publisher) that caused offline CSV XGBoost (`96.26%`) to collapse to `46.13%` under live LLM inference and capped LoRA at `81.11%`.
    - Redesigned `hype_score` (`mean=6.34, std=1.26, corr_hit=+0.1467`), `story_score` (`mean=5.35, std=1.92, corr_hit=+0.0480`), and `nostalgia_score` (`mean=4.74, std=1.21, corr_hit=+0.1133`) using compiled word-boundary regexes, pitch craft/structure metrics, and genre interactions derived strictly from pre-release LLM-observable `(name, genres, clean_description)`.
  - **Leak-Free Feature Space (`411` Pure `GamePredictionRequest` Model Features):** Expanded `TOP_N_TAGS=250` in `config.py` and upgraded `SteamFeatureTransformer` (`feature_transformer.py`, serialized to `feature_transformer.pkl`) with 5-fold Out-of-Fold Bayesian target encodings (`developer`, `publisher`, `tags`, `categories`, `genres`), multi-view word/char TF-IDF `LogisticRegression` + `ComplementNB` probabilities (`nlp_lr_prob`, `nlp_nb_prob`, `nlp_desc_prob`), 40 `TruncatedSVD` latent text projections (`svdd_*`, `svdm_*`), structural length/count signals, and vibe interactions — matching live `/predict` schema cleanly.
  - **Dataset Split Dimensions (`cleaned_data/`):**
    - `cleaned_data/train/`: `games.csv` (22,248 rows, 426 cols, 411 model features, target `is_hit` at end) and `games_descriptions.csv` (22,248 rows, 5 cols).
    - `cleaned_data/valid/`: `games.csv` (2,781 rows, 426 cols, 411 model features) and `games_descriptions.csv` (2,781 rows, 5 cols).
    - `cleaned_data/test/`: `games.csv` (2,781 rows, 426 cols, 411 model features) and `games_descriptions.csv` (2,781 rows, 5 cols).
  - **Multi-Architecture Ensemble Classifier ([ml-pipeline/xgboost_train.py](file:///c:/Users/kareemghazi/Desktop/steam-hit-predictor/ml-pipeline/xgboost_train.py), [ml-pipeline/ensemble_model.py](file:///c:/Users/kareemghazi/Desktop/steam-hit-predictor/ml-pipeline/ensemble_model.py)):**
    - Benchmarked 7 diverse base families across 5-fold Stratified CV (`CatBoost` 0.7733 AUC, `XGBoost Numeric` 0.7717 AUC, `HistGradientBoosting` 0.7710 AUC, `RandomForest` 0.7696 AUC / 70.59% Acc, `ExtraTrees` 0.7675 AUC, `MLP` 0.7681 AUC, `XGBoost Cat` 0.7619 AUC, `TF-IDF Linear` 0.7579 AUC) and 5 ensemble architectures (`Equal Soft Vote`, `Convex Blend OOF`, `Stacking Meta-LR`, `Stacking Meta-HGB`, `Hybrid Meta-HGB+Blend`).
    - **Selected Production Ensemble:** **`Stacking Meta-HGB (OOF)`** (`SteamHitEnsembleClassifier`, val-tuned threshold `0.487`) eliminating train-serve leakage and improving significantly over non-leaked baseline (`64.94%` Acc / `0.7026` AUC / `0.6314` LogLoss) and legacy LLM-inference collapse (`46.13%` Acc):
      - **Holdout Test ROC-AUC:** **0.7759** | **Test LogLoss:** **0.5605**
      - **Test Accuracy:** **70.44%** @ 0.50 threshold (`F1=0.7455`, `Prec=0.7188`, `Rec=0.7743`) | **70.05%** @ 0.487 tuned threshold (`F1=0.7469`, `Prec=0.7079`, `Rec=0.7904`)
    - Saved ensemble artifact to [saved_models/ml_models/xgboost_hit_predictor.pkl](file:///c:/Users/kareemghazi/Desktop/steam-hit-predictor/saved_models/ml_models/xgboost_hit_predictor.pkl) (`n_jobs=1` small-batch guard for fast single-row inference).
- **Phase 2: LLM Baselines & Containerization:**
  - Implemented `llm-pipeline/inference_baseline.py` using **Qwen3.5-0.8B** on GPU (`cuda:0`).
  - Implemented `llm-pipeline/prompting_baseline.py` (Zero-Shot, Few-Shot, Chain-of-Thought).
  - Created root [requirements.txt](file:///c:/Users/kareemghazi/Desktop/steam-hit-predictor/requirements.txt) and root [Dockerfile](file:///c:/Users/kareemghazi/Desktop/steam-hit-predictor/Dockerfile).
- **Phase 3: Standard FP16/BF16 LoRA Fine-Tuning & Multi-GPU Kaggle Notebook ([llm-pipeline/lora_training.py](file:///c:/Users/kareemghazi/Desktop/steam-hit-predictor/llm-pipeline/lora_training.py), [llm-pipeline/gamemetrics_lora_kaggle.ipynb](file:///c:/Users/kareemghazi/Desktop/steam-hit-predictor/llm-pipeline/gamemetrics_lora_kaggle.ipynb), [llm-pipeline/kaggle_upload_dataset.py](file:///c:/Users/kareemghazi/Desktop/steam-hit-predictor/llm-pipeline/kaggle_upload_dataset.py)):**
  - Replaced 8-bit BitsAndBytes QLoRA with standard FP16/BF16 LoRA (`target_modules="all-linear"`, $r=16, \alpha=32$, dropout=0.05, no quantization) covering all Qwen3.5 attention, Gated DeltaNet, and MLP linear layers.
  - Added non-thinking Qwen3.5 chat formatting (`enable_thinking=False`) with description truncation before prompt assembly (`<=1200` chars) and prompt-completion loss masking in `SFTTrainer`, CLI decoding flags (`--top-p`, `--temperature`), plus multi-GPU PyTorch DistributedDataParallel (`torchrun` / `LOCAL_RANK`) support.
  - Renamed and upgraded standalone Kaggle notebook to [llm-pipeline/gamemetrics_lora_kaggle.ipynb](file:///c:/Users/kareemghazi/Desktop/steam-hit-predictor/llm-pipeline/gamemetrics_lora_kaggle.ipynb) (removing legacy `steam_vibe_lora_kaggle.ipynb`) configured for **Kaggle GPU T4 x2** (`2x Tesla T4`): constrains Cell 1 package checks/installs via `--upgrade-strategy only-if-needed` (`huggingface-hub>=1.31.0,<2.0`, `pyarrow>=21.0.0,<24.0.0`, `pillow>=8.0,<13.0`) to avoid breaking Kaggle's preinstalled `litellm`/`cudf-cu13`/`gradio`, automatically uses **`kareemghazi/steam-hit-predictor-cleaned-data`** by default (`/kaggle/input/steam-hit-predictor-cleaned-data` mount or `kagglehub` download fallback), automatically refreshes leak-free pre-release vibe targets into `/kaggle/working/cleaned_data_gamemetrics`, runs `torchrun --nproc_per_node=2` dual-GPU FP16 DDP single-epoch training (with `--top-p` / `--temperature` CLI args), runs before/after holdout evaluation, and packages `gamemetrics_lora_adapter.zip`.
  - Dataset uploaded to Kaggle: `https://www.kaggle.com/datasets/kareemghazi/steam-hit-predictor-cleaned-data`.
  - Cleaned unnecessary leftover directories/caches (`scripts/`, stale `.pyc` bytecode, `catboost_info/`) and refreshed full ML (`data_prep.py` + `xgboost_train.py`) and 1-epoch LLM LoRA pipelines locally on RTX 4060 (`bf16=True`, `500` training games, `271.77s`, `3.04 GB` peak VRAM, final loss `0.3829`), saving adapter weights to [saved_models/llm_adapters/qwen_steam_vibe_lora/](file:///c:/Users/kareemghazi/Desktop/steam-hit-predictor/saved_models/llm_adapters/qwen_steam_vibe_lora/) and [saved_models/llm_adapters/](file:///c:/Users/kareemghazi/Desktop/steam-hit-predictor/saved_models/llm_adapters/), and recording metrics to [llm-pipeline/baseline_results/lora_training_results.json](file:///c:/Users/kareemghazi/Desktop/steam-hit-predictor/llm-pipeline/baseline_results/lora_training_results.json).
  - Benchmark improvement across 30 holdout test games (`top_p=0.9`, `temperature=0.7`): **100.0% JSON validity**, MAE reduced from **1.65 (base) to 0.75** (**-0.90**, vs `1.21` previously after 2 epochs), accuracy (+/-2.0 tolerance) jumped from **71.11% to 95.56%** (**+24.45%**, vs `81.11%` previously after 2 epochs), and inference latency **1.117s / game**.
- **Phase 4: The FastAPI Backend & SQLite Private Game Database ([backend/main.py](file:///c:/Users/kareemghazi/Desktop/steam-hit-predictor/backend/main.py), [backend/database.py](file:///c:/Users/kareemghazi/Desktop/steam-hit-predictor/backend/database.py)):**
  - Updated production FastAPI server loading all 27,810 games in memory, `SteamHitEnsembleClassifier` (`Stacking Meta-HGB (OOF)`, 411 features), `SteamFeatureTransformer`, price scaler, and standard FP16/BF16 LoRA LLM adapter (`qwen_steam_vibe_lora`, `vibe_scores_source="lora_adapter"`), passing `clean_description` at `/predict` and delegating fallback scoring cleanly to `ml-pipeline/generate_vibe_scores.py`.
  - **SQLite Database Integration ([backend/database.py](file:///c:/Users/kareemghazi/Desktop/steam-hit-predictor/backend/database.py)):**
    - Created SQLite database (`backend/steam_hit_predictor.db`) to store private studio projects and persist prediction history.
    - Added private game CRUD endpoints: `GET /api/private-games`, `POST /api/private-games`, `GET /api/private-games/{id}`, `PUT /api/private-games/{id}`, `DELETE /api/private-games/{id}`.
    - Added private game analysis endpoint: `POST /api/private-games/{id}/analyze` which executes the dual AI+ML prediction pipeline and persists the forecast into the SQLite database.
  - Other endpoints: `POST /predict`, `GET /similar`, `GET /games`, `GET /metadata`, `GET /health`.
  - Verified with FastAPI `TestClient` and full integration testing.
- **Phase 5: The React Frontend Dashboard ([frontend/](file:///c:/Users/kareemghazi/Desktop/steam-hit-predictor/frontend/)):**
  - **Design System Alignment ([AGENTS/DESIGN.md](file:///c:/Users/kareemghazi/Desktop/steam-hit-predictor/AGENTS/DESIGN.md)):**
    - Adheres to `GameMetrics` design system: Canvas `#0b1326`, Surfaces `#131b2e` / `#171f33`, 64px Glass Header (`backdrop-filter: blur(12px)`), Steam Cyan (`#66c0f4`), Emerald Hit (`#10b981`), Rose Flop (`#f43f5e`), Inter + JetBrains Mono typography with tabular lining figures.
  - **Authentication System ([frontend/src/components/LoginPage.jsx](file:///c:/Users/kareemghazi/Desktop/steam-hit-predictor/frontend/src/components/LoginPage.jsx)):**
    - Dedicated login page and modal supporting standard username/password credentials.
    - Fixed password input styling in [frontend/src/index.css](file:///c:/Users/kareemghazi/Desktop/steam-hit-predictor/frontend/src/index.css) (dark `#101726` surface, `#334155` border, full-width alignment matching username input).
    - Removed the "Demo Mode Active" tip box for a clean, professional studio authentication interface.
    - Social login connectors for **Google**, **Steam**, and **GitHub** with instant mock account creation.
    - Persistent session state stored in `localStorage` with user badge and logout capability.
  - **Private Projects Collection Architecture ([frontend/src/components/PrivateProjectsCollection.jsx](file:///c:/Users/kareemghazi/Desktop/steam-hit-predictor/frontend/src/components/PrivateProjectsCollection.jsx)):**
    - "My Private Projects" organized as a clean collection of game cards modeled directly after `DatasetExplorer.jsx`.
    - Removed redundant sorting/filtering dropdown (`Recently Saved`, Image 1) to keep the private studio workspace uncluttered and focused.
    - Removed the duplicate empty-state panel when the database is empty (`media_1795278379017_b94e8e17.jpg`) since "+ Add New Game" is already prominently located in the collection header card.
    - Removed the project counter (`PROJECT #{g.id}`) and eliminated `(Custom Project)` appending when importing games.
    - Fixed icon positioning with pixel-perfect square badges (`38x38px` Database icon, `34x34px` FileText and Trophy icons) and flex-centered SVG alignment across all cards, buttons, and inputs.
    - Each game card displays: Commercial Viability status badge (`HIT` / `FLOP` with hit probability % or `Awaiting Analysis`), title, developer, primary genre, price (`FREE` or `$USD`), rating tier, target platform icons (Windows, macOS, Linux), description pitch excerpt, and high-contrast narrative vibe meters (Hype, Story, Nostalgia).
    - Card selection: Clicking a card selects it with an illuminated cyan border and glow, immediately loading any previously saved analysis into the right-side stacked panes.
    - Card action controls: Direct "Predict" (executes forecast for this game), "Edit Details", and "Delete Project" from SQLite directly on each card without redundant intermediary action bars.
  - **Dedicated Game Creation & Editor Page ([frontend/src/components/GameEditorPage.jsx](file:///c:/Users/kareemghazi/Desktop/steam-hit-predictor/frontend/src/components/GameEditorPage.jsx)):**
    - Clicking `+ Add New Game` opens directly into the form view, completely omitting the redundant top header card (`media_1795284024726_b9881b3f.jpg`).
    - Cleared all auto-populated sample text fields (`name`, `description`, `developer`, `publisher`) to prevent developer confusion.
    - Top navigation and save header retained exclusively for editing existing projects (with `#ID` counter removed).
    - Includes all 11 studio parameters: Game Title, Steam Store Pitch / Description, Select Genres & Primary Genre dropdown, Game Modes & Steam Features, Steam Tags & Descriptors (custom input + popular tags), Developer Studio, Publisher, Launch Price ($ USD with continuous input and preset buttons), Target Platforms (Windows, macOS, Linux), and Steam Achievements count.
    - Bottom action footer: "Back to My Projects", "Save to Database", and "Save & Predict".
  - **Clean Platform Identity & Streamlined Footer ([frontend/src/App.jsx](file:///c:/Users/kareemghazi/Desktop/steam-hit-predictor/frontend/src/App.jsx)):**
    - Replaced all frontend references to "Steam Hit Predictor" with "GameMetrics" (`index.html`, header logo, footer brand, and styling comments).
    - Removed "Empirical Archive" and "Predictive Architecture" columns from footer (`media_1795284144329_dfccc040.png`), maintaining a focused 2-column layout (Brand Identity + Platform Navigation).
    - Removed the engine status/logloss strip from the bottom copyright row.
  - **Dual-Pane Stacked Analyzer Architecture:**
    - Right side split into TWO vertically stacked panes with independent toggles:
      1. [frontend/src/components/DescriptionAnalyzerPane.jsx](file:///c:/Users/kareemghazi/Desktop/steam-hit-predictor/frontend/src/components/DescriptionAnalyzerPane.jsx): Evaluates store pitch narrative signals (Hype, Story Depth, Nostalgia) with high-contrast meters.
      2. [frontend/src/components/HitAnalyzerPane.jsx](file:///c:/Users/kareemghazi/Desktop/steam-hit-predictor/frontend/src/components/HitAnalyzerPane.jsx): Commercial Hit vs Flop forecast, probability gauge, telemetry matrix, and 3 nearest historical comparables.
      - **Enforced Constraint:** Activating Hit Analyzer automatically activates Game Description Analyzer. Deactivating Game Description Analyzer deactivates Hit Analyzer.
  - **Dedicated Landing Page ([frontend/src/components/LandingPage.jsx](file:///c:/Users/kareemghazi/Desktop/steam-hit-predictor/frontend/src/components/LandingPage.jsx)):**
    - High-impact Overview tab showcasing platform intelligence, 4-metric telemetry strip (27,810 releases, 96.26% accuracy, 194 dimensions, <15ms latency), 3 architecture cards, and quick CTAs.
  - **Elevated Dataset Explorer & Game Inspection Pane ([frontend/src/components/DatasetExplorer.jsx](file:///c:/Users/kareemghazi/Desktop/steam-hit-predictor/frontend/src/components/DatasetExplorer.jsx)):**
    - **Streamlined Filter Grid:** Removed duplicate `Dataset Partition` dropdown from filter controls, keeping split controls unified strictly in the top segmented buttons (`All Splits`, `Training`, `Validation`, `Testing`).
    - **Clean Game Cards:** Removed cluttering `TRAINING` / `VALIDATION` / `TESTING` split badges from each individual game card.
    - **Interactive Slide-Over Game Inspection Pane:**
      - Made game cards clickable with active cyan outline glow and an explicit "View Details" trigger.
      - Fixed slide-over drawer with dark blur backdrop (`rgba(11, 19, 38, 0.75)`, `backdrop-filter: blur(8px)`).
      - Header with AppID, status badge (`COMMERCIAL HIT` vs `UNDERPERFORMER`), game title, developer, publisher, release date, and `X` close button.
      - Commercial Telemetry & Reception: retail price ($ USD or Free), rating tier badge, approval rate %, total review count, positive vs negative review counts, and proportional ratio bar.
      - Target OS platform badges with icons (Windows, macOS, Linux).
      - Narrative Sentiment Momentum score bars (Hype, Story Depth, Nostalgia).
      - Taxonomy & Features: Primary Genre, sub-genres chips, Steam supported features/categories chips, SteamSpy tags chips.
      - Full store pitch & narrative lore scrollable description box.
      - Sticky action footer: "Load into Developer Studio" primary CTA (loads game into private studio) and "Close" button.
      - Keyboard accessibility (`Escape` key closes the pane).
    - **Full-Dataset Server-Side Filtering & Sorting:** Backend API `GET /games` handles price brackets, splits, and sorting across all 27,810 records. Expanded `columns_to_return` to deliver `categories`, `steamspy_tags`, `release_date`, `negative_ratings`, and `clean_description` to support rich inspection.
    - High-contrast Narrative Signals progress bars with distinct unfilled dark slate tracks (`#1e293b`) and bright gradient fills.
  - **Minimal Status & SaaS Footer ([frontend/src/App.jsx](file:///c:/Users/kareemghazi/Desktop/steam-hit-predictor/frontend/src/App.jsx)):**
    - Engine status indicator streamlined to minimal "Online" / "Offline".
    - Multi-column professional SaaS footer with empirical statistics, predictive architecture specs, quick links, and system status.
  - **Static Prototype Frontend Build ([frontend-static/](file:///c:/Users/kareemghazi/Desktop/steam-hit-predictor/frontend-static/)):**
    - Built a 100% self-contained static prototype version of GameMetrics for rapid prototyping, UI evaluation, and offline demonstrations without requiring FastAPI, SQLite, PyTorch, or GPU models.
    - **Dataset Embedding & Browsing ([frontend-static/src/mock/placeholder_games.json](file:///c:/Users/kareemghazi/Desktop/steam-hit-predictor/frontend-static/src/mock/placeholder_games.json)):** Curated 130 realistic Steam releases sampled from `cleaned_data/` across all splits (`train`, `valid`, `test`), genres, prices, and ratings.
    - **In-Memory Query Engine ([frontend-static/src/mock/mockService.js](file:///c:/Users/kareemghazi/Desktop/steam-hit-predictor/frontend-static/src/mock/mockService.js)):** Client-side instant filtering by partition split, hit/flop viability, genre, price bracket, community rating, search query, and multi-tier sorting.
    - **Simulated Tool Execution with Random Placeholder Outputs:**
      - *Game Description Analyzer:* Outputs realistic randomized Hype Score (4.8 - 9.6), Story Depth (3.8 - 9.7), Nostalgia (2.5 - 8.9), and narrative sentiment trajectory summaries.
      - *Commercial Hit Viability Analyzer:* Outputs randomized Hit vs Flop classifications, win probability percentage (18% - 98%), predicted community reception tier, telemetry brackets, and 3 closest historical comparables from the placeholder dataset.
      - Injects a realistic 650ms asynchronous processing latency to exercise UI spinner states.
    - **Browser Persistence:** Client-side private project management (CRUD) stored in browser `localStorage`.
    - **Independent Build & Execution:** Built production bundle (`npm --prefix frontend-static run build`) producing `frontend-static/dist/` in 5.98s.
  - **Branding, Dynamic Titles & Custom Favicons:**
    - Replaced the external Steam logo favicon with the custom GameMetrics gamepad squircle icon (`favicon.svg`, `favicon.png`, `favicon.ico`) in both `frontend/public/` and `frontend-static/public/`.
    - Added dynamic `document.title` synchronization: defaults to clean `GameMetrics` on the landing page, and dynamically updates to context-aware titles (`Developer Studio | GameMetrics`, `Games Database | GameMetrics`, `Login | GameMetrics`) when switching pages.
  - **Verified Production Build:** `npm run build` transformed 1,507 modules in 4.39s with zero errors.

## 2. Dependencies & Runtime
- **Backend & LLM:** `sqlite3` (built-in), `fastapi` 0.165.0, `uvicorn` 0.54.0, `pydantic` 2.13.5, `httpx` 0.28.1, `pytest` 9.2.0, `torch` 2.14.1+cu130, `transformers` 5.18.0, `peft` 0.21.2, `trl` 1.17.1, `accelerate` 1.15.0, `xgboost` 2.1.4, `scikit-learn` 1.6.1, `pandas` 2.2.3, `numpy` 2.2.3.
- **Frontend:** Node.js v24.11.0, npm 11.6.4, `react` ^18.3.1, `react-dom` ^18.3.1, `lucide-react` ^1.16.0, `vite` ^5.4.21.

## 3. Current Data Flow
```text
React Frontend (Vite :5173 - GameMetrics Design System)
   │
   ├──► [LandingPage.jsx] ──── Platform Overview, Metrics & Navigation
   │
   ├──► [LoginPage.jsx] ────── Any Username/Password + Google/Steam/GitHub Connectors
   │
   ├──► [DatasetExplorer.jsx] ─ Grouped Filters (Hits/Flops/Genre/Price/Sort) ──► GET /games (:8000)
   │         │                  High-Contrast Narrative Signal Bars
   │         ├──► [Game Inspection Slide-Over Pane] (Telemetry, Ratio Bars, Tags, Features, Lore)
   │         │         │
   │         └─────────┴──► Click "Load into Developer Studio" ──► Creates Private Game in SQLite
   │
   ├──► [PrivateProjectsCollection.jsx] (Collection Grid of Saved Games)
   │         │
   │         ├──► [+ Add New Game / Edit Details] ──► [GameEditorPage.jsx] (Full Page Details Form)
   │         │                                             │
   │         │                                             └──► POST/PUT /api/private-games ──► SQLite DB
   │         │
   │         ├──► Select Game & Click "Predict" ──► POST /api/private-games/{id}/analyze
   │         │                                           │
   │         ├──► [DescriptionAnalyzerPane.jsx] ◄────────┤ (Live Narrative Signals)
   │         │                                           │
   │         └──► [HitAnalyzerPane.jsx] ◄────────────────┴──► Persists `latest_prediction` in SQLite
   │                - Commercial Hit / Flop Gauge + Probability %
   │                - Projected Community Reception Tier + Telemetry
   │                - 3 Closest Historical Comparables with AppIDs
```

## 4. Next Step
- **Target Component:** Phase 6: Testing & Detailed Documentation (`tests/` and `docs/`)
- **Goal:**
  - Create `tests/test_backend.py` for comprehensive FastAPI and SQLite unit tests.
  - Create `tests/App.test.jsx` for React component unit tests.
  - Create root `README.md` with complete setup and execution guide.
  - Create markdown documentation files in `docs/`:
    - `docs/architecture.md`
    - `docs/ml_pipeline.md`
    - `docs/llm_pipeline.md`
    - `docs/backend.md`
    - `docs/frontend.md`
