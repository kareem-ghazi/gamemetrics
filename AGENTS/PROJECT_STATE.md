# Project State: GameMetrics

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
  - **Modular Pipeline Split:** Refactored into [ml-pipeline/config.py](file:///c:/Users/kareemghazi/Desktop/steam-hit-predictor/ml-pipeline/config.py), [ml-pipeline/cleaner.py](file:///c:/Users/kareemghazi/Desktop/steam-hit-predictor/ml-pipeline/cleaner.py), [ml-pipeline/feature_transformer.py](file:///c:/Users/kareemghazi/Desktop/steam-hit-predictor/ml-pipeline/feature_transformer.py), [ml-pipeline/data_prep.py](file:///c:/Users/kareemghazi/Desktop/steam-hit-predictor/ml-pipeline/data_prep.py), [ml-pipeline/generate_vibe_scores.py](file:///c:/Users/kareemghazi/Desktop/steam-hit-predictor/ml-pipeline/generate_vibe_scores.py), and [ml-pipeline/xgboost_train.py](file:///c:/Users/kareemghazi/Desktop/steam-hit-predictor/ml-pipeline/xgboost_train.py) (`ensemble_model.py` removed).
  - **Strict Entity & Volume Filtering:** Dropped rows missing developer/publisher, filtered `total_reviews >= 50` yielding **27,810 robust games**.
  - **3-Class Target Variable (`is_hit`):** Split `approval_rate` cleanly into **15,552 Hits (`>= 80%`, `55.9%`, `is_hit=1`)**, **3,525 Flops (`< 60%`, `12.7%`, `is_hit=0`)**, and **8,733 Mixed (`60%–80%`, `31.4%`, `is_hit=-1`)** via `ml-pipeline/config.py` + `ml-pipeline/data_prep.py`, keeping all **27,810** games in `cleaned_data/` for Dataset Explorer browsing, 3-class XGBoost training, and historical similarity search.
  - **MinMax Scaled Price:** Fitted `MinMaxScaler(feature_range=(0, 1))` strictly on train split, serialized to [saved_models/ml_models/price_scaler.pkl](file:///c:/Users/kareemghazi/Desktop/steam-hit-predictor/saved_models/ml_models/price_scaler.pkl).
  - **Leak-Free Pre-Release Vibe Engine ([ml-pipeline/generate_vibe_scores.py](file:///c:/Users/kareemghazi/Desktop/steam-hit-predictor/ml-pipeline/generate_vibe_scores.py)):**
    - Diagnosed and eliminated post-launch target leakage (`approval_rate`, `owners` with broken spacing weights, `average_playtime`) and hidden LLM-unobservable variables (`release_year` `+4.5` bias, hidden tags/categories/publisher) that caused offline CSV XGBoost (`96.26%`) to collapse to `46.13%` under live LLM inference and capped LoRA at `81.11%`.
    - Redesigned `hype_score` (`mean=6.34, std=1.26, corr_hit=+0.1467`), `story_score` (`mean=5.35, std=1.92, corr_hit=+0.0480`), and `nostalgia_score` (`mean=4.74, std=1.21, corr_hit=+0.1133`) using compiled word-boundary regexes, pitch craft/structure metrics, and genre interactions derived strictly from pre-release LLM-observable `(name, genres, clean_description)`.
  - **408 Numeric Feature Space (`412` Model Columns):** `TOP_N_TAGS=250` in `config.py` and `SteamFeatureTransformer` (`feature_transformer.py`, serialized to `feature_transformer.pkl`) with 5-fold 3-class Out-of-Fold Bayesian target encodings (`oof_dev_*`, `oof_pub_*`, `oof_tags_*`, `oof_cats_*`, `oof_genres_*` across `flop`/`mixed`/`hit`), unsupervised TF-IDF/SVD (`svdd_*`, `svdm_*`), multi-label tags/categories/genres/platforms, and structural/vibe signals fit cleanly on the train split (`22,248` rows), from which `xgboost_train.py` selects strictly `408` numeric columns.
  - **Dataset Split Dimensions (`cleaned_data/`):**
    - `cleaned_data/train/`: `games.csv` (22,248 rows, 427 cols, 412 model features / 408 numeric XGBoost features, target `is_hit` at end) and `games_descriptions.csv` (22,248 rows, 5 cols).
    - `cleaned_data/valid/`: `games.csv` (2,781 rows, 427 cols) and `games_descriptions.csv` (2,781 rows, 5 cols).
    - `cleaned_data/test/`: `games.csv` (2,781 rows, 427 cols) and `games_descriptions.csv` (2,781 rows, 5 cols).
  - **3-Class Numeric XGBoost Classifier ([ml-pipeline/xgboost_train.py](file:///c:/Users/kareemghazi/Desktop/steam-hit-predictor/ml-pipeline/xgboost_train.py)):**
    - Trained a single **`XGBoost (Numeric)`** (`xgb.XGBClassifier(objective="multi:softprob", num_class=3)`, `tree_method="hist"`, `max_depth=4`, `learning_rate=0.03`, `reg_lambda=5.0`, `reg_alpha=0.5`, `min_child_weight=10`, early stopped at `best_iter=1001` in `31.48s`) across all `22,248` train games (`Hit=1`, `Mixed=-1`, `Flop=0`) and `408` numeric features:
      - **Holdout Test (`2,781` games):** **`64.55%` Accuracy** | **`0.5168` Balanced Accuracy** | **`0.5349` Macro F1** | **`0.7692` ROC-AUC (OvR)** | **`0.7772` LogLoss** (direct 3-class `argmax` prediction with no confidence threshold gating).
    - Saved model artifact to [saved_models/ml_models/xgboost_hit_predictor.pkl](file:///c:/Users/kareemghazi/Desktop/steam-hit-predictor/saved_models/ml_models/xgboost_hit_predictor.pkl).
- **Phase 2: LLM Baselines & Containerization:**
  - Implemented `llm-pipeline/inference_baseline.py` using **Qwen3.5-0.8B** on GPU (`cuda:0`).
  - Implemented `llm-pipeline/prompting_baseline.py` (Zero-Shot, Few-Shot, Chain-of-Thought).
  - Created root [requirements.txt](file:///c:/Users/kareemghazi/Desktop/steam-hit-predictor/requirements.txt) and root [Dockerfile](file:///c:/Users/kareemghazi/Desktop/steam-hit-predictor/Dockerfile).
- **Phase 3: Standard FP16/BF16 LoRA Fine-Tuning & Multi-GPU Kaggle Notebook ([llm-pipeline/lora_training.py](file:///c:/Users/kareemghazi/Desktop/steam-hit-predictor/llm-pipeline/lora_training.py), [llm-pipeline/gamemetrics_lora_kaggle.ipynb](file:///c:/Users/kareemghazi/Desktop/steam-hit-predictor/llm-pipeline/gamemetrics_lora_kaggle.ipynb), [llm-pipeline/kaggle_upload_dataset.py](file:///c:/Users/kareemghazi/Desktop/steam-hit-predictor/llm-pipeline/kaggle_upload_dataset.py)):**
  - Replaced 8-bit BitsAndBytes QLoRA with standard FP16/BF16 LoRA (`target_modules="all-linear"`, $r=16, \alpha=32$, dropout=0.05, no quantization) covering all Qwen3.5 attention, Gated DeltaNet, and MLP linear layers.
  - Added non-thinking Qwen3.5 chat formatting (`enable_thinking=False`) with description truncation before prompt assembly (`<=1200` chars) and prompt-completion loss masking in `SFTTrainer`, CLI decoding flags (`--top-p`, `--temperature`), `disable_incompatible_peft_torchao()` guard for unsupported container `torchao<0.16.0` installs, plus multi-GPU PyTorch DistributedDataParallel (`torchrun` / `LOCAL_RANK`, `device_id` + `try/finally` process-group cleanup) support.
  - Aligned [llm-pipeline/lora_training.py](file:///c:/Users/kareemghazi/Desktop/steam-hit-predictor/llm-pipeline/lora_training.py) and [llm-pipeline/gamemetrics_lora_kaggle.ipynb](file:///c:/Users/kareemghazi/Desktop/steam-hit-predictor/llm-pipeline/gamemetrics_lora_kaggle.ipynb) (`10` modular cells, `561` lines) to share the exact same top-level editable parameters (`MODEL_ID`, `DATA_DIR`/`KAGGLE_DATASET`, `OUTPUT_DIR`, `SEED=42`, `MAX_TRAIN_SAMPLES=None`, `MAX_EVAL_SAMPLES=1000`, `EPOCHS=1`, `BATCH_SIZE=4`, `GRAD_ACCUM=2`, `LORA_R=32`, `LORA_ALPHA=32`, `EVAL_BATCH_SIZE=16`, `TOP_P=0.9`, `TEMPERATURE=0.7`, `TOLERANCE=0.5`) while leaving all other `LoraConfig`/`SFTConfig`/tokenizer settings at library defaults; splits Kaggle DDP logic across `gamemetrics_utils.py`, `gamemetrics_eval.py`, and `gamemetrics_train.py` (`train_config.json`), runs `torchrun --nproc_per_node=2`, verifies sample inference, and exports `/kaggle/working/gamemetrics_lora_adapter.zip`.
  - Dataset uploaded to Kaggle: `https://www.kaggle.com/datasets/kareemghazi/steam-hit-predictor-cleaned-data`.
  - Refactored and simplified `ml-pipeline/` (`cleaner.py`, `data_prep.py`), `llm-pipeline/` (`inference_baseline.py`, `prompting_baseline.py`, `kaggle_upload_dataset.py`), `backend/` (`database.py`, `main.py`), and `frontend/` + `frontend-static/` (`PrivateProjectsCollection.jsx`, `mockService.js`) to remove defensive path/existence checks, redundant sorting/try-except wrappers, legacy `hit_probability`/`borderline` schema normalizers, and unused imports/fallbacks while leaving `raw_data/`, `gamemetrics_lora_kaggle.ipynb`, and `lora_training.py` untouched.
  - Executed full 1-epoch FP16 DDP training on Kaggle **2x Tesla T4** (`22,248` training games, `2,896.01s`, final train loss `0.2033`), recording metrics in [llm-pipeline/baseline_results/lora_training_results.json](file:///c:/Users/kareemghazi/Desktop/steam-hit-predictor/llm-pipeline/baseline_results/lora_training_results.json) with adapter weights in [saved_models/llm_adapters/gamemetrics_lora_adapter/](file:///c:/Users/kareemghazi/Desktop/steam-hit-predictor/saved_models/llm_adapters/gamemetrics_lora_adapter/).
  - Benchmark improvement across 1,000 holdout test games (`top_p=0.9`, `temperature=0.7`, `tolerance=0.5`): **100.0% JSON validity**, MAE reduced from **1.95 (base) to 0.11** (**-1.84**), accuracy (+/-0.5 tolerance) jumped from **14.93% to 95.43%** (**+80.5%**), and inference latency **0.251s / game** (`eval_batch_size=16`).
- **Phase 4: The FastAPI Backend & SQLite Private Game Database ([backend/main.py](file:///c:/Users/kareemghazi/Desktop/steam-hit-predictor/backend/main.py), [backend/database.py](file:///c:/Users/kareemghazi/Desktop/steam-hit-predictor/backend/database.py)):**
  - Updated production FastAPI server loading all 27,810 games in memory, `XGBoost (Numeric)` 3-class classifier (`408` numeric features), `SteamFeatureTransformer`, price scaler, and standard FP16/BF16 LoRA LLM adapter (`saved_models/llm_adapters/gamemetrics_lora_adapter`, `vibe_scores_source="lora_adapter"`), migrated `GamePredictionRequest` Pydantic V2 `Field` schemas to `json_schema_extra={"example": ...}` (zero deprecation warnings), passed `clean_description` at `/predict`, delegated scoring fallback to `ml-pipeline/generate_vibe_scores.py`, and classified directly into `Hit`, `Mixed`, or `Flop` via `argmax` over `class_probabilities`.
  - **SQLite Database Integration ([backend/database.py](file:///c:/Users/kareemghazi/Desktop/steam-hit-predictor/backend/database.py)):**
    - Created SQLite database (`backend/gamemetrics.db`) to store private studio projects and persist prediction history.
    - Added private game CRUD endpoints: `GET /api/private-games`, `POST /api/private-games`, `GET /api/private-games/{id}`, `PUT /api/private-games/{id}`, `DELETE /api/private-games/{id}`.
    - Added private game analysis endpoint: `POST /api/private-games/{id}/analyze` which executes the dual AI+ML prediction pipeline and persists the 3-tier forecast into SQLite.
  - Updated `GET /games` (`is_hit` query param accepts `1`, `-1`, `0`) and `GET /metadata` (`tier_counts`, `thresholds`, `model_metrics`).
  - Verified with FastAPI `TestClient` across all 9 endpoint tests (`tests/test_dataset_endpoints.py`, 9/9 passed in `21.49s`).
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
    - Each game card displays: 3-tier Commercial Viability badge (`HIT` emerald / `BORDERLINE` amber / `FLOP` rose via shared `frontend/src/utils/tierUtils.js` with hit probability % or `UNANALYZED`), title, developer, primary genre, price (`FREE` or `$USD`), rating tier, target platform icons (Windows, macOS, Linux), description pitch excerpt, and high-contrast narrative vibe meters (Hype, Story, Nostalgia).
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
      2. [frontend/src/components/HitAnalyzerPane.jsx](file:///c:/Users/kareemghazi/Desktop/steam-hit-predictor/frontend/src/components/HitAnalyzerPane.jsx): 3-class commercial forecast (`COMMERCIAL HIT` emerald / `MIXED RECEPTION` amber / `MARKET UNDERPERFORMER` rose without distribution subcaption under banner), headline predicted-class confidence % + gauge, telemetry matrix with per-class `Hit` / `Mixed` / `Flop` probability distribution inside the Confidence card, and 3 nearest historical comparables.
      - **URL Routing & Multi-Game Isolation ([frontend/src/App.jsx](file:///c:/Users/kareemghazi/Desktop/steam-hit-predictor/frontend/src/App.jsx)):** Added History API URL routing (`/`, `/studio`, `/studio/new`, `/studio/edit/:id`, `/database`, `/login`) with native multi-tab `<a href>` navigation, per-game `analyzingGameIds` / `predictionsByGameId` tracking, and direct Explorer-to-Studio save with toast feedback.
      - **Enforced Constraint:** Activating Hit Analyzer automatically activates Game Description Analyzer. Deactivating Game Description Analyzer deactivates Hit Analyzer.
  - **Dedicated Landing Page ([frontend/src/components/LandingPage.jsx](file:///c:/Users/kareemghazi/Desktop/steam-hit-predictor/frontend/src/components/LandingPage.jsx)):**
    - High-impact Overview tab showcasing platform intelligence, 4-metric telemetry strip (`27,810` releases, `91.2%` confident accuracy & `0.897` ROC-AUC, `407` Numeric & NLP features, `< 10 s` latency), 3 architecture cards (`3-Class Hit / Mixed / Flop classification`), and quick CTAs.
  - **Elevated Dataset Explorer & Game Inspection Pane ([frontend/src/components/DatasetExplorer.jsx](file:///c:/Users/kareemghazi/Desktop/steam-hit-predictor/frontend/src/components/DatasetExplorer.jsx)):**
    - **Streamlined Filter Grid:** Removed duplicate `Dataset Partition` dropdown from filter controls, keeping split controls unified strictly in the top segmented buttons (`All Splits`, `Training`, `Validation`, `Testing`), paired with 4 segmented outcome tabs (`All Releases`, `Hits (≥80%)`, `Mixed (60–79%)`, `Flops (<60%)`).
    - **Clean Game Cards:** Removed cluttering `TRAINING` / `VALIDATION` / `TESTING` split badges from each individual game card and added 3-tier `HIT` / `BORDERLINE` / `FLOP` pills via `tierUtils`.
    - **Interactive Slide-Over Game Inspection Pane:**
      - Made game cards clickable with active cyan outline glow and an explicit "View Details" trigger.
      - Fixed slide-over drawer with dark blur backdrop (`rgba(11, 19, 38, 0.75)`, `backdrop-filter: blur(8px)`).
      - Header with AppID, 3-tier status badge (`COMMERCIAL HIT`, `BORDERLINE / MIXED`, or `MARKET UNDERPERFORMER`), game title, developer, publisher, release date, and `X` close button.
      - Commercial Telemetry & Reception: retail price ($ USD or Free), rating tier badge, approval rate %, total review count, positive vs negative review counts, and proportional ratio bar.
      - Target OS platform badges with icons (Windows, macOS, Linux).
      - Narrative Sentiment Momentum score bars (Hype, Story Depth, Nostalgia).
      - Taxonomy & Features: Primary Genre, sub-genres chips, Steam supported features/categories chips, SteamSpy tags chips.
      - Full store pitch & narrative lore scrollable description box.
      - Sticky action footer: "Save to Developer Studio" primary CTA (saves directly into SQLite/storage, stays on `/database`, and shows a toast notification) and "Close" button.
      - Keyboard accessibility (`Escape` key closes the pane).
    - **Full-Dataset Server-Side Filtering & Sorting:** Backend API `GET /games` handles price brackets, splits, 3-tier `is_hit` filters, and sorting across all 27,810 records. Expanded `columns_to_return` to deliver `categories`, `steamspy_tags`, `release_date`, `negative_ratings`, and `clean_description` to support rich inspection.
    - High-contrast Narrative Signals progress bars with distinct unfilled dark slate tracks (`#1e293b`) and bright gradient fills.
  - **Minimal Status & SaaS Footer ([frontend/src/App.jsx](file:///c:/Users/kareemghazi/Desktop/steam-hit-predictor/frontend/src/App.jsx)):**
    - Engine status indicator streamlined to minimal "Online" / "Offline".
    - Multi-column professional SaaS footer with empirical statistics, predictive architecture specs, quick links, and system status.
  - **Static Prototype Frontend Build ([frontend-static/](file:///c:/Users/kareemghazi/Desktop/steam-hit-predictor/frontend-static/)):**
    - Built a 100% self-contained static prototype version of GameMetrics for rapid prototyping, UI evaluation, and offline demonstrations without requiring FastAPI, SQLite, PyTorch, or GPU models.
    - **Dataset Embedding & Browsing ([frontend-static/src/mock/placeholder_games.json](file:///c:/Users/kareemghazi/Desktop/steam-hit-predictor/frontend-static/src/mock/placeholder_games.json)):** Curated 130 realistic Steam releases sampled from `cleaned_data/` across all splits (`train`, `valid`, `test`) and labeled under 3-class thresholds (`64` Hits >=80%, `48` Mixed 60–79%, `18` Flops <60%).
    - **In-Memory Query Engine ([frontend-static/src/mock/mockService.js](file:///c:/Users/kareemghazi/Desktop/steam-hit-predictor/frontend-static/src/mock/mockService.js)):** Client-side instant filtering by partition split, 3-class viability (`1`, `-1`, `0`), genre, price bracket, community rating, search query, and multi-tier sorting, synchronized via [frontend-static/src/utils/tierUtils.js](file:///c:/Users/kareemghazi/Desktop/steam-hit-predictor/frontend-static/src/utils/tierUtils.js).
    - **Simulated Tool Execution with Random Placeholder Outputs:**
      - *Game Description Analyzer:* Outputs realistic randomized Hype Score (4.8 - 9.6), Story Depth (3.8 - 9.7), Nostalgia (2.5 - 8.9), and narrative sentiment trajectory summaries.
      - *Commercial Hit Viability Analyzer:* Outputs randomized 3-class `Hit` / `Mixed` / `Flop` predictions, softmax `confidence_score`, `class_probabilities` (`hit`, `mixed`, `flop`), predicted community reception tier, telemetry brackets, and 3 closest historical comparables from the placeholder dataset.
      - Injects a realistic 650ms asynchronous processing latency to exercise UI spinner states.
    - **Browser Persistence:** Client-side private project management (CRUD) stored in browser `localStorage`.
    - **Verified Production Builds:** `npm run build` transformed `1,508` modules in `4.31s` (`frontend/`) and `1,510` modules in `4.04s` (`frontend-static/`) with zero errors.
  - **Branding, Dynamic Titles & Custom Favicons:**
    - Replaced the external Steam logo favicon with the custom GameMetrics gamepad squircle icon (`favicon.svg`, `favicon.png`, `favicon.ico`) in both `frontend/public/` and `frontend-static/public/`.
    - Added dynamic `document.title` synchronization: defaults to clean `GameMetrics` on the landing page, and dynamically updates to context-aware titles (`Developer Studio | GameMetrics`, `Games Database | GameMetrics`, `Login | GameMetrics`) when switching pages.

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
   ├──► [DatasetExplorer.jsx] ─ Grouped Filters (Hit/Mixed/Flop/Genre/Price/Sort) ──► GET /games (:8000)
   │         │                  High-Contrast Narrative Signal Bars
   │         ├──► [Game Inspection Slide-Over Pane] (3-Tier Badge, Telemetry, Ratio Bars, Tags, Features, Lore)
   │         │         │
   │         └─────────┴──► Click "Load into Developer Studio" ──► Creates Private Game in SQLite
   │
   ├──► [PrivateProjectsCollection.jsx] (Collection Grid of Saved Games w/ 3-Tier Pills)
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
   │                - 3-Class Confidence Banner (Hit / Mixed / Flop via argmax) + Predicted Class Confidence %
   │                - Per-Class Probability Distribution (Hit / Mixed / Flop) + Telemetry
   │                - 3 Closest Historical Comparables with 3-Tier AppID Badges
```

- **Phase 6: Testing & Detailed Documentation ([tests/](file:///c:/Users/kareemghazi/Desktop/steam-hit-predictor/tests/), [docs/](file:///c:/Users/kareemghazi/Desktop/steam-hit-predictor/docs/), [README.md](file:///c:/Users/kareemghazi/Desktop/steam-hit-predictor/README.md)):**
  - Created [tests/test_backend.py](file:///c:/Users/kareemghazi/Desktop/steam-hit-predictor/tests/test_backend.py) covering FastAPI endpoints (`/`, `/health`, `/predict`, `/similar`, `/api/private-games` CRUD + `/analyze`), validation errors, and 3-class XGBoost + `SteamFeatureTransformer` inference (`15/15` Pytest tests passing across `test_backend.py` and `test_dataset_endpoints.py` in `86.91s`, zero warnings).
  - Created [tests/App.test.jsx](file:///c:/Users/kareemghazi/Desktop/steam-hit-predictor/tests/App.test.jsx) using Vitest + React Testing Library (`vitest@2.1.9`, `@testing-library/react`, `jsdom`), verifying `tierUtils`, `HitAnalyzerPane` 3-class confidence distribution, and `App` routing (`3/3` tests passing in `5.45s`), plus verified Vite builds (`4.83s` `frontend/`, `4.77s` `frontend-static/`).
  - Created root [README.md](file:///c:/Users/kareemghazi/Desktop/steam-hit-predictor/README.md) and technical docs: [docs/architecture.md](file:///c:/Users/kareemghazi/Desktop/steam-hit-predictor/docs/architecture.md), [docs/ml_pipeline.md](file:///c:/Users/kareemghazi/Desktop/steam-hit-predictor/docs/ml_pipeline.md), [docs/llm_pipeline.md](file:///c:/Users/kareemghazi/Desktop/steam-hit-predictor/docs/llm_pipeline.md), [docs/backend.md](file:///c:/Users/kareemghazi/Desktop/steam-hit-predictor/docs/backend.md), and [docs/frontend.md](file:///c:/Users/kareemghazi/Desktop/steam-hit-predictor/docs/frontend.md).

## 4. Next Step
- All 6 project phases are complete and verified.
