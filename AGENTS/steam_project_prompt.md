# Steam Hit Predictor

**Act as an expert Full-Stack Machine Learning Engineer.** Your goal is to guide me through building the "Steam Hit Predictor," a hybrid AI web application, step-by-step.

## Core Project Requirements

1. **Dataset:** We are using the Kaggle [Steam Store Games dataset](https://www.kaggle.com/datasets/nikdavis/steam-store-games) augmented with multi-source Steam archives (Crainbramp 2025 multi-modal package, Artermiloff 2025, and Fronkongames).
2. **Code Style:** Clean, simple, and stripped of unnecessary enterprise boilerplate, suitable for an undergraduate project.
3. **Execution Rule:** This is a multi-phase project. You must strictly output the code and instructions for **ONE phase at a time**.
4. **State Tracking:** You must maintain the checklist provided below. At the end of every response, you must print the full checklist, mark the completed tasks with an `[x]`, and ask for my confirmation before proceeding to the next unchecked task. Do not jump ahead. Before finishing a task, update PROJECT_STATE.md. Overwrite it with a brief summary of the completed components, any newly installed dependencies, the current data flow, and exactly what file we are supposed to work on next.

### The Target State

Here is the architecture and directory structure we are building towards.

**Directory Structure:**

```text
steam-hit-predictor/
├── Dockerfile                   # Docker containerization definition
├── requirements.txt             # Pinned project dependencies
├── raw_data/                    # Raw multi-dataset folder & modular attribute files
│   ├── dataset_attributes/      # Modular columnar attribute files (each containing [appid, <attribute>])
│   │   ├── name.csv
│   │   ├── price.csv
│   │   ├── genres.csv
│   │   ├── developer.csv
│   │   ├── publisher.csv
│   │   ├── short_description.csv
│   │   └── ...                  # (51 individual attribute CSV files, 153,163 games)
│   ├── merge_datasets.py        # Harmonization, crainbramp game integration & modular split script
│   ├── steam_games_cleaned/     # Original reference dataset
│   ├── artermiloff_steam_games_dataset/ # Kaggle March 2025 dataset
│   ├── fronkongames_steam_games_dataset/ # Kaggle complete archive
│   └── crainbramp_steam_dataset_2025/ # Kaggle 2025 analytics (CSV-only package)
├── cleaned_data/                # Cleaned & stratified three-folder dataset architecture (strictly sorted by appid)
│   ├── train/                   # 80% train split
│   │   ├── games.csv            # 22,248 rows, 426 cols (411 model features, target is_hit at end)
│   │   └── games_descriptions.csv # 22,248 rows, 5 cols (appid, short, about, detailed, clean_description)
│   ├── valid/                   # 10% validation split
│   │   ├── games.csv            # 2,781 rows, 426 cols (411 model features)
│   │   └── games_descriptions.csv # 2,781 rows, 5 cols
│   └── test/                    # 10% test split
│       ├── games.csv            # 2,781 rows, 426 cols (411 model features)
│       └── games_descriptions.csv # 2,781 rows, 5 cols
├── saved_models/                # Stores resulting model files
│   ├── ml_models/               # Ensemble .pkl, price_scaler.pkl (MinMaxScaler), & feature_transformer.pkl
│   └── llm_adapters/            # Fine-tuned LoRA adapter weights & tokenizer (standard precision, no quantization)
├── llm-pipeline/                
│   ├── baseline_results/        # Baseline & fine-tuning benchmark metric JSONs
│   │   ├── inference_baseline_results.json
│   │   ├── prompting_baseline_results.json
│   │   └── lora_training_results.json
│   ├── inference_baseline.py    # Baseline inference with RAM tracking & cleaned_data 3-split loader
│   ├── prompting_baseline.py    # Zero-shot, Few-shot, CoT benchmark on cleaned_data
│   ├── kaggle_upload_dataset.py # Kaggle dataset uploader for cleaned_data splits
│   ├── lora_training.py         # Standard FP16/BF16 LoRA fine-tuning (multi-GPU DDP & local)
│   └── gamemetrics_lora_kaggle.ipynb # Standalone Kaggle 2x T4 GPU DDP LoRA training notebook (auto-loads Kaggle dataset)
├── ml-pipeline/                 # Modular, refactored machine learning pipeline
│   ├── config.py                # 3-tier contrast thresholds (>=0.92 Hit, <0.55 Flop, [0.35, 0.65] confidence gating), FX rates & helpers
│   ├── cleaner.py               # Raw attribute ingestion, HTML cleaning, USD conversion & data filtering
│   ├── feature_transformer.py   # Multi-label, leak-free 5-fold OOF Bayesian TE (on clear-contrast rows) & multi-view TF-IDF/SVD
│   ├── data_prep.py             # Pipeline orchestrator (3-tier contrast labeling {1, -1, 0}, ordered DataFrame assembly, 80/10/10 split)
│   ├── generate_vibe_scores.py  # Leak-free pre-release vibe scorer (boundary regexes + pitch craft)
│   ├── ensemble_model.py        # Multi-architecture FoldBagged & Convex Blend / Stacking Meta-HGB classifier wrapper
│   └── xgboost_train.py         # Multi-architecture benchmark, OOF ensemble selection & 3-tier confidence evaluation
├── backend/                     
│   ├── main.py                  
│   └── requirements.txt         
├── frontend/                    
│   ├── src/
│   │   ├── components/
│   │   │   ├── DatasetExplorer.jsx
│   │   │   └── PredictionStudio.jsx
│   │   └── App.jsx              
│   └── package.json
├── docs/                        # Detailed component documentation
│   ├── architecture.md
│   ├── ml_pipeline.md
│   ├── llm_pipeline.md
│   ├── backend.md
│   └── frontend.md
└── tests/                       # Unit tests for frontend, backend, and ML
    ├── test_backend.py
    └── App.test.jsx

```

**System Architecture:**

```mermaid
graph TD
    A[User] -->|Submits Game Concept| B(React Frontend)
    B -->|POST JSON Request| C[Python FastAPI Backend]
    
    C -->|1. Sends Description| D[[Local LLM via LoRA]]
    D -->|2. Returns JSON Scores| C
    
    C -->|3. Merges Scores + Tabular Data| E[(Ensemble Classifier + 3-Tier Gating)]
    E -->|4. Returns Hit / Borderline / Flop| C
    
    C -->|5. Sends Final Result & Similar Games| B
    B -->|Displays Dashboard| A

```

---

### Task Execution Checklist

Please begin with Phase 1. Output the code, explain it briefly, and then output this checklist with the first item marked `[x]`.

#### Phase 1: Data Engineering & XGBoost Training (ml-pipeline)

* [x] Harmonize and split raw datasets via `raw_data/merge_datasets.py` into `raw_data/dataset_attributes/` (153,163 games from crainbramp + reference datasets with 51 attribute CSVs).
* [x] In `data_prep.py`, load attributes directly from `raw_data/dataset_attributes/`, clean tabular data, and drop rows missing developer or publisher entirely (no imputation).
* [x] Filter games under 50 reviews first (`total_reviews >= 50`), yielding 27,971 robust, well-reviewed games.
* [x] Clean and prepare Steam descriptions (stripping HTML tags, unescaping HTML entities, normalizing text) and create `clean_description`.
* [x] Engineer `approval_rate`: (Positive Ratings / Total Reviews), `rating_text` Steam tiers, and 3-tier gray-zone contrast target `is_hit` (`1` = Clear Hit >= 0.92 [5,994 games, 21.6%], `0` = Clear Flop < 0.55 [2,549 games, 9.2%], `-1` = Borderline gray zone 0.55–0.92 [19,267 games, 69.3%], retaining full 27,810-game catalog for explorer/similarity search while excluding `-1` from binary classifier fitting).
* [x] Unify price format to USD using `currency.csv` exchange rates and apply `MinMaxScaler` to price (`price_scaled` in [0, 1], saved to `saved_models/ml_models/price_scaler.pkl`). Remove ordinal encoding and preserve raw categorical columns.
* [x] In `generate_vibe_scores.py`, eliminate post-launch target leakage (`approval_rate`, `owners`, `average_playtime`) and hidden LLM-unobservable noise (`release_year`, unprompted tags/publisher) and score `hype_score`, `story_score`, and `nostalgia_score` via word-boundary regexes and pitch-craft signals strictly from `(name, genres, clean_description)`, integrated into `data_prep.py`.
* [x] Split and prepare the cleaned dataset into three stratified folders in `cleaned_data/`: `cleaned_data/train/`, `cleaned_data/valid/`, and `cleaned_data/test/`, strictly sorted by `appid` ascending with logically ordered columns and regular integer review ratings, each containing 2 files: `games.csv` (train: 22,248, valid: 2,781, test: 2,781; 426 cols with 411 leak-free Pure `GamePredictionRequest` model features including 5-fold OOF Bayesian TE fit strictly on `{0, 1}` contrast rows, multi-view TF-IDF/SVD, `TOP_N_TAGS=250`, and target `is_hit` at end) and `games_descriptions.csv` (train: 22,248, valid: 2,781, test: 2,781; 5 cols: `appid`, `short_description`, `about_the_game`, `detailed_description`, `clean_description`).
* [x] Train and benchmark 7 base architectures (`CatBoost`, `XGBoost Numeric`, `XGBoost Cat`, `HistGradientBoosting`, `ExtraTrees`, `RandomForest`, `MLP`) and 5 ensemble strategies in `ml-pipeline/xgboost_train.py` & `ml-pipeline/ensemble_model.py`, selecting `Convex Blend (OOF)` on the clear-contrast split (`0.9469` test ROC-AUC, `0.2641` test LogLoss, `89.46%` test contrast accuracy @ `0.50` / `89.34%` @ `0.482`, and **`92.98%` accuracy / `90.18%` balanced accuracy / `0.9519` F1 at `90.0%` coverage** under 3-tier confidence gating `p >= 0.65` or `p <= 0.35`).

#### Phase 2: LLM Baselines (llm-pipeline)

* [x] Write `inference_baseline.py` to establish a working inference baseline, running `Qwen/Qwen3.5-0.8B` on GPU end-to-end to extract vibe scores, and measure process RAM, system RAM, and GPU VRAM after every output.
* [x] Write `prompting_baseline.py` to establish a prompting baseline that records zero-shot, few-shot, and CoT results, measuring both JSON validity and accuracy (MAE and % within tolerance against ground-truth consensus).
* [x] Add `requirements.txt` and `Dockerfile` for dependency management and containerized deployment.
* [x] Adapt all `llm-pipeline/` scripts (`inference_baseline.py` and `prompting_baseline.py`) to work seamlessly with the 3-split folder architecture in `cleaned_data/` (`train/`, `valid/`, `test/` pairing `games.csv` and `games_descriptions.csv`) with automatic directory resolution and dynamic non-leakage ground-truth vibe scores.

#### Phase 3: LLM Fine-Tuning & Main Build (llm-pipeline)

* [x] Write `lora_training.py` to achieve a training/data milestone without BitsAndBytes quantization (standard FP16/BF16 LoRA). This script constructs a prompt-completion dataset from `cleaned_data/train/` pairing Steam descriptions (`games_descriptions.csv`) with target JSON vibe scores (from `games.csv`, free of textual description data leakage), uses `enable_thinking=False` chat formatting with completion-only loss masking, modified `top_p=0.9` nucleus sampling, auto-selected native `bf16` (Ada/Ampere) or `fp16` mixed precision (Kaggle Turing T4), vectorized `Dataset.map(batched=True)` preprocessing, LoRA targeting `"all-linear"` across Qwen3.5 attention + Gated DeltaNet + MLP layers ($r=16, \alpha=32$, dropout=0.05) with `SFTTrainer`, and native multi-GPU DistributedDataParallel (`torchrun` / `LOCAL_RANK`) support.
* [x] Create and update an end-to-end Kaggle Notebook (`llm-pipeline/gamemetrics_lora_kaggle.ipynb`, renamed from `steam_vibe_lora_kaggle.ipynb`) configured for Kaggle **GPU T4 x2** (`2x Tesla T4`): automatically utilizes `kareemghazi/steam-hit-predictor-cleaned-data` by default (from `/kaggle/input/steam-hit-predictor-cleaned-data` or `kagglehub` fallback), refreshes leak-free pre-release vibe targets into `/kaggle/working/cleaned_data_gamemetrics`, executes true multi-GPU DistributedDataParallel (`torchrun --nproc_per_node=2`) single-epoch FP16 training across both T4 GPUs without quantization, runs before/after holdout evaluation, and exports `/kaggle/working/gamemetrics_lora_adapter.zip`.
* [x] Dynamic Kaggle Dataset Path Resolution & Dataset Uploader: `resolve_data_dir()` and `--data-dir` in `lora_training.py` seamlessly resolve Kaggle input paths (`/kaggle/input/<dataset-slug>`), handles, or local directories, paired with `kaggle_upload_dataset.py` pointing to `/kaggle/input/steam-hit-predictor-cleaned-data`.
* [x] Clean unnecessary leftover files (`scripts/`, stale caches), refresh all ML splits (`cleaned_data/`) & ensemble weights (`saved_models/ml_models/`), and re-run Phase 3 fine-tuning for 1 epoch (`saved_models/llm_adapters/` + `qwen_steam_vibe_lora/`), recording metrics in `llm-pipeline/baseline_results/lora_training_results.json` (100.0% JSON validity, MAE reduced from 1.65 to 0.75 [-0.90], +/-2.0 tolerance accuracy jumping from 71.11% to 95.56% [+24.45%] in 1 epoch) with passing `pytest` and `/predict` checks.

#### Phase 4: The FastAPI Backend (backend/)

* [x] Create `main.py` that loads `cleaned_data/` into memory and initializes both the XGBoost classifier and the LoRA adapter.
* [x] Create a `/predict` endpoint that accepts new game data, processes the description through the local LLM pipeline to extract vibe scores, runs the ML ensemble with 3-tier confidence gating (`Hit` `p>=0.65`, `Borderline` `0.35<p<0.65`, `Flop` `p<=0.35`, returning `confidence_tier` and `decision_band`), and returns the result alongside `/games?is_hit=1|-1|0` filtering and `/metadata` tier telemetry.
* [x] Create a `/similar` endpoint that filters the loaded dataset to return 3 historical games matching the predicted game's genre, price bracket, and `rating_text`.

#### Phase 5: The React Frontend Dashboard (frontend/)

* [x] Build a **Dataset Explorer** component to display the `cleaned_data/` games in a UI grid with split filtering tabs (`all`, `train` [22,248], `valid` [2,781], `test` [2,781]), 3-tier outcome tabs (`All Releases`, `Hits (≥92%)`, `Borderline (55–91%)`, `Flops (<55%)`), server-side price bracket and sorting across all 27,810 records, high-contrast narrative vibe signal meters, clean card layouts (split badges removed from cards, redundant dropdown removed), and an interactive slide-over **Game Inspection Pane** displaying deep commercial telemetry, ratio bars, platforms, tags, Steam features, and store narrative lore on card click.
* [x] Build a **Developer Studio & Private Projects Collection** architecture (`PrivateProjectsCollection.jsx`) displaying saved private projects in a card grid modeled after the Dataset Explorer, with search, status filters (All/Analyzed/Awaiting), 3-tier `HIT`/`BORDERLINE`/`FLOP` card badges via shared `tierUtils`, selection-based prediction, project counter removed, and direct CRUD operations against the SQLite database.
* [x] Build a dedicated **Game Creation & Editor Page** (`GameEditorPage.jsx`) containing all 11 studio parameters with empty default inputs for new projects, omitting redundant top header bars when adding games, and bottom actions for "Back to My Projects", "Save to Database", and "Save & Predict".
* [x] Build a **Dual-Pane Stacked Results Analyzer** (`DescriptionAnalyzerPane.jsx` & `HitAnalyzerPane.jsx`) with independent toggles to display narrative sentiment momentum, 3-tier confidence forecast (`COMMERCIAL HIT` emerald / `BORDERLINE / MIXED` amber / `MARKET UNDERPERFORMER` rose with `decision_band` subtitle), probability gauge, and 3 nearest historical benchmarks.
* [x] Build a **Studio Authentication System** (`LoginPage.jsx`) supporting credentials login (with fixed full-width dark styled password inputs) and social connectors for Google, Steam, and GitHub.
* [x] Build a dedicated **Landing Page** (`LandingPage.jsx`) showcasing platform intelligence, live 4-metric strip (`93.0%` 3-tier contrast accuracy / `411` features), and predictive architecture specs.
* [x] Build a standalone **Static Prototype Frontend** (`frontend-static/`) with pre-bundled placeholder games (130 curated releases from `cleaned_data/` re-labeled to 23 Hits / 94 Borderline / 13 Flops), client-side in-memory search and 3-tier filtering, slide-over detail inspection pane, browser `localStorage` private project persistence, and simulated tools generating realistic randomized narrative signals and 3-tier `Hit`/`Borderline`/`Flop` predictions with zero backend dependencies.

#### Phase 6: Testing & Detailed Documentation (tests/ & docs/)

* [ ] Write Pytest unit tests in `tests/test_backend.py` for the FastAPI endpoints and XGBoost inference pipeline logic.
* [ ] Write frontend component tests using Jest / React Testing Library in `tests/App.test.jsx`.
* [ ] Create a `README.md` at the root directory containing project setup and execution guides.
* [ ] Create detailed Markdown documentation inside the `docs/` folder:
  * `docs/architecture.md`: System design and data flow breakdown.
  * `docs/ml_pipeline.md`: Feature engineering, target creation, and XGBoost training details.
  * `docs/llm_pipeline.md`: Evaluation of baselines, standard FP16/BF16 LoRA setup, and multi-GPU Kaggle T4 fine-tuning.
  * `docs/backend.md`: FastAPI endpoints, payload schemas, and model loading.
  * `docs/frontend.md`: Component layout, state management, and user interaction design.
