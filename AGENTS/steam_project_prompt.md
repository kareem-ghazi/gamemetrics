# GameMetrics

**Act as an expert Full-Stack Machine Learning Engineer.** Your goal is to guide me through building "GameMetrics," a hybrid AI web application, step-by-step.

## Core Project Requirements

1. **Dataset:** We are using the Kaggle [Steam Store Games dataset](https://www.kaggle.com/datasets/nikdavis/steam-store-games) augmented with multi-source Steam archives (Crainbramp 2025 multi-modal package, Artermiloff 2025, and Fronkongames).
2. **Code Style:** Clean, simple, and stripped of unnecessary enterprise boilerplate, suitable for an undergraduate project.
3. **Execution Rule:** This is a multi-phase project. You must strictly output the code and instructions for **ONE phase at a time**.
4. **State Tracking:** You must maintain the checklist provided below. At the end of every response, you must print the full checklist, mark the completed tasks with an `[x]`, and ask for my confirmation before proceeding to the next unchecked task. Do not jump ahead. Before finishing a task, update PROJECT_STATE.md. Overwrite it with a brief summary of the completed components, any newly installed dependencies, the current data flow, and exactly what file we are supposed to work on next.

### The Target State

Here is the architecture and directory structure we are building towards.

**Directory Structure:**

```text
GameMetrics/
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
│   │   ├── games.csv            # 22,248 rows, 427 cols (408 numeric XGBoost features, target is_hit at end)
│   │   └── games_descriptions.csv # 22,248 rows, 5 cols (appid, short, about, detailed, clean_description)
│   ├── valid/                   # 10% validation split
│   │   ├── games.csv            # 2,781 rows, 427 cols (408 numeric XGBoost features)
│   │   └── games_descriptions.csv # 2,781 rows, 5 cols
│   └── test/                    # 10% test split
│       ├── games.csv            # 2,781 rows, 427 cols (408 numeric XGBoost features)
│       └── games_descriptions.csv # 2,781 rows, 5 cols
├── saved_models/                # Stores resulting model files
│   ├── ml_models/               # XGBoost numeric .pkl, price_scaler.pkl (MinMaxScaler), & feature_transformer.pkl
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
│   ├── config.py                # Constants-only config (thresholds, FX rates, INVALID_TOKENS)
│   ├── cleaner.py               # Raw attribute ingestion, HTML cleaning, token parsing, USD conversion & filtering
│   ├── feature_transformer.py   # Multi-label, 5-fold OOF Bayesian TE & multi-view TF-IDF/SVD transformer
│   ├── data_prep.py             # Pipeline orchestrator (3-tier labeling {1, -1, 0}, rating tiers, 80/10/10 split)
│   ├── generate_vibe_scores.py  # Pre-release vibe scorer (boundary regexes + pitch craft)
│   └── xgboost_train.py         # Regularized numeric XGBoost classifier training & 3-tier confidence evaluation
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
    
    C -->|3. Merges Scores + Tabular Data| E[(3-Class XGBoost Numeric)]
    E -->|4. Returns Hit / Mixed / Flop| C
    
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
* [x] Engineer `approval_rate`: (Positive Ratings / Total Reviews), `rating_text` Steam tiers, and 3-class target `is_hit` (`1` = Hit >= 0.80 [15,552 games, 55.9%], `0` = Flop < 0.60 [3,525 games, 12.7%], `-1` = Mixed 0.60–0.80 [8,733 games, 31.4%], retaining full 27,810-game catalog for training, explorer, and similarity search).
* [x] Unify price format to USD using `currency.csv` exchange rates and apply `MinMaxScaler` to price (`price_scaled` in [0, 1], saved to `saved_models/ml_models/price_scaler.pkl`). Remove ordinal encoding and preserve raw categorical columns.
* [x] In `generate_vibe_scores.py`, eliminate post-launch target leakage (`approval_rate`, `owners`, `average_playtime`) and hidden LLM-unobservable noise (`release_year`, unprompted tags/publisher) and score `hype_score`, `story_score`, and `nostalgia_score` via word-boundary regexes and pitch-craft signals strictly from `(name, genres, clean_description)`, integrated into `data_prep.py`.
* [x] Split and prepare the cleaned dataset into three stratified folders in `cleaned_data/`: `cleaned_data/train/`, `cleaned_data/valid/`, and `cleaned_data/test/`, strictly sorted by `appid` ascending with logically ordered columns and regular integer review ratings, each containing 2 files: `games.csv` (train: 22,248, valid: 2,781, test: 2,781; 427 cols with 412 transformer features from which `408` numeric features feed XGBoost [5-fold 3-class OOF Bayesian TE across `flop`/`mixed`/`hit`, unsupervised TF-IDF/SVD, `TOP_N_TAGS=250`, multi-label categories/genres/platforms, structural & vibe features], and target `is_hit` at end) and `games_descriptions.csv` (train: 22,248, valid: 2,781, test: 2,781; 5 cols: `appid`, `short_description`, `about_the_game`, `detailed_description`, `clean_description`).
* [x] Train regularized numeric 3-class `XGBoost (Numeric)` classifier (`multi:softprob`, `num_class=3`) in `ml-pipeline/xgboost_train.py` across all `22,248` train games (`64.55%` test accuracy, `0.7692` OvR ROC-AUC, direct 3-class `Hit`/`Mixed`/`Flop` prediction without confidence threshold gating).

#### Phase 2: LLM Baselines (llm-pipeline)

* [x] Write `inference_baseline.py` to establish a working inference baseline, running `Qwen/Qwen3.5-0.8B` on GPU end-to-end to extract vibe scores, and measure process RAM, system RAM, and GPU VRAM after every output.
* [x] Write `prompting_baseline.py` to establish a prompting baseline that records zero-shot, few-shot, and CoT results, measuring both JSON validity and accuracy (MAE and % within tolerance against ground-truth consensus).
* [x] Add `requirements.txt` and `Dockerfile` for dependency management and containerized deployment.
* [x] Adapt all `llm-pipeline/` scripts (`inference_baseline.py` and `prompting_baseline.py`) to work seamlessly with the 3-split folder architecture in `cleaned_data/` (`train/`, `valid/`, `test/` pairing `games.csv` and `games_descriptions.csv`) with automatic directory resolution and dynamic non-leakage ground-truth vibe scores.

#### Phase 3: LLM Fine-Tuning & Main Build (llm-pipeline)

* [x] Write `lora_training.py` to achieve a training/data milestone without BitsAndBytes quantization (standard FP16/BF16 LoRA). This script constructs a prompt-completion dataset from `cleaned_data/train/` pairing Steam descriptions (`games_descriptions.csv`) with target JSON vibe scores (from `games.csv`, free of textual description data leakage), uses `enable_thinking=False` chat formatting with completion-only loss masking, modified `top_p=0.9` nucleus sampling, auto-selected native `bf16` (Ada/Ampere) or `fp16` mixed precision (Kaggle Turing T4), vectorized `Dataset.map(batched=True)` preprocessing, LoRA targeting `"all-linear"` across Qwen3.5 attention + Gated DeltaNet + MLP layers ($r=16, \alpha=32$, dropout=0.05) with `SFTTrainer`, and native multi-GPU DistributedDataParallel (`torchrun` / `LOCAL_RANK`) support.
* [x] Create and align `llm-pipeline/lora_training.py` and the modular Kaggle Notebook (`llm-pipeline/gamemetrics_lora_kaggle.ipynb`, `10` cells / `561` lines) with identical top-level editable parameters (`MODEL_ID`, `SEED=42`, `MAX_TRAIN_SAMPLES=None`, `MAX_EVAL_SAMPLES=1000`, `EPOCHS=1`, `BATCH_SIZE=4`, `GRAD_ACCUM=2`, `LORA_R=32`, `LORA_ALPHA=32`, `EVAL_BATCH_SIZE=16`, `TOP_P=0.9`, `TEMPERATURE=0.7`, `TOLERANCE=0.5`), using library defaults for omitted `LoraConfig`/`SFTConfig`/tokenizer options, running single-epoch FP16/BF16 DDP via `torchrun`, and exporting `/kaggle/working/gamemetrics_lora_adapter.zip`.
* [x] Dynamic Kaggle Dataset Path Resolution & Dataset Uploader: `resolve_data_dir()` in `lora_training.py` resolves Kaggle input paths (`/kaggle/input/<dataset-slug>`) or local directories, paired with `kaggle_upload_dataset.py` pointing to `/kaggle/input/steam-hit-predictor-cleaned-data`.
* [x] Clean unnecessary/unused files (`PredictionStudio.jsx`, `ResultsPane.jsx`), defensive path/existence checks, legacy fallback code, and redundant wrappers across `ml-pipeline/`, `llm-pipeline/`, `backend/`, and `frontend/`/`frontend-static/`, refresh ML splits (`cleaned_data/`) & weights (`saved_models/ml_models/`), and verify 1-epoch adapter (`saved_models/llm_adapters/gamemetrics_lora_adapter/`) with passing `pytest` (`9/9` in `21.49s`) and Vite build checks.

#### Phase 4: The FastAPI Backend (backend/)

* [x] Create `main.py` that loads `cleaned_data/` into memory and initializes both the XGBoost classifier and the LoRA adapter.
* [x] Create a `/predict` endpoint that accepts new game data, processes the description through the local LLM pipeline to extract vibe scores, runs the direct 3-class numeric XGBoost classifier (`Hit`, `Mixed`, `Flop` via `argmax` over `class_probabilities`), and returns the result alongside `/games?is_hit=1|-1|0` filtering and `/metadata` tier telemetry.
* [x] Create a `/similar` endpoint that filters the loaded dataset to return 3 historical games matching the predicted game's genre, price bracket, and `rating_text`.

#### Phase 5: The React Frontend Dashboard (frontend/)

* [x] Build a **Dataset Explorer** component to display the `cleaned_data/` games in a UI grid with split filtering tabs (`all`, `train` [22,248], `valid` [2,781], `test` [2,781]), 3-class outcome tabs (`All Releases`, `Hits (≥80%)`, `Mixed (60–79%)`, `Flops (<60%)`), server-side price bracket and sorting across all 27,810 records, high-contrast narrative vibe signal meters, clean card layouts (split badges removed from cards, redundant dropdown removed), and an interactive slide-over **Game Inspection Pane** displaying deep commercial telemetry, ratio bars, platforms, tags, Steam features, and store narrative lore on card click.
* [x] Build a **Developer Studio & Private Projects Collection** architecture (`PrivateProjectsCollection.jsx`) displaying saved private projects in a card grid modeled after the Dataset Explorer, with search, status filters (All/Analyzed/Awaiting), 3-class `HIT`/`MIXED`/`FLOP` card badges via shared `tierUtils`, selection-based prediction, project counter removed, and direct CRUD operations against the SQLite database.
* [x] Build a dedicated **Game Creation & Editor Page** (`GameEditorPage.jsx`) containing all 11 studio parameters with empty default inputs for new projects, omitting redundant top header bars when adding games, and bottom actions for "Back to My Projects", "Save to Database", and "Save & Predict".
* [x] Build a **Dual-Pane Stacked Results Analyzer** (`DescriptionAnalyzerPane.jsx` & `HitAnalyzerPane.jsx`) with independent toggles to display narrative sentiment momentum, clean 3-class forecast banner (`COMMERCIAL HIT` emerald / `MIXED RECEPTION` amber / `MARKET UNDERPERFORMER` rose) with predicted-class confidence % gauge, per-class `Hit` / `Mixed` / `Flop` probability distribution inside the Confidence telemetry card, and 3 nearest historical benchmarks.
* [x] Build a **Studio Authentication System** (`LoginPage.jsx`) supporting credentials login (with fixed full-width dark styled password inputs) and social connectors for Google, Steam, and GitHub.
* [x] Build a dedicated **Landing Page** (`LandingPage.jsx`) showcasing platform intelligence, live 4-metric strip (`64.6%` 3-class accuracy / `0.769` ROC-AUC / `408` features), and predictive architecture specs.
* [x] Build a standalone **Static Prototype Frontend** (`frontend-static/`) with pre-bundled placeholder games (130 curated releases from `cleaned_data/` re-labeled to 64 Hits / 48 Mixed / 18 Flops), client-side in-memory search and 3-class filtering, slide-over detail inspection pane, browser `localStorage` private project persistence, and simulated tools generating realistic randomized narrative signals and 3-class `Hit`/`Mixed`/`Flop` predictions with zero backend dependencies.

#### Phase 6: Testing & Detailed Documentation (tests/ & docs/)

* [x] Write Pytest unit tests in `tests/test_backend.py` for the FastAPI endpoints and XGBoost inference pipeline logic (`15/15` Pytest tests passing across `test_backend.py` and `test_dataset_endpoints.py`).
* [x] Write frontend component tests using Vitest / React Testing Library in `tests/App.test.jsx` (`3/3` passing).
* [x] Create a `README.md` at the root directory containing project setup and execution guides.
* [x] Create detailed Markdown documentation inside the `docs/` folder:
  * `docs/architecture.md`: System design and data flow breakdown.
  * `docs/ml_pipeline.md`: Feature engineering, target creation, and XGBoost training details.
  * `docs/llm_pipeline.md`: Evaluation of baselines, standard FP16/BF16 LoRA setup, and multi-GPU Kaggle T4 fine-tuning.
  * `docs/backend.md`: FastAPI endpoints, payload schemas, and model loading.
  * `docs/frontend.md`: Component layout, state management, and user interaction design.
