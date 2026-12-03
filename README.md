<div align="center">
  <img src="frontend/public/favicon.svg" alt="GameMetrics Logo" width="88" height="88" />
  <h1>GameMetrics</h1>
  <p><strong>Hybrid AI + ML Steam Game Viability &amp; Commercial Forecast Platform</strong></p>

  <p>
    <img src="https://img.shields.io/badge/Python-3.12-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python 3.12" />
    <img src="https://img.shields.io/badge/FastAPI-0.165-009688?style=for-the-badge&logo=fastapi&logoColor=white" alt="FastAPI" />
    <img src="https://img.shields.io/badge/React-18.3-61DAFB?style=for-the-badge&logo=react&logoColor=0b1326" alt="React" />
    <img src="https://img.shields.io/badge/Vite-5.4-646CFF?style=for-the-badge&logo=vite&logoColor=white" alt="Vite" />
    <img src="https://img.shields.io/badge/XGBoost-2.1-EB5E28?style=for-the-badge" alt="XGBoost" />
    <img src="https://img.shields.io/badge/Qwen3.5--0.8B-LoRA-7C3AED?style=for-the-badge&logo=huggingface&logoColor=white" alt="Qwen3.5-0.8B LoRA" />
  </p>
  <p>
    <img src="https://img.shields.io/badge/Dataset-27%2C810%20Steam%20Games-66C0F4?style=flat-square&logo=steam&logoColor=white" alt="27,810 Steam Games" />
    <img src="https://img.shields.io/badge/Pytest-15%2F15%20Passing-10B981?style=flat-square&logo=pytest&logoColor=white" alt="Pytest 15/15 Passing" />
    <img src="https://img.shields.io/badge/Vitest-3%2F3%20Passing-10B981?style=flat-square&logo=vitest&logoColor=white" alt="Vitest 3/3 Passing" />
    <img src="https://img.shields.io/badge/License-MIT-94A3B8?style=flat-square" alt="License MIT" />
  </p>
</div>

---

**GameMetrics** combines a fine-tuned **Qwen3.5-0.8B** LoRA vibe evaluator (`hype_score`, `story_score`, `nostalgia_score`) with a 3-class numeric **XGBoost** classifier (`Hit`, `Mixed`, `Flop`) trained on **27,810** verified Steam releases (`>= 50` community reviews) across **408** strictly pre-release features.

## Key Benchmarks

| Component | Metric | Result |
| --- | --- | --- |
| **3-Class XGBoost (`408` Features)** | Holdout Test Accuracy (`2,781` games) | **`64.55%`** |
| **3-Class XGBoost (`408` Features)** | Holdout Test ROC-AUC (OvR Macro) | **`0.7692`** |
| **Qwen3.5-0.8B LoRA (`1` Epoch, 2x T4)** | JSON Schema Validity (`1,000` holdout games) | **`100.0%`** |
| **Qwen3.5-0.8B LoRA (`1` Epoch, 2x T4)** | Score MAE (`+/- 0.5` Tolerance Accuracy) | **`0.11`** (`95.43%`) |

## Project Structure

```text
├── raw_data/                # Raw Steam datasets & modular attribute CSVs (dataset_attributes/)
├── cleaned_data/            # Stratified train (22,248) / valid (2,781) / test (2,781) splits
├── ml-pipeline/             # Data prep, vibe scoring, 408-feature engineering & 3-class XGBoost
├── llm-pipeline/            # Qwen3.5-0.8B baselines, LoRA training, Kaggle DDP notebook & uploader
├── saved_models/            # Serialized XGBoost, SteamFeatureTransformer, MinMaxScaler & LoRA adapter
├── backend/                 # FastAPI server (main.py) & SQLite persistence (database.py, gamemetrics.db)
├── frontend/                # React + Vite dashboard connected to FastAPI
├── frontend-static/         # Standalone React + Vite prototype (mockService + localStorage)
├── tests/                   # Pytest backend/ML tests & Vitest React component tests
└── docs/                    # Architecture, ML, LLM, backend, and frontend technical guides
```

## Quick Start

### 1. Python Environment
```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Run the ML Pipeline *(Optional — trained artifacts already included)*
```powershell
.venv\Scripts\python.exe ml-pipeline\data_prep.py
.venv\Scripts\python.exe ml-pipeline\xgboost_train.py
```

### 3. Start the FastAPI Backend
```powershell
.venv\Scripts\python.exe -m uvicorn main:app --app-dir backend --host 127.0.0.1 --port 8000 --reload
```
Interactive Swagger API docs: `http://127.0.0.1:8000/docs`

### 4. Start the React Frontend
```powershell
cd frontend
npm install
npm run dev
```
Open `http://localhost:5173`.

### 5. Standalone Static Prototype *(No Backend Required)*
```powershell
cd frontend-static
npm install
npm run dev
```

## Running Tests

### Backend & ML Tests (Pytest)
```powershell
.venv\Scripts\pytest.exe tests\test_dataset_endpoints.py tests\test_backend.py -v
```

### Frontend Component Tests (Vitest + React Testing Library)
```powershell
npm --prefix frontend test
```

## Documentation
- [System Architecture](docs/architecture.md)
- [ML Pipeline](docs/ml_pipeline.md)
- [LLM Pipeline](docs/llm_pipeline.md)
- [Backend API](docs/backend.md)
- [Frontend Dashboard](docs/frontend.md)
