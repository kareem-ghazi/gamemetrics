# System Architecture

GameMetrics uses a two-stage hybrid inference architecture that separates qualitative pitch analysis (LLM) from structured tabular classification (XGBoost), backed by SQLite for studio project persistence and a React SPA for exploration and forecasting.

## High-Level Data Flow

```text
React Frontend (:5173)
  ├── /database ──► GET /games, GET /metadata (27,810 historical Steam games)
  ├── /studio   ──► GET/POST/PUT/DELETE /api/private-games ──► SQLite (backend/gamemetrics.db)
  └── Analyze   ──► POST /api/private-games/{id}/analyze (or POST /predict)
                      │
                      ├──► 1. LoRA LLM (Qwen/Qwen3.5-0.8B + gamemetrics_lora_adapter)
                      │       Extracts {hype_score, story_score, nostalgia_score} in [1.0, 10.0]
                      │       (Falls back to ml-pipeline/generate_vibe_scores.py if adapter absent)
                      │
                      ├──► 2. SteamFeatureTransformer (408 numeric features)
                      │       3-class OOF target encodings + TF-IDF/SVD + multi-hot tags/genres/platforms
                      │
                      ├──► 3. 3-Class XGBoost Classifier (multi:softprob, num_class=3)
                      │       Outputs class_probabilities {hit, mixed, flop} and argmax prediction
                      │
                      └──► 4. Historical Comparables (/similar)
                              Returns 3 matching Steam releases by class, genre, and price bracket
```

## Components

| Component | Location | Responsibility |
| --- | --- | --- |
| Data Ingestion | `raw_data/merge_datasets.py` | Consolidates 153,163 Steam records into 51 attribute CSVs |
| ML Pipeline | `ml-pipeline/` | Cleaning, vibe scoring, 408-feature engineering, 3-class XGBoost training |
| LLM Pipeline | `llm-pipeline/` | Qwen3.5-0.8B baselines, FP16/BF16 LoRA fine-tuning, Kaggle DDP notebook |
| Backend API | `backend/` | FastAPI serving, hybrid inference orchestration, SQLite CRUD |
| Frontend | `frontend/` & `frontend-static/` | URL-routed React dashboard (`/` `/studio` `/database` `/login`) |
