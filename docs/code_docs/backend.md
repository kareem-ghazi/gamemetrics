# Backend API (`backend/`)

The FastAPI backend (`backend/main.py`) loads all **27,810** cleaned Steam games into memory at startup alongside the 3-class XGBoost model (`408` features), `SteamFeatureTransformer`, `price_scaler.pkl`, and the `gamemetrics_lora_adapter` Qwen3.5-0.8B model, paired with SQLite persistence (`backend/database.py` -> `backend/gamemetrics.db`).

## Endpoints

| Method & Path | Description |
| --- | --- |
| `GET /` | Service status, loaded dataset count (`27,810`), feature count (`408`), LLM status |
| `GET /health` | Readiness check returning `503` if models/dataset are uninitialized |
| `POST /predict` | Runs LoRA LLM vibe scoring (or optional `vibe_scores`) + 3-class XGBoost + 3 similar games |
| `GET /similar` | Returns up to `n` historical Steam comparables matching `genre`, `price`, and optional `rating_text` |
| `GET /games` | Paginated Games Database explorer with `split`, `query`, `genre`, `rating_text`, `is_hit`, `price_bracket`, and `sort_by` |
| `GET /metadata` | Primary genres, rating tiers, `split_counts`, `tier_counts`, approval thresholds, and `model_metrics` |
| `GET /api/private-games` | Lists saved Developer Studio projects (optional `username` filter) |
| `POST /api/private-games` | Creates a new private game project in SQLite |
| `GET /api/private-games/{id}` | Fetches a single private game (`404` if missing) |
| `PUT /api/private-games/{id}` | Updates private game attributes |
| `DELETE /api/private-games/{id}` | Deletes a private game |
| `POST /api/private-games/{id}/analyze` | Executes hybrid LLM + XGBoost prediction and persists `latest_prediction` in SQLite |

## Prediction Payload & Response (`POST /predict`)

- **Request (`GamePredictionRequest`):** `name`, `description` (required), plus `developer`, `publisher`, `primary_genre`, `genres`, `categories`, `steamspy_tags`, `platforms`, `price`, `english`, `required_age`, `achievements`, and optional `vibe_scores`.
- **Response (`PredictionResponse`):** `is_hit` (`1` = Hit, `-1` = Mixed, `0` = Flop via `argmax`), `prediction_label`, `confidence_score` (predicted class probability), `class_probabilities` (`{hit, mixed, flop}`), `vibe_scores`, `vibe_scores_source`, `projected_rating_tier`, `features_used_count` (`408`), `inference_duration_ms`, and `similar_games`.
