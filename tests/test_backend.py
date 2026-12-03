"""Unit and integration tests for the GameMetrics FastAPI backend and XGBoost pipeline."""

import os
import sys

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

BACKEND_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "backend"))
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

from main import app, state
from config import XGB_TARGET_TO_IS_HIT


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def test_root_and_health_endpoints(client):
    root_res = client.get("/")
    assert root_res.status_code == 200
    root_data = root_res.json()
    assert root_data["status"] == "healthy"
    assert root_data["app_name"] == "GameMetrics API"
    assert root_data["dataset_records_loaded"] == 27810
    assert root_data["xgboost_features"] == 408

    health_res = client.get("/health")
    assert health_res.status_code == 200
    assert health_res.json()["status"] == "ok"


def test_predict_with_vibe_override(client):
    payload = {
        "name": "Chrono Tactics",
        "description": "A tactical sci-fi roguelike deckbuilder with branching lore and pixel art.",
        "developer": "Cosmic Byte",
        "publisher": "Cosmic Byte",
        "genres": "Indie;RPG;Strategy",
        "categories": "Single-player;Steam Achievements",
        "steamspy_tags": "Roguelike;Deckbuilder;Pixel Art",
        "platforms": "windows;mac",
        "price": 19.99,
        "english": 1,
        "required_age": 0,
        "achievements": 25,
        "vibe_scores": {
            "hype_score": 8.2,
            "story_score": 7.5,
            "nostalgia_score": 6.8,
        },
    }
    res = client.post("/predict", json=payload)
    assert res.status_code == 200
    data = res.json()

    assert data["vibe_scores_source"] == "user_override"
    assert data["features_used_count"] == 408
    assert data["is_hit"] in (-1, 0, 1)
    assert data["prediction_label"] in ("Hit", "Mixed", "Flop")
    assert 0.0 <= data["confidence_score"] <= 1.0

    probs = data["class_probabilities"]
    assert set(probs.keys()) == {"hit", "mixed", "flop"}
    assert abs(sum(probs.values()) - 1.0) < 0.02
    assert len(data["similar_games"]) == 3


def test_predict_validation_error(client):
    res = client.post("/predict", json={"price": 9.99})
    assert res.status_code == 422


def test_similar_endpoint(client):
    res = client.get("/similar?genre=RPG&price=19.99&n=3")
    assert res.status_code == 200
    games = res.json()
    assert isinstance(games, list)
    assert 1 <= len(games) <= 3
    for g in games:
        assert "appid" in g and "name" in g


def test_private_games_crud_and_analyze(client):
    create_payload = {
        "username": "pytest_user",
        "name": "Pytest Studio Odyssey",
        "description": "Hand-drawn metroidvania adventure with rich worldbuilding and tight combat.",
        "developer": "Test Forge",
        "publisher": "Test Forge",
        "primary_genre": "Action",
        "genres": "Action;Adventure;Indie",
        "categories": "Single-player;Steam Achievements",
        "steamspy_tags": "Metroidvania;Action;Indie",
        "platforms": "windows",
        "price": 14.99,
        "english": 1,
        "required_age": 0,
        "achievements": 20,
    }
    created = client.post("/api/private-games", json=create_payload)
    assert created.status_code == 200
    game = created.json()
    game_id = game["id"]
    assert game["name"] == "Pytest Studio Odyssey"

    try:
        fetched = client.get(f"/api/private-games/{game_id}")
        assert fetched.status_code == 200
        assert fetched.json()["id"] == game_id

        updated = client.put(f"/api/private-games/{game_id}", json={"price": 24.99})
        assert updated.status_code == 200
        assert updated.json()["price"] == 24.99

        analyzed = client.post(f"/api/private-games/{game_id}/analyze")
        assert analyzed.status_code == 200
        pred = analyzed.json()
        assert pred["prediction_label"] in ("Hit", "Mixed", "Flop")
        assert set(pred["class_probabilities"].keys()) == {"hit", "mixed", "flop"}

        refetched = client.get(f"/api/private-games/{game_id}")
        assert refetched.status_code == 200
        assert refetched.json()["latest_prediction"]["prediction_label"] == pred["prediction_label"]
    finally:
        deleted = client.delete(f"/api/private-games/{game_id}")
        assert deleted.status_code == 200

    missing = client.get(f"/api/private-games/{game_id}")
    assert missing.status_code == 404


def test_xgboost_inference_pipeline_unit(client):
    sample_df = pd.DataFrame([{
        "name": "Unit Test Tactical",
        "clean_description": "Turn-based strategy roguelike with deep narrative choices.",
        "developer": "Independent Studio",
        "publisher": "Independent Studio",
        "primary_genre": "Strategy",
        "genres": "Strategy;Indie",
        "categories": "Single-player",
        "steamspy_tags": "Strategy;Roguelike;Turn-Based",
        "platforms": "windows",
        "price": 19.99,
        "english": 1,
        "required_age": 0,
        "achievements": 15,
        "hype_score": 7.4,
        "story_score": 7.1,
        "nostalgia_score": 5.8,
    }])

    transformed = state.feature_transformer.transform(sample_df)
    X = transformed[state.training_features]
    assert X.shape == (1, 408)

    probs = state.xgb_model.predict_proba(X)[0]
    assert probs.shape == (3,)
    assert abs(float(np.sum(probs)) - 1.0) < 1e-5
    assert XGB_TARGET_TO_IS_HIT[int(np.argmax(probs))] in (-1, 0, 1)
