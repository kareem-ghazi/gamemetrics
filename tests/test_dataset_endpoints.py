import pytest
import sys
import os

# Add backend directory to sys.path
backend_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "backend"))
if backend_dir not in sys.path:
    sys.path.insert(0, backend_dir)

from fastapi.testclient import TestClient
from main import app

@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c

def test_metadata_split_counts(client):
    res = client.get("/metadata")
    assert res.status_code == 200
    data = res.json()
    assert "split_counts" in data
    counts = data["split_counts"]
    assert counts["all"] == 27810
    assert counts["train"] == 22248
    assert counts["valid"] == 2781
    assert counts["test"] == 2781

def test_games_all_splits(client):
    res = client.get("/games?limit=10")
    assert res.status_code == 200
    data = res.json()
    assert data["total"] == 27810
    assert len(data["games"]) == 10
    assert "split" in data["games"][0]

def test_games_training_split(client):
    res = client.get("/games?split=train&limit=10")
    assert res.status_code == 200
    data = res.json()
    assert data["total"] == 22248
    for g in data["games"]:
        assert g["split"] == "train"

def test_games_validation_split(client):
    res = client.get("/games?split=valid&limit=10")
    assert res.status_code == 200
    data = res.json()
    assert data["total"] == 2781
    for g in data["games"]:
        assert g["split"] == "valid"

def test_games_testing_split(client):
    res = client.get("/games?split=test&limit=10")
    assert res.status_code == 200
    data = res.json()
    assert data["total"] == 2781
    for g in data["games"]:
        assert g["split"] == "test"

def test_games_price_bracket_filtering(client):
    # Free
    res_free = client.get("/games?price_bracket=free&limit=10")
    assert res_free.status_code == 200
    data_free = res_free.json()
    assert data_free["total"] > 0
    for g in data_free["games"]:
        assert g["price"] == 0.0

    # Budget
    res_budget = client.get("/games?price_bracket=budget&limit=10")
    assert res_budget.status_code == 200
    data_budget = res_budget.json()
    assert data_budget["total"] > 0
    for g in data_budget["games"]:
        assert 0.0 < g["price"] < 10.0

def test_games_sorting(client):
    res = client.get("/games?sort_by=reviews_desc&limit=10")
    assert res.status_code == 200
    data = res.json()
    revs = [g["total_reviews"] for g in data["games"]]
    assert revs == sorted(revs, reverse=True)

def test_games_three_tier_filtering(client):
    res_meta = client.get("/metadata")
    assert res_meta.status_code == 200
    meta = res_meta.json()
    assert "tier_counts" in meta
    tc = meta["tier_counts"]
    assert tc["hit"] + tc["borderline"] + tc["flop"] == 27810
    assert tc["hit"] > 0 and tc["borderline"] > 0 and tc["flop"] > 0
    assert meta["thresholds"]["hit_approval"] == 0.80
    assert meta["thresholds"]["flop_approval"] == 0.60

    for tier_val in (1, -1, 0):
        res = client.get(f"/games?is_hit={tier_val}&limit=5")
        assert res.status_code == 200
        data = res.json()
        assert data["total"] > 0
        for g in data["games"]:
            assert g["is_hit"] == tier_val


def test_predict_three_tier_response(client):
    payloads = [
        {
            "name": "Chrono Pixel Knights",
            "description": "A retro 16-bit tactical RPG with deep branching lore, hand-crafted turn-based combat, and classic pixel art.",
            "developer": "Supergiant Games",
            "publisher": "Supergiant Games",
            "genres": "RPG;Indie;Strategy",
            "categories": "Single-player;Steam Achievements;Steam Cloud",
            "steamspy_tags": "RPG;Pixel Graphics;Great Soundtrack;Tactical",
            "platforms": "windows;mac;linux",
            "price": 19.99,
            "english": 1,
            "required_age": 0,
            "achievements": 30,
        },
        {
            "name": "Echoes of Valoria",
            "description": "A deeply atmospheric tactical roguelike deckbuilder with rich lore, hand-drawn art, and intense boss fights.",
            "developer": "Independent Studio",
            "publisher": "Independent Studio",
            "primary_genre": "RPG",
            "genres": "RPG;Strategy;Indie",
            "categories": "Single-player;Steam Achievements;Steam Cloud",
            "steamspy_tags": "Roguelike;Deckbuilder;Dark Fantasy;Turn-Based",
            "platforms": "windows;mac",
            "price": 19.99,
            "english": 1,
            "required_age": 0,
            "achievements": 25,
        },
    ]
    for payload in payloads:
        res = client.post("/predict", json=payload)
        assert res.status_code == 200
        data = res.json()
        assert data["is_hit"] in (-1, 0, 1)
        assert data["prediction_label"] in ("Hit", "Flop", "Mixed")
        assert data["confidence_tier"] == data["prediction_label"]
        assert "decision_band" in data and len(data["decision_band"]) > 0
        assert 0.0 <= data["hit_probability"] <= 1.0
        assert "class_probabilities" in data and set(data["class_probabilities"].keys()) == {"hit", "mixed", "flop"}
        assert data["features_used_count"] == 408
        assert len(data["similar_games"]) == 3
