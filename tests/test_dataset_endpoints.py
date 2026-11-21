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
