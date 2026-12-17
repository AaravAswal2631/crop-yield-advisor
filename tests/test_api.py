"""API tests using the tiny fake model (so they run anywhere), plus one smoke test on your real model."""
import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.predictor import MODEL_PATH

GOOD = {"state": "Alpha", "district": "ONE", "crop": "Rice", "season": "Kharif"}


@pytest.fixture()
def client(tiny_bundle_path, monkeypatch):
    monkeypatch.setenv("CROP_MODEL_PATH", str(tiny_bundle_path))  # app loads the tiny model at startup
    with TestClient(app) as c:
        yield c


def test_health(client):
    assert client.get("/health").json() == {"status": "ok"}


def test_home_page_is_html(client):
    r = client.get("/")
    assert r.status_code == 200 and "text/html" in r.headers["content-type"]
    assert "Crop Yield Advisor" in r.text


def test_catalog_drives_the_dropdowns(client):
    cat = client.get("/catalog").json()
    assert cat["Alpha"]["ONE"]["Rice"] == ["Kharif"]


def test_predict_ok(client):
    r = client.get("/predict", params=GOOD)
    assert r.status_code == 200
    body = r.json()
    assert body["crop"] == "Rice" and body["year"] == 2012
    assert isinstance(body["predicted_yield"], float) and body["predicted_yield"] > 0
    assert {"historical_mean", "difference_pct", "years_of_data", "typical_error", "unit"} <= set(body)


def test_history_ok(client):
    r = client.get("/history", params=GOOD)
    assert r.status_code == 200
    body = r.json()
    assert body["unit"] == "tonnes per hectare"
    assert [p["year"] for p in body["points"]] == list(range(2000, 2012))
    assert all(set(p) == {"year", "yield"} for p in body["points"])


def test_whitespace_around_values_is_trimmed(client):
    r = client.get("/predict", params={**GOOD, "crop": "  Rice "})
    assert r.status_code == 200


@pytest.mark.parametrize("override, fragment", [
    ({"state": "Nowhere"}, "Unknown state"),
    ({"district": "SIX"}, "No data for district"),
    ({"crop": "Apple"}, "No records of Apple"),
    ({"season": "Rabi"}, "no records for season"),
])
@pytest.mark.parametrize("path", ["/predict", "/history"])
def test_unseen_combination_gives_404_with_reason(client, path, override, fragment):
    r = client.get(path, params={**GOOD, **override})
    assert r.status_code == 404
    assert fragment in r.json()["detail"]


def test_missing_parameter_gives_422(client):
    r = client.get("/predict", params={"state": "Alpha"})
    assert r.status_code == 422
    missing = {e["loc"][-1] for e in r.json()["detail"]}
    assert missing == {"district", "crop", "season"}


def test_empty_and_oversized_values_give_422(client):
    assert client.get("/predict", params={**GOOD, "crop": ""}).status_code == 422
    assert client.get("/predict", params={**GOOD, "crop": "x" * 101}).status_code == 422


def test_model_info(client):
    info = client.get("/model-info").json()
    assert info["predicts_year"] == 2012 and info["trained_on_years"] == [2000, 2011]


@pytest.mark.skipif(not MODEL_PATH.exists(), reason="real model not built; run scripts.save_model")
def test_real_model_smoke(monkeypatch):
    monkeypatch.delenv("CROP_MODEL_PATH", raising=False)
    with TestClient(app) as c:
        cat = c.get("/catalog").json()
        state = sorted(cat)[0]
        district = sorted(cat[state])[0]
        crop = sorted(cat[state][district])[0]
        season = cat[state][district][crop][0]
        r = c.get("/predict", params={"state": state, "district": district, "crop": crop, "season": season})
        assert r.status_code == 200 and r.json()["predicted_yield"] >= 0
