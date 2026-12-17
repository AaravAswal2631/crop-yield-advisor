"""Shared test fixtures.

`tiny_bundle` builds a small fake dataset and trains a small model on it, in the
same format as the real models/yield_model.joblib. Tests therefore do not need your
CSV or your saved model, and run in a couple of seconds.
"""
import joblib
import pandas as pd
import pytest

from app.features import build_features, learn_categories
from app.modeling import fit

TINY_CONFIG = {"loss": "squared_error", "log": False, "lr": 0.2, "iters": 30, "leaves": 8}
STATES = {"Alpha": ["ONE", "TWO", "THREE", "FOUR"], "Beta": ["FIVE", "SIX", "SEVEN", "EIGHT"],
          "Gamma": ["NINE", "TEN", "ELEVEN", "TWELVE"]}
CROP_BASE = {"Rice": 2.0, "Wheat": 3.0, "Maize": 1.5}
YEARS = range(2000, 2012)


def make_tiny_history() -> pd.DataFrame:
    """Deterministic yields: crop base + district offset + small upward trend."""
    rows = []
    for si, (state, districts) in enumerate(STATES.items()):
        for di, district in enumerate(districts):
            for crop, base in CROP_BASE.items():
                for year in YEARS:
                    rows.append({"state": state, "district": district, "crop": crop,
                                 "season": "Kharif" if crop != "Wheat" else "Rabi", "year": year,
                                 "yield": base + 0.1 * di + 0.2 * si + 0.05 * (year - 2000)})
    return pd.DataFrame(rows)


@pytest.fixture(scope="session")
def tiny_history() -> pd.DataFrame:
    return make_tiny_history()


@pytest.fixture(scope="session")
def tiny_bundle(tiny_history) -> dict:
    cats = learn_categories(tiny_history)
    model = fit(build_features(tiny_history, tiny_history, cats), tiny_history["yield"], TINY_CONFIG)
    return {
        "model": model, "categories": cats, "config": TINY_CONFIG, "history": tiny_history,
        "predict_year": 2012, "crop_test_mae": {"Rice": 0.3},
        "metadata": {"trained_on_years": [2000, 2011], "trained_rows": len(tiny_history)},
    }


@pytest.fixture(scope="session")
def tiny_bundle_path(tiny_bundle, tmp_path_factory):
    path = tmp_path_factory.mktemp("model") / "tiny.joblib"
    joblib.dump(tiny_bundle, path)
    return path
