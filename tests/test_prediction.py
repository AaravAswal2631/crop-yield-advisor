"""Tests for app/predictor.py: output shape, sensible values, clear errors."""
import pytest

from app.predictor import Predictor, UnknownCombination

EXPECTED_KEYS = {"state", "district", "crop", "season", "year", "predicted_yield", "historical_mean",
                 "difference_pct", "years_of_data", "first_year", "last_year", "typical_error", "unit"}


@pytest.fixture(scope="module")
def predictor(tiny_bundle):
    return Predictor(tiny_bundle)


def test_prediction_has_the_expected_shape(predictor):
    out = predictor.predict("Alpha", "ONE", "Rice", "Kharif")
    assert set(out) == EXPECTED_KEYS
    assert isinstance(out["predicted_yield"], float)
    assert out["year"] == 2012
    assert out["years_of_data"] == 12 and out["first_year"] == 2000 and out["last_year"] == 2011
    assert out["unit"] == "tonnes per hectare"


def test_prediction_is_sensible(predictor):
    out = predictor.predict("Alpha", "ONE", "Rice", "Kharif")
    assert out["predicted_yield"] >= 0
    # Fake data rises smoothly to 2.55 in 2011; a working model should land near it.
    assert 2.0 < out["predicted_yield"] < 3.1
    expected_diff = 100 * (out["predicted_yield"] / out["historical_mean"] - 1)
    assert abs(out["difference_pct"] - expected_diff) < 0.1


def test_typical_error_only_when_known(predictor):
    assert predictor.predict("Alpha", "ONE", "Rice", "Kharif")["typical_error"] == 0.3
    assert predictor.predict("Alpha", "ONE", "Maize", "Kharif")["typical_error"] is None


def test_history_is_sorted_and_complete(predictor):
    points = predictor.history("Beta", "SIX", "Wheat", "Rabi")
    assert [p["year"] for p in points] == list(range(2000, 2012))
    assert all(p["yield"] > 0 for p in points)


def test_catalog_is_nested_state_district_crop_seasons(predictor):
    assert set(predictor.catalog) == {"Alpha", "Beta", "Gamma"}
    assert predictor.catalog["Alpha"]["ONE"]["Wheat"] == ["Rabi"]


@pytest.mark.parametrize("args, fragment", [
    (("Nowhere", "ONE", "Rice", "Kharif"), "Unknown state"),
    (("Alpha", "SIX", "Rice", "Kharif"), "No data for district"),            # SIX is in Beta
    (("Alpha", "ONE", "Apple", "Kharif"), "No records of Apple"),
    (("Alpha", "ONE", "Rice", "Rabi"), "no records for season"),
])
def test_unseen_combinations_raise_a_clear_error(predictor, args, fragment):
    with pytest.raises(UnknownCombination, match=fragment):
        predictor.predict(*args)
    with pytest.raises(UnknownCombination):
        predictor.history(*args)


def test_error_message_lists_what_does_exist(predictor):
    with pytest.raises(UnknownCombination) as err:
        predictor.predict("Alpha", "ONE", "Apple", "Kharif")
    assert "Maize" in str(err.value) and "Rice" in str(err.value)
