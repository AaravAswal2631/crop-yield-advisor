"""Tests that guard against information leaking from the future into a prediction."""
import numpy as np
import pandas as pd

from app.evaluation import TEST_YEARS, TRAIN_YEARS, baseline_predict, metrics, split_by_year
from app.features import FEATURE_COLUMNS, build_features, history_features


def small_history() -> pd.DataFrame:
    return pd.DataFrame({
        "state": "S", "district": "D", "crop": "Rice", "season": "Kharif",
        "year": [2000, 2001, 2002], "yield": [1.0, 2.0, 3.0],
    })


def target_for(years) -> pd.DataFrame:
    return pd.DataFrame({"state": "S", "district": "D", "crop": "Rice", "season": "Kharif", "year": list(years)})


def test_history_uses_only_strictly_earlier_years():
    out = history_features(small_history(), target_for([2000, 2001, 2003, 2010]))
    assert np.isnan(out["mean_dc"].iloc[0]) and out["n_dc"].iloc[0] == 0   # nothing before 2000
    assert out["mean_dc"].iloc[1] == 1.0 and out["n_dc"].iloc[1] == 1      # only 2000
    assert out["mean_dc"].iloc[2] == 2.0 and out["n_dc"].iloc[2] == 3      # 2000-2002
    assert out["mean_dc"].iloc[3] == 2.0 and out["n_dc"].iloc[3] == 3


def test_a_rows_own_yield_never_enters_its_features():
    hist = small_history()
    changed = hist.copy()
    changed.loc[changed["year"] == 2002, "yield"] = 999.0   # change only the 2002 answer
    a = history_features(hist, target_for([2002]))
    b = history_features(changed, target_for([2002]))
    assert a["mean_dc"].iloc[0] == b["mean_dc"].iloc[0]


def test_unseen_group_gets_missing_history_not_an_error():
    target = target_for([2005]).assign(district="OTHER")
    out = history_features(small_history(), target)
    assert np.isnan(out["mean_dc"].iloc[0]) and out["n_dc"].iloc[0] == 0


def test_build_features_has_the_expected_columns_and_categories(tiny_history, tiny_bundle):
    target = tiny_history.head(5).assign(year=2012)
    X = build_features(tiny_history, target, tiny_bundle["categories"])
    assert list(X.columns) == FEATURE_COLUMNS
    assert len(X) == 5
    assert str(X["crop"].dtype) == "category"


def test_unseen_category_becomes_missing_instead_of_crashing(tiny_history, tiny_bundle):
    target = tiny_history.head(1).assign(year=2012, crop="Dragonfruit")
    X = build_features(tiny_history, target, tiny_bundle["categories"])
    assert X["crop"].isna().all()


def test_split_by_year_is_chronological_and_disjoint():
    df = pd.DataFrame({"year": list(range(1997, 2016)), "yield": 1.0})
    train, test = split_by_year(df)
    assert train["year"].max() < test["year"].min()
    assert set(train["year"]) == set(range(TRAIN_YEARS[0], TRAIN_YEARS[1] + 1))
    assert set(test["year"]) == set(range(TEST_YEARS[0], TEST_YEARS[1] + 1))
    assert 2015 not in set(train["year"]) | set(test["year"])   # partial year excluded


def test_baseline_predicts_the_training_mean_and_falls_back():
    train = pd.DataFrame({"state": "S", "district": "D", "crop": "Rice", "season": "Kharif",
                          "year": [2000, 2001], "yield": [2.0, 4.0]})
    test = pd.DataFrame({"state": "S", "district": ["D", "OTHER"], "crop": "Rice", "season": "Kharif", "year": 2012})
    out = baseline_predict(train, test, ["state", "district", "crop"])
    assert out["pred"].tolist() == [3.0, 3.0]                       # same-crop mean as fallback
    assert out["source"].tolist() == ["state+district+crop", "crop"]


def test_metrics_values():
    m = metrics(pd.Series([2.0, 4.0]), pd.Series([3.0, 3.0]))
    assert m["MAE"] == 1.0 and m["RMSE"] == 1.0 and abs(m["WAPE_%"] - 100 * 2 / 6) < 1e-9
