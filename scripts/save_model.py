r"""Stage 5: score honestly, then refit on all years and save the model bundle.

Run from the project folder:
    .\.venv\Scripts\python.exe -m scripts.save_model

Writes:
    models/yield_model.joblib  - model + category lists + history table (used by the API)
    models/metrics.json        - test scores (used for the README table)
"""
import json
from pathlib import Path

import joblib
import pandas as pd
import sklearn

from app.evaluation import TEST_YEARS, TRAIN_YEARS, baseline_predict, metrics, split_by_year
from app.features import build_features, learn_categories
from app.modeling import BEST_CONFIG, fit, predict

ROOT = Path(__file__).resolve().parent.parent
CLEAN = ROOT / "data" / "clean.csv"
MODEL_OUT = ROOT / "models" / "yield_model.joblib"
METRICS_OUT = ROOT / "models" / "metrics.json"
FINAL_LAST_YEAR = 2014  # 2015 is a partial year (561 rows), so it is excluded everywhere
HIST_COLUMNS = ["state", "district", "crop", "season", "year", "yield"]

df = pd.read_csv(CLEAN)
df = df[df["year"] <= FINAL_LAST_YEAR]

# ---- 1. honest scorecard: fit on 1997-2011 only, score 2012-2014 -------------
train, test = split_by_year(df)
cats = learn_categories(train)
model = fit(build_features(train, train, cats), train["yield"], BEST_CONFIG)
pred = pd.Series(predict(model, build_features(train, test, cats), BEST_CONFIG), index=test.index)

scores = {
    "baseline_A_district_crop": metrics(test["yield"], baseline_predict(train, test, ["state", "district", "crop"])["pred"]),
    "baseline_B_district_crop_season": metrics(test["yield"], baseline_predict(train, test, ["state", "district", "crop", "season"])["pred"]),
    "model": metrics(test["yield"], pred),
}
abs_err = (pred - test["yield"]).abs()
crop_n = test.groupby("crop").size()
crop_mae = abs_err.groupby(test["crop"]).mean()
crop_test_mae = {c: float(crop_mae[c]) for c in crop_mae.index if crop_n[c] >= 30}

report = {
    "train_years": TRAIN_YEARS, "test_years": TEST_YEARS,
    "train_rows": len(train), "test_rows": len(test),
    "scores": scores, "model_config": BEST_CONFIG,
}
METRICS_OUT.parent.mkdir(exist_ok=True)
METRICS_OUT.write_text(json.dumps(report, indent=2))
print("Test scores (fit on 1997-2011, scored on 2012-2014):")
print(pd.DataFrame(scores).T.round(3).to_string())

# ---- 2. the model we ship: refit on every year up to 2014 ---------------------
cats = learn_categories(df)
final_model = fit(build_features(df, df, cats), df["yield"], BEST_CONFIG)
bundle = {
    "model": final_model,
    "categories": cats,
    "config": BEST_CONFIG,
    "history": df[HIST_COLUMNS].reset_index(drop=True),
    "predict_year": FINAL_LAST_YEAR + 1,
    "crop_test_mae": crop_test_mae,
    "metadata": {
        "sklearn_version": sklearn.__version__,
        "pandas_version": pd.__version__,
        "trained_on_years": [int(df["year"].min()), int(df["year"].max())],
        "trained_rows": len(df),
        "test_scores": scores,
    },
}
joblib.dump(bundle, MODEL_OUT, compress=3)
print(f"\nSaved {MODEL_OUT}  ({MODEL_OUT.stat().st_size / 1e6:.1f} MB)")
print(f"Saved {METRICS_OUT}")
print(f"Shipped model trained on {len(df):,} rows, years {bundle['metadata']['trained_on_years']}, predicts year {bundle['predict_year']}")
