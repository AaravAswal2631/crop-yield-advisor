r"""Stage 4: train HistGradientBoostingRegressor and compare it with the baselines.

Run from the project folder:
    .\.venv\Scripts\python.exe -m scripts.train_model
"""
import time
from pathlib import Path

import numpy as np
import pandas as pd

from app.evaluation import (
    TEST_YEARS, TRAIN_YEARS, baseline_predict, error_by_crop, metrics, split_by_year,
)
from app.features import FEATURE_COLUMNS, build_features, learn_categories
from app.modeling import fit, predict

CLEAN = Path(__file__).resolve().parent.parent / "data" / "clean.csv"
VAL_YEARS = (2010, 2011)  # carved out of the END of the training years for choosing settings

pd.set_option("display.width", 220)
pd.set_option("display.max_columns", 30)
pd.set_option("display.float_format", lambda x: f"{x:,.3f}")

# Candidate settings. "log" = learn log(1+yield) so sugarcane (yield ~58) does not dominate.
CANDIDATES = [
    {"loss": "squared_error", "log": False, "lr": 0.1, "iters": 300, "leaves": 31},
    {"loss": "absolute_error", "log": False, "lr": 0.1, "iters": 300, "leaves": 31},
    {"loss": "squared_error", "log": True, "lr": 0.1, "iters": 300, "leaves": 31},
    {"loss": "squared_error", "log": True, "lr": 0.05, "iters": 600, "leaves": 63},
]


def run(train, target, cfg):
    """Fit on `train` (history = train itself, earlier years only), predict `target`."""
    cats = learn_categories(train)
    model = fit(build_features(train, train, cats), train["yield"], cfg)
    return model, predict(model, build_features(train, target, cats), cfg)


df = pd.read_csv(CLEAN)
train, test = split_by_year(df)

# ---- 1. choose settings on a validation slice (test years are NOT touched) ----
sub_train = train[train["year"] < VAL_YEARS[0]]
val = train[train["year"].between(*VAL_YEARS)]
print(f"Choosing settings: train {TRAIN_YEARS[0]}-{VAL_YEARS[0] - 1} ({len(sub_train):,} rows), "
      f"validate {VAL_YEARS[0]}-{VAL_YEARS[1]} ({len(val):,} rows)\n")
val_base = baseline_predict(sub_train, val, ["state", "district", "crop", "season"])
print(f"Baseline B on validation: {metrics(val['yield'], val_base['pred'])}")
best, best_mae = None, np.inf
for cfg in CANDIDATES:
    t0 = time.time()
    _, p = run(sub_train, val, cfg)
    m = metrics(val["yield"], pd.Series(p, index=val.index))
    print(f"  {cfg}  ->  MAE {m['MAE']:.3f}  RMSE {m['RMSE']:.3f}  WAPE {m['WAPE_%']:.1f}%  ({time.time() - t0:.0f}s)")
    if m["MAE"] < best_mae:
        best, best_mae = cfg, m["MAE"]
print(f"\nChosen settings (lowest validation MAE): {best}")

# ---- 2. refit on ALL training years, score the test years once ----
model, p = run(train, test, best)
scored = test.copy()
scored["pred"] = p
scored["abs_err"] = (scored["pred"] - scored["yield"]).abs()

base_a = baseline_predict(train, test, ["state", "district", "crop"])
base_b = baseline_predict(train, test, ["state", "district", "crop", "season"])

rows = []
for name, s in [("Baseline A: district+crop", base_a), ("Baseline B: district+crop+season", base_b),
                ("HistGradientBoosting model", scored)]:
    rows.append({"method": name, **metrics(test["yield"], s["pred"])})
results = pd.DataFrame(rows)
print(f"\n=== TEST RESULTS, years {TEST_YEARS[0]}-{TEST_YEARS[1]}, {len(test):,} rows ===")
print(results.to_string(index=False))

# ---- 3. where does it win and lose? ----
base_b = base_b.assign(abs_err=(base_b["pred"] - base_b["yield"]).abs())
seen = (base_b["source"] == "state+district+crop+season")
print("\nBy kind of test row (MAE, lower is better):")
for label, mask in [("combination seen in training", seen), ("combination NOT seen in training", ~seen)]:
    print(f"  {label:34s} rows={mask.sum():6,}  baseline B={base_b.loc[mask, 'abs_err'].mean():.3f}"
          f"  model={scored.loc[mask, 'abs_err'].mean():.3f}")

print("\nBy test year (MAE):")
for y in range(TEST_YEARS[0], TEST_YEARS[1] + 1):
    m = test["year"] == y
    print(f"  {y}: baseline B={base_b.loc[m, 'abs_err'].mean():.3f}  model={scored.loc[m, 'abs_err'].mean():.3f}")

by_b = error_by_crop(base_b)[["test_rows", "mean_actual", "MAE"]].rename(columns={"MAE": "MAE_baseline_B"})
by_m = error_by_crop(scored)[["MAE", "MAE_%_of_mean"]].rename(columns={"MAE": "MAE_model", "MAE_%_of_mean": "model_%_of_mean"})
by = by_b.join(by_m)
by["change_%"] = 100 * (by["MAE_model"] / by["MAE_baseline_B"] - 1)
print("\nError by crop, crops with >= 200 test rows (negative change = model better):")
print(by.sort_values("test_rows", ascending=False).head(20).to_string())
worse = by[by["change_%"] > 0].sort_values("change_%", ascending=False)
print(f"\nCrops where the model is WORSE than baseline B: {len(worse)} of {len(by)}")
print(worse.head(10).to_string())

row_win = (scored["abs_err"] < base_b["abs_err"]).mean()
print(f"\nShare of test rows where the model's error is smaller than baseline B's: {row_win:.1%}")
print("Features used:", FEATURE_COLUMNS)
