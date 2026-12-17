r"""Stage 3: baseline = mean training yield per (state, district, crop).

Run from the project folder:
    .\.venv\Scripts\python.exe -m scripts.baseline
"""
from pathlib import Path

import pandas as pd

from app.evaluation import (
    TEST_YEARS, TRAIN_YEARS, baseline_predict, error_by_crop, metrics, split_by_year,
)

CLEAN = Path(__file__).resolve().parent.parent / "data" / "clean.csv"

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 20)
pd.set_option("display.float_format", lambda x: f"{x:,.3f}")

df = pd.read_csv(CLEAN)
train, test = split_by_year(df)
print(f"Train years {TRAIN_YEARS}: {len(train):,} rows | Test years {TEST_YEARS}: {len(test):,} rows")
print(f"Rows dropped by the split (2015): {len(df) - len(train) - len(test):,}")

# Baseline A (what you asked for): state + district + crop.
# Baseline B (stronger, extra): also uses season, which the web form asks for.
results = {}
for label, keys in [("A: district+crop", ["state", "district", "crop"]),
                    ("B: district+crop+season", ["state", "district", "crop", "season"])]:
    scored = baseline_predict(train, test, keys)
    results[label] = scored
    print(f"\n=== Baseline {label} ===")
    print("Where each test prediction came from:")
    print(scored["source"].value_counts().to_string())
    seen = scored["source"] == "+".join(keys)
    print(f"\nAll test rows        : {metrics(scored['yield'], scored['pred'])}")
    print(f"Only seen combos ({seen.mean():.1%}): {metrics(scored.loc[seen, 'yield'], scored.loc[seen, 'pred'])}")

print("\n=== Baseline A: error by crop (crops with >= 200 test rows) ===")
print(error_by_crop(results["A: district+crop"]).to_string())

print("\nHow volatile is yield? Share of the test-set error that comes from sugarcane:")
a = results["A: district+crop"]
abs_err = (a["pred"] - a["yield"]).abs()
print(f"  sugarcane = {a['crop'].eq('Sugarcane').mean():.1%} of rows, "
      f"{abs_err[a['crop'].eq('Sugarcane')].sum() / abs_err.sum():.1%} of total absolute error")
