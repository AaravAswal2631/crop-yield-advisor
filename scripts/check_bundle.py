r"""Stage 5 check: load the saved bundle in a fresh process and try it out.

Run from the project folder:
    .\.venv\Scripts\python.exe -m scripts.check_bundle
"""
import time

import numpy as np
import pandas as pd

from app.features import build_features
from app.modeling import predict
from app.predictor import Predictor, UnknownCombination, load_bundle

t0 = time.time()
bundle = load_bundle()
p = Predictor(bundle)
print(f"Loaded in {time.time() - t0:.1f}s | trained on years {bundle['metadata']['trained_on_years']} "
      f"| predicts year {p.predict_year}")
print(f"Dropdown catalog: {len(p.catalog)} states, "
      f"{sum(len(d) for d in p.catalog.values())} districts")

# A real example taken from the catalog (not guessed)
state = "Punjab"
district = sorted(p.catalog[state])[0]
crop = "Wheat" if "Wheat" in p.catalog[state][district] else sorted(p.catalog[state][district])[0]
season = p.catalog[state][district][crop][0]
t0 = time.time()
result = p.predict(state, district, crop, season)
print(f"\nExample prediction ({(time.time() - t0) * 1000:.0f} ms):")
for k, v in result.items():
    print(f"  {k}: {v}")
print("History (last 5 years):", p.history(state, district, crop, season)[-5:])

# Consistency: one-row prediction must equal the same row predicted in a batch.
sample = bundle["history"].sample(300, random_state=1).copy()
sample["year"] = p.predict_year
batch = predict(bundle["model"], build_features(bundle["history"], sample, bundle["categories"]), bundle["config"])
single = np.array([p.predict(r.state, r.district, r.crop, r.season)["predicted_yield"]
                   for r in sample.itertuples()])
print(f"\nSingle vs batch predictions on 300 rows: max difference = {np.abs(single - batch).max():.4f} t/ha")

# Sanity: predictions should be close to each combination's own history.
ratio = single / np.array([p.predict(r.state, r.district, r.crop, r.season)["historical_mean"]
                           for r in sample.itertuples()])
print(f"Prediction / historical mean: median {np.median(ratio):.2f}, 5th pct {np.percentile(ratio, 5):.2f}, "
      f"95th pct {np.percentile(ratio, 95):.2f}")

print("\nError messages for bad input:")
for args in [("Atlantis", "X", "Rice", "Kharif"),
             (state, "NOT A DISTRICT", "Rice", "Kharif"),
             (state, district, "Apple", "Kharif"),
             (state, district, crop, "Winter" if season != "Winter" else "Summer")]:
    try:
        p.predict(*args)
        print("  NO ERROR RAISED for", args)
    except UnknownCombination as e:
        print("  -", e)
