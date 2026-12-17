"""Load the saved model bundle and answer prediction / history questions.

Used by the API (Stage 6) and the tests (Stage 8).
"""
from pathlib import Path

import joblib
import pandas as pd

from app.features import build_features, make_tables
from app.modeling import predict as model_predict

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "models" / "yield_model.joblib"
UNIT = "tonnes per hectare"


class UnknownCombination(ValueError):
    """The state/district/crop/season has no records, so we refuse to guess."""


def load_bundle(path: Path = MODEL_PATH) -> dict:
    if not Path(path).exists():
        raise FileNotFoundError(
            f"{path} not found. Create it with: .\\.venv\\Scripts\\python.exe -m scripts.save_model"
        )
    return joblib.load(path)


class Predictor:
    def __init__(self, bundle: dict):
        self.model = bundle["model"]
        self.categories = bundle["categories"]
        self.config = bundle["config"]
        self.predict_year = bundle["predict_year"]
        self.metadata = bundle["metadata"]
        self.crop_test_mae = bundle["crop_test_mae"]
        self.hist = bundle["history"]
        self.tables = make_tables(self.hist)  # built once, so each request is fast
        self.groups = {k: g.sort_values("year")
                       for k, g in self.hist.groupby(["state", "district", "crop"])}

        # state -> district -> crop -> [seasons], used for the dropdowns
        self.catalog: dict = {}
        combos = self.hist[["state", "district", "crop", "season"]].drop_duplicates()
        for s, d, c, se in combos.sort_values(["state", "district", "crop", "season"]).itertuples(index=False):
            self.catalog.setdefault(s, {}).setdefault(d, {}).setdefault(c, []).append(se)

    # ---- validation -------------------------------------------------------
    def _rows(self, state: str, district: str, crop: str, season: str) -> pd.DataFrame:
        if state not in self.catalog:
            raise UnknownCombination(f"Unknown state '{state}'.")
        if district not in self.catalog[state]:
            raise UnknownCombination(f"No data for district '{district}' in {state}.")
        crops = self.catalog[state][district]
        if crop not in crops:
            raise UnknownCombination(
                f"No records of {crop} in {district}, {state}. "
                f"Crops recorded there: {', '.join(sorted(crops)[:15])}"
                f"{'...' if len(crops) > 15 else ''}."
            )
        if season not in crops[crop]:
            raise UnknownCombination(
                f"{crop} in {district}, {state} has no records for season '{season}'. "
                f"Seasons recorded: {', '.join(crops[crop])}."
            )
        g = self.groups[(state, district, crop)]
        return g[g["season"] == season]

    # ---- public API -------------------------------------------------------
    def history(self, state: str, district: str, crop: str, season: str) -> list[dict]:
        rows = self._rows(state, district, crop, season)
        return [{"year": int(y), "yield": round(float(v), 4)} for y, v in zip(rows["year"], rows["yield"])]

    def predict(self, state: str, district: str, crop: str, season: str) -> dict:
        rows = self._rows(state, district, crop, season)
        target = pd.DataFrame([{"state": state, "district": district, "crop": crop,
                                "season": season, "year": self.predict_year}])
        X = build_features(self.hist, target, self.categories, self.tables)
        pred = float(model_predict(self.model, X, self.config)[0])
        hist_mean = float(rows["yield"].mean())
        mae = self.crop_test_mae.get(crop)
        return {
            "state": state, "district": district, "crop": crop, "season": season,
            "year": self.predict_year,
            "predicted_yield": round(pred, 3),
            "historical_mean": round(hist_mean, 3),
            "difference_pct": round(100 * (pred / hist_mean - 1), 1),
            "years_of_data": int(len(rows)),
            "first_year": int(rows["year"].min()),
            "last_year": int(rows["year"].max()),
            "typical_error": None if mae is None else round(mae, 3),
            "unit": UNIT,
        }
