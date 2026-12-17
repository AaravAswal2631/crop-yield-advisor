r"""FastAPI app: /predict, /history, /catalog, /model-info, /health.

Run from the project folder:
    .\.venv\Scripts\python.exe -m uvicorn app.main:app --reload
Then open http://127.0.0.1:8000/docs
"""
import json
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

from fastapi import Depends, FastAPI, HTTPException, Query
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, ConfigDict, Field

from app.predictor import MODEL_PATH, Predictor, UnknownCombination, load_bundle

METRICS_PATH = Path(MODEL_PATH).parent / "metrics.json"
INDEX_HTML = Path(__file__).resolve().parent / "static" / "index.html"


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Runs once at startup: load the model so each request is fast.
    path = Path(os.environ.get("CROP_MODEL_PATH", MODEL_PATH))
    app.state.predictor = Predictor(load_bundle(path))
    yield


app = FastAPI(
    title="Crop Yield Advisor API",
    description="Predicted district-level crop yield (tonnes per hectare) vs. the historical average. "
                "Trained on Indian district data for 1997-2014.",
    lifespan=lifespan,
)
app.add_middleware(GZipMiddleware, minimum_size=1000)  # the catalog is large; compress it


def get_predictor() -> Predictor:
    return app.state.predictor


# ---- input validation ---------------------------------------------------------
# Query(...) rejects missing/empty/oversized values with HTTP 422 before our code runs.
Text = Annotated[str, Query(min_length=1, max_length=100)]


class Combo(BaseModel):
    state: str
    district: str
    crop: str
    season: str


def get_combo(state: Text, district: Text, crop: Text, season: Text) -> Combo:
    return Combo(state=state.strip(), district=district.strip(), crop=crop.strip(), season=season.strip())


# ---- response shapes (these also appear in /docs) ------------------------------
class PredictionOut(BaseModel):
    state: str
    district: str
    crop: str
    season: str
    year: int = Field(description="The year being predicted (first year after the data)")
    predicted_yield: float
    historical_mean: float = Field(description="Average yield of this exact combination over all recorded years")
    difference_pct: float
    years_of_data: int
    first_year: int
    last_year: int
    typical_error: float | None = Field(description="Model's mean absolute error for this crop on the 2012-2014 test years")
    unit: str


class HistoryPoint(BaseModel):
    model_config = ConfigDict(populate_by_name=True)
    year: int
    yield_: float = Field(alias="yield")


class HistoryOut(BaseModel):
    state: str
    district: str
    crop: str
    season: str
    unit: str
    points: list[HistoryPoint]


# ---- endpoints ------------------------------------------------------------------
@app.get("/", include_in_schema=False)
def home():
    return FileResponse(INDEX_HTML)  # the web page


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/catalog", summary="state -> district -> crop -> seasons (fills the dropdowns)")
def catalog(p: Annotated[Predictor, Depends(get_predictor)]):
    return p.catalog


@app.get("/predict", response_model=PredictionOut)
def predict(combo: Annotated[Combo, Depends(get_combo)], p: Annotated[Predictor, Depends(get_predictor)]):
    try:
        return p.predict(combo.state, combo.district, combo.crop, combo.season)
    except UnknownCombination as e:
        raise HTTPException(status_code=404, detail=str(e))


@app.get("/history", response_model=HistoryOut)
def history(combo: Annotated[Combo, Depends(get_combo)], p: Annotated[Predictor, Depends(get_predictor)]):
    try:
        points = p.history(combo.state, combo.district, combo.crop, combo.season)
    except UnknownCombination as e:
        raise HTTPException(status_code=404, detail=str(e))
    return {**combo.model_dump(), "unit": "tonnes per hectare", "points": points}


@app.get("/model-info", summary="How the model scored on held-out years (for the web page footer)")
def model_info(p: Annotated[Predictor, Depends(get_predictor)]):
    info = {"trained_on_years": p.metadata["trained_on_years"], "predicts_year": p.predict_year}
    if METRICS_PATH.exists():
        info.update(json.loads(METRICS_PATH.read_text()))
    return info
