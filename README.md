# Crop Yield Advisor

A web app where you pick an Indian state, district, crop and season and see the predicted yield, how it compares with that district's historical average, and a chart of past years. Built with scikit-learn, FastAPI and plain JavaScript + Chart.js, and evaluated against simple baselines on held-out years.

<!-- Add a screenshot: save it as docs/screenshot.png and uncomment the next line -->
<!-- ![Crop Yield Advisor screenshot](docs/screenshot.png) -->

> **Screenshot placeholder:** take one after running the app (Punjab, Amritsar, Wheat, Rabi works well) and add it here.

## Results

Trained on 1997-2011, tested on the **held-out years 2012-2014** (36,872 rows). All three methods are scored on exactly the same rows. Yield is in tonnes per hectare (t/ha); lower error is better.

| Method | MAE (t/ha) | RMSE (t/ha) | WAPE |
|---|---|---|---|
| Baseline A: mean yield per district + crop | 1.185 | 3.948 | 23.8% |
| Baseline B: mean yield per district + crop + season | 1.133 | 3.900 | 22.8% |
| **HistGradientBoosting model** | **1.031** | **3.588** | **20.7%** |

- **MAE** (mean absolute error): the average miss. **RMSE**: like MAE but punishes large misses more. **WAPE**: total absolute error divided by total actual yield, which does not depend on a crop's unit size.
- Against the stronger baseline B, the model's MAE is about **9% lower** and its RMSE about **8% lower**. Against baseline A it is about 13% lower in MAE.
- The model has a smaller error in 57% of individual test rows, and in each of the three test years (MAE 0.98 / 1.04 / 1.09 for 2012 / 2013 / 2014, versus 1.07 / 1.18 / 1.16 for baseline B).
- **Biggest gain is on combinations with little history:** where a district's crop+season never appeared in training (2,872 test rows), MAE falls from 3.04 to 2.43. Where it did appear (34,000 rows), the gain is smaller: 0.97 to 0.91.

**Where it works and where it does not**

- Better than baseline B on 42 of the 48 crops that have at least 200 test rows. Examples (MAE, t/ha): rice 0.52 to 0.40, maize 0.75 to 0.63, wheat 0.49 to 0.42, sugarcane 11.0 to 10.3.
- **Worse on 6 of 48 crops.** The largest loss is black pepper (error 12% higher than baseline B), then garlic (+5%), niger seed (+4%) and turmeric (+2%). These have few, noisy records, so history-based features mislead.
- **Typical error is still large:** across the 48 crops, the model's MAE is a median of 24% of the crop's average yield (17-30% for the middle 80% of crops, up to 42% for cowpea). Sugarcane alone is 3.2% of test rows but 31.6% of the total absolute error, because its yields are around 59 t/ha.

## Limitations

Please read these before trusting any number the app shows.

- **The data is old.** It covers 1997-2014 (2015 is a partial year and is excluded). The "prediction" is for **2015, the first year after the data**, not for the current season. Crop practices, yields and district boundaries have changed since.
- **District boundaries have changed.** Many districts have been split or renamed since the data was recorded, so some current districts are missing and some old ones no longer exist.
- **No weather, soil or price features.** The model uses only state, crop, season, year and the district's own past yields, so it cannot anticipate a drought, a flood or a good monsoon. Most year-to-year variation comes from weather, which is why errors stay large.
- **The gain over a simple average is modest** (about 9%). It is measured on three test years, and I did not run a statistical significance test, so treat it as "better in this test", not as proof.
- **Yields are district averages for recorded combinations**, not field-level predictions. If a district never grew a crop in a season, the API refuses with a clear error instead of guessing.
- **Units are assumed.** The CSV does not state units. Area is treated as hectares and production as tonnes (the published convention for this data); medians such as sugarcane around 53 t/ha and rice around 1.9 t/ha agree. Coconut is excluded because its production is counted in nuts.
- **Seasons are sometimes relabelled.** For example, Pune sugarcane is recorded as "Kharif" until 2010 and "Whole Year" afterwards, so a season-specific history can stop early.
- **Cleaning is heuristic.** Rows with blank or zero production, coconut, and yields that look like typos (see `app/cleaning.py`) were removed: 234,568 of 246,091 rows (95.3%) were kept. The typo rules compare each yield with the median of its crop and of its own district/crop/season, and those medians include the test years. This is a small leak of information into cleaning, but it affects the baselines and the model equally.
- **Rice and Paddy** appear as separate crops in the data and were left as they are.

## How it works

1. **Clean** the raw CSV (`app/cleaning.py`): drop unusable rows, compute `yield = production / area`.
2. **Split by year**, never randomly: train on 1997-2011, test on 2012-2014. A random split would let the model see neighbouring years of the same district while predicting a "held-out" year.
3. **Baselines first:** the mean training yield per district+crop (A) and per district+crop+season (B), with fallbacks to the crop mean if a combination was never seen.
4. **Model:** scikit-learn `HistGradientBoostingRegressor`. Inputs are state, season, crop, year and "history" numbers: the average past yield of the same district+crop(+season) and state+crop, using **strictly earlier years only**. `Area` is not used, because the web form cannot provide it. Settings were chosen on a validation slice (2010-2011) carved from the training years; the test years were used only for reporting.
5. **Ship:** the saved model is refit on all of 1997-2014. Its own test score cannot be measured (it has seen those years), so the table above comes from the 1997-2011 fit.

## Project layout

```
app/
  cleaning.py     data cleaning rules and the removal report
  evaluation.py   year split, baselines, error metrics
  features.py     builds model inputs (earlier-years-only history)
  modeling.py     model settings, fit and predict
  predictor.py    loads the saved bundle; predict / history / catalog
  main.py         FastAPI app and routes
  static/index.html   the web page
scripts/          profile_data, profile_yield, clean_data, baseline, train_model, save_model, check_*
tests/            pytest tests (41)
data/             put the raw CSV here (not committed)
models/           saved model and test metrics (committed; rebuilt by scripts.save_model)
```

## Install and run

Tested on Windows 11 with Python 3.14.3 and the exact library versions in `requirements.txt`. Other versions and operating systems are untested. The saved `.joblib` model only loads with the same scikit-learn version (1.10.0).

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

The trained model (`models/yield_model.joblib`) is included in this repository, so you can start the app right away with the command below. You only need the raw data file `data\crop_production.csv` (see Data below) if you want to rebuild the model or reproduce the results:

```powershell
.\.venv\Scripts\python.exe -m scripts.clean_data
.\.venv\Scripts\python.exe -m scripts.save_model
```

Start the app and open <http://127.0.0.1:8123/>:

```powershell
.\.venv\Scripts\python.exe -m uvicorn app.main:app --port 8123
```

Interactive API docs are at <http://127.0.0.1:8123/docs>. The page loads Chart.js 4.6.3 from the jsDelivr CDN, so it needs an internet connection.

## API

| Endpoint | Returns |
|---|---|
| `GET /predict?state=&district=&crop=&season=` | predicted yield, historical average, % difference, years of data, typical error for the crop |
| `GET /history?state=&district=&crop=&season=` | yield for each recorded year |
| `GET /catalog` | state -> district -> crop -> seasons (fills the dropdowns) |
| `GET /model-info` | training years and test scores |
| `GET /health` | `{"status": "ok"}` |

Unknown combinations return **404** with a message saying what is missing (for example, which crops *are* recorded for that district). Missing or empty parameters return **422**.

## Reproduce the results

Run in this order from the project folder (each prints its results):

```powershell
.\.venv\Scripts\python.exe -m scripts.profile_data
.\.venv\Scripts\python.exe -m scripts.clean_data
.\.venv\Scripts\python.exe -m scripts.baseline
.\.venv\Scripts\python.exe -m scripts.train_model
.\.venv\Scripts\python.exe -m scripts.save_model
```

`scripts.train_model` prints the validation search, the test table above, error by crop and where the model loses. `scripts.save_model` writes `models/yield_model.joblib` and `models/metrics.json`. Training is seeded, so numbers should match to rounding on the same library versions. If you change a cleaning rule, re-run `scripts.train_model` and update `BEST_CONFIG` in `app/modeling.py` if the validation winner changes.

## Docker

Because the saved model is in the repository, the app runs in a container straight from a fresh clone (image about 743 MB on disk; it copies the saved model, not the raw data):

```powershell
docker build -t crop-yield-advisor .
docker run --rm -p 8080:8000 crop-yield-advisor
```

Then open <http://127.0.0.1:8080/>. The app has **not** been deployed anywhere; see [DEPLOYMENT.md](DEPLOYMENT.md) for what was verified and what to decide first (notably the dataset licence, because the saved model contains the cleaned yield history).

## Tests

```powershell
.\.venv\Scripts\python.exe -m pytest
```

41 tests cover the cleaning rules, the "no peeking at the future" guarantees for features and the year split, prediction output and errors, and every API route. They use a tiny synthetic dataset and model, so they do not need the CSV or your saved model (one smoke test uses the real model if it exists).

## Data

- **Source:** the Kaggle dataset ["Crop Production in India"](https://www.kaggle.com/datasets/abhinand05/crop-production-in-india) by Abhinand (file `crop_production.csv`, 15.32 MB, last updated about 7 years before this project). Its page says the content was taken from data.world: <https://data.world/thatzprem/agriculture-india>. The file has columns `State_Name, District_Name, Crop_Year, Season, Crop, Area, Production` (246,091 rows, 1997-2015).
- **Licence: unclear.** Kaggle lists the licence as "Other (specified in description)", and the description gives no licence text. I did not check the licence of the original data.world dataset. Do not assume the data can be redistributed.
- The raw CSV is not committed to this repository (see `.gitignore`). To reproduce the results, download it from the Kaggle page above and put it at `data/crop_production.csv`.
- **The saved model file is committed, and it contains the cleaned yield history** (state, district, crop, season, year, yield) derived from this dataset, because the app needs it to draw the history chart and build features. Given the unclear licence above, treat that as unresolved; if the dataset's owners object, the file will be removed.
