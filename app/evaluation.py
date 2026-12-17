"""Year-based split, baseline predictors and error metrics.

Shared by the baseline script (Stage 3) and the model script (Stage 4) so both
are scored on exactly the same rows.
"""
import numpy as np
import pandas as pd

# Train on earlier years, test on later ones. A random split would let the model
# see 2013 rows while predicting 2013 neighbours, which leaks information.
# 2015 is left out entirely: it has only ~560 rows, mostly non-main seasons.
TRAIN_YEARS = (1997, 2011)
TEST_YEARS = (2012, 2014)

GROUP = ["state", "district", "crop"]  # district names repeat across states, so state is included


def split_by_year(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    train = df[df["year"].between(*TRAIN_YEARS)].copy()
    test = df[df["year"].between(*TEST_YEARS)].copy()
    return train, test


def baseline_predict(train: pd.DataFrame, test: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    """Predict the mean training yield for the same `keys` (e.g. state+district+crop).

    If a test row's combination never appears in training, fall back step by step:
    shorter key -> crop mean -> overall mean. Returns the test rows with two new
    columns: `pred` and `source` (which level supplied the prediction).
    """
    out = test.copy()
    out["pred"] = np.nan
    out["source"] = ""

    # Levels to try, most specific first.
    levels = [("+".join(keys), keys)]
    if "season" in keys:
        levels.append(("+".join(GROUP), GROUP))
    levels.append(("crop", ["crop"]))

    for name, cols in levels:
        means = train.groupby(cols)["yield"].mean().rename("_m").reset_index()
        merged = out[cols].merge(means, on=cols, how="left")
        fill = out["pred"].isna() & merged["_m"].notna().values
        out.loc[fill, "pred"] = merged["_m"].values[fill]
        out.loc[fill, "source"] = name

    still = out["pred"].isna()
    out.loc[still, "pred"] = train["yield"].mean()
    out.loc[still, "source"] = "overall mean"
    return out


def metrics(actual: pd.Series, pred: pd.Series) -> dict:
    err = pred - actual
    return {
        "MAE": float(err.abs().mean()),
        "RMSE": float(np.sqrt((err ** 2).mean())),
        # Weighted absolute % error: total error / total actual yield. Easier to
        # read than MAE because it does not depend on the crop's unit size.
        "WAPE_%": float(100 * err.abs().sum() / actual.sum()),
    }


def error_by_crop(scored: pd.DataFrame, min_rows: int = 200) -> pd.DataFrame:
    """MAE per crop for crops with at least `min_rows` test rows."""
    g = scored.assign(abs_err=(scored["pred"] - scored["yield"]).abs()).groupby("crop")
    table = pd.DataFrame({
        "test_rows": g.size(),
        "mean_actual": g["yield"].mean(),
        "MAE": g["abs_err"].mean(),
    })
    table["MAE_%_of_mean"] = 100 * table["MAE"] / table["mean_actual"]
    return table[table["test_rows"] >= min_rows].sort_values("test_rows", ascending=False)
