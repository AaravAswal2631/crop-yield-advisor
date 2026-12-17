"""Turn rows into model inputs.

The model sees: state, season, crop (categories), the year, and "history"
numbers: the average yield of the same district+crop (and others) in EARLIER
years only. Earlier-only matters: a row must never see its own yield.
"""
import numpy as np
import pandas as pd

CATEGORICAL = ["state", "season", "crop"]

# name -> columns that define the group whose past yields are averaged
HISTORY_KEYS = {
    "dc": ["state", "district", "crop"],
    "dcs": ["state", "district", "crop", "season"],
    "sc": ["state", "crop"],
}

FEATURE_COLUMNS = (
    CATEGORICAL
    + ["year"]
    + [f"mean_{k}" for k in HISTORY_KEYS]
    + ["n_dc", "n_dcs"]
)


def _history_table(hist: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    """Cumulative yield sum and count per group, as of the end of each year."""
    g = (hist.groupby(keys + ["year"])["yield"].agg(["sum", "count"]).reset_index()
         .sort_values(keys + ["year"]))
    cum = g.groupby(keys)[["sum", "count"]].cumsum()
    g["csum"], g["ccount"] = cum["sum"].values, cum["count"].values
    return g[keys + ["year", "csum", "ccount"]].rename(columns={"year": "hyear"})


def make_tables(hist: pd.DataFrame) -> dict:
    """Precompute the cumulative tables once (the API does this at startup)."""
    return {name: _history_table(hist, keys).sort_values("hyear") for name, keys in HISTORY_KEYS.items()}


def history_features(hist: pd.DataFrame, target: pd.DataFrame, tables: dict | None = None) -> pd.DataFrame:
    """For each target row: mean yield and count of `hist` rows from strictly earlier years."""
    tables = tables or make_tables(hist)
    out = pd.DataFrame(index=target.index)
    base = target[["year"] + sorted({c for k in HISTORY_KEYS.values() for c in k})].copy()
    base["_row"] = np.arange(len(base))
    base = base.sort_values("year")  # merge_asof needs the 'on' column sorted

    for name, keys in HISTORY_KEYS.items():
        merged = pd.merge_asof(
            base[keys + ["year", "_row"]], tables[name],
            left_on="year", right_on="hyear", by=keys,
            direction="backward", allow_exact_matches=False,  # strictly earlier years
        ).sort_values("_row")
        out[f"mean_{name}"] = (merged["csum"] / merged["ccount"]).values
        out[f"n_{name}"] = merged["ccount"].fillna(0).values
    return out


def build_features(hist: pd.DataFrame, target: pd.DataFrame, categories: dict,
                   tables: dict | None = None) -> pd.DataFrame:
    """Model inputs for `target`, using `hist` as the known past.

    `categories` maps state/season/crop -> list of allowed values (fixed at training time,
    so an unseen value becomes missing instead of crashing).
    """
    X = history_features(hist, target, tables)
    X["year"] = target["year"].values
    for col in CATEGORICAL:
        values = pd.Series(target[col].values)
        values = values.where(values.isin(categories[col]))  # unseen value -> missing, explicitly
        X[col] = pd.Categorical(values, categories=categories[col])
    return X[FEATURE_COLUMNS]


def learn_categories(train: pd.DataFrame) -> dict:
    return {col: sorted(train[col].unique()) for col in CATEGORICAL}
