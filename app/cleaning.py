"""Data cleaning for the crop production CSV.

Used by the training script, the API and the tests, so it lives in app/.
"""
import pandas as pd

# Raw CSV column name -> the name used everywhere else in this project.
COLUMN_MAP = {
    "State_Name": "state",
    "District_Name": "district",
    "Crop_Year": "year",
    "Season": "season",
    "Crop": "crop",
    "Area": "area",
    "Production": "production",
}

# Crops whose Production is not in tonnes (found by looking at the data:
# coconut "yield" is ~4000 per hectare, so it is counted in nuts).
NON_TONNE_CROPS = {"Coconut"}

# A row is an outlier if its yield is more than HIGH_FACTOR times, or less than
# 1/LOW_FACTOR of, the median yield of its crop. The errors we saw (e.g. area
# typed as 3 instead of 3000) are all enormous, so these limits are generous.
HIGH_FACTOR = 10
LOW_FACTOR = 100

# Second, tighter check against the row's OWN history: for a state+district+crop+season
# with at least GROUP_MIN_ROWS years, drop a year whose yield is more than GROUP_FACTOR
# times above or below that group's median. (Found when the web page charted Pune
# sugarcane: 1997 had a yield of 0.96 t/ha while every other year was ~90-100.)
GROUP_FACTOR = 5
GROUP_MIN_ROWS = 5


def clean(raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (clean_df, report). The report lists every removal step and why."""
    df = raw.rename(columns=COLUMN_MAP).copy()
    steps = [("start", len(df), 0, "rows in raw file")]

    def record(name: str, before: int, reason: str) -> None:
        steps.append((name, len(df), before - len(df), reason))

    # 1. Text columns have stray spaces ("Kharif     ", "Coconut "). Not a removal.
    for col in ["state", "district", "season", "crop"]:
        df[col] = df[col].astype(str).str.strip()

    n = len(df)
    df = df.dropna(subset=["production"])
    record("missing production", n, "Production is blank, so yield cannot be computed")

    n = len(df)
    df = df[df["production"] > 0]
    record("zero production", n,
           "Production == 0; many crops (e.g. Apple, Ber) are 0 in 100% of rows, "
           "so 0 means 'not recorded', not 'harvest failed'")

    n = len(df)
    df = df[df["area"] > 0]
    record("non-positive area", n, "Area <= 0 would make yield infinite or negative")

    n = len(df)
    df = df[~df["crop"].isin(NON_TONNE_CROPS)]
    record("non-tonne crops", n, f"{sorted(NON_TONNE_CROPS)} not measured in tonnes")

    n = len(df)
    df = df.drop_duplicates(subset=["state", "district", "crop", "season", "year"])
    record("duplicate keys", n, "same state/district/crop/season/year twice")

    df["yield"] = df["production"] / df["area"]  # tonnes per hectare (assumed units)

    n = len(df)
    median = df.groupby("crop")["yield"].transform("median")
    too_high = df["yield"] > median * HIGH_FACTOR
    too_low = df["yield"] < median / LOW_FACTOR
    df = df[~(too_high | too_low)]
    record("yield outliers", n,
           f"yield > {HIGH_FACTOR}x or < 1/{LOW_FACTOR} of the crop's median "
           f"({int(too_high.sum())} too high, {int(too_low.sum())} too low); "
           "likely typos in Area or Production")

    n = len(df)
    grp = df.groupby(["state", "district", "crop", "season"])["yield"]
    gmed, gsize = grp.transform("median"), grp.transform("size")
    off = (gsize >= GROUP_MIN_ROWS) & ((df["yield"] > gmed * GROUP_FACTOR) | (df["yield"] < gmed / GROUP_FACTOR))
    df = df[~off]
    record("outliers vs own history", n,
           f"yield more than {GROUP_FACTOR}x above/below the median of its own "
           f"district+crop+season (groups with >= {GROUP_MIN_ROWS} years); likely typos")

    df = df.sort_values(["state", "district", "crop", "season", "year"]).reset_index(drop=True)
    report = pd.DataFrame(steps, columns=["step", "rows_left", "rows_removed", "reason"])
    return df, report
