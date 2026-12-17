"""Tests for app/cleaning.py. Uses a hand-made raw table with one known problem per row."""
import pandas as pd

from app.cleaning import clean

RAW_COLUMNS = ["State_Name", "District_Name", "Crop_Year", "Season", "Crop", "Area", "Production"]


def raw_table() -> pd.DataFrame:
    s, d, season = "S", "D", "Kharif     "  # note the trailing spaces, as in the real file
    rows = [(s, d, y, season, "Rice", 100.0, 200.0) for y in range(2000, 2006)]  # 6 good rows, yield 2.0
    rows += [
        (s, d, 2006, season, "Rice", 100.0, 1200.0),     # yield 12: passes the crop rule, fails own-history rule
        (s, d, 2007, season, "Rice", 1.0, 100000.0),     # yield 100000: typo, fails the crop rule
        (s, d, 2008, season, "Rice", 100.0, None),       # missing production
        (s, d, 2009, season, "Rice", 100.0, 0.0),        # zero production
        (s, d, 2010, season, "Rice", 0.0, 10.0),         # zero area
        (s, d, 2000, season, "Rice", 100.0, 200.0),      # exact duplicate key of the first good row
        (s, d, 2000, season, "Coconut ", 100.0, 5000.0), # coconut (counted in nuts) with a trailing space
    ]
    return pd.DataFrame(rows, columns=RAW_COLUMNS)


def removed(report: pd.DataFrame, step: str) -> int:
    return int(report.loc[report["step"] == step, "rows_removed"].iloc[0])


def test_keeps_only_the_good_rows():
    df, _ = clean(raw_table())
    assert len(df) == 6
    assert sorted(df["year"]) == list(range(2000, 2006))


def test_each_problem_is_removed_by_the_expected_step():
    _, report = clean(raw_table())
    assert removed(report, "missing production") == 1
    assert removed(report, "zero production") == 1
    assert removed(report, "non-positive area") == 1
    assert removed(report, "non-tonne crops") == 1
    assert removed(report, "duplicate keys") == 1
    assert removed(report, "yield outliers") == 1
    assert removed(report, "outliers vs own history") == 1


def test_report_adds_up():
    raw = raw_table()
    df, report = clean(raw)
    assert report["rows_removed"].sum() == len(raw) - len(df)
    assert report["rows_left"].iloc[-1] == len(df)


def test_columns_renamed_text_stripped_and_yield_computed():
    df, _ = clean(raw_table())
    assert {"state", "district", "year", "season", "crop", "area", "production", "yield"} <= set(df.columns)
    assert set(df["season"]) == {"Kharif"}  # trailing spaces gone
    assert (df["yield"] == df["production"] / df["area"]).all()
    assert (df["yield"] > 0).all()


def test_does_not_modify_the_input():
    raw = raw_table()
    before = raw.copy()
    clean(raw)
    pd.testing.assert_frame_equal(raw, before)
