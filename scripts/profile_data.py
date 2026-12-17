r"""Stage 2a: print what is really in the raw CSV. Does not change anything.

Run from the project folder:
    .\.venv\Scripts\python.exe scripts\profile_data.py
"""
from pathlib import Path

import pandas as pd

CSV_PATH = Path(__file__).resolve().parent.parent / "data" / "crop_production.csv"

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 50)

df = pd.read_csv(CSV_PATH)

print("ROWS, COLUMNS:", df.shape)
print("\nCOLUMN NAMES (repr shows hidden spaces):")
print([c for c in df.columns])
print("\nDTYPES:")
print(df.dtypes)
print("\nMISSING VALUES PER COLUMN:")
print(df.isna().sum())
print("\n5 SAMPLE ROWS:")
print(df.sample(5, random_state=0))

num = df.select_dtypes("number")
print("\nNUMERIC SUMMARY:")
print(num.describe().T)

print("\nUNIQUE COUNTS:")
for c in df.select_dtypes(exclude="number").columns:
    print(f"  {c}: {df[c].nunique()} unique")

print("\nSEASON VALUES (repr shows trailing spaces):")
print([s for s in df.iloc[:, df.columns.str.contains("season", case=False)].iloc[:, 0].unique()])

for c in df.columns:
    if "year" in c.lower():
        print(f"\n{c} range: {df[c].min()} to {df[c].max()}")
        print(df[c].value_counts().sort_index().to_string())

area_col = next((c for c in df.columns if "area" in c.lower()), None)
prod_col = next((c for c in df.columns if "prod" in c.lower()), None)
print(f"\nArea column: {area_col!r}   Production column: {prod_col!r}")
print("Rows with area == 0:", int((df[area_col] == 0).sum()))
print("Rows with area < 0:", int((df[area_col] < 0).sum()))
print("Rows with production == 0:", int((df[prod_col] == 0).sum()))
print("Rows with production < 0:", int((df[prod_col] < 0).sum()))
print("Exact duplicate rows:", int(df.duplicated().sum()))
