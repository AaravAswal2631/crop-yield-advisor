r"""Stage 2c: clean the raw CSV, print what was removed, save data/clean.csv.

Run from the project folder (note the -m, it lets Python find the app/ folder):
    .\.venv\Scripts\python.exe -m scripts.clean_data
"""
from pathlib import Path

import pandas as pd

from app.cleaning import clean

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "crop_production.csv"
OUT = ROOT / "data" / "clean.csv"

pd.set_option("display.width", 220)
pd.set_option("display.max_colwidth", 120)
pd.set_option("display.max_columns", 20)

raw = pd.read_csv(RAW)
df, report = clean(raw)

print("CLEANING REPORT")
print(report.to_string(index=False))
print(f"\nKept {len(df):,} of {len(raw):,} rows ({len(df) / len(raw):.1%}).")

print("\nCLEAN COLUMNS:", list(df.columns))
print("\nYIELD (tonnes/ha) after cleaning:")
print(df["yield"].describe(percentiles=[0.01, 0.5, 0.99]))

print("\nMEDIAN YIELD, MAIN CROPS (sanity check on units):")
for c in ["Rice", "Wheat", "Maize", "Sugarcane", "Potato", "Cotton(lint)"]:
    print(f"  {c:14s} {df.loc[df['crop'] == c, 'yield'].median():6.2f}")

print("\nROWS PER YEAR:")
print(df["year"].value_counts().sort_index().to_string())

print("\nDISTINCT: states", df["state"].nunique(), "| districts", df.groupby(["state", "district"]).ngroups,
      "| crops", df["crop"].nunique())

df.to_csv(OUT, index=False)
print(f"\nSaved {OUT}")
