r"""Stage 2b: look at yield (Production / Area) before cleaning. Changes nothing.

Run from the project folder:
    .\.venv\Scripts\python.exe scripts\profile_yield.py
"""
from pathlib import Path

import pandas as pd

CSV_PATH = Path(__file__).resolve().parent.parent / "data" / "crop_production.csv"
pd.set_option("display.width", 200)
pd.set_option("display.max_rows", 200)

df = pd.read_csv(CSV_PATH)
df["Season"] = df["Season"].str.strip()
df["Yield"] = df["Production"] / df["Area"]

print("YIELD SUMMARY (rows with Production present):")
print(df["Yield"].describe(percentiles=[0.01, 0.05, 0.5, 0.95, 0.99, 0.999]))

print("\nMEDIAN YIELD PER CROP (top 15 and bottom 10):")
med = df.groupby("Crop")["Yield"].median().sort_values()
print(med.tail(15))
print(med.head(10))

print("\nRows with missing Production, by year (is it concentrated?):")
print(df[df["Production"].isna()].groupby("Crop_Year").size().to_string())

print("\nRows with Production == 0, top crops:")
print(df[df["Production"] == 0]["Crop"].value_counts().head(8))

key = ["State_Name", "District_Name", "Crop", "Season", "Crop_Year"]
print("\nDuplicate rows on the key", key, ":", int(df.duplicated(key).sum()))
print(df[df.duplicated(key, keep=False)].sort_values(key).head(8))

print("\nStates with fewer than 3 years of data:")
yrs = df.groupby("State_Name")["Crop_Year"].nunique()
print(yrs[yrs < 3])

print("\n(district, crop) groups and how many have >= 5 distinct years:")
g = df.groupby(["State_Name", "District_Name", "Crop"])["Crop_Year"].nunique()
print("total groups:", len(g), "| with >=5 years:", int((g >= 5).sum()))

print("\nDistrict names that appear in more than one state:")
ds = df.groupby("District_Name")["State_Name"].nunique()
print(ds[ds > 1])

print("\nCoconut rows (units differ?):")
print(df[df["Crop"] == "Coconut "][["Area", "Production", "Yield"]].describe().T)
print("Crop names with odd whitespace:", [c for c in df["Crop"].unique() if c != c.strip()])
