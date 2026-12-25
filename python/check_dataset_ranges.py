import pandas as pd
import os

files = [
    "processed_data/chlorophyll_clean.csv",
    "processed_data/sargawatch_grid_chlorophyll.csv",
    "processed_data/sargawatch_grid_sst.csv",
    "processed_data/sargawatch_grid_currents.csv",
    "processed_data/sargawatch_grid_turbidity.csv",
]

print("=" * 70)
print("SARGAWATCH - DATASET SPATIAL COVERAGE CHECK")
print("=" * 70)

for file in files:

    if not os.path.exists(file):
        print()
        print("MISSING:", file)
        continue

    df = pd.read_csv(file)

    print()
    print("=" * 70)
    print("FILE:", file)
    print("=" * 70)

    print("ROWS:", len(df))
    print("COLUMNS:", list(df.columns))

    if "latitude" in df.columns:
        print(
            "LATITUDE:",
            df["latitude"].min(),
            "to",
            df["latitude"].max()
        )

    if "longitude" in df.columns:
        print(
            "LONGITUDE:",
            df["longitude"].min(),
            "to",
            df["longitude"].max()
        )

print()
print("=" * 70)
print("CHECK COMPLETE")
print("=" * 70)