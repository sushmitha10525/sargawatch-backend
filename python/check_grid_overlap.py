import pandas as pd
import numpy as np
import os

print("==============================================")
print("SARGAWATCH - CHECK GRID OVERLAP")
print("==============================================")

FILES = {
    "chlorophyll": "processed_data/sargawatch_grid_chlorophyll.csv",
    "turbidity": "processed_data/sargawatch_grid_turbidity.csv",
    "sst": "processed_data/sargawatch_grid_sst.csv",
    "currents": "processed_data/sargawatch_grid_currents.csv"
}

data = {}

for name, file_path in FILES.items():

    print(f"\nLoading {name}...")

    if not os.path.exists(file_path):
        raise FileNotFoundError(file_path)

    df = pd.read_csv(file_path)

    data[name] = df

    print(f"Rows: {len(df):,}")

    if name == "chlorophyll":
        column = "chlorophyll"
    elif name == "turbidity":
        column = "Kd_490"
    elif name == "sst":
        column = "sst"
    else:
        column = "current_speed"

    valid = df[column].notna()

    print(
        f"Valid {column}: "
        f"{valid.sum():,}"
    )

# ==========================================================
# MERGE
# ==========================================================

print("\n==============================================")
print("CHECKING ALL FEATURE OVERLAP")
print("==============================================")

chl = data["chlorophyll"][
    ["latitude", "longitude", "chlorophyll"]
].copy()

turb = data["turbidity"][
    ["latitude", "longitude", "Kd_490"]
].copy()

sst = data["sst"][
    ["latitude", "longitude", "sst"]
].copy()

current = data["currents"][
    ["latitude", "longitude", "current_speed"]
].copy()

merged = chl.merge(
    turb,
    on=["latitude", "longitude"],
    how="inner"
)

print(
    f"\nChlorophyll + Turbidity: "
    f"{len(merged):,}"
)

merged = merged.merge(
    sst,
    on=["latitude", "longitude"],
    how="inner"
)

print(
    f"Chlorophyll + Turbidity + SST: "
    f"{len(merged):,}"
)

merged = merged.merge(
    current,
    on=["latitude", "longitude"],
    how="inner"
)

print(
    f"ALL FOUR FEATURES: "
    f"{len(merged):,}"
)

# ==========================================================
# MISSING VALUES
# ==========================================================

print("\n==============================================")
print("FINAL OVERLAP")
print("==============================================")

if len(merged) > 0:

    print("✅ Common feature points exist")

    print(
        f"Final usable rows: "
        f"{len(merged):,}"
    )

    print("\nColumns:")

    for column in merged.columns:
        print(f"- {column}")

    print("\nFirst 5 rows:")
    print(merged.head())

else:

    print("❌ No complete common points found")

print("\n==============================================")
print("OVERLAP CHECK COMPLETE")
print("==============================================")