import os
import pandas as pd

print("==============================================")
print("SARGAWATCH - CHECK INTERPOLATED FEATURE OVERLAP")
print("==============================================")

BASE = "processed_data"

FILES = {
    "chlorophyll": os.path.join(
        BASE,
        "sargawatch_grid_chlorophyll.csv"
    ),
    "turbidity": os.path.join(
        BASE,
        "sargawatch_grid_turbidity.csv"
    ),
    "sst": os.path.join(
        BASE,
        "sargawatch_grid_sst.csv"
    ),
    "currents": os.path.join(
        BASE,
        "sargawatch_grid_currents.csv"
    )
}

# ==========================================================
# LOAD FILES
# ==========================================================

print("\nLoading feature grids...")

data = {}

for name, path in FILES.items():

    if not os.path.exists(path):

        print(f"❌ Missing: {path}")
        raise SystemExit(1)

    df = pd.read_csv(path)

    data[name] = df

    print(
        f"✅ {name}: "
        f"{len(df):,} rows"
    )

# ==========================================================
# VALID FEATURE COUNTS
# ==========================================================

print("\n==============================================")
print("VALID FEATURE COUNTS")
print("==============================================")

chl = data["chlorophyll"]
turb = data["turbidity"]
sst = data["sst"]
curr = data["currents"]

print(
    "chlorophyll:",
    chl["chlorophyll"].notna().sum()
)

print(
    "Kd_490:",
    turb["Kd_490"].notna().sum()
)

print(
    "sst:",
    sst["sst"].notna().sum()
)

print(
    "current_speed:",
    curr["current_speed"].notna().sum()
)

# ==========================================================
# MERGE ALL DATASETS
# ==========================================================

print("\n==============================================")
print("MERGING FEATURE GRIDS")
print("==============================================")

merged = chl[
    [
        "latitude",
        "longitude",
        "chlorophyll",
        "chlorophyll_normalized"
    ]
].merge(
    turb[
        [
            "latitude",
            "longitude",
            "Kd_490"
        ]
    ],
    on=[
        "latitude",
        "longitude"
    ],
    how="inner"
).merge(
    sst[
        [
            "latitude",
            "longitude",
            "sst"
        ]
    ],
    on=[
        "latitude",
        "longitude"
    ],
    how="inner"
).merge(
    curr[
        [
            "latitude",
            "longitude",
            "current_speed"
        ]
    ],
    on=[
        "latitude",
        "longitude"
    ],
    how="inner"
)

print(
    f"Merged grid rows: "
    f"{len(merged):,}"
)

# ==========================================================
# CHECK COMPLETE ROWS
# ==========================================================

print("\n==============================================")
print("CHECKING COMPLETE ML ROWS")
print("==============================================")

feature_columns = [
    "chlorophyll",
    "chlorophyll_normalized",
    "Kd_490",
    "sst",
    "current_speed"
]

complete = merged.dropna(
    subset=feature_columns
).copy()

print(
    f"Complete ML rows: "
    f"{len(complete):,}"
)

print(
    f"Incomplete rows: "
    f"{len(merged) - len(complete):,}"
)

# ==========================================================
# FINAL RESULT
# ==========================================================

if len(complete) > 0:

    print("\n==============================================")
    print("✅ COMPLETE ML OVERLAP FOUND")
    print("==============================================")

    print(
        f"Rows available: "
        f"{len(complete):,}"
    )

    print("\nLatitude range:")

    print(
        complete["latitude"].min(),
        "to",
        complete["latitude"].max()
    )

    print("\nLongitude range:")

    print(
        complete["longitude"].min(),
        "to",
        complete["longitude"].max()
    )

    print("\nFirst 10 complete rows:")

    print(
        complete.head(10)
    )

else:

    print("\n==============================================")
    print("❌ NO COMPLETE ML ROWS")
    print("==============================================")

# ==========================================================
# SAVE CHECK RESULT
# ==========================================================

output = os.path.join(
    BASE,
    "interpolated_overlap_check.csv"
)

merged.to_csv(
    output,
    index=False
)

print("\nSaved overlap check:")

print(
    os.path.abspath(output)
)

print("\n==============================================")
print("OVERLAP CHECK COMPLETE")
print("==============================================")