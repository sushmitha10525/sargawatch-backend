import os
import pandas as pd
import numpy as np

print("==============================================")
print("SARGAWATCH - CHECK ML DATASET")
print("==============================================")

# ==========================================================
# FILE
# ==========================================================

INPUT_FILE = (
    "processed_data/"
    "sargawatch_features_combined.csv"
)

# ==========================================================
# CHECK FILE
# ==========================================================

print("\nChecking input file...")

if not os.path.exists(INPUT_FILE):
    print("\n❌ ERROR: ML dataset not found")
    print(INPUT_FILE)
    raise SystemExit(1)

print(f"✅ {INPUT_FILE}")

# ==========================================================
# LOAD DATASET
# ==========================================================

print("\n==============================================")
print("LOADING ML DATASET")
print("==============================================")

df = pd.read_csv(INPUT_FILE)

print(f"Rows    : {len(df):,}")
print(f"Columns : {len(df.columns)}")

print("\nColumns:")
for column in df.columns:
    print(f"- {column}")

# ==========================================================
# CHECK REQUIRED FEATURES
# ==========================================================

required_features = [
    "latitude",
    "longitude",
    "chlorophyll",
    "chlorophyll_normalized",
    "Kd_490",
    "sst",
    "current_speed"
]

print("\n==============================================")
print("CHECKING REQUIRED FEATURES")
print("==============================================")

missing_columns = []

for column in required_features:

    if column in df.columns:
        print(f"✅ {column}")
    else:
        print(f"❌ {column} MISSING")
        missing_columns.append(column)

if missing_columns:
    print("\n❌ Required columns are missing:")
    print(missing_columns)
    raise SystemExit(1)

# ==========================================================
# DATA TYPES
# ==========================================================

print("\n==============================================")
print("DATA TYPES")
print("==============================================")

print(df.dtypes)

# ==========================================================
# MISSING VALUES
# ==========================================================

print("\n==============================================")
print("MISSING VALUE CHECK")
print("==============================================")

missing = df[required_features].isna().sum()

for column, count in missing.items():

    if count == 0:
        print(f"✅ {column}: 0 missing")
    else:
        print(f"⚠️ {column}: {count:,} missing")

total_missing = missing.sum()

print(f"\nTotal missing feature values: {total_missing:,}")

# ==========================================================
# DUPLICATE CHECK
# ==========================================================

print("\n==============================================")
print("DUPLICATE CHECK")
print("==============================================")

duplicates = df.duplicated().sum()

print(f"Duplicate rows: {duplicates:,}")

if duplicates == 0:
    print("✅ No duplicate rows")
else:
    print("⚠️ Duplicate rows found")

# ==========================================================
# COORDINATE RANGE
# ==========================================================

print("\n==============================================")
print("SPATIAL COVERAGE")
print("==============================================")

print(
    f"Latitude : "
    f"{df['latitude'].min():.6f} "
    f"to "
    f"{df['latitude'].max():.6f}"
)

print(
    f"Longitude: "
    f"{df['longitude'].min():.6f} "
    f"to "
    f"{df['longitude'].max():.6f}"
)

# ==========================================================
# FEATURE STATISTICS
# ==========================================================

print("\n==============================================")
print("FEATURE STATISTICS")
print("==============================================")

numeric_features = [
    "chlorophyll",
    "chlorophyll_normalized",
    "Kd_490",
    "sst",
    "current_speed"
]

print(
    df[numeric_features]
    .describe()
    .round(6)
)

# ==========================================================
# CHECK INVALID VALUES
# ==========================================================

print("\n==============================================")
print("INVALID VALUE CHECK")
print("==============================================")

for column in numeric_features:

    values = df[column].to_numpy()

    nan_count = np.isnan(values).sum()
    inf_count = np.isinf(values).sum()

    print(
        f"{column}: "
        f"NaN={nan_count:,}, "
        f"Inf={inf_count:,}"
    )

# ==========================================================
# CHLOROPHYLL CHECK
# ==========================================================

print("\n==============================================")
print("CHLOROPHYLL ANALYSIS")
print("==============================================")

print(
    f"Minimum chlorophyll : "
    f"{df['chlorophyll'].min():.6f}"
)

print(
    f"Maximum chlorophyll : "
    f"{df['chlorophyll'].max():.6f}"
)

print(
    f"Mean chlorophyll    : "
    f"{df['chlorophyll'].mean():.6f}"
)

print(
    f"Median chlorophyll  : "
    f"{df['chlorophyll'].median():.6f}"
)

# ==========================================================
# TURBIDITY CHECK
# ==========================================================

print("\n==============================================")
print("TURBIDITY ANALYSIS")
print("==============================================")

print(
    f"Minimum Kd_490 : "
    f"{df['Kd_490'].min():.6f}"
)

print(
    f"Maximum Kd_490 : "
    f"{df['Kd_490'].max():.6f}"
)

print(
    f"Mean Kd_490    : "
    f"{df['Kd_490'].mean():.6f}"
)

# ==========================================================
# SST CHECK
# ==========================================================

print("\n==============================================")
print("SST ANALYSIS")
print("==============================================")

print(
    f"Minimum SST : "
    f"{df['sst'].min():.6f}"
)

print(
    f"Maximum SST : "
    f"{df['sst'].max():.6f}"
)

print(
    f"Mean SST    : "
    f"{df['sst'].mean():.6f}"
)

# ==========================================================
# CURRENT CHECK
# ==========================================================

print("\n==============================================")
print("OCEAN CURRENT ANALYSIS")
print("==============================================")

print(
    f"Minimum current speed : "
    f"{df['current_speed'].min():.6f}"
)

print(
    f"Maximum current speed : "
    f"{df['current_speed'].max():.6f}"
)

print(
    f"Mean current speed    : "
    f"{df['current_speed'].mean():.6f}"
)

# ==========================================================
# FIRST ROWS
# ==========================================================

print("\n==============================================")
print("FIRST 10 ROWS")
print("==============================================")

print(
    df.head(10).to_string(index=False)
)

# ==========================================================
# FINAL RESULT
# ==========================================================

print("\n==============================================")
print("ML DATASET CHECK COMPLETE")
print("==============================================")

if total_missing == 0 and duplicates == 0:

    print("✅ Dataset structure is valid")
    print("✅ No missing feature values")
    print("✅ No duplicate rows")

else:

    print("⚠️ Dataset needs further cleaning")

print("\nCurrent dataset size:")
print(f"Rows    : {len(df):,}")
print(f"Columns : {len(df.columns)}")

print("\nNext step:")
print("Create and validate the Sargassum bloom target label.")

print("\nSARGAWATCH_RESULT=ML_DATASET_CHECK_COMPLETE")