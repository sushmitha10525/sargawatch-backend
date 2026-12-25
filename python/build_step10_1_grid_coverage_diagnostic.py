"""
======================================================================
SARGAWATCH STEP 10.1
GRID SPATIAL COVERAGE DIAGNOSTIC
======================================================================

PURPOSE
-------
Determine exactly where spatial coverage is being lost between the
raw environmental data and the gridded datasets.

SCIENTIFIC SAFETY
-----------------
READ-ONLY
NO LABEL CREATION
NO INTERPOLATION
NO IMPUTATION
NO SYNTHETIC VALUES
NO DATA MODIFICATION
======================================================================
"""

import os
import numpy as np
import pandas as pd


print("=" * 70)
print("SARGAWATCH STEP 10.1")
print("GRID SPATIAL COVERAGE DIAGNOSTIC")
print("=" * 70)


# ==========================================================
# PATHS
# ==========================================================

BASE_DIR = os.path.dirname(
    os.path.abspath(__file__)
)

PROCESSED_DIR = os.path.join(
    BASE_DIR,
    "processed_data"
)


FILES = {
    "raw_chlorophyll":
        "chlorophyll_clean.csv",

    "grid_chlorophyll":
        "sargawatch_grid_chlorophyll.csv",

    "grid_sst":
        "sargawatch_grid_sst.csv",

    "grid_currents":
        "sargawatch_grid_currents.csv",

    "grid_turbidity":
        "sargawatch_grid_turbidity.csv",

    "combined_features":
        "sargawatch_features_combined.csv"
}


# ==========================================================
# FIND COORDINATES
# ==========================================================

def find_coordinate_columns(df):

    lat_candidates = [
        "latitude",
        "lat",
        "Latitude",
        "LATITUDE"
    ]

    lon_candidates = [
        "longitude",
        "lon",
        "Longitude",
        "LONGITUDE"
    ]

    lat_col = None
    lon_col = None

    for col in lat_candidates:
        if col in df.columns:
            lat_col = col
            break

    for col in lon_candidates:
        if col in df.columns:
            lon_col = col
            break

    return lat_col, lon_col


# ==========================================================
# AUDIT
# ==========================================================

results = []


for name, filename in FILES.items():

    print()
    print("=" * 70)
    print(name.upper())
    print("=" * 70)

    filepath = os.path.join(
        PROCESSED_DIR,
        filename
    )

    print()
    print("File:")
    print(filepath)

    if not os.path.isfile(filepath):

        print("❌ FILE NOT FOUND")

        continue

    df = pd.read_csv(filepath)

    print()
    print("Rows:", f"{len(df):,}")

    lat_col, lon_col = find_coordinate_columns(df)

    if lat_col is None or lon_col is None:

        print("❌ Coordinate columns not found")

        print(
            "Available columns:",
            list(df.columns)
        )

        continue

    lat = pd.to_numeric(
        df[lat_col],
        errors="coerce"
    )

    lon = pd.to_numeric(
        df[lon_col],
        errors="coerce"
    )

    valid = (
        lat.notna()
        &
        lon.notna()
    )

    lat = lat[valid]
    lon = lon[valid]

    print()
    print("Coordinate columns:")
    print("Latitude :", lat_col)
    print("Longitude:", lon_col)

    print()
    print("Coverage:")
    print(
        f"Latitude : {lat.min():.6f} "
        f"to {lat.max():.6f}"
    )

    print(
        f"Longitude: {lon.min():.6f} "
        f"to {lon.max():.6f}"
    )

    # ------------------------------------------------------
    # LONGITUDE BINS
    # ------------------------------------------------------

    bins = [
        40,
        45,
        50,
        55,
        60,
        65,
        70,
        75,
        80,
        85,
        90,
        95,
        100,
        105,
        110,
        115,
        120,
        125
    ]

    counts = []

    for lower, upper in zip(
        bins[:-1],
        bins[1:]
    ):

        count = int(
            (
                (lon >= lower)
                &
                (lon < upper)
            ).sum()
        )

        counts.append(
            {
                "dataset": name,
                "longitude_range":
                    f"{lower}-{upper}",
                "count": count
            }
        )

    results.extend(counts)

    print()
    print("LONGITUDE DISTRIBUTION")
    print()

    for item in counts:

        print(
            f"{item['longitude_range']:>10} : "
            f"{item['count']:,}"
        )


# ==========================================================
# SAVE
# ==========================================================

output_file = os.path.join(
    PROCESSED_DIR,
    "step10_1_grid_coverage_diagnostic.csv"
)

pd.DataFrame(results).to_csv(
    output_file,
    index=False
)


# ==========================================================
# COMPLETE
# ==========================================================

print()
print("=" * 70)
print("STEP 10.1 COMPLETE")
print("=" * 70)

print()
print("Saved:")
print(output_file)

print()
print(
    "SARGAWATCH_RESULT="
    "GRID_COVERAGE_DIAGNOSTIC_COMPLETE"
)

print("=" * 70)