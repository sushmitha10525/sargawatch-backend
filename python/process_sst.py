
# ==========================================================
# SARGAWATCH SST PROCESSING
# ==========================================================
#
# Purpose:
#   Process REAL NOAA OISST v2.1 CSV data downloaded by
#   download_sst_latest.py.
#
# SCIENTIFIC SAFETY
# -----------------
#   REAL NOAA SST VALUES ONLY
#   NO SYNTHETIC VALUES
#   NO IMPUTATION
#   NO INTERPOLATION
#   NO SPATIAL AVERAGING
#   NO TEMPORAL INTERPOLATION
#   NO RESAMPLING
#
# IMPORTANT:
#   This script processes ONLY:
#
#       sst_YYYY-MM-DD.csv
#
#   It does NOT use:
#
#       sst_clean.csv
#
#   The original downloaded NOAA coordinates are preserved.
#
# ==========================================================

import sys
import os
import glob
import re
import numpy as np
import pandas as pd
import xarray as xr
import matplotlib.pyplot as plt


# ==========================================================
# UTF-8 SUPPORT;
# ==========================================================

try:
    sys.stdout.reconfigure(
        encoding="utf-8"
    )
    sys.stderr.reconfigure(
        encoding="utf-8"
    )
except Exception:
    pass


# ==========================================================
# HEADER
# ==========================================================

print("=" * 70)
print("SARGAWATCH SST PROCESSING")
print("=" * 70)

print()
print("SCIENTIFIC SAFETY MODE")
print()
print("Real NOAA SST values only")
print("No synthetic values")
print("No imputation")
print("No interpolation")
print("No spatial averaging")
print("No temporal interpolation")
print("No resampling")
print()


# ==========================================================
# CONFIGURATION
# ==========================================================

INPUT_FOLDER = os.path.join(
    "datasets",
    "sst"
)

OUTPUT_FOLDER = "processed_data"

# Optional Step 42 staging mode.
# Normal execution keeps the original behavior.
CLI_INPUT_FILE = None
CLI_OUTPUT_FOLDER = None

if "--input" in sys.argv:
    input_index = sys.argv.index("--input")

    if input_index + 1 >= len(sys.argv):
        print("ERROR: --input requires a CSV file path.")
        print("SARGAWATCH_RESULT=FAILED")
        sys.exit(1)

    CLI_INPUT_FILE = sys.argv[input_index + 1]

if "--output" in sys.argv:
    output_index = sys.argv.index("--output")

    if output_index + 1 >= len(sys.argv):
        print("ERROR: --output requires an output folder.")
        print("SARGAWATCH_RESULT=FAILED")
        sys.exit(1)

    CLI_OUTPUT_FOLDER = sys.argv[output_index + 1]

if CLI_INPUT_FILE is not None:
    INPUT_FOLDER = os.path.dirname(
        os.path.abspath(CLI_INPUT_FILE)
    )

if CLI_OUTPUT_FOLDER is not None:
    OUTPUT_FOLDER = CLI_OUTPUT_FOLDER


OUTPUT_NC = os.path.join(
    OUTPUT_FOLDER,
    "indian_ocean_sst_processed.nc"
)


OUTPUT_CSV = os.path.join(
    OUTPUT_FOLDER,
    "sargawatch_grid_sst.csv"
)


OUTPUT_PNG = os.path.join(
    OUTPUT_FOLDER,
    "indian_ocean_sst_map.png"
)


# ==========================================================
# SARGAWATCH TARGET REGION
# ==========================================================

LAT_MIN = -30.0
LAT_MAX = 30.0

LON_MIN = 40.0
LON_MAX = 120.0


# ==========================================================
# CREATE OUTPUT DIRECTORY
# ==========================================================

os.makedirs(
    OUTPUT_FOLDER,
    exist_ok=True
)


# ==========================================================
# STEP 1
# FIND ONLY NEW NOAA DOWNLOADER FILES
# ==========================================================

print("\n1. SEARCHING NOAA SST DATA")
print("-" * 70)


all_csv_files = glob.glob(
    os.path.join(
        INPUT_FOLDER,
        "*.csv"
    )
)


# ----------------------------------------------------------
# Only accept filenames like:
#
#   sst_2026-09-04.csv
#   sst_2026-08-08.csv
#
# Do NOT accept:
#
#   sst_clean.csv
# ----------------------------------------------------------

date_pattern = re.compile(
    r"^sst_\d{4}-\d{2}-\d{2}\.csv$"
)


downloaded_files = []


for file_path in all_csv_files:

    filename = os.path.basename(
        file_path
    )

    if date_pattern.match(
        filename
    ):

        downloaded_files.append(
            file_path
        )


if not downloaded_files:

    print(
        "ERROR: No NOAA dated SST CSV found."
    )

    print()
    print(
        "Expected filename:"
    )

    print(
        "sst_YYYY-MM-DD.csv"
    )

    print()
    print(
        "Files currently present:"
    )

    for file_path in sorted(
        all_csv_files
    ):

        print(
            " ",
            os.path.basename(
                file_path
            )
        )

    print()
    print(
        "SARGAWATCH_RESULT=FAILED"
    )

    sys.exit(1)


downloaded_files = sorted(
    downloaded_files
)


print(
    "NOAA dated SST files found:",
    len(downloaded_files)
)


for file_path in downloaded_files:

    print(
        " ",
        os.path.basename(
            file_path
        )
    )


# ----------------------------------------------------------
# Select latest dated NOAA download.
# ----------------------------------------------------------

if CLI_INPUT_FILE is not None:
    sst_file = os.path.abspath(
        CLI_INPUT_FILE
    )

    if not os.path.isfile(sst_file):
        print(
            "ERROR: Explicit SST input file does not exist:"
        )

        print(
            sst_file
        )

        print(
            "\nSARGAWATCH_RESULT=FAILED"
        )

        sys.exit(1)

    filename = os.path.basename(
        sst_file
    )

    if not date_pattern.match(
        filename
    ):
        print(
            "ERROR: Explicit SST input must match sst_YYYY-MM-DD.csv:"
        )

        print(
            filename
        )

        print(
            "\nSARGAWATCH_RESULT=FAILED"
        )

        sys.exit(1)

    print()
    print(
        "Step 42 explicit SST input selected:"
    )

    print(
        os.path.abspath(
            sst_file
        )

    )
else:
    sst_file = downloaded_files[-1]


print()
print(
    "Selected NOAA SST file:"
)


print(
    os.path.abspath(
        sst_file
    )
)


# ==========================================================
# STEP 2
# READ NOAA CSV
# ==========================================================

print("\n2. READING NOAA SST CSV")
print("-" * 70)


try:

    df = pd.read_csv(
        sst_file
    )

except Exception as error:

    print(
        "ERROR: Could not read NOAA SST CSV."
    )

    print(
        error
    )

    print(
        "\nSARGAWATCH_RESULT=FAILED"
    )

    sys.exit(1)


print(
    "Rows:",
    f"{len(df):,}"
)


print(
    "Columns:",
    list(df.columns)
)


if len(df) == 0:

    print(
        "ERROR: NOAA SST CSV is empty."
    )

    print(
        "\nSARGAWATCH_RESULT=FAILED"
    )

    sys.exit(1)


# ==========================================================
# STEP 3
# VALIDATE NOAA CSV STRUCTURE
# ==========================================================

print("\n3. VALIDATING NOAA CSV STRUCTURE")
print("-" * 70)


required_columns = [
    "time",
    "zlev",
    "latitude",
    "longitude",
    "sst"
]


missing_columns = [
    column
    for column in required_columns
    if column not in df.columns
]


if missing_columns:

    print(
        "ERROR: This is not the expected NOAA "
        "downloaded SST structure."
    )

    print()

    print(
        "Missing columns:"
    )

    for column in missing_columns:

        print(
            " ",
            column
        )

    print()

    print(
        "Available columns:"
    )

    for column in df.columns:

        print(
            " ",
            column
        )

    print()

    print(
        "The file was NOT modified."
    )

    print(
        "\nSARGAWATCH_RESULT=FAILED"
    )

    sys.exit(1)


print(
    "NOAA CSV structure verified."
)


for column in required_columns:

    print(
        "  OK:",
        column
    )


# ==========================================================
# STEP 4
# PARSE TIME
# ==========================================================

print("\n4. VALIDATING OBSERVATION TIME")
print("-" * 70)


df["time"] = pd.to_datetime(
    df["time"],
    errors="coerce",
    utc=True
)


invalid_time = (
    df["time"].isna()
)


invalid_time_count = int(
    invalid_time.sum()
)


print(
    "Invalid time rows:",
    f"{invalid_time_count:,}"
)


if invalid_time_count > 0:

    print(
        "Invalid time rows are excluded."
    )

    print(
        "No time values are created."
    )

    df = df.loc[
        ~invalid_time
    ].copy()


if len(df) == 0:

    print(
        "ERROR: No valid observation times remain."
    )

    print(
        "\nSARGAWATCH_RESULT=FAILED"
    )

    sys.exit(1)


# ==========================================================
# STEP 5
# SELECT LATEST ACTUAL NOAA TIME
# ==========================================================

print("\n5. SELECTING LATEST ACTUAL OBSERVATION")
print("-" * 70)


latest_timestamp = (
    df["time"].max()
)


print(
    "Latest timestamp:",
    latest_timestamp
)


df = df[
    df["time"] == latest_timestamp
].copy()


if len(df) == 0:

    print(
        "ERROR: Latest timestamp contains no rows."
    )

    print(
        "\nSARGAWATCH_RESULT=FAILED"
    )

    sys.exit(1)


print(
    "Rows at latest timestamp:",
    f"{len(df):,}"
)


# ==========================================================
# STEP 6
# CONVERT NUMERIC COLUMNS
# ==========================================================

print("\n6. VALIDATING NUMERIC DATA")
print("-" * 70)


df["zlev"] = pd.to_numeric(
    df["zlev"],
    errors="coerce"
)


df["latitude"] = pd.to_numeric(
    df["latitude"],
    errors="coerce"
)


df["longitude"] = pd.to_numeric(
    df["longitude"],
    errors="coerce"
)


df["sst"] = pd.to_numeric(
    df["sst"],
    errors="coerce"
)


# ==========================================================
# STEP 7
# SURFACE SST ONLY
# ==========================================================

print("\n7. SELECTING REAL SURFACE SST")
print("-" * 70)


surface_mask = (
    np.isfinite(
        df["zlev"].to_numpy(
            dtype=float
        )
    )
    &
    np.isclose(
        df["zlev"].to_numpy(
            dtype=float
        ),
        0.0,
        rtol=0.0,
        atol=1e-6
    )
)


surface_df = df.loc[
    surface_mask
].copy()


print(
    "Surface observations:",
    f"{len(surface_df):,}"
)


if len(surface_df) == 0:

    print(
        "ERROR: No real surface SST observations "
        "with zlev = 0.0."
    )

    print(
        "\nSARGAWATCH_RESULT=FAILED"
    )

    sys.exit(1)


df = surface_df


# ==========================================================
# STEP 8
# REMOVE NONFINITE OBSERVATIONS
# ==========================================================

print("\n8. VALIDATING REAL SST OBSERVATIONS")
print("-" * 70)


numeric_values = (
    df[
        [
            "latitude",
            "longitude",
            "sst"
        ]
    ]
    .to_numpy(
        dtype=float
    )
)


finite_mask = np.isfinite(
    numeric_values
).all(
    axis=1
)


invalid_numeric_count = int(
    (~finite_mask).sum()
)


print(
    "Invalid/non-finite rows:",
    f"{invalid_numeric_count:,}"
)


if invalid_numeric_count > 0:

    print(
        "Invalid rows are excluded."
    )

    print(
        "No values are replaced."
    )

    df = df.loc[
        finite_mask
    ].copy()


if len(df) == 0:

    print(
        "ERROR: No finite real SST observations remain."
    )

    print(
        "\nSARGAWATCH_RESULT=FAILED"
    )

    sys.exit(1)


print(
    "Valid real SST observations:",
    f"{len(df):,}"
)


# ==========================================================
# STEP 9
# FILTER SARGAWATCH REGION
# ==========================================================

print("\n9. FILTERING SARGAWATCH REGION")
print("-" * 70)


print(
    "Requested region:"
)


print(
    "Latitude :",
    LAT_MIN,
    "to",
    LAT_MAX
)


print(
    "Longitude:",
    LON_MIN,
    "to",
    LON_MAX
)


regional_df = df[
    (
        df["latitude"]
        >= LAT_MIN
    )
    &
    (
        df["latitude"]
        <= LAT_MAX
    )
    &
    (
        df["longitude"]
        >= LON_MIN
    )
    &
    (
        df["longitude"]
        <= LON_MAX
    )
].copy()


if len(regional_df) == 0:

    print(
        "ERROR: No real NOAA SST observations "
        "fall inside SARGAWATCH region."
    )

    print(
        "\nSARGAWATCH_RESULT=FAILED"
    )

    sys.exit(1)


print(
    "Real NOAA observations inside region:",
    f"{len(regional_df):,}"
)


# ==========================================================
# STEP 10
# PRESERVE ORIGINAL NOAA GRID
# ==========================================================

print("\n10. PRESERVING ORIGINAL NOAA GRID")
print("-" * 70)


# ----------------------------------------------------------
# IMPORTANT:
#
# Do NOT:
#
#   round coordinates
#   interpolate
#   resample
#   average
#   fill missing points
#
# We simply retain the coordinates supplied by NOAA.
# ----------------------------------------------------------

sst_grid_df = regional_df[
    [
        "latitude",
        "longitude",
        "sst"
    ]
].copy()


sst_grid_df = sst_grid_df.sort_values(
    [
        "latitude",
        "longitude"
    ]
).reset_index(
    drop=True
)


print(
    "Original NOAA coordinates preserved."
)


print(
    "Final SST grid points:",
    f"{len(sst_grid_df):,}"
)


# ==========================================================
# STEP 11
# CHECK DUPLICATES
# ==========================================================

print("\n11. CHECKING COORDINATE DUPLICATES")
print("-" * 70)


duplicates = (
    sst_grid_df
    .duplicated(
        subset=[
            "latitude",
            "longitude"
        ],
        keep=False
    )
)


duplicate_count = int(
    duplicates.sum()
)


print(
    "Duplicate coordinate rows:",
    f"{duplicate_count:,}"
)


if duplicate_count > 0:

    print(
        "ERROR: Duplicate coordinates detected."
    )

    print(
        "No averaging or arbitrary selection "
        "will be performed."
    )

    print(
        "\nSARGAWATCH_RESULT=FAILED"
    )

    sys.exit(1)


# ==========================================================
# STEP 12
# FINAL SST STATISTICS
# ==========================================================

print("\n12. REAL NOAA SST STATISTICS")
print("-" * 70)


sst_values = (
    sst_grid_df[
        "sst"
    ]
    .to_numpy(
        dtype=float
    )
)


if not np.isfinite(
    sst_values
).all():

    print(
        "ERROR: Non-finite SST remains."
    )

    print(
        "\nSARGAWATCH_RESULT=FAILED"
    )

    sys.exit(1)


print(
    "Minimum:",
    float(
        np.min(
            sst_values
        )
    )
)


print(
    "Maximum:",
    float(
        np.max(
            sst_values
        )
    )
)


print(
    "Mean:",
    float(
        np.mean(
            sst_values
        )
    )
)


# ==========================================================
# STEP 13
# SAVE CSV
# ==========================================================

print("\n13. SAVING SST GRID CSV")
print("-" * 70)


sst_grid_df.to_csv(
    OUTPUT_CSV,
    index=False
)


print(
    "Saved:"
)


print(
    os.path.abspath(
        OUTPUT_CSV
    )
)


# ==========================================================
# STEP 14
# CREATE NETCDF
# ==========================================================

print("\n14. CREATING PROCESSED NETCDF")
print("-" * 70)


latitudes = np.sort(
    sst_grid_df[
        "latitude"
    ].unique()
)


longitudes = np.sort(
    sst_grid_df[
        "longitude"
    ].unique()
)


# ----------------------------------------------------------
# Create matrix.
#
# NaN means there was no NOAA observation at that exact
# coordinate in the downloaded data.
#
# NaN is NOT an imputed value.
# ----------------------------------------------------------

sst_matrix = np.full(
    (
        len(latitudes),
        len(longitudes)
    ),
    np.nan,
    dtype=np.float32
)


lat_index = {
    value: index
    for index, value
    in enumerate(
        latitudes
    )
}


lon_index = {
    value: index
    for index, value
    in enumerate(
        longitudes
    )
}


for row in sst_grid_df.itertuples(
    index=False
):

    latitude = float(
        row.latitude
    )

    longitude = float(
        row.longitude
    )

    sst_value = float(
        row.sst
    )


    i = lat_index[
        latitude
    ]


    j = lon_index[
        longitude
    ]


    if np.isfinite(
        sst_matrix[i, j]
    ):

        print(
            "ERROR: Duplicate coordinate "
            "encountered during NetCDF construction."
        )

        print(
            "Latitude:",
            latitude
        )

        print(
            "Longitude:",
            longitude
        )

        print(
            "\nNo averaging performed."
        )

        print(
            "\nSARGAWATCH_RESULT=FAILED"
        )

        sys.exit(1)


    sst_matrix[i, j] = (
        np.float32(
            sst_value
        )
    )


# ==========================================================
# CREATE XARRAY DATASET
# ==========================================================

processed = xr.Dataset(
    {
        "sst": (
            [
                "latitude",
                "longitude"
            ],
            sst_matrix
        )
    },
    coords={
        "latitude": latitudes,
        "longitude": longitudes
    }
)


# ==========================================================
# NETCDF ATTRIBUTES
# ==========================================================

processed["sst"].attrs[
    "long_name"
] = (
    "Sea Surface Temperature"
)


processed["sst"].attrs[
    "source"
] = (
    "NOAA OISST v2.1"
)


processed["sst"].attrs[
    "source_dataset"
] = (
    "ncdcOisst21NrtAgg"
)


processed["sst"].attrs[
    "observation_time"
] = (
    str(
        latest_timestamp
    )
)


processed["sst"].attrs[
    "sargawatch_region"
] = (
    "Latitude -30 to 30, "
    "Longitude 40 to 120"
)


processed["sst"].attrs[
    "processing"
] = (
    "Direct NOAA observation filtering only; "
    "original NOAA grid preserved; "
    "no interpolation; no imputation; "
    "no spatial averaging; no resampling"
)


# ==========================================================
# SAVE NETCDF
# ==========================================================

try:

    processed.to_netcdf(
        OUTPUT_NC,
        mode="w"
    )

except Exception as error:

    print(
        "ERROR: Failed to save NetCDF."
    )

    print(
        error
    )

    processed.close()

    print(
        "\nSARGAWATCH_RESULT=FAILED"
    )

    sys.exit(1)


processed.close()


print(
    "Saved:"
)


print(
    os.path.abspath(
        OUTPUT_NC
    )
)


# ==========================================================
# STEP 15
# VERIFY NETCDF
# ==========================================================

print("\n15. VERIFYING NETCDF")
print("-" * 70)


try:

    verify_ds = xr.open_dataset(
        OUTPUT_NC
    )


    verify_values = (
        verify_ds[
            "sst"
        ].values
    )


    finite_count = int(
        np.isfinite(
            verify_values
        ).sum()
    )


    print(
        "NetCDF dimensions:",
        dict(
            verify_ds.sizes
        )
    )


    print(
        "Finite SST values:",
        f"{finite_count:,}"
    )


    if finite_count == 0:

        print(
            "ERROR: NetCDF contains no real SST values."
        )

        verify_ds.close()

        print(
            "\nSARGAWATCH_RESULT=FAILED"
        )

        sys.exit(1)


    verify_ds.close()


except Exception as error:

    print(
        "ERROR: NetCDF verification failed."
    )

    print(
        error
    )

    print(
        "\nSARGAWATCH_RESULT=FAILED"
    )

    sys.exit(1)


# ==========================================================
# STEP 16
# CREATE MAP
# ==========================================================

print("\n16. CREATING SST MAP")
print("-" * 70)


try:

    map_ds = xr.open_dataset(
        OUTPUT_NC
    )


    plt.figure(
        figsize=(12, 7)
    )


    map_ds[
        "sst"
    ].plot(
        x="longitude",
        y="latitude"
    )


    plt.title(
        "SARGAWATCH - NOAA OISST v2.1 SST"
    )


    plt.xlabel(
        "Longitude (°E)"
    )


    plt.ylabel(
        "Latitude (°N)"
    )


    plt.xlim(
        LON_MIN,
        LON_MAX
    )


    plt.ylim(
        LAT_MIN,
        LAT_MAX
    )


    plt.grid(
        True,
        alpha=0.25
    )


    plt.tight_layout()


    plt.savefig(
        OUTPUT_PNG,
        dpi=150,
        bbox_inches="tight"
    )


    plt.close()


    map_ds.close()


    print(
        "Map saved:"
    )


    print(
        os.path.abspath(
            OUTPUT_PNG
        )
    )


except Exception as error:

    print(
        "WARNING: Map creation failed."
    )

    print(
        error
    )

    print(
        "The real SST CSV and NetCDF remain valid."
    )


# ==========================================================
# STEP 17
# ACTUAL DATA COVERAGE
# ==========================================================

print("\n17. ACTUAL DOWNLOADED SST COVERAGE")
print("-" * 70)


actual_lat_min = float(
    sst_grid_df[
        "latitude"
    ].min()
)


actual_lat_max = float(
    sst_grid_df[
        "latitude"
    ].max()
)


actual_lon_min = float(
    sst_grid_df[
        "longitude"
    ].min()
)


actual_lon_max = float(
    sst_grid_df[
        "longitude"
    ].max()
)


print(
    "Latitude :",
    actual_lat_min,
    "to",
    actual_lat_max
)


print(
    "Longitude:",
    actual_lon_min,
    "to",
    actual_lon_max
)


# ==========================================================
# STEP 18
# SCIENTIFIC SAFETY AUDIT
# ==========================================================

print("\n" + "=" * 70)
print("SCIENTIFIC SAFETY AUDIT")
print("=" * 70)

print()

print(
    "Real NOAA SST values       : YES"
)

print(
    "Synthetic SST values       : NO"
)

print(
    "SST imputation             : NO"
)

print(
    "SST interpolation          : NO"
)

print(
    "Spatial averaging          : NO"
)

print(
    "Temporal interpolation     : NO"
)

print(
    "Resampling                 : NO"
)

print(
    "Original NOAA coordinates  : PRESERVED"
)

print(
    "Missing values created     : NO"
)

print(
    "Environmental values made  : NO"
)


# ==========================================================
# FINAL
# ==========================================================

print("\n" + "=" * 70)
print("SST PROCESSING COMPLETE")
print("=" * 70)

print()

print(
    "Source file:"
)

print(
    os.path.abspath(
        sst_file
    )
)


print()

print(
    "Observation timestamp:"
)

print(
    latest_timestamp
)


print()

print(
    "Real SST points:"
)

print(
    f"{len(sst_grid_df):,}"
)


print()

print(
    "Actual latitude coverage:"
)

print(
    actual_lat_min,
    "to",
    actual_lat_max
)


print()

print(
    "Actual longitude coverage:"
)

print(
    actual_lon_min,
    "to",
    actual_lon_max
)


print()

print(
    "Output CSV:"
)

print(
    os.path.abspath(
        OUTPUT_CSV
    )
)


print()

print(
    "Output NetCDF:"
)

print(
    os.path.abspath(
        OUTPUT_NC
    )
)


print()

print(
    "Output map:"
)

print(
    os.path.abspath(
        OUTPUT_PNG
    )
)


print()

print(
    "SARGAWATCH_RESULT=SST_PROCESSING_COMPLETE"
)

print("=" * 70)
