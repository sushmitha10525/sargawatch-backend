"""
======================================================================
SARGAWATCH STEP 15
SALINITY VALIDATION
======================================================================

PURPOSE
-------
Independently validate the already processed REAL salinity dataset.

IMPORTANT
---------
This script ONLY VALIDATES.

It does NOT:
    - download data
    - modify data
    - interpolate
    - impute
    - resample
    - average
    - change coordinates
    - change dates
    - create environmental values

PRIMARY VALIDATION
------------------
The processed salinity NetCDF must match the original raw
Copernicus source exactly in:

    1. Grid shape
    2. Missing-value mask
    3. Salinity values

EXPECTED VERIFIED DATA
----------------------
Dataset:
    cmems_mod_glo_phy_my_0.083deg_P1D-m

Source variable:
    so

Processed variable:
    salinity

Observation date:
    2026-06-23

Surface depth:
    0.49402499198913574 m

Region:
    Longitude: 40E to 120E
    Latitude : -30N to 30N

Grid:
    721 × 961

Expected total cells:
    692,881

Expected finite observations:
    508,522

Expected missing observations:
    184,359
======================================================================
"""

import os
import sys
import traceback

import numpy as np
import pandas as pd
import xarray as xr


# ======================================================================
# FILE PATHS
# ======================================================================

PROCESSED_NETCDF = os.path.join(
    "processed_data",
    "indian_ocean_salinity_processed.nc"
)

SALINITY_CSV = os.path.join(
    "processed_data",
    "sargawatch_grid_salinity.csv"
)

RAW_NETCDF = os.path.join(
    "datasets",
    "salinity",
    "indian_ocean_salinity.nc"
)


# ======================================================================
# EXPECTED VERIFIED VALUES
# ======================================================================

EXPECTED_DATASET = (
    "cmems_mod_glo_phy_my_0.083deg_P1D-m"
)

EXPECTED_SOURCE_VARIABLE = "so"

EXPECTED_PROCESSED_VARIABLE = "salinity"

EXPECTED_DATE = "2026-06-23"

EXPECTED_DEPTH = 0.49402499198913574

EXPECTED_MIN_LAT = -30.0
EXPECTED_MAX_LAT = 30.0

EXPECTED_MIN_LON = 40.0
EXPECTED_MAX_LON = 120.0

EXPECTED_LAT_COUNT = 721
EXPECTED_LON_COUNT = 961

EXPECTED_TOTAL_CELLS = 692881

EXPECTED_FINITE_CELLS = 508522

EXPECTED_MISSING_CELLS = 184359


# ======================================================================
# FLOATING-POINT COORDINATE TOLERANCE
# ======================================================================
#
# This is ONLY used to recognize the same stored grid coordinate when
# comparing CSV text representation with NetCDF floating-point values.
#
# It does NOT create, interpolate, modify, or resample coordinates.
#
# The actual NetCDF coordinate arrays remain authoritative.
# ======================================================================

COORDINATE_TOLERANCE = 1e-5

VALUE_TOLERANCE = 1e-10


# ======================================================================
# COUNTERS
# ======================================================================

passed = 0
failed = 0
warnings = 0


# ======================================================================
# RESULT FUNCTIONS
# ======================================================================

def PASS(message):

    global passed

    passed += 1

    print(
        f"PASS: {message}"
    )


def FAIL(message):

    global failed

    failed += 1

    print(
        f"FAIL: {message}"
    )


def WARNING(message):

    global warnings

    warnings += 1

    print(
        f"WARNING: {message}"
    )


# ======================================================================
# HEADER
# ======================================================================

print("=" * 70)
print("SARGAWATCH STEP 15")
print("SALINITY VALIDATION")
print("=" * 70)

print()
print("Processed NetCDF:")
print(PROCESSED_NETCDF)

print()
print("Processed CSV:")
print(SALINITY_CSV)

print()
print("Raw verified source:")
print(RAW_NETCDF)


# ======================================================================
# 1. REQUIRED FILE CHECK
# ======================================================================

print()
print("=" * 70)
print("1. CHECKING REQUIRED FILES")
print("=" * 70)


required_files = [
    (
        PROCESSED_NETCDF,
        "Processed salinity NetCDF"
    ),
    (
        SALINITY_CSV,
        "Salinity CSV"
    ),
    (
        RAW_NETCDF,
        "Raw verified salinity source"
    )
]


for path, description in required_files:

    if not os.path.exists(path):

        FAIL(
            f"{description} does not exist."
        )

    else:

        file_size = os.path.getsize(
            path
        )

        print()
        print(
            f"{description}: {file_size:,} bytes"
        )

        if file_size > 0:

            PASS(
                f"{description} exists and is non-empty."
            )

        else:

            FAIL(
                f"{description} is empty."
            )


if failed > 0:

    print()
    print(
        "SARGAWATCH_RESULT=SALINITY_VALIDATION_FAILED"
    )

    sys.exit(1)


# ======================================================================
# 2. OPEN PROCESSED NETCDF
# ======================================================================

print()
print("=" * 70)
print("2. OPENING PROCESSED SALINITY")
print("=" * 70)


try:

    processed = xr.open_dataset(
        PROCESSED_NETCDF,
        engine="netcdf4"
    )

    PASS(
        "Processed salinity NetCDF opened successfully."
    )

except Exception as exc:

    print()
    traceback.print_exc()

    FAIL(
        f"Could not open processed salinity NetCDF: {exc}"
    )

    print()
    print(
        "SARGAWATCH_RESULT=SALINITY_VALIDATION_FAILED"
    )

    sys.exit(1)


# ======================================================================
# 3. PROCESSED VARIABLE CHECK
# ======================================================================

print()
print("=" * 70)
print("3. CHECKING PROCESSED SALINITY VARIABLE")
print("=" * 70)

print()
print("Variables:")

for variable in processed.data_vars:

    print(
        f"  {variable}"
    )


if EXPECTED_PROCESSED_VARIABLE in processed.data_vars:

    PASS(
        "Processed 'salinity' variable exists."
    )

else:

    FAIL(
        "Processed 'salinity' variable is missing."
    )


# ======================================================================
# 4. PROCESSED GRID DIMENSIONS
# ======================================================================

print()
print("=" * 70)
print("4. CHECKING PROCESSED GRID")
print("=" * 70)

print()
print("Dimensions:")

for name, size in processed.sizes.items():

    print(
        f"  {name}: {size}"
    )


if processed.sizes.get(
    "latitude"
) == EXPECTED_LAT_COUNT:

    PASS(
        "Latitude dimension is 721."
    )

else:

    FAIL(
        "Latitude dimension is not 721."
    )


if processed.sizes.get(
    "longitude"
) == EXPECTED_LON_COUNT:

    PASS(
        "Longitude dimension is 961."
    )

else:

    FAIL(
        "Longitude dimension is not 961."
    )


# ======================================================================
# 5. PROCESSED COORDINATES
# ======================================================================

print()
print("=" * 70)
print("5. CHECKING PROCESSED COORDINATES")
print("=" * 70)


lat = np.asarray(
    processed["latitude"].values,
    dtype=float
)

lon = np.asarray(
    processed["longitude"].values,
    dtype=float
)


print()
print(
    f"Latitude range: {lat.min()} to {lat.max()}"
)

print(
    f"Longitude range: {lon.min()} to {lon.max()}"
)


if np.isclose(
    lat.min(),
    EXPECTED_MIN_LAT,
    rtol=0,
    atol=1e-10
):

    PASS(
        "Minimum latitude is -30."
    )

else:

    FAIL(
        "Minimum latitude is incorrect."
    )


if np.isclose(
    lat.max(),
    EXPECTED_MAX_LAT,
    rtol=0,
    atol=1e-10
):

    PASS(
        "Maximum latitude is 30."
    )

else:

    FAIL(
        "Maximum latitude is incorrect."
    )


if np.isclose(
    lon.min(),
    EXPECTED_MIN_LON,
    rtol=0,
    atol=1e-10
):

    PASS(
        "Minimum longitude is 40."
    )

else:

    FAIL(
        "Minimum longitude is incorrect."
    )


if np.isclose(
    lon.max(),
    EXPECTED_MAX_LON,
    rtol=0,
    atol=1e-10
):

    PASS(
        "Maximum longitude is 120."
    )

else:

    FAIL(
        "Maximum longitude is incorrect."
    )


# ======================================================================
# 6. DATE VALIDATION
# ======================================================================

print()
print("=" * 70)
print("6. CHECKING REAL OBSERVATION DATE")
print("=" * 70)


observation_date = processed.attrs.get(
    "observation_date"
)


print()
print(
    f"Processed observation date: "
    f"{observation_date}"
)


if str(
    observation_date
) == EXPECTED_DATE:

    PASS(
        "REAL observation date is 2026-06-23."
    )

else:

    FAIL(
        "Observation date does not match "
        "the verified REAL observation date."
    )


# ======================================================================
# 7. DEPTH VALIDATION
# ======================================================================

print()
print("=" * 70)
print("7. CHECKING REAL SURFACE DEPTH")
print("=" * 70)


surface_depth = processed.attrs.get(
    "surface_depth_m"
)


print()
print(
    f"Processed surface depth: "
    f"{surface_depth}"
)


if surface_depth is not None:

    if np.isclose(
        float(surface_depth),
        EXPECTED_DEPTH,
        rtol=0,
        atol=1e-10
    ):

        PASS(
            "REAL Copernicus surface depth is correct."
        )

    else:

        FAIL(
            "Surface depth is incorrect."
        )

else:

    FAIL(
        "Surface depth provenance is missing."
    )


# ======================================================================
# 8. SALINITY ARRAY
# ======================================================================

print()
print("=" * 70)
print("8. CHECKING SALINITY ARRAY")
print("=" * 70)


salinity = np.asarray(
    processed["salinity"].values,
    dtype=float
)


print()
print(
    f"Salinity shape: {salinity.shape}"
)


if salinity.shape == (
    EXPECTED_LAT_COUNT,
    EXPECTED_LON_COUNT
):

    PASS(
        "Salinity grid is exactly 721 × 961."
    )

else:

    FAIL(
        "Salinity grid shape is incorrect."
    )


# ======================================================================
# 9. CELL COUNTS
# ======================================================================

print()
print("=" * 70)
print("9. CHECKING OBSERVATION COUNTS")
print("=" * 70)


total_cells = int(
    salinity.size
)


finite_mask = np.isfinite(
    salinity
)


finite_cells = int(
    np.count_nonzero(
        finite_mask
    )
)


missing_cells = (
    total_cells -
    finite_cells
)


print()
print(
    f"Total cells: {total_cells:,}"
)

print(
    f"Finite cells: {finite_cells:,}"
)

print(
    f"Missing cells: {missing_cells:,}"
)


if total_cells == EXPECTED_TOTAL_CELLS:

    PASS(
        "Total cells = 692,881."
    )

else:

    FAIL(
        f"Expected 692,881 cells, "
        f"found {total_cells:,}."
    )


if finite_cells == EXPECTED_FINITE_CELLS:

    PASS(
        "Finite REAL observations = 508,522."
    )

else:

    FAIL(
        f"Expected 508,522 finite observations, "
        f"found {finite_cells:,}."
    )


if missing_cells == EXPECTED_MISSING_CELLS:

    PASS(
        "Missing observations = 184,359."
    )

else:

    FAIL(
        f"Expected 184,359 missing observations, "
        f"found {missing_cells:,}."
    )


# ======================================================================
# 10. SALINITY STATISTICS
# ======================================================================

print()
print("=" * 70)
print("10. SALINITY STATISTICS")
print("=" * 70)


finite_values = salinity[
    finite_mask
]


if finite_values.size > 0:

    minimum_value = float(
        np.min(
            finite_values
        )
    )

    maximum_value = float(
        np.max(
            finite_values
        )
    )

    mean_value = float(
        np.mean(
            finite_values
        )
    )


    print()
    print(
        f"Minimum: {minimum_value}"
    )

    print(
        f"Maximum: {maximum_value}"
    )

    print(
        f"Mean: {mean_value}"
    )


    PASS(
        "Finite REAL salinity observations are present."
    )

else:

    FAIL(
        "No finite salinity observations found."
    )


# ======================================================================
# 11. PROVENANCE
# ======================================================================

print()
print("=" * 70)
print("11. CHECKING PROVENANCE")
print("=" * 70)


print()
print("Dataset attributes:")


for key, value in processed.attrs.items():

    print(
        f"  {key}: {value}"
    )


if processed.attrs.get(
    "source_dataset"
) == EXPECTED_DATASET:

    PASS(
        "Correct Copernicus source dataset recorded."
    )

else:

    FAIL(
        "Copernicus source dataset provenance is "
        "missing or incorrect."
    )


if processed.attrs.get(
    "source_variable"
) == EXPECTED_SOURCE_VARIABLE:

    PASS(
        "Original source variable 'so' recorded."
    )

else:

    FAIL(
        "Original source variable 'so' provenance "
        "is missing or incorrect."
    )


processing_description = str(
    processed.attrs.get(
        "processing",
        ""
    )
)


required_safety_terms = [
    "interpolation",
    "imputation",
    "resampling",
    "spatial averaging"
]


missing_safety_terms = [
    term
    for term in required_safety_terms
    if term.lower()
    not in processing_description.lower()
]


if not missing_safety_terms:

    PASS(
        "Processing provenance contains the required "
        "scientific safety restrictions."
    )

else:

    FAIL(
        "Processing provenance is missing: "
        + str(missing_safety_terms)
    )


# ======================================================================
# 12. CSV VALIDATION
# ======================================================================

print()
print("=" * 70)
print("12. CHECKING SALINITY CSV")
print("=" * 70)


try:

    csv_df = pd.read_csv(
        SALINITY_CSV
    )

    PASS(
        "Salinity CSV opened successfully."
    )

except Exception as exc:

    csv_df = None

    FAIL(
        f"Could not open salinity CSV: {exc}"
    )


if csv_df is not None:

    required_columns = [
        "observation_date",
        "depth_m",
        "latitude",
        "longitude",
        "salinity"
    ]


    missing_columns = [
        column
        for column in required_columns
        if column not in csv_df.columns
    ]


    if not missing_columns:

        PASS(
            "CSV contains all required columns."
        )

    else:

        FAIL(
            "CSV is missing columns: "
            + str(missing_columns)
        )


    csv_rows = len(
        csv_df
    )


    print()
    print(
        f"CSV rows: {csv_rows:,}"
    )


    if csv_rows == EXPECTED_FINITE_CELLS:

        PASS(
            "CSV contains exactly 508,522 REAL observations."
        )

    else:

        FAIL(
            f"Expected 508,522 CSV rows, "
            f"found {csv_rows:,}."
        )


# ======================================================================
# 13. CSV DATE
# ======================================================================

print()
print("=" * 70)
print("13. CHECKING CSV DATE")
print("=" * 70)


if csv_df is not None:

    csv_dates = (
        csv_df[
            "observation_date"
        ]
        .astype(str)
        .unique()
    )


    print()
    print(
        f"CSV dates: {csv_dates}"
    )


    if (
        len(csv_dates) == 1
        and
        csv_dates[0] == EXPECTED_DATE
    ):

        PASS(
            "CSV observation date is correct."
        )

    else:

        FAIL(
            "CSV observation date is incorrect."
        )


# ======================================================================
# 14. CSV DEPTH
# ======================================================================

print()
print("=" * 70)
print("14. CHECKING CSV DEPTH")
print("=" * 70)


if csv_df is not None:

    csv_depth = pd.to_numeric(
        csv_df[
            "depth_m"
        ],
        errors="coerce"
    )


    unique_depths = (
        csv_depth
        .dropna()
        .unique()
    )


    print()
    print(
        f"CSV depth values: {unique_depths}"
    )


    if (
        len(unique_depths) == 1
        and
        np.isclose(
            float(unique_depths[0]),
            EXPECTED_DEPTH,
            rtol=0,
            atol=1e-8
        )
    ):

        PASS(
            "CSV surface depth is correct."
        )

    else:

        FAIL(
            "CSV surface depth is incorrect."
        )


# ======================================================================
# 15. CSV COORDINATE RANGE
# ======================================================================

print()
print("=" * 70)
print("15. CHECKING CSV COORDINATE RANGE")
print("=" * 70)


if csv_df is not None:

    csv_lat = pd.to_numeric(
        csv_df[
            "latitude"
        ],
        errors="coerce"
    )


    csv_lon = pd.to_numeric(
        csv_df[
            "longitude"
        ],
        errors="coerce"
    )


    print()
    print(
        f"CSV latitude range: "
        f"{csv_lat.min()} to {csv_lat.max()}"
    )

    print(
        f"CSV longitude range: "
        f"{csv_lon.min()} to {csv_lon.max()}"
    )


    if (
        np.isclose(
            csv_lat.min(),
            EXPECTED_MIN_LAT,
            rtol=0,
            atol=1e-10
        )
        and
        np.isclose(
            csv_lat.max(),
            EXPECTED_MAX_LAT,
            rtol=0,
            atol=1e-10
        )
    ):

        PASS(
            "CSV latitude range is correct."
        )

    else:

        FAIL(
            "CSV latitude range is incorrect."
        )


    if (
        np.isclose(
            csv_lon.min(),
            EXPECTED_MIN_LON,
            rtol=0,
            atol=1e-10
        )
        and
        np.isclose(
            csv_lon.max(),
            EXPECTED_MAX_LON,
            rtol=0,
            atol=1e-10
        )
    ):

        PASS(
            "CSV longitude range is correct."
        )

    else:

        FAIL(
            "CSV longitude range is incorrect."
        )


# ======================================================================
# 16. CSV FINITE VALUES
# ======================================================================

print()
print("=" * 70)
print("16. CHECKING CSV SALINITY VALUES")
print("=" * 70)


if csv_df is not None:

    csv_salinity = pd.to_numeric(
        csv_df[
            "salinity"
        ],
        errors="coerce"
    )


    csv_finite_count = int(
        csv_salinity.notna().sum()
    )


    print()
    print(
        f"CSV finite values: "
        f"{csv_finite_count:,}"
    )


    if csv_finite_count == EXPECTED_FINITE_CELLS:

        PASS(
            "CSV contains 508,522 finite REAL values."
        )

    else:

        FAIL(
            "CSV finite value count is incorrect."
        )


# ======================================================================
# 17. CSV COORDINATE MATCHING
# ======================================================================
#
# IMPORTANT:
#
# The previous validator reconstructed grid indices from the grid
# spacing. That produced false coordinate failures because the source
# grid contains floating-point coordinate representations.
#
# This version does NOT reconstruct the grid.
#
# Instead:
#
#     CSV coordinate
#           ↓
#     compare against actual NetCDF coordinate array
#           ↓
#     find closest EXISTING coordinate
#           ↓
#     verify difference is within tolerance
#
# No coordinate is created or modified.
# ======================================================================

print()
print("=" * 70)
print("17. NETCDF ↔ CSV COORDINATE VALIDATION")
print("=" * 70)


if csv_df is not None:

    csv_lat_values = csv_df[
        "latitude"
    ].to_numpy(
        dtype=float
    )

    csv_lon_values = csv_df[
        "longitude"
    ].to_numpy(
        dtype=float
    )


    coordinate_errors = 0

    maximum_lat_coordinate_difference = 0.0

    maximum_lon_coordinate_difference = 0.0


    # --------------------------------------------------------------
    # Because the actual NetCDF grid is authoritative, each CSV
    # coordinate is compared with the nearest EXISTING grid value.
    #
    # No new coordinate is generated.
    # --------------------------------------------------------------

    for i in range(
        len(csv_df)
    ):

        csv_lat_value = csv_lat_values[i]

        csv_lon_value = csv_lon_values[i]


        # Find nearest EXISTING latitude
        lat_index = int(
            np.argmin(
                np.abs(
                    lat -
                    csv_lat_value
                )
            )
        )


        # Find nearest EXISTING longitude
        lon_index = int(
            np.argmin(
                np.abs(
                    lon -
                    csv_lon_value
                )
            )
        )


        actual_lat = lat[
            lat_index
        ]

        actual_lon = lon[
            lon_index
        ]


        lat_difference = abs(
            csv_lat_value -
            actual_lat
        )

        lon_difference = abs(
            csv_lon_value -
            actual_lon
        )


        if lat_difference > (
            maximum_lat_coordinate_difference
        ):

            maximum_lat_coordinate_difference = (
                lat_difference
            )


        if lon_difference > (
            maximum_lon_coordinate_difference
        ):

            maximum_lon_coordinate_difference = (
                lon_difference
            )


        if (
            lat_difference >
            COORDINATE_TOLERANCE
            or
            lon_difference >
            COORDINATE_TOLERANCE
        ):

            coordinate_errors += 1


    print()
    print(
        "Coordinate tolerance:"
    )

    print(
        COORDINATE_TOLERANCE
    )


    print()
    print(
        "Maximum latitude coordinate difference:"
    )

    print(
        maximum_lat_coordinate_difference
    )


    print()
    print(
        "Maximum longitude coordinate difference:"
    )

    print(
        maximum_lon_coordinate_difference
    )


    print()
    print(
        "Coordinate mapping errors:"
    )

    print(
        coordinate_errors
    )


    if coordinate_errors == 0:

        PASS(
            "All CSV coordinates correspond to "
            "existing NetCDF grid coordinates."
        )

    else:

        FAIL(
            f"{coordinate_errors} CSV coordinates do not "
            f"correspond to the existing NetCDF grid."
        )


# ======================================================================
# 18. NETCDF ↔ CSV VALUE CHECK
# ======================================================================

print()
print("=" * 70)
print("18. NETCDF ↔ CSV VALUE VALIDATION")
print("=" * 70)


if csv_df is not None:

    csv_lat_values = csv_df[
        "latitude"
    ].to_numpy(
        dtype=float
    )

    csv_lon_values = csv_df[
        "longitude"
    ].to_numpy(
        dtype=float
    )

    csv_salinity_values = csv_df[
        "salinity"
    ].to_numpy(
        dtype=float
    )


    value_mismatches = 0

    maximum_value_difference = 0.0


    for i in range(
        len(csv_df)
    ):

        csv_lat_value = csv_lat_values[i]

        csv_lon_value = csv_lon_values[i]


        lat_index = int(
            np.argmin(
                np.abs(
                    lat -
                    csv_lat_value
                )
            )
        )


        lon_index = int(
            np.argmin(
                np.abs(
                    lon -
                    csv_lon_value
                )
            )
        )


        netcdf_value = salinity[
            lat_index,
            lon_index
        ]


        csv_value = csv_salinity_values[i]


        difference = abs(
            netcdf_value -
            csv_value
        )


        if difference > (
            maximum_value_difference
        ):

            maximum_value_difference = (
                difference
            )


        if not np.isclose(
            netcdf_value,
            csv_value,
            rtol=0,
            atol=VALUE_TOLERANCE
        ):

            value_mismatches += 1


    print()
    print(
        "Maximum NetCDF/CSV value difference:"
    )

    print(
        maximum_value_difference
    )


    print()
    print(
        "Value mismatches:"
    )

    print(
        value_mismatches
    )


    if value_mismatches == 0:

        PASS(
            "All CSV salinity values match the "
            "processed NetCDF values."
        )

    else:

        FAIL(
            f"{value_mismatches} CSV salinity values "
            f"do not match the processed NetCDF."
        )


# ======================================================================
# 19. RAW SOURCE VALIDATION
# ======================================================================

print()
print("=" * 70)
print("19. PROCESSED NETCDF ↔ RAW SOURCE VALIDATION")
print("=" * 70)


try:

    raw = xr.open_dataset(
        RAW_NETCDF,
        engine="netcdf4"
    )


    PASS(
        "Raw verified salinity source opened successfully."
    )


    # --------------------------------------------------------------
    # Source variable
    # --------------------------------------------------------------

    if "so" not in raw.data_vars:

        FAIL(
            "Raw source variable 'so' is missing."
        )

    else:

        raw_so = raw[
            "so"
        ]


        # ----------------------------------------------------------
        # Remove ONLY singleton dimensions.
        #
        # This is not interpolation.
        # This is not resampling.
        # This is not averaging.
        #
        # It simply removes dimensions of size 1.
        # ----------------------------------------------------------

        while raw_so.ndim > 2:

            singleton_dimensions = [
                dimension
                for dimension in raw_so.dims
                if raw_so.sizes[
                    dimension
                ] == 1
            ]


            if not singleton_dimensions:

                break


            raw_so = raw_so.squeeze(
                dim=singleton_dimensions[0],
                drop=True
            )


        raw_values = np.asarray(
            raw_so.values,
            dtype=float
        )


        print()
        print(
            f"Raw source shape: "
            f"{raw_values.shape}"
        )

        print(
            f"Processed shape: "
            f"{salinity.shape}"
        )


        # ----------------------------------------------------------
        # Shape comparison
        # ----------------------------------------------------------

        if raw_values.shape == salinity.shape:

            PASS(
                "Raw and processed grid shapes match."
            )

        else:

            FAIL(
                "Raw and processed grid shapes do not match."
            )


        if raw_values.shape == salinity.shape:

            # ------------------------------------------------------
            # Missing mask comparison
            # ------------------------------------------------------

            raw_finite_mask = np.isfinite(
                raw_values
            )

            processed_finite_mask = np.isfinite(
                salinity
            )


            mask_difference_count = int(
                np.count_nonzero(
                    raw_finite_mask
                    !=
                    processed_finite_mask
                )
            )


            print()
            print(
                "Missing-mask differences:"
            )

            print(
                mask_difference_count
            )


            if mask_difference_count == 0:

                PASS(
                    "Missing-value mask is preserved exactly."
                )

            else:

                FAIL(
                    "Missing-value mask changed during processing."
                )


            # ------------------------------------------------------
            # Value comparison
            # ------------------------------------------------------

            common_finite_mask = (
                raw_finite_mask
                &
                processed_finite_mask
            )


            if np.any(
                common_finite_mask
            ):

                absolute_difference = np.abs(
                    raw_values[
                        common_finite_mask
                    ]
                    -
                    salinity[
                        common_finite_mask
                    ]
                )


                maximum_raw_processed_difference = float(
                    np.max(
                        absolute_difference
                    )
                )

            else:

                maximum_raw_processed_difference = 0.0


            print()
            print(
                "Maximum raw/processed difference:"
            )

            print(
                maximum_raw_processed_difference
            )


            if maximum_raw_processed_difference == 0.0:

                PASS(
                    "Processed salinity values exactly match "
                    "the REAL raw source."
                )

            else:

                FAIL(
                    "Processed salinity values differ from "
                    "the REAL raw source."
                )


    raw.close()


except Exception as exc:

    print()
    traceback.print_exc()

    FAIL(
        f"Raw source validation failed: {exc}"
    )


# ======================================================================
# 20. FINAL CLEANUP
# ======================================================================

try:

    processed.close()

except Exception:

    pass


# ======================================================================
# FINAL SUMMARY
# ======================================================================

print()
print("=" * 70)
print("SALINITY VALIDATION SUMMARY")
print("=" * 70)

print()
print(
    f"Checks passed : {passed}"
)

print(
    f"Checks failed : {failed}"
)

print(
    f"Warnings      : {warnings}"
)


# ======================================================================
# FINAL RESULT
# ======================================================================

if failed == 0:

    print()
    print("=" * 70)
    print("SALINITY VALIDATION PASS")
    print("=" * 70)

    print()
    print(
        "The REAL salinity dataset passed validation."
    )

    print()
    print(
        "Verified:"
    )

    print(
        "  - REAL observation date"
    )

    print(
        "  - REAL Copernicus surface depth"
    )

    print(
        "  - REAL latitude/longitude grid"
    )

    print(
        "  - REAL observation count"
    )

    print(
        "  - REAL missing-value mask"
    )

    print(
        "  - CSV consistency"
    )

    print(
        "  - Raw source value preservation"
    )

    print()
    print(
        "No interpolation, imputation, resampling, "
        "or spatial averaging was introduced."
    )

    print()
    print(
        "SARGAWATCH_RESULT=SALINITY_VALIDATION_PASS"
    )

    sys.exit(0)


else:

    print()
    print("=" * 70)
    print("SALINITY VALIDATION FAILED")
    print("=" * 70)

    print()
    print(
        "One or more validation checks failed."
    )

    print()
    print(
        "Do NOT modify or redownload the salinity dataset "
        "until the failure is reviewed."
    )

    print()
    print(
        "SARGAWATCH_RESULT=SALINITY_VALIDATION_FAILED"
    )

    sys.exit(1)