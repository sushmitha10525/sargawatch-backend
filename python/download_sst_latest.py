"""
======================================================================
SARGAWATCH AUTOMATIC SST DOWNLOADER
======================================================================

SOURCE
------
NOAA CoastWatch ERDDAP
OISST v2.1

PURPOSE
-------
Automatically check NOAA for the latest available SST observation and
download REAL SST observations for the SARGAWATCH Indian Ocean region.

SARGAWATCH REGION
-----------------
Longitude: 40 to 120 degrees East
Latitude : -30 to 30 degrees North

SCIENTIFIC SAFETY
-----------------
REAL NOAA SST VALUES ONLY

NO:
    Synthetic values
    Imputation
    Interpolation
    Spatial averaging
    Temporal interpolation
    Resampling
    Fabricated environmental values

AUTOMATIC UPDATE LOGIC
----------------------
The local SST file is considered current only when BOTH:

    1. The local observation timestamp is current
    2. The spatial coverage is sufficient

A file covering only part of the requested region is NOT accepted
as a complete SARGAWATCH SST dataset.

IMPORTANT
---------
This file performs the ACTUAL SST download when an update is required.

It should NOT be imported by a check-only source-date script because
the top-level program can perform a download.

======================================================================
"""

import sys
import os
import json
from datetime import datetime, timezone
from io import StringIO

import requests
import pandas as pd
import xarray as xr


# =====================================================================
# WINDOWS UTF-8 SUPPORT
# =====================================================================

try:

    sys.stdout.reconfigure(
        encoding="utf-8"
    )

    sys.stderr.reconfigure(
        encoding="utf-8"
    )

except Exception:
    pass


print(
    "============================================================"
)

print(
    " SARGAWATCH AUTOMATIC SST DOWNLOADER"
)

print(
    "============================================================"
)


# =====================================================================
# CONFIGURATION
# =====================================================================

LOCAL_SST_FILE = os.path.join(
    "processed_data",
    "indian_ocean_sst_processed.nc"
)


OUTPUT_FOLDER = os.path.join(
    "datasets",
    "sst"
)


PROCESSED_FOLDER = os.path.join(
    "processed_data"
)


SOURCE_STATUS_FILE = os.path.join(
    PROCESSED_FOLDER,
    "sst_source_status.json"
)


os.makedirs(
    OUTPUT_FOLDER,
    exist_ok=True
)


os.makedirs(
    PROCESSED_FOLDER,
    exist_ok=True
)


# =====================================================================
# NOAA COASTWATCH ERDDAP
# OISST v2.1
# =====================================================================

ERDDAP_BASE_URL = (
    "https://coastwatch.pfeg.noaa.gov/erddap"
)


NRT_DATASET = (
    "ncdcOisst21NrtAgg"
)


FINAL_DATASET = (
    "ncdcOisst21Agg"
)


# =====================================================================
# SARGAWATCH INDIAN OCEAN REGION
# =====================================================================

MIN_LON = 40
MAX_LON = 120

MIN_LAT = -30
MAX_LAT = 30


# =====================================================================
# SST VARIABLE
# =====================================================================

VARIABLE = "sst"


# =====================================================================
# HELPER: CURRENT UTC TIME
# =====================================================================

def utc_now():

    return datetime.now(
        timezone.utc
    )


# =====================================================================
# HELPER: NORMALIZE METADATA COLUMN NAMES
# =====================================================================

def normalize_columns(df):
    """
    Normalize NOAA metadata column names.
    """

    df.columns = (
        df.columns
        .astype(str)
        .str.strip()
        .str.lower()
        .str.replace(
            " ",
            "_",
            regex=False
        )
    )

    return df


# =====================================================================
# SAVE MACHINE-READABLE STATUS
# =====================================================================

def save_status(status):

    try:

        with open(
            SOURCE_STATUS_FILE,
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                status,
                file,
                indent=4,
                ensure_ascii=False
            )

        print(
            "\nSST status file:"
        )

        print(
            SOURCE_STATUS_FILE
        )

    except Exception as error:

        print(
            "\nWARNING: Could not write SST status file."
        )

        print(
            "Reason:",
            error
        )


# =====================================================================
# NOAA METADATA
# =====================================================================

def get_dataset_metadata(
    dataset_id
):

    info_url = (
        f"{ERDDAP_BASE_URL}/info/"
        f"{dataset_id}/index.csv"
    )

    print(
        "\nChecking NOAA dataset:"
    )

    print(
        dataset_id
    )

    print(
        "Metadata URL:"
    )

    print(
        info_url
    )

    response = requests.get(
        info_url,
        timeout=60
    )

    response.raise_for_status()

    metadata = pd.read_csv(
        StringIO(
            response.content.decode(
                "ISO-8859-1"
            )
        )
    )

    metadata = normalize_columns(
        metadata
    )

    print(
        "Metadata columns:",
        list(metadata.columns)
    )

    return metadata


# =====================================================================
# GET NOAA EXACT LATEST TIMESTAMP
# =====================================================================

def get_latest_timestamp(
    dataset_id
):
    """
    Return the exact REAL NOAA source timestamp.

    Unlike the old implementation, this does not reduce the
    source timestamp to date-only.

    Future timestamps are rejected.
    """

    metadata = get_dataset_metadata(
        dataset_id
    )

    required_columns = [
        "row_type",
        "variable_name",
        "attribute_name",
        "value"
    ]

    for column in required_columns:

        if column not in metadata.columns:

            raise RuntimeError(
                "NOAA metadata column missing: "
                + column
            )

    matches = metadata[
        (
            metadata["row_type"]
            .astype(str)
            .str.lower()
            == "attribute"
        )
        &
        (
            metadata["variable_name"]
            .astype(str)
            .str.lower()
            == "nc_global"
        )
        &
        (
            metadata["attribute_name"]
            .astype(str)
            .str.lower()
            == "time_coverage_end"
        )
    ]

    if matches.empty:

        raise RuntimeError(
            "NOAA time_coverage_end "
            "was not found."
        )

    timestamp = (
        matches.iloc[0]["value"]
    )

    if pd.isna(timestamp):

        raise RuntimeError(
            "NOAA returned an empty "
            "time_coverage_end."
        )

    timestamp = str(
        timestamp
    ).strip()

    if not timestamp:

        raise RuntimeError(
            "NOAA returned an empty "
            "time_coverage_end."
        )

    latest_timestamp = pd.to_datetime(
        timestamp,
        utc=True
    )

    # ---------------------------------------------------------------
    # FUTURE DATE/TIME PROTECTION
    # ---------------------------------------------------------------

    now_timestamp = pd.Timestamp(
        utc_now()
    )

    if latest_timestamp > now_timestamp:

        raise RuntimeError(
            "NOAA returned a future SST observation: "
            f"{latest_timestamp.isoformat()}"
        )

    return latest_timestamp


# =====================================================================
# CHECK LOCAL SST DATE AND COVERAGE
# =====================================================================

def inspect_local_sst():

    if not os.path.exists(
        LOCAL_SST_FILE
    ):

        print(
            "No existing local SST "
            "processed file."
        )

        return {
            "exists": False,
            "timestamp": None,
            "date": None,
            "coverage_complete": False,
            "min_lat": None,
            "max_lat": None,
            "min_lon": None,
            "max_lon": None
        }

    print(
        "\nLocal SST dataset found."
    )

    try:

        ds = xr.open_dataset(
            LOCAL_SST_FILE
        )

        print(
            "Coordinates:",
            list(ds.coords)
        )

        # -------------------------------------------------------------
        # DATE / TIMESTAMP
        # -------------------------------------------------------------

        local_timestamp = None
        local_date = None

        observation_time = ds["sst"].attrs.get("observation_time")

        if observation_time:
            local_timestamp = pd.to_datetime(
                observation_time, utc=True, errors="coerce"
            )
        elif "time" in ds.coords:
            time_values = ds["time"].values
            time_index = pd.to_datetime(time_values, utc=True)
            local_timestamp = (
                time_index if isinstance(time_index, pd.Timestamp)
                else time_index.max()
            )

        if local_timestamp is not None and pd.notna(local_timestamp):
            local_date = local_timestamp.date()
        else:
            local_timestamp = None

        # -------------------------------------------------------------
        # LATITUDE
        # -------------------------------------------------------------

        min_lat = None
        max_lat = None

        if "latitude" in ds.coords:

            lat_values = pd.to_numeric(
                ds["latitude"].values,
                errors="coerce"
            )

            lat_values = lat_values[
                pd.notna(lat_values)
            ]

            if len(lat_values) > 0:

                min_lat = float(
                    lat_values.min()
                )

                max_lat = float(
                    lat_values.max()
                )

        elif "lat" in ds.coords:

            lat_values = pd.to_numeric(
                ds["lat"].values,
                errors="coerce"
            )

            lat_values = lat_values[
                pd.notna(lat_values)
            ]

            if len(lat_values) > 0:

                min_lat = float(
                    lat_values.min()
                )

                max_lat = float(
                    lat_values.max()
                )

        # -------------------------------------------------------------
        # LONGITUDE
        # -------------------------------------------------------------

        min_lon = None
        max_lon = None

        if "longitude" in ds.coords:

            lon_values = pd.to_numeric(
                ds["longitude"].values,
                errors="coerce"
            )

            lon_values = lon_values[
                pd.notna(lon_values)
            ]

            if len(lon_values) > 0:

                min_lon = float(
                    lon_values.min()
                )

                max_lon = float(
                    lon_values.max()
                )

        elif "lon" in ds.coords:

            lon_values = pd.to_numeric(
                ds["lon"].values,
                errors="coerce"
            )

            lon_values = lon_values[
                pd.notna(lon_values)
            ]

            if len(lon_values) > 0:

                min_lon = float(
                    lon_values.min()
                )

                max_lon = float(
                    lon_values.max()
                )

        ds.close()

        # -------------------------------------------------------------
        # COVERAGE CHECK
        # -------------------------------------------------------------

        coverage_complete = (
            min_lat is not None
            and max_lat is not None
            and min_lon is not None
            and max_lon is not None
            and min_lat <= MIN_LAT + 0.25
            and max_lat >= MAX_LAT - 0.25
            and min_lon <= MIN_LON + 0.25
            and max_lon >= MAX_LON - 0.25
        )

        print(
            "\nLocal SST timestamp:",
            local_timestamp
        )

        print(
            "Local SST date:",
            local_date
        )

        print(
            "Local SST coverage:"
        )

        print(
            f"Latitude : {min_lat} to {max_lat}"
        )

        print(
            f"Longitude: {min_lon} to {max_lon}"
        )

        print(
            "Complete SARGAWATCH coverage:",
            "YES"
            if coverage_complete
            else "NO"
        )

        return {
            "exists": True,
            "timestamp": local_timestamp,
            "date": local_date,
            "coverage_complete": coverage_complete,
            "min_lat": min_lat,
            "max_lat": max_lat,
            "min_lon": min_lon,
            "max_lon": max_lon
        }

    except Exception as error:

        print(
            "\nWARNING: Could not inspect "
            "local SST dataset."
        )

        print(
            "Reason:",
            error
        )

        return {
            "exists": True,
            "timestamp": None,
            "date": None,
            "coverage_complete": False,
            "min_lat": None,
            "max_lat": None,
            "min_lon": None,
            "max_lon": None
        }


# =====================================================================
# STEP 1
# CHECK NOAA LATEST SST TIMESTAMP
# =====================================================================

print(
    "\n1. CHECKING NOAA LATEST SST TIMESTAMP"
)

print(
    "------------------------------------------------------------"
)


online_timestamp = None
selected_dataset = None


nrt_error = None
final_error = None


# =====================================================================
# TRY NRT DATASET
# =====================================================================

try:

    online_timestamp = (
        get_latest_timestamp(
            NRT_DATASET
        )
    )

    selected_dataset = (
        NRT_DATASET
    )

    print(
        "\nNOAA NRT latest SST timestamp:",
        online_timestamp
    )

    print(
        "Selected dataset:",
        selected_dataset
    )

except Exception as error:

    nrt_error = error

    print(
        "\nWARNING: NOAA NRT dataset "
        "could not be read."
    )

    print(
        "Reason:",
        error
    )

    print(
        "\nTrying NOAA FINAL dataset..."
    )


# =====================================================================
# TRY FINAL DATASET
# =====================================================================

if online_timestamp is None:

    try:

        online_timestamp = (
            get_latest_timestamp(
                FINAL_DATASET
            )
        )

        selected_dataset = (
            FINAL_DATASET
        )

        print(
            "\nNOAA FINAL latest SST timestamp:",
            online_timestamp
        )

        print(
            "Selected dataset:",
            selected_dataset
        )

    except Exception as error:

        final_error = error

        print(
            "\nERROR: NOAA SST date/time check failed."
        )

        print(
            "NRT error:",
            nrt_error
        )

        print(
            "FINAL error:",
            final_error
        )

        print(
            "\nNo SST values will be created."
        )

        print(
            "No fallback values will be used."
        )

        save_status(
            {
                "source": "NOAA CoastWatch ERDDAP",
                "variable": VARIABLE,
                "status": "SOURCE_DATE_CHECK_FAILED",
                "selected_dataset": None,
                "latest_timestamp": None,
                "checked_at_utc": utc_now().isoformat(),
                "download_performed": False
            }
        )

        print(
            "\nSARGAWATCH_RESULT=FAILED"
        )

        sys.exit(1)


# =====================================================================
# STEP 2
# CHECK LOCAL SST DATASET
# =====================================================================

print(
    "\n2. CHECKING LOCAL SST DATASET"
)

print(
    "------------------------------------------------------------"
)


local_info = (
    inspect_local_sst()
)


local_timestamp = (
    local_info["timestamp"]
)


local_date = (
    local_info["date"]
)


local_coverage_complete = (
    local_info["coverage_complete"]
)


# =====================================================================
# STEP 3
# SST UPDATE DECISION
# =====================================================================

print(
    "\n3. SST UPDATE DECISION"
)

print(
    "------------------------------------------------------------"
)


print(
    "NOAA timestamp:",
    online_timestamp
)


print(
    "Local timestamp:",
    local_timestamp
)


print(
    "NOAA date:",
    online_timestamp.date()
)


print(
    "Local date:",
    local_date
)


print(
    "Local spatial coverage:",
    "COMPLETE"
    if local_coverage_complete
    else "INCOMPLETE"
)


# =====================================================================
# CHECK WHETHER LOCAL DATA IS CURRENT
# =====================================================================

if (
    local_timestamp is not None
    and local_timestamp >= online_timestamp
    and local_coverage_complete
):

    print(
        "\nLocal SST is current."
    )

    print(
        "Local timestamp is current."
    )

    print(
        "Spatial coverage is complete."
    )

    print(
        "No SST download required."
    )

    save_status(
        {
            "source": "NOAA CoastWatch ERDDAP",
            "dataset": selected_dataset,
            "variable": VARIABLE,
            "status": "UP_TO_DATE",
            "latest_source_timestamp": (
                online_timestamp.isoformat()
            ),
            "local_timestamp": (
                local_timestamp.isoformat()
            ),
            "coverage_complete": True,
            "checked_at_utc": (
                utc_now().isoformat()
            ),
            "download_performed": False
        }
    )

    print(
        "\nSARGAWATCH_RESULT=UP_TO_DATE"
    )

    sys.exit(0)


# =====================================================================
# DOWNLOAD REQUIRED
# =====================================================================

if local_timestamp is not None:

    if local_timestamp < online_timestamp:

        print(
            "\nNew NOAA SST data is available."
        )

        print(
            "Source timestamp is newer than "
            "the local SST timestamp."
        )

    if not local_coverage_complete:

        print(
            "\nLocal SST spatial coverage "
            "is incomplete."
        )

        print(
            "A new full-region SST download "
            "will be attempted."
        )

else:

    print(
        "\nNo usable local SST timestamp found."
    )

    print(
        "Initial SST download will be attempted."
    )


# =====================================================================
# STEP 4
# PREPARE DOWNLOAD
# =====================================================================

download_timestamp = (
    online_timestamp
)


download_date = (
    download_timestamp.strftime(
        "%Y-%m-%d"
    )
)


download_time = (
    download_timestamp.strftime(
        "%Y-%m-%dT%H:%M:%SZ"
    )
)


print(
    "\n4. PREPARING SST DOWNLOAD"
)

print(
    "------------------------------------------------------------"
)


print(
    "Dataset:",
    selected_dataset
)


print(
    "Exact source timestamp:",
    download_timestamp
)


print(
    "Download date:",
    download_date
)


print(
    "Download timestamp:",
    download_time
)


print(
    "Requested SARGAWATCH longitude:",
    MIN_LON,
    "to",
    MAX_LON
)


print(
    "Requested SARGAWATCH latitude:",
    MIN_LAT,
    "to",
    MAX_LAT
)


print(
    "Variable:",
    VARIABLE
)


# =====================================================================
# STEP 5
# BUILD ERDDAP QUERY
# =====================================================================

print(
    "\n5. PREPARING NOAA ERDDAP REQUEST"
)

print(
    "------------------------------------------------------------"
)


# ---------------------------------------------------------------------
# IMPORTANT
#
# Use the EXACT source timestamp returned by NOAA.
#
# Do NOT force T12:00:00Z.
#
# This prevents the downloader from requesting a different observation
# time than the one actually reported by NOAA metadata.
#
# This is a direct subset request.
#
# No:
#     interpolation
#     averaging
#     resampling
#
# is performed.
# ---------------------------------------------------------------------

query = (
    f"{VARIABLE}"
    f"[({download_time})]"
    f"[(0.0)]"
    f"[({MIN_LAT}):1:({MAX_LAT})]"
    f"[({MIN_LON}):1:({MAX_LON})]"
)


erddap_url = (
    f"{ERDDAP_BASE_URL}/griddap/"
    f"{selected_dataset}.csv"
)


download_url = (
    erddap_url
    + "?"
    + query
)


output_csv = os.path.join(
    OUTPUT_FOLDER,
    f"sst_{download_date}.csv"
)

temporary_output_csv = output_csv + ".part"


print(
    "\nNOAA ERDDAP URL:"
)


print(
    download_url
)


print(
    "\nOutput file:"
)


print(
    output_csv
)


# =====================================================================
# STEP 6
# DOWNLOAD
# =====================================================================

print(
    "\n6. DOWNLOADING SST"
)

print(
    "------------------------------------------------------------"
)


try:

    response = requests.get(
        download_url,
        timeout=600
    )

    response.raise_for_status()

    with open(
        temporary_output_csv,
        "wb"
    ) as file:
        file.write(
            response.content
        )

    os.replace(
        temporary_output_csv,
        output_csv
    )

except Exception as error:

    print(
        "\nERROR: SST download failed."
    )

    print(
        "Reason:",
        error
    )

    save_status(
        {
            "source": "NOAA CoastWatch ERDDAP",
            "dataset": selected_dataset,
            "variable": VARIABLE,
            "status": "DOWNLOAD_FAILED",
            "latest_source_timestamp": (
                online_timestamp.isoformat()
            ),
            "checked_at_utc": (
                utc_now().isoformat()
            ),
            "download_performed": False,
            "error": str(error)
        }
    )

    print(
        "\nNo synthetic SST values "
        "will be generated."
    )

    print(
        "\nSARGAWATCH_RESULT=FAILED"
    )

    sys.exit(1)


# =====================================================================
# STEP 7
# VERIFY FILE
# =====================================================================

print(
    "\n7. VERIFYING DOWNLOADED FILE"
)

print(
    "------------------------------------------------------------"
)


if not os.path.exists(
    output_csv
):

    print(
        "ERROR: SST file was not created."
    )

    print(
        "\nSARGAWATCH_RESULT=FAILED"
    )

    sys.exit(1)


file_size = os.path.getsize(
    output_csv
)


print(
    "Downloaded file:",
    output_csv
)


print(
    f"File size: {file_size:,} bytes"
)


if file_size == 0:

    print(
        "ERROR: Downloaded SST file is empty."
    )

    print(
        "\nSARGAWATCH_RESULT=FAILED"
    )

    sys.exit(1)


# =====================================================================
# STEP 8
# READ CSV
# =====================================================================

print(
    "\n8. VALIDATING SST CSV"
)

print(
    "------------------------------------------------------------"
)


try:

    df = pd.read_csv(
        output_csv
    )

except Exception as error:

    print(
        "\nERROR: SST CSV could not be read."
    )

    print(
        "Reason:",
        error
    )

    print(
        "\nSARGAWATCH_RESULT=FAILED"
    )

    sys.exit(1)


print(
    f"Rows: {len(df):,}"
)


print(
    "Columns:",
    list(df.columns)
)


if len(df) == 0:

    print(
        "\nERROR: SST CSV contains no rows."
    )

    print(
        "\nSARGAWATCH_RESULT=FAILED"
    )

    sys.exit(1)


# =====================================================================
# STEP 9
# VALIDATE REQUIRED COLUMNS
# =====================================================================

print(
    "\n9. VALIDATING REQUIRED COLUMNS"
)

print(
    "------------------------------------------------------------"
)


required_columns = [
    "time",
    "zlev",
    "latitude",
    "longitude",
    "sst"
]


normalized_columns = {
    str(column).strip().lower(): column
    for column in df.columns
}


missing_columns = [
    column
    for column in required_columns
    if column not in normalized_columns
]


if missing_columns:

    print(
        "\nERROR: Required SST columns are missing:"
    )

    for column in missing_columns:

        print(
            "  -",
            column
        )

    print(
        "\nAvailable columns:",
        list(df.columns)
    )

    print(
        "\nSARGAWATCH_RESULT=FAILED"
    )

    sys.exit(1)


time_column = (
    normalized_columns["time"]
)

zlev_column = (
    normalized_columns["zlev"]
)

lat_column = (
    normalized_columns["latitude"]
)

lon_column = (
    normalized_columns["longitude"]
)

sst_column = (
    normalized_columns["sst"]
)


print(
    "Time column:",
    time_column
)


print(
    "Z-level column:",
    zlev_column
)


print(
    "Latitude column:",
    lat_column
)


print(
    "Longitude column:",
    lon_column
)


print(
    "SST column:",
    sst_column
)


# =====================================================================
# STEP 10
# VALIDATE OBSERVATION TIME
# =====================================================================

print(
    "\n10. VALIDATING OBSERVATION TIME"
)

print(
    "------------------------------------------------------------"
)


df[time_column] = pd.to_datetime(
    df[time_column],
    utc=True,
    errors="coerce"
)


invalid_time_rows = (
    df[time_column].isna()
)


invalid_time_count = int(
    invalid_time_rows.sum()
)


print(
    "Invalid time rows:",
    invalid_time_count
)


if invalid_time_count > 0:

    print(
        "Invalid time rows are excluded."
    )

    df = df.loc[
        ~invalid_time_rows
    ].copy()


if len(df) == 0:

    print(
        "\nERROR: No valid time observations remain."
    )

    print(
        "\nSARGAWATCH_RESULT=FAILED"
    )

    sys.exit(1)


# =====================================================================
# STEP 11
# SELECT ACTUAL LATEST OBSERVATION
# =====================================================================

print(
    "\n11. SELECTING LATEST ACTUAL OBSERVATION"
)

print(
    "------------------------------------------------------------"
)


actual_latest_timestamp = (
    df[time_column].max()
)


print(
    "Latest timestamp returned by NOAA:",
    actual_latest_timestamp
)


# ---------------------------------------------------------------------
# IMPORTANT:
#
# The actual returned timestamp must not be later than the current
# real UTC time.
# ---------------------------------------------------------------------

now_timestamp = pd.Timestamp(
    utc_now()
)


if actual_latest_timestamp > now_timestamp:

    print(
        "\nERROR: Returned SST observation "
        "is in the future."
    )

    print(
        "Returned:",
        actual_latest_timestamp
    )

    print(
        "Current UTC:",
        now_timestamp
    )

    print(
        "\nThe observation will NOT be accepted."
    )

    print(
        "\nSARGAWATCH_RESULT=FAILED"
    )

    sys.exit(1)


df = df[
    df[time_column]
    == actual_latest_timestamp
].copy()


print(
    "Rows at latest timestamp:",
    len(df)
)


# =====================================================================
# STEP 11B
# VERIFY SOURCE TIMESTAMP
# =====================================================================

print(
    "\n11B. VERIFYING SOURCE TIMESTAMP"
)

print(
    "------------------------------------------------------------"
)


print(
    "NOAA metadata timestamp:",
    online_timestamp
)


print(
    "Returned data timestamp:",
    actual_latest_timestamp
)


if actual_latest_timestamp != online_timestamp:

    print(
        "\nWARNING: Returned timestamp does not "
        "exactly match NOAA metadata timestamp."
    )

    print(
        "The returned real observation will be used "
        "only if it is the latest valid observation "
        "returned by the selected dataset."
    )


# =====================================================================
# STEP 12
# VALIDATE Z-LEVEL
# =====================================================================

print(
    "\n12. VALIDATING SURFACE Z-LEVEL"
)

print(
    "------------------------------------------------------------"
)


df[zlev_column] = pd.to_numeric(
    df[zlev_column],
    errors="coerce"
)


valid_zlev = (
    df[zlev_column].notna()
)


df = df.loc[
    valid_zlev
].copy()


if len(df) == 0:

    print(
        "\nERROR: No valid z-level observations."
    )

    print(
        "\nSARGAWATCH_RESULT=FAILED"
    )

    sys.exit(1)


surface_mask = (
    df[zlev_column]
    == 0.0
)


surface_df = df.loc[
    surface_mask
].copy()


print(
    "Surface observations:",
    len(surface_df)
)


if surface_df.empty:

    print(
        "\nERROR: No real surface SST "
        "observations were returned."
    )

    print(
        "\nSARGAWATCH_RESULT=FAILED"
    )

    sys.exit(1)


df = surface_df


# =====================================================================
# STEP 13
# NUMERIC VALIDATION
# =====================================================================

print(
    "\n13. VALIDATING NUMERIC DATA"
)

print(
    "------------------------------------------------------------"
)


df[lat_column] = pd.to_numeric(
    df[lat_column],
    errors="coerce"
)


df[lon_column] = pd.to_numeric(
    df[lon_column],
    errors="coerce"
)


df[sst_column] = pd.to_numeric(
    df[sst_column],
    errors="coerce"
)


# =====================================================================
# STEP 14
# REMOVE INVALID OBSERVATIONS
# =====================================================================

print(
    "\n14. VALIDATING REAL SST OBSERVATIONS"
)

print(
    "------------------------------------------------------------"
)


finite_mask = (
    df[lat_column].notna()
    &
    df[lon_column].notna()
    &
    df[sst_column].notna()
    &
    df[lat_column].apply(
        pd.api.types.is_number
    )
    &
    df[lon_column].apply(
        pd.api.types.is_number
    )
    &
    df[sst_column].apply(
        pd.api.types.is_number
    )
)


invalid_count = int(
    (~finite_mask).sum()
)


print(
    "Invalid/non-finite rows:",
    invalid_count
)


if invalid_count > 0:

    print(
        "Invalid rows are excluded."
    )

    print(
        "No values are replaced."
    )


df = df.loc[
    finite_mask
].copy()


if df.empty:

    print(
        "\nERROR: No valid real SST observations remain."
    )

    print(
        "\nSARGAWATCH_RESULT=FAILED"
    )

    sys.exit(1)


print(
    "Valid real SST observations:",
    len(df)
)


# =====================================================================
# STEP 15
# CHECK ACTUAL DOWNLOADED COVERAGE
# =====================================================================

print(
    "\n15. CHECKING ACTUAL DOWNLOADED COVERAGE"
)

print(
    "------------------------------------------------------------"
)


actual_min_lat = float(
    df[lat_column].min()
)


actual_max_lat = float(
    df[lat_column].max()
)


actual_min_lon = float(
    df[lon_column].min()
)


actual_max_lon = float(
    df[lon_column].max()
)


print(
    "\nRequested SARGAWATCH coverage:"
)


print(
    f"Latitude : {MIN_LAT} to {MAX_LAT}"
)


print(
    f"Longitude: {MIN_LON} to {MAX_LON}"
)


print(
    "\nActual downloaded SST coverage:"
)


print(
    f"Latitude : {actual_min_lat} "
    f"to {actual_max_lat}"
)


print(
    f"Longitude: {actual_min_lon} "
    f"to {actual_max_lon}"
)


# =====================================================================
# STEP 16
# REQUIRE FULL REGION COVERAGE
# =====================================================================

print(
    "\n16. VALIDATING FULL REGION COVERAGE"
)

print(
    "------------------------------------------------------------"
)


lat_values = sorted(
    df[lat_column].unique()
)


lon_values = sorted(
    df[lon_column].unique()
)


if len(lat_values) >= 2:

    lat_spacing = min(
        abs(
            lat_values[i + 1]
            - lat_values[i]
        )
        for i in range(
            len(lat_values) - 1
        )
    )

else:

    lat_spacing = 0.0


if len(lon_values) >= 2:

    lon_spacing = min(
        abs(
            lon_values[i + 1]
            - lon_values[i]
        )
        for i in range(
            len(lon_values) - 1
        )
    )

else:

    lon_spacing = 0.0


lat_tolerance = (
    lat_spacing / 2
    if lat_spacing > 0
    else 0.0
)


lon_tolerance = (
    lon_spacing / 2
    if lon_spacing > 0
    else 0.0
)


latitude_complete = (
    actual_min_lat
    <=
    MIN_LAT + lat_tolerance
    and
    actual_max_lat
    >=
    MAX_LAT - lat_tolerance
)


longitude_complete = (
    actual_min_lon
    <=
    MIN_LON + lon_tolerance
    and
    actual_max_lon
    >=
    MAX_LON - lon_tolerance
)


coverage_complete = (
    latitude_complete
    and
    longitude_complete
)


print(
    "Latitude coverage complete:",
    "YES"
    if latitude_complete
    else "NO"
)


print(
    "Longitude coverage complete:",
    "YES"
    if longitude_complete
    else "NO"
)


print(
    "Full SARGAWATCH coverage:",
    "YES"
    if coverage_complete
    else "NO"
)


if not coverage_complete:

    print(
        "\nERROR: NOAA returned only "
        "partial spatial coverage."
    )

    print(
        "The downloaded SST file will NOT "
        "be accepted as a complete "
        "SARGAWATCH SST dataset."
    )

    print(
        "\nNo interpolation will be used."
    )

    print(
        "No missing region will be filled."
    )

    print(
        "No spatial averaging will be used."
    )

    print(
        "\nSARGAWATCH_RESULT=FAILED"
    )

    sys.exit(1)


# =====================================================================
# STEP 17
# CHECK COORDINATE DUPLICATES
# =====================================================================

print(
    "\n17. CHECKING COORDINATE DUPLICATES"
)

print(
    "------------------------------------------------------------"
)


duplicate_count = int(
    df.duplicated(
        subset=[
            lat_column,
            lon_column
        ]
    ).sum()
)


print(
    "Duplicate coordinate rows:",
    duplicate_count
)


if duplicate_count > 0:

    print(
        "\nERROR: Duplicate SST coordinates detected."
    )

    print(
        "No averaging or duplicate merging "
        "will be performed."
    )

    print(
        "\nSARGAWATCH_RESULT=FAILED"
    )

    sys.exit(1)


# =====================================================================
# STEP 18
# REAL SST STATISTICS
# =====================================================================

print(
    "\n18. REAL DOWNLOADED SST STATISTICS"
)

print(
    "------------------------------------------------------------"
)


real_sst = df[
    sst_column
]


print(
    "Minimum:",
    real_sst.min()
)


print(
    "Maximum:",
    real_sst.max()
)


print(
    "Mean:",
    real_sst.mean()
)


# =====================================================================
# STEP 19
# SCIENTIFIC SAFETY AUDIT
# =====================================================================

print(
    "\n============================================================"
)


print(
    " SCIENTIFIC SAFETY CHECK"
)


print(
    "============================================================"
)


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
    "Environmental values made : NO"
)


print(
    "Partial spatial coverage  : NO"
)


print(
    "Future observations        : NO"
)


print(
    "Exact source timestamp     : YES"
)


# =====================================================================
# STEP 20
# SAVE SUCCESS STATUS
# =====================================================================

status_data = {

    "source": (
        "NOAA CoastWatch ERDDAP"
    ),

    "dataset": (
        selected_dataset
    ),

    "dataset_type": (
        "OISST v2.1"
    ),

    "variable": (
        VARIABLE
    ),

    "status": (
        "DOWNLOADED"
    ),

    "latest_source_timestamp": (
        online_timestamp.isoformat()
    ),

    "actual_observation_timestamp": (
        actual_latest_timestamp.isoformat()
    ),

    "download_performed": True,

    "rows": int(
        len(df)
    ),

    "latitude_min": (
        actual_min_lat
    ),

    "latitude_max": (
        actual_max_lat
    ),

    "longitude_min": (
        actual_min_lon
    ),

    "longitude_max": (
        actual_max_lon
    ),

    "coverage_complete": True,

    "synthetic_values": False,

    "imputation": False,

    "interpolation": False,

    "temporal_interpolation": False,

    "spatial_averaging": False,

    "resampling": False,

    "future_observation": False,

    "checked_at_utc": (
        utc_now().isoformat()
    ),

    "output_csv": (
        output_csv
    )
}


save_status(
    status_data
)


# =====================================================================
# STEP 21
# SUCCESS
# =====================================================================

print(
    "\n============================================================"
)


print(
    " AUTOMATIC SST DOWNLOAD COMPLETE"
)


print(
    "============================================================"
)


print(
    "\nDownloaded:",
    output_csv
)


print(
    "Source timestamp:",
    online_timestamp
)


print(
    "Actual observation timestamp:",
    actual_latest_timestamp
)


print(
    "Dataset:",
    selected_dataset
)


print(
    "Rows:",
    len(df)
)


print(
    "Latitude:",
    actual_min_lat,
    "to",
    actual_max_lat
)


print(
    "Longitude:",
    actual_min_lon,
    "to",
    actual_max_lon
)


print(
    "\nFull SARGAWATCH spatial coverage: YES"
)


print(
    "\nSARGAWATCH_RESULT=DOWNLOADED"
)


print(
    "\nNext:"
)


print(
    "Run process_sst.py"
)


print(
    "\n============================================================"
)


print(
    " SST DOWNLOADER FINISHED"
)


print(
    "============================================================"
)


