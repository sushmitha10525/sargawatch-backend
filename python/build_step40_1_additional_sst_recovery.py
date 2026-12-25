"""
======================================================================
SARGAWATCH STEP 40.1
ADDITIONAL HISTORICAL SST RECOVERY
======================================================================

PURPOSE
-------
Perform a second, independent recovery pass for SST values that
remain missing after Step 40.

STEP 40:
    Real NOAA/NCEI OISST v2.1
    Daily AVHRR-only observations
    Exact target date
    Real source grid cell
    Maximum 15 km

STEP 40.1:
    Investigate every remaining missing SST target.
    Retry only using REAL NOAA/NCEI OISST observations.

SCIENTIFIC SAFETY MODE
----------------------
1. Existing SST values are NEVER changed.
2. Existing labels are NEVER changed.
3. Existing coordinates are NEVER changed.
4. Row count is NEVER changed.
5. Only real Step 32 target dates are used.
6. Source observation date MUST exactly equal target day.
7. Only real NOAA/NCEI OISST values are accepted.
8. No interpolation.
9. No imputation.
10. No averaging.
11. No synthetic values.
12. No guessed dates.
13. No date shifting.
14. No temporal substitution.
15. Maximum source-target distance remains 15 km.
16. Missing SST remains NaN when no valid observation exists.
17. No labels are created.
18. No negative labels are created.
19. No ML training.

IMPORTANT
---------
This script is NOT designed to force all missing SST values to become
non-missing.

A value is recovered ONLY when a real NOAA/OISST observation passes
all scientific validation rules.

INPUTS
------
processed_data/

    step40_historical_sst_acquisition.csv
    step40_historical_sst_query_log.csv
    step32_target_temporal_provenance.csv

NOAA/NCEI SOURCE
----------------
NOAA/NCEI OISST v2.1
Daily AVHRR-only NetCDF

OUTPUTS
-------
processed_data/

    step40_1_additional_sst_recovery.csv
    step40_1_additional_sst_recovery_report.csv
    step40_1_additional_sst_recovery_query_log.csv
    step40_1_additional_sst_recovery_status.json
======================================================================
"""

from pathlib import Path
from datetime import datetime, timezone
import json
import math
import sys
import time

import numpy as np
import pandas as pd
import requests

try:
    import xarray as xr
except ImportError:
    xr = None


# ======================================================================
# PATHS
# ======================================================================

BASE_DIR = Path(__file__).resolve().parent

PROCESSED_DIR = BASE_DIR / "processed_data"

DATASETS_DIR = BASE_DIR / "datasets"

SST_CACHE_DIR = (
    DATASETS_DIR
    / "sst"
    / "historical_oisst"
)

STEP40_FILE = (
    PROCESSED_DIR
    / "step40_historical_sst_acquisition.csv"
)

STEP40_QUERY_LOG = (
    PROCESSED_DIR
    / "step40_historical_sst_query_log.csv"
)

STEP32_FILE = (
    PROCESSED_DIR
    / "step32_target_temporal_provenance.csv"
)

OUTPUT_FILE = (
    PROCESSED_DIR
    / "step40_1_additional_sst_recovery.csv"
)

REPORT_FILE = (
    PROCESSED_DIR
    / "step40_1_additional_sst_recovery_report.csv"
)

QUERY_LOG_FILE = (
    PROCESSED_DIR
    / "step40_1_additional_sst_recovery_query_log.csv"
)

STATUS_FILE = (
    PROCESSED_DIR
    / "step40_1_additional_sst_recovery_status.json"
)


# ======================================================================
# SCIENTIFIC CONFIGURATION
# ======================================================================

EXPECTED_TARGET_COUNT = 75

MAX_DISTANCE_KM = 15.0

MAX_REQUEST_RETRIES = 3

REQUEST_TIMEOUT_SECONDS = 120

REQUEST_DELAY_SECONDS = 0.25

NOAA_BASE_URL = (
    "https://www.ncei.noaa.gov/"
    "thredds/fileServer/"
    "OisstBase/NetCDF/V2.1/AVHRR"
)

SOURCE_START_DATE = pd.Timestamp(
    "1981-09-01",
    tz="UTC"
)


# ======================================================================
# HELPERS
# ======================================================================

def banner(title):

    print()
    print("=" * 70)
    print(title)
    print("=" * 70)


def utc_now():

    return datetime.now(
        timezone.utc
    ).isoformat()


def safe_float(value):

    try:

        value = float(value)

        if not np.isfinite(value):

            return np.nan

        return value

    except Exception:

        return np.nan


def parse_date(value):

    if pd.isna(value):

        return pd.NaT

    try:

        return pd.to_datetime(
            value,
            errors="coerce",
            utc=True
        )

    except Exception:

        return pd.NaT


def normalize_longitude_0_360(longitude):

    lon = float(longitude)

    while lon < 0:

        lon += 360.0

    while lon >= 360.0:

        lon -= 360.0

    return lon


def haversine_km(
    lat1,
    lon1,
    lat2,
    lon2
):

    try:

        lat1 = math.radians(float(lat1))
        lon1 = math.radians(float(lon1))

        lat2 = math.radians(float(lat2))
        lon2 = math.radians(float(lon2))

    except Exception:

        return np.nan

    dlat = lat2 - lat1
    dlon = lon2 - lon1

    a = (
        math.sin(dlat / 2.0) ** 2
        +
        math.cos(lat1)
        * math.cos(lat2)
        * math.sin(dlon / 2.0) ** 2
    )

    c = (
        2.0
        *
        math.asin(
            min(
                1.0,
                math.sqrt(a)
            )
        )
    )

    return 6371.0088 * c


def find_column(df, candidates):

    mapping = {
        str(column).strip().lower(): column
        for column in df.columns
    }

    for candidate in candidates:

        key = (
            str(candidate)
            .strip()
            .lower()
        )

        if key in mapping:

            return mapping[key]

    return None


# ======================================================================
# LOAD STEP 40
# ======================================================================

def load_step40():

    banner(
        "1. LOADING STEP 40 DATASET"
    )

    if not STEP40_FILE.exists():

        raise FileNotFoundError(
            f"Step 40 file not found:\n{STEP40_FILE}"
        )

    df = pd.read_csv(
        STEP40_FILE,
        low_memory=False
    )

    print(
        f"Rows loaded: {len(df):,}"
    )

    if len(df) != EXPECTED_TARGET_COUNT:

        raise ValueError(
            f"Expected {EXPECTED_TARGET_COUNT} "
            f"targets but found {len(df)}."
        )

    lat_col = find_column(
        df,
        [
            "latitude",
            "lat"
        ]
    )

    lon_col = find_column(
        df,
        [
            "longitude",
            "lon",
            "lng"
        ]
    )

    if lat_col is None:

        raise ValueError(
            "Latitude column not found."
        )

    if lon_col is None:

        raise ValueError(
            "Longitude column not found."
        )

    if "sst" not in df.columns:

        df["sst"] = np.nan

    print(
        f"SST available: "
        f"{df['sst'].notna().sum()}"
    )

    print(
        f"SST missing  : "
        f"{df['sst'].isna().sum()}"
    )

    return df, lat_col, lon_col


# ======================================================================
# LOAD STEP 32 DATES
# ======================================================================

def load_target_dates():

    banner(
        "2. LOADING REAL STEP 32 TARGET DATES"
    )

    if not STEP32_FILE.exists():

        raise FileNotFoundError(
            f"Step 32 file not found:\n{STEP32_FILE}"
        )

    provenance = pd.read_csv(
        STEP32_FILE,
        low_memory=False
    )

    required = [
        "target_row",
        "source_date_value",
        "source_date_parseable"
    ]

    for column in required:

        if column not in provenance.columns:

            raise ValueError(
                f"Missing Step 32 column: {column}"
            )

    parseable = (
        provenance[
            "source_date_parseable"
        ]
        .astype(str)
        .str.strip()
        .str.lower()
        .isin(
            [
                "true",
                "1",
                "yes"
            ]
        )
    )

    provenance = provenance.loc[
        parseable
    ].copy()

    provenance["_parsed_date"] = (
        provenance[
            "source_date_value"
        ]
        .apply(parse_date)
    )

    provenance = provenance.loc[
        provenance["_parsed_date"].notna()
    ].copy()

    provenance["_day"] = (
        provenance[
            "_parsed_date"
        ]
        .dt
        .normalize()
    )

    date_map = {}

    for _, row in provenance.iterrows():

        try:

            target_row = int(
                row["target_row"]
            )

        except Exception:

            continue

        date_value = row["_day"]

        if pd.isna(date_value):

            continue

        date_map.setdefault(
            target_row,
            set()
        )

        date_map[
            target_row
        ].add(
            date_value
        )

    print(
        f"Targets with real dates: "
        f"{len(date_map)}"
    )

    return date_map


# ======================================================================
# BUILD NOAA PATH
# ======================================================================

def build_cache_filename(target_date):

    date_text = (
        pd.Timestamp(target_date)
        .strftime("%Y%m%d")
    )

    return (
        SST_CACHE_DIR
        /
        f"oisst-avhrr-v02r01."
        f"{date_text}.nc"
    )


def build_source_url(target_date):

    ts = pd.Timestamp(target_date)

    date_text = ts.strftime(
        "%Y%m%d"
    )

    year_month = ts.strftime(
        "%Y%m"
    )

    filename = (
        f"oisst-avhrr-v02r01."
        f"{date_text}.nc"
    )

    return (
        f"{NOAA_BASE_URL}/"
        f"{year_month}/"
        f"{filename}"
    )


# ======================================================================
# DOWNLOAD
# ======================================================================

def download_file(
    url,
    output_path
):

    if output_path.exists():

        if output_path.stat().st_size > 0:

            print(
                f"[CACHE] {output_path.name}"
            )

            return True, "CACHE"

        output_path.unlink(
            missing_ok=True
        )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    headers = {
        "User-Agent":
            "SARGAWATCH/1.0 "
            "NOAA-OISST-additional-recovery"
    }

    for attempt in range(
        1,
        MAX_REQUEST_RETRIES + 1
    ):

        try:

            print(
                f"[DOWNLOAD] "
                f"{output_path.name} "
                f"(attempt {attempt}/"
                f"{MAX_REQUEST_RETRIES})"
            )

            response = requests.get(
                url,
                headers=headers,
                timeout=REQUEST_TIMEOUT_SECONDS
            )

            response.raise_for_status()

            content = response.content

            if len(content) < 10000:

                raise RuntimeError(
                    "Response unexpectedly small."
                )

            temporary = (
                output_path.with_suffix(
                    ".partial"
                )
            )

            with open(
                temporary,
                "wb"
            ) as handle:

                handle.write(content)

            temporary.replace(
                output_path
            )

            print(
                f"[DOWNLOADED] "
                f"{output_path.name}"
            )

            return True, "DOWNLOADED"

        except Exception as exc:

            print(
                f"[WARNING] "
                f"Download failed: {exc}"
            )

            if attempt < MAX_REQUEST_RETRIES:

                time.sleep(attempt)

    return False, "DOWNLOAD_FAILED"


# ======================================================================
# OPEN NOAA DATASET
# ======================================================================

def open_oisst_dataset(
    source_path
):

    if xr is None:

        raise RuntimeError(
            "xarray is not installed."
        )

    return xr.open_dataset(
        source_path,
        decode_times=True,
        mask_and_scale=True
    )


# ======================================================================
# FIND SST VARIABLE
# ======================================================================

def find_sst_variable(ds):

    if "sst" in ds.data_vars:

        return "sst"

    for name in ds.data_vars:

        if (
            str(name)
            .strip()
            .lower()
            ==
            "sst"
        ):

            return name

    return None


# ======================================================================
# READ ONE REAL SST CELL
# ======================================================================

def read_real_sst_value(
    source_path,
    target_date,
    target_lat,
    target_lon
):

    ds = None

    try:

        ds = open_oisst_dataset(
            source_path
        )

        sst_name = find_sst_variable(
            ds
        )

        if sst_name is None:

            return None, "MISSING_SST_VARIABLE"

        sst = ds[
            sst_name
        ]

        required_dimensions = [
            "time",
            "zlev",
            "lat",
            "lon"
        ]

        missing_dimensions = [
            dimension
            for dimension in required_dimensions
            if dimension not in sst.dims
        ]

        if missing_dimensions:

            return (
                None,
                "MISSING_SST_DIMENSIONS:"
                +
                ",".join(
                    missing_dimensions
                )
            )

        if "lat" not in ds.coords:

            return None, "MISSING_LAT_COORDINATE"

        if "lon" not in ds.coords:

            return None, "MISSING_LON_COORDINATE"

        if "time" not in ds.coords:

            return None, "MISSING_TIME_COORDINATE"

        lat_values = np.asarray(
            ds["lat"].values
        )

        lon_values = np.asarray(
            ds["lon"].values
        )

        time_values = np.asarray(
            ds["time"].values
        )

        if lat_values.ndim != 1:

            return None, "LATITUDE_NOT_1D"

        if lon_values.ndim != 1:

            return None, "LONGITUDE_NOT_1D"

        if time_values.size != 1:

            return (
                None,
                "UNEXPECTED_TIME_SLICE_COUNT"
            )

        source_time = parse_date(
            time_values[0]
        )

        target_day = (
            pd.Timestamp(
                target_date
            )
            .tz_convert("UTC")
            .normalize()
        )

        if pd.isna(source_time):

            return None, "SOURCE_TIME_INVALID"

        source_day = (
            source_time
            .normalize()
        )

        if source_day != target_day:

            return (
                None,
                "SOURCE_DATE_DOES_NOT_MATCH_TARGET_DATE"
            )

        target_lat = float(
            target_lat
        )

        target_lon = float(
            target_lon
        )

        target_lon_0360 = (
            normalize_longitude_0_360(
                target_lon
            )
        )

        lat_index = int(
            np.nanargmin(
                np.abs(
                    lat_values
                    -
                    target_lat
                )
            )
        )

        lon_index = int(
            np.nanargmin(
                np.abs(
                    lon_values
                    -
                    target_lon_0360
                )
            )
        )

        source_lat = safe_float(
            lat_values[
                lat_index
            ]
        )

        source_lon_0360 = safe_float(
            lon_values[
                lon_index
            ]
        )

        if (
            pd.isna(source_lat)
            or
            pd.isna(source_lon_0360)
        ):

            return (
                None,
                "INVALID_SOURCE_COORDINATE"
            )

        source_lon = source_lon_0360

        if source_lon > 180:

            source_lon -= 360

        distance_km = haversine_km(
            target_lat,
            target_lon,
            source_lat,
            source_lon
        )

        metadata = {

            "source_latitude":
                source_lat,

            "source_longitude":
                source_lon,

            "source_longitude_0_360":
                source_lon_0360,

            "distance_km":
                float(distance_km),

            "source_time":
                source_time.isoformat(),

            "sst_variable":
                str(sst_name),

            "sst_dimensions":
                str(
                    tuple(
                        sst.dims
                    )
                )
        }

        if distance_km > MAX_DISTANCE_KM:

            return (
                metadata,
                "SOURCE_DISTANCE_EXCEEDS_LIMIT"
            )

        indexers = {

            "time": 0,

            "zlev": 0,

            "lat":
                lat_index,

            "lon":
                lon_index
        }

        selected = sst.isel(
            indexers
        )

        raw = np.asarray(
            selected.values
        )

        if raw.size != 1:

            return (
                None,
                "SST_SELECTION_NOT_SCALAR"
            )

        value = safe_float(
            raw.reshape(-1)[0]
        )

        if pd.isna(value):

            return (
                metadata,
                "REAL_SST_VALUE_MISSING"
            )

        metadata[
            "value"
        ] = value

        return (
            metadata,
            "REAL_SOURCE_MATCH"
        )

    except Exception as exc:

        return (
            None,
            "SOURCE_READ_ERROR:"
            +
            str(exc)
        )

    finally:

        if ds is not None:

            try:

                ds.close()

            except Exception:

                pass


# ======================================================================
# LABEL VALIDATION
# ======================================================================

def validate_labels(df):

    if "sargassum_label" not in df.columns:

        return None, None

    labels = pd.to_numeric(
        df[
            "sargassum_label"
        ],
        errors="coerce"
    )

    invalid = (
        labels.notna()
        &
        ~labels.isin([0, 1])
    ).sum()

    if invalid:

        raise ValueError(
            f"Invalid labels detected: {invalid}"
        )

    return (
        int((labels == 1).sum()),
        int((labels == 0).sum())
    )


# ======================================================================
# MAIN
# ======================================================================

def main():

    banner(
        "SARGAWATCH STEP 40.1"
        "\nADDITIONAL HISTORICAL SST RECOVERY"
    )

    print(
        """
SCIENTIFIC SAFETY MODE

  REAL Step 32 dates only
  REAL NOAA/NCEI OISST only
  EXACT target day required
  REAL source grid cell only
  Maximum distance = 15 km

  Existing SST preserved
  Existing labels preserved
  Coordinates preserved
  Row count preserved

  NO interpolation
  NO imputation
  NO averaging
  NO synthetic values
  NO guessed dates
  NO date shifting
  NO temporal substitution
  NO label creation
  NO negative-label creation
  NO ML training
"""
    )

    if xr is None:

        print(
            "[ERROR] xarray is not installed."
        )

        return 1

    # ==================================================================
    # LOAD
    # ==================================================================

    df, lat_col, lon_col = load_step40()

    original_df = df.copy(
        deep=True
    )

    original_columns = list(
        df.columns
    )

    positive_before, negative_before = (
        validate_labels(df)
    )

    date_map = load_target_dates()

    SST_CACHE_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # ==================================================================
    # IDENTIFY REMAINING MISSING SST
    # ==================================================================

    banner(
        "3. IDENTIFYING REMAINING MISSING SST"
    )

    missing_indices = []

    for index in df.index:

        value = safe_float(
            df.at[
                index,
                "sst"
            ]
        )

        if pd.isna(value):

            missing_indices.append(
                index
            )

    initial_missing = len(
        missing_indices
    )

    print(
        f"Remaining missing SST: "
        f"{initial_missing}"
    )

    if initial_missing == 0:

        print(
            "No additional SST recovery required."
        )

        return 0

    # ==================================================================
    # LOAD STEP 40 QUERY LOG
    # ==================================================================

    banner(
        "4. READING STEP 40 FAILURE LOG"
    )

    if STEP40_QUERY_LOG.exists():

        previous_log = pd.read_csv(
            STEP40_QUERY_LOG,
            low_memory=False
        )

        print(
            f"Step 40 query-log rows: "
            f"{len(previous_log)}"
        )

        if "status" in previous_log.columns:

            print()
            print(
                "Step 40 failure summary:"
            )

            print(
                previous_log[
                    "status"
                ]
                .value_counts()
                .to_string()
            )

    else:

        previous_log = pd.DataFrame()

        print(
            "[INFO] Step 40 query log not found."
        )

    # ==================================================================
    # RECOVERY
    # ==================================================================

    banner(
        "5. ADDITIONAL REAL NOAA/OISST RECOVERY"
    )

    query_rows = []

    recovered_count = 0

    no_date_count = 0

    download_failures = 0

    source_failures = 0

    distance_failures = 0

    source_missing_count = 0

    recovered_distances = []

    for position, index in enumerate(
        missing_indices,
        start=1
    ):

        target_number = index + 1

        print()
        print(
            f"[{position}/{initial_missing}] "
            f"TARGET {target_number}"
        )

        target_lat = safe_float(
            df.at[
                index,
                lat_col
            ]
        )

        target_lon = safe_float(
            df.at[
                index,
                lon_col
            ]
        )

        if (
            pd.isna(target_lat)
            or
            pd.isna(target_lon)
        ):

            query_rows.append({

                "target_row":
                    target_number,

                "target_latitude":
                    target_lat,

                "target_longitude":
                    target_lon,

                "target_date":
                    "",

                "status":
                    "INVALID_TARGET_COORDINATES",

                "source_file":
                    "",

                "source_url":
                    "",

                "source_latitude":
                    np.nan,

                "source_longitude":
                    np.nan,

                "distance_km":
                    np.nan,

                "sst_value":
                    np.nan,

                "source_time":
                    "",

                "reason":
                    "INVALID_TARGET_COORDINATES"
            })

            continue

        target_dates = sorted(
            date_map.get(
                target_number,
                set()
            )
        )

        if not target_dates:

            no_date_count += 1

            print(
                "[NO MATCH] "
                "No real Step 32 target date."
            )

            query_rows.append({

                "target_row":
                    target_number,

                "target_latitude":
                    target_lat,

                "target_longitude":
                    target_lon,

                "target_date":
                    "",

                "status":
                    "NO_REAL_TARGET_DATE",

                "source_file":
                    "",

                "source_url":
                    "",

                "source_latitude":
                    np.nan,

                "source_longitude":
                    np.nan,

                "distance_km":
                    np.nan,

                "sst_value":
                    np.nan,

                "source_time":
                    "",

                "reason":
                    "NO_REAL_TARGET_DATE"
            })

            continue

        recovered = False

        # --------------------------------------------------------------
        # TRY ALL REAL DATES ASSOCIATED WITH THIS TARGET
        # --------------------------------------------------------------

        for target_date in target_dates:

            target_day = (
                pd.Timestamp(
                    target_date
                )
                .tz_convert("UTC")
                .normalize()
            )

            if target_day < SOURCE_START_DATE:

                query_rows.append({

                    "target_row":
                        target_number,

                    "target_latitude":
                        target_lat,

                    "target_longitude":
                        target_lon,

                    "target_date":
                        target_day.isoformat(),

                    "status":
                        "TARGET_DATE_BEFORE_SOURCE_START",

                    "source_file":
                        "",

                    "source_url":
                        "",

                    "source_latitude":
                        np.nan,

                    "source_longitude":
                        np.nan,

                    "distance_km":
                        np.nan,

                    "sst_value":
                        np.nan,

                    "source_time":
                        "",

                    "reason":
                        "TARGET_DATE_BEFORE_SOURCE_START"
                })

                continue

            cache_file = (
                build_cache_filename(
                    target_day
                )
            )

            source_url = (
                build_source_url(
                    target_day
                )
            )

            download_ok, download_status = (
                download_file(
                    source_url,
                    cache_file
                )
            )

            if not download_ok:

                download_failures += 1

                query_rows.append({

                    "target_row":
                        target_number,

                    "target_latitude":
                        target_lat,

                    "target_longitude":
                        target_lon,

                    "target_date":
                        target_day.isoformat(),

                    "status":
                        "DOWNLOAD_FAILED",

                    "source_file":
                        str(cache_file),

                    "source_url":
                        source_url,

                    "source_latitude":
                        np.nan,

                    "source_longitude":
                        np.nan,

                    "distance_km":
                        np.nan,

                    "sst_value":
                        np.nan,

                    "source_time":
                        "",

                    "reason":
                        download_status
                })

                continue

            result, status = (
                read_real_sst_value(
                    cache_file,
                    target_day,
                    target_lat,
                    target_lon
                )
            )

            source_latitude = (
                result.get(
                    "source_latitude",
                    np.nan
                )
                if result
                else np.nan
            )

            source_longitude = (
                result.get(
                    "source_longitude",
                    np.nan
                )
                if result
                else np.nan
            )

            distance_km = (
                result.get(
                    "distance_km",
                    np.nan
                )
                if result
                else np.nan
            )

            source_time = (
                result.get(
                    "source_time",
                    ""
                )
                if result
                else ""
            )

            source_value = (
                result.get(
                    "value",
                    np.nan
                )
                if result
                else np.nan
            )

            # ----------------------------------------------------------
            # DISTANCE FAILURE
            # ----------------------------------------------------------

            if status == (
                "SOURCE_DISTANCE_EXCEEDS_LIMIT"
            ):

                distance_failures += 1

                print(
                    f"[NO MATCH] "
                    f"distance={distance_km:.3f} km "
                    f"> {MAX_DISTANCE_KM} km"
                )

                query_rows.append({

                    "target_row":
                        target_number,

                    "target_latitude":
                        target_lat,

                    "target_longitude":
                        target_lon,

                    "target_date":
                        target_day.isoformat(),

                    "status":
                        status,

                    "source_file":
                        str(cache_file),

                    "source_url":
                        source_url,

                    "source_latitude":
                        source_latitude,

                    "source_longitude":
                        source_longitude,

                    "distance_km":
                        distance_km,

                    "sst_value":
                        np.nan,

                    "source_time":
                        source_time,

                    "reason":
                        status
                })

                continue

            # ----------------------------------------------------------
            # REAL SOURCE CELL MISSING
            # ----------------------------------------------------------

            if status == (
                "REAL_SST_VALUE_MISSING"
            ):

                source_missing_count += 1

                print(
                    "[NO MATCH] "
                    "Real NOAA grid cell contains "
                    "missing SST."
                )

                query_rows.append({

                    "target_row":
                        target_number,

                    "target_latitude":
                        target_lat,

                    "target_longitude":
                        target_lon,

                    "target_date":
                        target_day.isoformat(),

                    "status":
                        status,

                    "source_file":
                        str(cache_file),

                    "source_url":
                        source_url,

                    "source_latitude":
                        source_latitude,

                    "source_longitude":
                        source_longitude,

                    "distance_km":
                        distance_km,

                    "sst_value":
                        np.nan,

                    "source_time":
                        source_time,

                    "reason":
                        status
                })

                continue

            # ----------------------------------------------------------
            # OTHER FAILURE
            # ----------------------------------------------------------

            if (
                result is None
                or
                status != "REAL_SOURCE_MATCH"
            ):

                source_failures += 1

                print(
                    f"[NO MATCH] {status}"
                )

                query_rows.append({

                    "target_row":
                        target_number,

                    "target_latitude":
                        target_lat,

                    "target_longitude":
                        target_lon,

                    "target_date":
                        target_day.isoformat(),

                    "status":
                        status,

                    "source_file":
                        str(cache_file),

                    "source_url":
                        source_url,

                    "source_latitude":
                        source_latitude,

                    "source_longitude":
                        source_longitude,

                    "distance_km":
                        distance_km,

                    "sst_value":
                        np.nan,

                    "source_time":
                        source_time,

                    "reason":
                        status
                })

                continue

            # ----------------------------------------------------------
            # ACCEPT ONLY VALID REAL SST
            # ----------------------------------------------------------

            if pd.isna(source_value):

                source_missing_count += 1

                continue

            if (
                pd.isna(distance_km)
                or
                distance_km > MAX_DISTANCE_KM
            ):

                distance_failures += 1

                continue

            # ----------------------------------------------------------
            # WRITE RECOVERED VALUE
            # ----------------------------------------------------------

            df.at[
                index,
                "sst"
            ] = source_value

            recovered_count += 1

            recovered_distances.append(
                float(distance_km)
            )

            print(
                f"[RECOVERED]"
                f" target={target_number}"
                f" SST={source_value:.6f}"
                f" date={target_day.date()}"
                f" source_lat={source_latitude:.6f}"
                f" source_lon={source_longitude:.6f}"
                f" distance={distance_km:.3f} km"
            )

            query_rows.append({

                "target_row":
                    target_number,

                "target_latitude":
                    target_lat,

                "target_longitude":
                    target_lon,

                "target_date":
                    target_day.isoformat(),

                "status":
                    "REAL_SOURCE_MATCH",

                "source_file":
                    str(cache_file),

                "source_url":
                    source_url,

                "source_latitude":
                    source_latitude,

                "source_longitude":
                    source_longitude,

                "distance_km":
                    distance_km,

                "sst_value":
                    source_value,

                "source_time":
                    source_time,

                "sst_variable":
                    result.get(
                        "sst_variable",
                        ""
                    ),

                "sst_dimensions":
                    result.get(
                        "sst_dimensions",
                        ""
                    ),

                "reason":
                    "REAL_SOURCE_MATCH"
            })

            recovered = True

            break

        if not recovered:

            print(
                f"[NOT RECOVERED] "
                f"target={target_number}"
            )

        if REQUEST_DELAY_SECONDS > 0:

            time.sleep(
                REQUEST_DELAY_SECONDS
            )

    # ==================================================================
    # SAFETY VALIDATION
    # ==================================================================

    banner(
        "6. SCIENTIFIC SAFETY VALIDATION"
    )

    if len(df) != len(original_df):

        raise RuntimeError(
            "FAIL: Row count changed."
        )

    print(
        "[PASS] Row count preserved."
    )

    if list(df.columns) != original_columns:

        raise RuntimeError(
            "FAIL: Column structure changed."
        )

    print(
        "[PASS] Column structure preserved."
    )

    if not df[
        lat_col
    ].equals(
        original_df[
            lat_col
        ]
    ):

        raise RuntimeError(
            "FAIL: Latitude changed."
        )

    if not df[
        lon_col
    ].equals(
        original_df[
            lon_col
        ]
    ):

        raise RuntimeError(
            "FAIL: Longitude changed."
        )

    print(
        "[PASS] Coordinates preserved."
    )

    # --------------------------------------------------------------
    # LABELS
    # --------------------------------------------------------------

    if "sargassum_label" in original_df.columns:

        if not df[
            "sargassum_label"
        ].equals(
            original_df[
                "sargassum_label"
            ]
        ):

            raise RuntimeError(
                "FAIL: Labels changed."
            )

        print(
            "[PASS] Labels preserved."
        )

    # --------------------------------------------------------------
    # EXISTING SST
    # --------------------------------------------------------------

    existing_mask = (
        original_df[
            "sst"
        ].notna()
    )

    for index in original_df.index:

        if not existing_mask.loc[index]:

            continue

        old = safe_float(
            original_df.at[
                index,
                "sst"
            ]
        )

        new = safe_float(
            df.at[
                index,
                "sst"
            ]
        )

        if pd.isna(old) or pd.isna(new):

            raise RuntimeError(
                "FAIL: Existing SST became missing "
                f"at row {index + 1}."
            )

        if not np.isclose(
            old,
            new,
            rtol=0,
            atol=0
        ):

            raise RuntimeError(
                "FAIL: Existing SST changed "
                f"at row {index + 1}."
            )

    print(
        "[PASS] Existing SST values preserved."
    )

    # ==================================================================
    # FINAL STATUS
    # ==================================================================

    banner(
        "7. FINAL SST STATUS"
    )

    final_sst = pd.to_numeric(
        df[
            "sst"
        ],
        errors="coerce"
    )

    final_available = int(
        final_sst.notna().sum()
    )

    final_missing = int(
        final_sst.isna().sum()
    )

    infinite_count = int(
        np.isinf(
            final_sst.to_numpy(
                dtype=float
            )
        ).sum()
    )

    if infinite_count:

        raise RuntimeError(
            "Infinite SST values detected."
        )

    maximum_distance = (
        max(recovered_distances)
        if recovered_distances
        else None
    )

    print(
        f"Step 40 missing SST : "
        f"{initial_missing}"
    )

    print(
        f"Additional recovered: "
        f"{recovered_count}"
    )

    print(
        f"Final SST available : "
        f"{final_available}/{len(df)}"
    )

    print(
        f"Final SST missing   : "
        f"{final_missing}/{len(df)}"
    )

    # ==================================================================
    # SAVE DATASET
    # ==================================================================

    banner(
        "8. SAVING STEP 40.1 DATASET"
    )

    df.to_csv(
        OUTPUT_FILE,
        index=False
    )

    print(
        f"[SAVED] {OUTPUT_FILE}"
    )

    # ==================================================================
    # SAVE QUERY LOG
    # ==================================================================

    query_df = pd.DataFrame(
        query_rows
    )

    query_df.to_csv(
        QUERY_LOG_FILE,
        index=False
    )

    print(
        f"[SAVED] {QUERY_LOG_FILE}"
    )

    # ==================================================================
    # REPORT
    # ==================================================================

    report = pd.DataFrame([{

        "step":
            "40.1",

        "feature":
            "sst",

        "target_count":
            len(df),

        "step40_missing":
            initial_missing,

        "additional_real_sst_recovered":
            recovered_count,

        "final_sst_available":
            final_available,

        "final_sst_missing":
            final_missing,

        "targets_without_real_date":
            no_date_count,

        "download_failures":
            download_failures,

        "source_read_failures":
            source_failures,

        "source_distance_failures":
            distance_failures,

        "real_source_sst_missing":
            source_missing_count,

        "maximum_recovered_distance_km":
            maximum_distance,

        "maximum_allowed_distance_km":
            MAX_DISTANCE_KM,

        "synthetic_values":
            False,

        "interpolation":
            False,

        "imputation":
            False,

        "averaging":
            False,

        "guessed_dates":
            False,

        "date_shifting":
            False,

        "temporal_substitution":
            False,

        "labels_created":
            False,

        "negative_labels_created":
            False,

        "existing_sst_overwritten":
            False,

        "coordinates_modified":
            False,

        "ml_training":
            False
    }])

    report.to_csv(
        REPORT_FILE,
        index=False
    )

    print(
        f"[SAVED] {REPORT_FILE}"
    )

    # ==================================================================
    # STATUS JSON
    # ==================================================================

    status = {

        "step":
            "40.1",

        "step_name":
            "ADDITIONAL HISTORICAL SST RECOVERY",

        "timestamp_utc":
            utc_now(),

        "target_count":
            len(df),

        "step40_missing":
            initial_missing,

        "additional_real_sst_recovered":
            recovered_count,

        "final_sst_available":
            final_available,

        "final_sst_missing":
            final_missing,

        "download_failures":
            download_failures,

        "source_read_failures":
            source_failures,

        "source_distance_failures":
            distance_failures,

        "real_source_sst_missing":
            source_missing_count,

        "maximum_recovered_distance_km":
            maximum_distance,

        "maximum_allowed_distance_km":
            MAX_DISTANCE_KM,

        "positive_labels":
            positive_before,

        "negative_labels":
            negative_before,

        "scientific_safety": {

            "real_target_dates_only":
                True,

            "exact_target_day_required":
                True,

            "real_noaa_oisst_observations_only":
                True,

            "real_grid_cell_only":
                True,

            "maximum_distance_km":
                MAX_DISTANCE_KM,

            "interpolation":
                False,

            "imputation":
                False,

            "averaging":
                False,

            "synthetic_values":
                False,

            "guessed_dates":
                False,

            "date_shifting":
                False,

            "temporal_substitution":
                False,

            "missing_to_zero":
                False,

            "labels_created":
                False,

            "negative_labels_created":
                False,

            "coordinates_modified":
                False,

            "existing_sst_overwritten":
                False,

            "ml_training":
                False
        },

        "source": {

            "provider":
                "NOAA/NCEI",

            "dataset":
                "OISST v2.1",

            "product":
                "Daily AVHRR-only",

            "base_url":
                NOAA_BASE_URL,

            "cache_directory":
                str(
                    SST_CACHE_DIR
                )
        },

        "outputs": {

            "dataset":
                str(
                    OUTPUT_FILE
                ),

            "report":
                str(
                    REPORT_FILE
                ),

            "query_log":
                str(
                    QUERY_LOG_FILE
                ),

            "status":
                str(
                    STATUS_FILE
                )
        }
    }

    with open(
        STATUS_FILE,
        "w",
        encoding="utf-8"
    ) as handle:

        json.dump(
            status,
            handle,
            indent=2
        )

    print(
        f"[SAVED] {STATUS_FILE}"
    )

    # ==================================================================
    # FINAL
    # ==================================================================

    banner(
        "STEP 40.1 FINAL SCIENTIFIC STATUS"
    )

    print(
        f"Targets                 : {len(df)}"
    )

    print(
        f"Step 40 missing         : "
        f"{initial_missing}"
    )

    print(
        f"Additional SST recovered: "
        f"{recovered_count}"
    )

    print(
        f"Final SST available     : "
        f"{final_available}"
    )

    print(
        f"Final SST missing       : "
        f"{final_missing}"
    )

    print()

    print(
        "Existing SST preserved  : YES"
    )

    print(
        "Labels preserved        : YES"
    )

    print(
        "Coordinates preserved   : YES"
    )

    print(
        "Exact target date       : YES"
    )

    print(
        "Real NOAA/OISST only    : YES"
    )

    print(
        "Interpolation           : NO"
    )

    print(
        "Imputation              : NO"
    )

    print(
        "Averaging               : NO"
    )

    print(
        "Synthetic values        : NO"
    )

    print(
        "Date shifting           : NO"
    )

    print(
        "Temporal substitution   : NO"
    )

    print(
        "ML training             : NO"
    )

    print()

    if recovered_count > 0:

        print(
            "RESULT: ADDITIONAL REAL "
            "SST VALUES RECOVERED."
        )

    else:

        print(
            "RESULT: NO ADDITIONAL "
            "VALID REAL SST VALUES RECOVERED."
        )

        print(
            "Remaining missing SST "
            "values remain NaN."
        )

    print()

    print("=" * 70)

    print(
        "STEP 40.1 COMPLETE"
    )

    print("=" * 70)

    return 0


# ======================================================================
# ENTRY POINT
# ======================================================================

if __name__ == "__main__":

    try:

        sys.exit(
            main()
        )

    except KeyboardInterrupt:

        print(
            "\n[STOPPED] Step 40.1 interrupted."
        )

        sys.exit(1)

    except Exception as exc:

        print(
            "\n[ERROR] Step 40.1 failed:"
        )

        print(
            str(exc)
        )

        sys.exit(1)