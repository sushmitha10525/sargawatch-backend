"""
======================================================================
SARGAWATCH STEP 40
HISTORICAL SST ACQUISITION
======================================================================

PURPOSE
-------
Recover ONLY the currently missing SST values in the verified
Sargassum target dataset using REAL NOAA/NCEI OISST v2.1 daily
AVHRR-only NetCDF observations.

SCIENTIFIC SAFETY MODE
----------------------
1. Existing SST values are NEVER changed.
2. Existing labels are NEVER changed.
3. Existing coordinates are NEVER changed.
4. Existing row count is NEVER changed.
5. Only REAL target dates from Step 32 are accepted.
6. The NOAA source observation date MUST exactly match the target day.
7. Only REAL NOAA/NCEI OISST grid-cell values are accepted.
8. Nearest grid cell is used ONLY to select the actual source cell.
9. No interpolation is performed by this script.
10. No imputation is performed.
11. No averaging is performed.
12. No synthetic values are generated.
13. No guessed dates are used.
14. No date shifting is allowed.
15. Maximum source-target distance = 15 km.
16. Missing SST remains NaN if no valid real observation exists.
17. No labels are created.
18. No negative labels are created.
19. No ML training is performed.

NOAA/NCEI SOURCE
----------------
NOAA/NCEI OISST v2.1
Daily AVHRR-only NetCDF

Official source structure:

    OisstBase/NetCDF/V2.1/AVHRR/YYYYMM/
        oisst-avhrr-v02r01.YYYYMMDD.nc

KNOWN DATASET STRUCTURE
-----------------------
Typical file:

    time = 1
    zlev = 1
    lat  = 720
    lon  = 1440

SST:

    sst(time, zlev, lat, lon)

EXTRACTION:

    time -> 0
    zlev -> 0
    lat  -> nearest REAL source grid coordinate
    lon  -> nearest REAL source grid coordinate

IMPORTANT
---------
The script does NOT calculate a spatially interpolated SST.

It reads the SST value directly from one real NOAA/OISST grid cell.

OUTPUTS
-------
processed_data/

    step40_historical_sst_acquisition.csv
    step40_historical_sst_acquisition_report.csv
    step40_historical_sst_query_log.csv
    step40_historical_sst_status.json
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

STEP28_FILE = (
    PROCESSED_DIR
    / "step28_environmental_feature_recovery.csv"
)

STEP32_FILE = (
    PROCESSED_DIR
    / "step32_target_temporal_provenance.csv"
)

OUTPUT_FILE = (
    PROCESSED_DIR
    / "step40_historical_sst_acquisition.csv"
)

REPORT_FILE = (
    PROCESSED_DIR
    / "step40_historical_sst_acquisition_report.csv"
)

QUERY_LOG_FILE = (
    PROCESSED_DIR
    / "step40_historical_sst_query_log.csv"
)

STATUS_FILE = (
    PROCESSED_DIR
    / "step40_historical_sst_status.json"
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

# OISST v2.1 begins on 1981-09-01.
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
# LOAD STEP 28
# ======================================================================

def load_step28():

    banner(
        "1. LOADING STEP 28 DATASET"
    )

    if not STEP28_FILE.exists():

        raise FileNotFoundError(
            f"Step 28 file not found:\n{STEP28_FILE}"
        )

    df = pd.read_csv(
        STEP28_FILE,
        low_memory=False
    )

    print(
        f"Rows loaded: {len(df):,}"
    )

    if len(df) != EXPECTED_TARGET_COUNT:

        raise ValueError(
            f"Expected exactly "
            f"{EXPECTED_TARGET_COUNT} targets, "
            f"but found {len(df)}."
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
        f"Latitude column : {lat_col}"
    )

    print(
        f"Longitude column: {lon_col}"
    )

    print(
        f"SST available   : "
        f"{df['sst'].notna().sum()}"
    )

    print(
        f"SST missing     : "
        f"{df['sst'].isna().sum()}"
    )

    return df, lat_col, lon_col


# ======================================================================
# LOAD REAL TARGET DATES
# ======================================================================

def load_target_date_map():

    banner(
        "2. LOADING REAL TARGET DATES FROM STEP 32"
    )

    if not STEP32_FILE.exists():

        raise FileNotFoundError(
            f"Step 32 file not found:\n{STEP32_FILE}"
        )

    provenance = pd.read_csv(
        STEP32_FILE,
        low_memory=False
    )

    required_columns = [
        "target_row",
        "source_date_value",
        "source_date_parseable"
    ]

    for column in required_columns:

        if column not in provenance.columns:

            raise ValueError(
                f"Missing Step 32 column: {column}"
            )

    parseable_mask = (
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
        parseable_mask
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
        provenance["_parsed_date"]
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
        ].add(date_value)

    unique_dates = sorted(
        {
            date
            for dates in date_map.values()
            for date in dates
        }
    )

    print(
        f"Targets with real dates: "
        f"{len(date_map)}/{EXPECTED_TARGET_COUNT}"
    )

    print(
        f"Unique real dates: "
        f"{len(unique_dates)}"
    )

    if unique_dates:

        print(
            f"Earliest: {unique_dates[0]}"
        )

        print(
            f"Latest  : {unique_dates[-1]}"
        )

    return date_map


# ======================================================================
# NOAA FILE PATH
# ======================================================================

def build_cache_filename(target_date):

    date_text = (
        pd.Timestamp(target_date)
        .strftime("%Y%m%d")
    )

    return (
        SST_CACHE_DIR
        /
        f"oisst-avhrr-v02r01.{date_text}.nc"
    )


def build_source_url(target_date):

    ts = pd.Timestamp(target_date)

    date_text = ts.strftime("%Y%m%d")

    year_month = ts.strftime("%Y%m")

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
            "NOAA-OISST-historical-acquisition"
    }

    for attempt in range(
        1,
        MAX_REQUEST_RETRIES + 1
    ):

        try:

            print(
                f"[DOWNLOAD] {output_path.name} "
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
                    "Response is unexpectedly small; "
                    "possible error page."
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
                f"[DOWNLOADED] {output_path.name}"
            )

            return True, "DOWNLOADED"

        except Exception as exc:

            print(
                f"[WARNING] Download failed: {exc}"
            )

            if attempt < MAX_REQUEST_RETRIES:

                time.sleep(
                    attempt
                )

    return False, "DOWNLOAD_FAILED"


# ======================================================================
# OPEN DATASET
# ======================================================================

def open_oisst_dataset(source_path):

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
# READ REAL SST
# ======================================================================

def read_real_sst_value(
    source_path,
    target_date,
    target_lat,
    target_lon
):

    """
    Read exactly ONE real SST value from ONE NOAA/OISST grid cell.

    No interpolation.
    No averaging.
    No imputation.
    """

    ds = None

    try:

        ds = open_oisst_dataset(
            source_path
        )

        # --------------------------------------------------------------
        # SST VARIABLE
        # --------------------------------------------------------------

        sst_name = find_sst_variable(
            ds
        )

        if sst_name is None:

            return None, "MISSING_SST_VARIABLE"

        sst = ds[
            sst_name
        ]

        # --------------------------------------------------------------
        # STRICT DIMENSION REQUIREMENTS
        # --------------------------------------------------------------

        required_dimensions = [
            "time",
            "zlev",
            "lat",
            "lon"
        ]

        unresolved = [
            dim
            for dim in required_dimensions
            if dim not in sst.dims
        ]

        if unresolved:

            return (
                None,
                "MISSING_SST_DIMENSIONS:"
                + ",".join(unresolved)
            )

        # --------------------------------------------------------------
        # COORDINATES
        # --------------------------------------------------------------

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

        # --------------------------------------------------------------
        # EXACT SOURCE DATE CHECK
        # --------------------------------------------------------------

        source_time = parse_date(
            time_values[0]
        )

        target_day = (
            pd.Timestamp(target_date)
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

        # --------------------------------------------------------------
        # SOURCE GRID CELL
        # --------------------------------------------------------------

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

            return None, "INVALID_SOURCE_COORDINATE"

        source_lon = source_lon_0360

        if source_lon > 180:

            source_lon -= 360

        # --------------------------------------------------------------
        # DISTANCE
        # --------------------------------------------------------------

        distance_km = haversine_km(
            target_lat,
            target_lon,
            source_lat,
            source_lon
        )

        if pd.isna(distance_km):

            return None, "INVALID_DISTANCE"

        # Return source metadata even if distance fails.
        source_metadata = {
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
                source_metadata,
                "SOURCE_DISTANCE_EXCEEDS_LIMIT"
            )

        # --------------------------------------------------------------
        # STRICT INDEX SELECTION
        # --------------------------------------------------------------

        indexers = {
            "time": 0,
            "zlev": 0,
            "lat": lat_index,
            "lon": lon_index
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
                source_metadata,
                "REAL_SST_VALUE_MISSING"
            )

        source_metadata[
            "value"
        ] = value

        return (
            source_metadata,
            "REAL_SOURCE_MATCH"
        )

    except Exception as exc:

        return (
            None,
            "SOURCE_READ_ERROR: "
            + str(exc)
        )

    finally:

        if ds is not None:

            try:
                ds.close()
            except Exception:
                pass


# ======================================================================
# LABEL SAFETY
# ======================================================================

def validate_labels(df):

    if "sargassum_label" not in df.columns:

        return {
            "present": False,
            "positive": None,
            "negative": None
        }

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

    return {
        "present": True,
        "positive":
            int((labels == 1).sum()),
        "negative":
            int((labels == 0).sum())
    }


# ======================================================================
# MAIN
# ======================================================================

def main():

    banner(
        "SARGAWATCH STEP 40"
        "\nREAL HISTORICAL SST ACQUISITION"
    )

    print(
        """
SCIENTIFIC SAFETY MODE

  REAL Step 32 dates only
  REAL NOAA/NCEI OISST observations only
  EXACT target day required
  REAL source grid cell only
  Maximum distance = 15 km

  Existing SST preserved
  Existing labels preserved
  Coordinates preserved
  Row count preserved

  No interpolation
  No imputation
  No averaging
  No synthetic values
  No guessed dates
  No date shifting
  No missing -> zero
  No label creation
  No negative-label creation
  No ML training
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

    df, lat_col, lon_col = load_step28()

    original_df = df.copy(
        deep=True
    )

    original_columns = list(
        df.columns
    )

    label_snapshot = validate_labels(
        df
    )

    date_map = load_target_date_map()

    SST_CACHE_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # ==================================================================
    # IDENTIFY MISSING SST
    # ==================================================================

    banner(
        "3. IDENTIFYING MISSING SST VALUES"
    )

    missing_indices = [
        index
        for index in df.index
        if pd.isna(
            safe_float(
                df.at[
                    index,
                    "sst"
                ]
            )
        )
    ]

    print(
        f"Missing SST targets: "
        f"{len(missing_indices)}"
    )

    if len(missing_indices) != 26:

        print(
            "[INFO] Current missing count is "
            f"{len(missing_indices)}, not 26."
        )

    # ==================================================================
    # RECOVERY
    # ==================================================================

    banner(
        "4. REAL NOAA/NCEI OISST RECOVERY"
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
            f"[{position}/{len(missing_indices)}] "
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
                "[NO MATCH] No real Step 32 date."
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

            cache_file = build_cache_filename(
                target_day
            )

            source_url = build_source_url(
                target_day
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
            # MISSING REAL VALUE
            # ----------------------------------------------------------

            if status == (
                "REAL_SST_VALUE_MISSING"
            ):

                source_missing_count += 1

                print(
                    "[NO MATCH] Real source grid cell "
                    "contains missing SST."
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
            # FINAL VALUE VALIDATION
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
            # ACCEPT REAL SST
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

            # IMPORTANT:
            # Stop immediately after one valid real observation.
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
        "5. SCIENTIFIC SAFETY VALIDATION"
    )

    # Row count
    if len(df) != len(original_df):

        raise RuntimeError(
            "FAIL: Row count changed."
        )

    print(
        "[PASS] Row count preserved."
    )

    # Columns
    if list(df.columns) != original_columns:

        raise RuntimeError(
            "FAIL: Column structure changed."
        )

    print(
        "[PASS] Column structure preserved."
    )

    # Coordinates
    if not df[lat_col].equals(
        original_df[lat_col]
    ):

        raise RuntimeError(
            "FAIL: Latitude changed."
        )

    if not df[lon_col].equals(
        original_df[lon_col]
    ):

        raise RuntimeError(
            "FAIL: Longitude changed."
        )

    print(
        "[PASS] Coordinates preserved."
    )

    # Labels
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

    # Existing SST
    existing_mask = (
        original_df["sst"].notna()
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
                f"FAIL: Existing SST missing "
                f"after Step 40 at row {index + 1}."
            )

        if not np.isclose(
            old,
            new,
            rtol=0,
            atol=0
        ):

            raise RuntimeError(
                f"FAIL: Existing SST changed "
                f"at row {index + 1}."
            )

    print(
        "[PASS] Existing SST values preserved."
    )

    # ==================================================================
    # FINAL SST STATUS
    # ==================================================================

    banner(
        "6. FINAL SST STATUS"
    )

    final_sst = pd.to_numeric(
        df["sst"],
        errors="coerce"
    )

    initial_available = int(
        original_df["sst"].notna().sum()
    )

    initial_missing = int(
        original_df["sst"].isna().sum()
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
            "Infinite SST value detected."
        )

    maximum_distance = (
        max(recovered_distances)
        if recovered_distances
        else None
    )

    print(
        f"Initial SST available : "
        f"{initial_available}/{len(df)}"
    )

    print(
        f"Initial SST missing   : "
        f"{initial_missing}/{len(df)}"
    )

    print(
        f"Recovered real SST   : "
        f"{recovered_count}"
    )

    print(
        f"Final SST available   : "
        f"{final_available}/{len(df)}"
    )

    print(
        f"Final SST missing     : "
        f"{final_missing}/{len(df)}"
    )

    # ==================================================================
    # SAVE DATASET
    # ==================================================================

    banner(
        "7. SAVING STEP 40 DATASET"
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
    # LABEL COUNTS
    # ==================================================================

    if "sargassum_label" in df.columns:

        labels = pd.to_numeric(
            df[
                "sargassum_label"
            ],
            errors="coerce"
        )

        positive_count = int(
            (labels == 1).sum()
        )

        negative_count = int(
            (labels == 0).sum()
        )

    else:

        positive_count = None
        negative_count = None

    # ==================================================================
    # REPORT
    # ==================================================================

    report = pd.DataFrame([{

        "step":
            40,

        "feature":
            "sst",

        "target_count":
            len(df),

        "initial_sst_available":
            initial_available,

        "initial_sst_missing":
            initial_missing,

        "recovered_real_sst_values":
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

        "step": 40,

        "step_name":
            "HISTORICAL SST ACQUISITION",

        "timestamp_utc":
            utc_now(),

        "target_count":
            len(df),

        "targets_with_real_dates":
            len(date_map),

        "initial_sst_available":
            initial_available,

        "initial_sst_missing":
            initial_missing,

        "recovered_real_sst_values":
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
            positive_count,

        "negative_labels":
            negative_count,

        "scientific_safety": {

            "real_target_dates_only":
                True,

            "exact_target_day_required":
                True,

            "real_noaa_oisst_observations_only":
                True,

            "real_grid_cell_only":
                True,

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
                str(SST_CACHE_DIR),

            "source_start":
                str(SOURCE_START_DATE)
        },

        "outputs": {

            "dataset":
                str(OUTPUT_FILE),

            "report":
                str(REPORT_FILE),

            "query_log":
                str(QUERY_LOG_FILE),

            "status":
                str(STATUS_FILE)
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
        "STEP 40 FINAL SCIENTIFIC STATUS"
    )

    print(
        f"Targets                  : {len(df)}"
    )

    print(
        f"Initial SST available    : "
        f"{initial_available}"
    )

    print(
        f"Initial SST missing      : "
        f"{initial_missing}"
    )

    print(
        f"Real SST recovered       : "
        f"{recovered_count}"
    )

    print(
        f"Final SST available      : "
        f"{final_available}"
    )

    print(
        f"Final SST missing        : "
        f"{final_missing}"
    )

    print()

    print(
        "Existing SST preserved   : YES"
    )

    print(
        "Existing labels preserved: YES"
    )

    print(
        "Coordinates preserved    : YES"
    )

    print(
        "Exact target date        : YES"
    )

    print(
        "Interpolation            : NO"
    )

    print(
        "Imputation               : NO"
    )

    print(
        "Averaging                : NO"
    )

    print(
        "Synthetic values         : NO"
    )

    print(
        "Guessed dates            : NO"
    )

    print(
        "Labels created           : NO"
    )

    print(
        "Negative labels created : NO"
    )

    print(
        "ML training              : NO"
    )

    print()

    if recovered_count > 0:

        print(
            "RESULT: REAL HISTORICAL "
            "SST VALUES RECOVERED."
        )

    else:

        print(
            "RESULT: NO ACCEPTABLE REAL "
            "HISTORICAL SST VALUES RECOVERED."
        )

        print(
            "Missing SST values remain NaN."
        )

    print()

    print(
        "=" * 70
    )

    print(
        "STEP 40 COMPLETE"
    )

    print(
        "=" * 70
    )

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
            "\n[STOPPED] Step 40 interrupted."
        )

        sys.exit(1)

    except Exception as exc:

        print(
            "\n[ERROR] Step 40 failed:"
        )

        print(
            str(exc)
        )

        sys.exit(1)