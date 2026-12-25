"""
======================================================================
SARGAWATCH STEP 43.2
TARGETED NEGATIVE SOURCE AVAILABILITY DIAGNOSTIC
======================================================================

PURPOSE
-------
Diagnose exactly why the two verified GBIF ABSENT records still have
missing environmental features after Step 43.1.

THIS STEP DOES NOT:
    - create labels
    - change labels
    - create negative labels
    - fill missing values
    - interpolate
    - impute
    - use nearest-neighbour filling
    - increase the 15 km distance rule
    - modify Step 39
    - modify Step 40
    - modify Step 42.3
    - modify Step 43.1
    - train ML

NEGATIVE RECORD SOURCE:
    Step 42.3 verified explicit GBIF ABSENT records

TARGETS:
    2028081916
    2028081965

REAL ENVIRONMENTAL SOURCES
--------------------------
SST:
    NOAA/NCEI OISST v2.1 daily AVHRR NetCDF
    Exact target date

Kd_490:
    NASA Aqua MODIS daily Kd490 ERDDAP
    Exact target date

Current speed:
    OSCAR 5-day surface current ERDDAP
    Real observation within +/- 3 days

SPATIAL RULE
------------
Maximum source-target distance = 15 km.

IMPORTANT:
    Distance is used only to test eligibility.

OUTPUT
------
processed_data/
    step43_2_negative_source_availability_diagnostic.csv
    step43_2_negative_source_availability_samples.csv
    step43_2_negative_source_availability_query_log.csv
    step43_2_negative_source_availability_status.json
======================================================================
"""

from pathlib import Path
from datetime import datetime, timezone
from io import StringIO
import json
import math
import sys
import time

import numpy as np
import pandas as pd
import requests
import xarray as xr


# ======================================================================
# PATHS
# ======================================================================

BASE_DIR = Path(__file__).resolve().parent
PROCESSED_DIR = BASE_DIR / "processed_data"

STEP42_3_FILE = (
    PROCESSED_DIR
    / "step42_3_verified_gbif_negative_labels.csv"
)

STEP43_1_FILE = (
    PROCESSED_DIR
    / "step43_1_negative_targeted_source_recovery.csv"
)

OUTPUT_FILE = (
    PROCESSED_DIR
    / "step43_2_negative_source_availability_diagnostic.csv"
)

SAMPLE_FILE = (
    PROCESSED_DIR
    / "step43_2_negative_source_availability_samples.csv"
)

QUERY_LOG_FILE = (
    PROCESSED_DIR
    / "step43_2_negative_source_availability_query_log.csv"
)

STATUS_FILE = (
    PROCESSED_DIR
    / "step43_2_negative_source_availability_status.json"
)

SST_CACHE_DIR = (
    BASE_DIR
    / "datasets"
    / "sst"
    / "historical_oisst"
)


# ======================================================================
# SCIENTIFIC CONFIGURATION
# ======================================================================

MAX_DISTANCE_KM = 15.0

CURRENT_DATE_TOLERANCE_DAYS = 3

REQUEST_TIMEOUT_SECONDS = 90

MAX_REQUEST_RETRIES = 2

REQUEST_DELAY_SECONDS = 0.10

PROJECT_MIN_LAT = -40.0
PROJECT_MAX_LAT = 30.0

PROJECT_MIN_LON = 40.0
PROJECT_MAX_LON = 120.0


# ======================================================================
# REAL SOURCES
# ======================================================================

KDSOURCE = {
    "server":
        "https://oceanwatch.pifsc.noaa.gov/erddap",
    "dataset":
        "aqua_kd490_1d_2018_0",
    "variable":
        "Kd_490",
}


CURRENTSOURCE = {
    "server":
        "https://oceanwatch.pifsc.noaa.gov/erddap",
    "dataset":
        "yearly_336c_0b32_9cd3",
    "u":
        "u",
    "v":
        "v",
    "depth":
        15,
}


NCEI_SST_BASE = (
    "https://www.ncei.noaa.gov/thredds/fileServer/"
    "OisstBase/NetCDF/V2.1/AVHRR"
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
    return datetime.now(timezone.utc).isoformat()


def normalize_name(value):
    return (
        str(value)
        .strip()
        .lower()
        .replace("-", "_")
        .replace(" ", "_")
    )


def find_column(df, candidates):
    mapping = {
        normalize_name(column): column
        for column in df.columns
    }

    for candidate in candidates:
        key = normalize_name(candidate)

        if key in mapping:
            return mapping[key]

    return None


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
            utc=True,
            format="mixed",
        )

    except Exception:
        return pd.NaT


def haversine_km(lat1, lon1, lat2, lon2):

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
        math.sin(dlat / 2) ** 2
        +
        math.cos(lat1)
        *
        math.cos(lat2)
        *
        math.sin(dlon / 2) ** 2
    )

    c = (
        2
        *
        math.asin(
            min(
                1.0,
                math.sqrt(a)
            )
        )
    )

    return 6371.0088 * c


def convert_lon_0_360(lon):
    lon = float(lon)

    while lon < 0:
        lon += 360.0

    while lon >= 360:
        lon -= 360.0

    return lon


def convert_lon_20_420(lon):
    lon = float(lon)

    while lon < 20:
        lon += 360.0

    while lon > 420:
        lon -= 360.0

    return lon


def nearest_index(values, target):
    arr = np.asarray(values, dtype=float)

    if arr.size == 0:
        return None

    differences = np.abs(arr - float(target))

    index = int(
        np.nanargmin(differences)
    )

    return index


# ======================================================================
# LOAD VERIFIED NEGATIVES
# ======================================================================

def load_verified_negatives():

    banner(
        "1. LOADING STEP 42.3 VERIFIED NEGATIVES"
    )

    if not STEP42_3_FILE.exists():

        raise FileNotFoundError(
            f"Step 42.3 file not found:\n"
            f"{STEP42_3_FILE}"
        )

    df = pd.read_csv(
        STEP42_3_FILE,
        low_memory=False
    )

    print(
        f"Rows loaded: {len(df)}"
    )

    id_col = find_column(
        df,
        [
            "key",
            "gbifID",
            "identifier",
            "occurrenceID"
        ]
    )

    lat_col = find_column(
        df,
        [
            "decimalLatitude",
            "latitude",
            "_latitude"
        ]
    )

    lon_col = find_column(
        df,
        [
            "decimalLongitude",
            "longitude",
            "_longitude"
        ]
    )

    date_col = find_column(
        df,
        [
            "eventDate",
            "_event_date",
            "date"
        ]
    )

    status_col = find_column(
        df,
        [
            "occurrenceStatus",
            "negative_verification"
        ]
    )

    label_col = find_column(
        df,
        [
            "sargassum_label"
        ]
    )

    if lat_col is None:
        raise ValueError(
            "Negative latitude column not found."
        )

    if lon_col is None:
        raise ValueError(
            "Negative longitude column not found."
        )

    if date_col is None:
        raise ValueError(
            "Negative event date column not found."
        )

    if status_col is None:
        raise ValueError(
            "Negative verification/status column not found."
        )

    if label_col is None:
        raise ValueError(
            "sargassum_label column not found."
        )

    df["_negative_id"] = (
        df[id_col].astype(str)
        if id_col is not None
        else df.index.astype(str)
    )

    df["_latitude"] = pd.to_numeric(
        df[lat_col],
        errors="coerce"
    )

    df["_longitude"] = pd.to_numeric(
        df[lon_col],
        errors="coerce"
    )

    df["_event_date"] = df[date_col].apply(
        parse_date
    )

    df["_label"] = pd.to_numeric(
        df[label_col],
        errors="coerce"
    )

    status_text = (
        df[status_col]
        .astype(str)
        .str.strip()
        .str.upper()
    )

    verified = df.loc[
        (status_text == "ABSENT")
        &
        (df["_label"] == 0)
    ].copy()

    if verified.empty:

        raise ValueError(
            "No verified class-0 GBIF ABSENT records found."
        )

    print(
        f"Verified negative rows: {len(verified)}"
    )

    for _, row in verified.iterrows():

        print(
            f"  negative={row['_negative_id']} "
            f"lat={row['_latitude']} "
            f"lon={row['_longitude']} "
            f"date={row['_event_date']}"
        )

    return verified


# ======================================================================
# LOAD STEP 43.1
# ======================================================================

def load_step43_1():

    banner(
        "2. LOADING STEP 43.1"
    )

    if not STEP43_1_FILE.exists():

        print(
            "[INFO] Step 43.1 file not found."
        )

        return None

    df = pd.read_csv(
        STEP43_1_FILE,
        low_memory=False
    )

    print(
        f"Step 43.1 rows: {len(df)}"
    )

    for feature in [
        "chlorophyll",
        "sst",
        "current_speed",
        "Kd_490"
    ]:

        if feature in df.columns:

            available = int(
                pd.to_numeric(
                    df[feature],
                    errors="coerce"
                )
                .notna()
                .sum()
            )

            print(
                f"{feature:<18}"
                f"available={available}"
            )

    return df


# ======================================================================
# SST FILE
# ======================================================================

def sst_file_for_date(target_date):

    day = parse_date(
        target_date
    )

    if pd.isna(day):
        return None

    date_text = day.strftime(
        "%Y%m%d"
    )

    filename = (
        "oisst-avhrr-v02r01."
        f"{date_text}.nc"
    )

    return SST_CACHE_DIR / filename


def sst_url_for_date(target_date):

    day = parse_date(
        target_date
    )

    if pd.isna(day):
        return None

    year = day.strftime(
        "%Y"
    )

    year_month = day.strftime(
        "%Y%m"
    )

    date_text = day.strftime(
        "%Y%m%d"
    )

    return (
        f"{NCEI_SST_BASE}/"
        f"{year}/{year_month}/"
        f"oisst-avhrr-v02r01."
        f"{date_text}.nc"
    )


def download_sst_if_needed(target_date):

    path = sst_file_for_date(
        target_date
    )

    url = sst_url_for_date(
        target_date
    )

    if path is None or url is None:
        return None, "INVALID_DATE"

    SST_CACHE_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    if path.exists():

        print(
            f"[SST CACHE] {path.name}"
        )

        return path, "CACHE"

    for attempt in range(
        1,
        MAX_REQUEST_RETRIES + 1
    ):

        try:

            print(
                f"[SST DOWNLOAD] "
                f"{path.name} "
                f"(attempt {attempt}/"
                f"{MAX_REQUEST_RETRIES})"
            )

            response = requests.get(
                url,
                timeout=REQUEST_TIMEOUT_SECONDS,
                headers={
                    "User-Agent":
                        "SARGAWATCH/1.0"
                }
            )

            response.raise_for_status()

            path.write_bytes(
                response.content
            )

            print(
                f"[SST DOWNLOADED] {path}"
            )

            return path, "DOWNLOADED"

        except Exception as exc:

            print(
                f"[WARNING] SST download failed: "
                f"{exc}"
            )

            if attempt < MAX_REQUEST_RETRIES:

                time.sleep(
                    attempt
                )

    return None, "REQUEST_FAILED"


# ======================================================================
# SST DIAGNOSTIC
# ======================================================================

def diagnose_sst(
    target_date,
    target_lat,
    target_lon
):

    result = {
        "feature": "sst",
        "source_dataset":
            "NOAA/NCEI OISST v2.1",
        "target_date":
            str(target_date),
        "target_latitude":
            target_lat,
        "target_longitude":
            target_lon,
        "source_rows":
            np.nan,
        "valid_values":
            np.nan,
        "candidate_min_distance_km":
            np.nan,
        "nearest_grid_latitude":
            np.nan,
        "nearest_grid_longitude":
            np.nan,
        "nearest_grid_distance_km":
            np.nan,
        "nearest_grid_raw_value":
            np.nan,
        "nearest_grid_is_valid":
            False,
        "nearest_valid_latitude":
            np.nan,
        "nearest_valid_longitude":
            np.nan,
        "nearest_valid_distance_km":
            np.nan,
        "nearest_valid_value":
            np.nan,
        "diagnosis":
            "",
        "source_file":
            "",
    }

    path, status = download_sst_if_needed(
        target_date
    )

    if path is None:

        result["diagnosis"] = (
            "SST_SOURCE_DOWNLOAD_FAILED"
        )

        return result, []

    result["source_file"] = str(
        path
    )

    try:

        ds = xr.open_dataset(
            path
        )

    except Exception as exc:

        result["diagnosis"] = (
            "SST_NETCDF_OPEN_FAILED:"
            f"{exc}"
        )

        return result, []

    try:

        if "sst" not in ds:

            result["diagnosis"] = (
                "SST_VARIABLE_NOT_FOUND"
            )

            return result, []

        sst = ds["sst"]

        if "time" in sst.dims:
            sst = sst.isel(time=0)

        if "zlev" in sst.dims:
            sst = sst.isel(zlev=0)

        if "lat" not in sst.coords:
            result["diagnosis"] = (
                "SST_LAT_COORDINATE_NOT_FOUND"
            )

            return result, []

        if "lon" not in sst.coords:
            result["diagnosis"] = (
                "SST_LON_COORDINATE_NOT_FOUND"
            )

            return result, []

        lat_values = np.asarray(
            sst["lat"].values,
            dtype=float
        )

        lon_values = np.asarray(
            sst["lon"].values,
            dtype=float
        )

        target_lon_360 = (
            convert_lon_0_360(
                target_lon
            )
        )

        lat_index = nearest_index(
            lat_values,
            target_lat
        )

        lon_index = nearest_index(
            lon_values,
            target_lon_360
        )

        if (
            lat_index is None
            or
            lon_index is None
        ):

            result["diagnosis"] = (
                "SST_GRID_INDEX_NOT_FOUND"
            )

            return result, []

        nearest_lat = float(
            lat_values[lat_index]
        )

        nearest_lon = float(
            lon_values[lon_index]
        )

        nearest_distance = (
            haversine_km(
                target_lat,
                target_lon,
                nearest_lat,
                nearest_lon
            )
        )

        raw_value = sst.isel(
            lat=lat_index,
            lon=lon_index
        ).values

        raw_value = np.asarray(
            raw_value
        ).squeeze()

        raw_value_float = (
            safe_float(
                raw_value
            )
        )

        result[
            "nearest_grid_latitude"
        ] = nearest_lat

        result[
            "nearest_grid_longitude"
        ] = nearest_lon

        result[
            "nearest_grid_distance_km"
        ] = nearest_distance

        result[
            "nearest_grid_raw_value"
        ] = raw_value_float

        valid_nearest = (
            pd.notna(
                raw_value_float
            )
            and
            raw_value_float >
            -4.0
        )

        result[
            "nearest_grid_is_valid"
        ] = bool(
            valid_nearest
        )

        sample_rows = []

        result[
            "source_rows"
        ] = int(
            len(lat_values)
            *
            len(lon_values)
        )

        valid_count = 0

        best_valid = None

        # Inspect real source cells inside a 15 km bounding area.
        lat_delta = 0.20
        lon_delta = 0.25

        lat_mask = (
            np.abs(
                lat_values
                -
                float(target_lat)
            )
            <= lat_delta
        )

        lon_mask = (
            np.abs(
                lon_values
                -
                target_lon_360
            )
            <= lon_delta
        )

        lat_indices = np.where(
            lat_mask
        )[0]

        lon_indices = np.where(
            lon_mask
        )[0]

        if (
            len(lat_indices) == 0
            or
            len(lon_indices) == 0
        ):

            result["diagnosis"] = (
                "SST_NO_GRID_CELLS_IN_LOCAL_WINDOW"
            )

            return result, sample_rows

        for li in lat_indices:

            for loi in lon_indices:

                source_lat = float(
                    lat_values[li]
                )

                source_lon_360 = float(
                    lon_values[loi]
                )

                distance = (
                    haversine_km(
                        target_lat,
                        target_lon,
                        source_lat,
                        source_lon_360
                    )
                )

                if pd.isna(distance):
                    continue

                raw = sst.isel(
                    lat=li,
                    lon=loi
                ).values

                raw = np.asarray(
                    raw
                ).squeeze()

                value = safe_float(
                    raw
                )

                valid = (
                    pd.notna(value)
                    and
                    value > -4.0
                )

                if distance <= MAX_DISTANCE_KM:

                    if valid:
                        valid_count += 1

                        if (
                            best_valid is None
                            or
                            distance
                            <
                            best_valid[
                                "distance"
                            ]
                        ):

                            best_valid = {
                                "distance":
                                    distance,
                                "lat":
                                    source_lat,
                                "lon":
                                    source_lon_360,
                                "value":
                                    value
                            }

                    if len(sample_rows) < 50:

                        sample_rows.append(
                            {
                                "feature":
                                    "sst",
                                "target_date":
                                    str(
                                        target_date
                                    ),
                                "target_latitude":
                                    target_lat,
                                "target_longitude":
                                    target_lon,
                                "source_latitude":
                                    source_lat,
                                "source_longitude":
                                    source_lon_360,
                                "distance_km":
                                    distance,
                                "raw_value":
                                    value,
                                "valid_value":
                                    bool(valid)
                            }
                        )

        result["valid_values"] = int(
            valid_count
        )

        if best_valid is None:

            if (
                pd.notna(
                    result[
                        "nearest_grid_distance_km"
                    ]
                )
                and
                result[
                    "nearest_grid_distance_km"
                ]
                >
                MAX_DISTANCE_KM
            ):

                result["diagnosis"] = (
                    "SST_NEAREST_GRID_OUTSIDE_15KM"
                )

            else:

                result["diagnosis"] = (
                    "SST_NO_VALID_VALUE_WITHIN_15KM"
                )

        else:

            result[
                "nearest_valid_latitude"
            ] = best_valid["lat"]

            result[
                "nearest_valid_longitude"
            ] = best_valid["lon"]

            result[
                "nearest_valid_distance_km"
            ] = best_valid["distance"]

            result[
                "nearest_valid_value"
            ] = best_valid["value"]

            result["diagnosis"] = (
                "SST_VALID_SOURCE_CELL_AVAILABLE"
            )

        return result, sample_rows

    finally:

        ds.close()


# ======================================================================
# ERDDAP REQUEST
# ======================================================================

def request_csv(url):

    headers = {
        "User-Agent":
            "SARGAWATCH/1.0 diagnostic"
    }

    for attempt in range(
        1,
        MAX_REQUEST_RETRIES + 1
    ):

        try:

            response = requests.get(
                url,
                headers=headers,
                timeout=REQUEST_TIMEOUT_SECONDS
            )

            response.raise_for_status()

            return (
                response.text,
                "SUCCESS"
            )

        except Exception as exc:

            print(
                f"[WARNING] ERDDAP request failed "
                f"(attempt {attempt}/"
                f"{MAX_REQUEST_RETRIES}): "
                f"{exc}"
            )

            if attempt < MAX_REQUEST_RETRIES:

                time.sleep(
                    attempt
                )

    return (
        None,
        "REQUEST_FAILED"
    )


def parse_csv(text):

    if text is None:
        return None

    if not text.strip():
        return None

    try:

        return pd.read_csv(
            StringIO(text)
        )

    except Exception:

        return None


# ======================================================================
# KD490 DIAGNOSTIC
# ======================================================================

def diagnose_kd490(
    target_date,
    target_lat,
    target_lon
):

    target_day = parse_date(
        target_date
    ).normalize()

    lon = convert_lon_0_360(
        target_lon
    )

    min_lat = max(
        -90,
        target_lat - 0.25
    )

    max_lat = min(
        90,
        target_lat + 0.25
    )

    min_lon = lon - 0.25
    max_lon = lon + 0.25

    date_text = target_day.strftime(
        "%Y-%m-%dT00:00:00Z"
    )

    expression = (
        "Kd_490"
        f"[({date_text}):({date_text})]"
        f"[({min_lat}):({max_lat})]"
        f"[({min_lon}):({max_lon})]"
    )

    url = (
        f"{KDSOURCE['server']}"
        "/griddap/"
        f"{KDSOURCE['dataset']}"
        ".csv?"
        f"{expression}"
    )

    text, status = request_csv(
        url
    )

    base = {
        "feature":
            "Kd_490",
        "source_dataset":
            KDSOURCE["dataset"],
        "target_date":
            str(target_date),
        "target_latitude":
            target_lat,
        "target_longitude":
            target_lon,
        "source_rows":
            0,
        "valid_values":
            0,
        "nearest_source_latitude":
            np.nan,
        "nearest_source_longitude":
            np.nan,
        "nearest_source_distance_km":
            np.nan,
        "nearest_valid_value":
            np.nan,
        "diagnosis":
            "",
        "query_url":
            url,
    }

    if status != "SUCCESS":

        base["diagnosis"] = (
            "KD490_REQUEST_FAILED"
        )

        return base, []

    df = parse_csv(
        text
    )

    if df is None or df.empty:

        base["diagnosis"] = (
            "KD490_NO_SOURCE_ROWS"
        )

        return base, []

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
            "lon"
        ]
    )

    value_col = find_column(
        df,
        [
            "Kd_490",
            "kd490",
            "kd_490"
        ]
    )

    time_col = find_column(
        df,
        [
            "time",
            "date",
            "datetime"
        ]
    )

    base[
        "source_rows"
    ] = int(
        len(df)
    )

    if (
        lat_col is None
        or
        lon_col is None
        or
        value_col is None
    ):

        base["diagnosis"] = (
            "KD490_REQUIRED_COLUMNS_MISSING"
        )

        return base, []

    df["_lat"] = pd.to_numeric(
        df[lat_col],
        errors="coerce"
    )

    df["_lon"] = pd.to_numeric(
        df[lon_col],
        errors="coerce"
    )

    df["_value"] = pd.to_numeric(
        df[value_col],
        errors="coerce"
    )

    if time_col is not None:

        df["_time"] = pd.to_datetime(
            df[time_col],
            errors="coerce",
            utc=True,
            format="mixed"
        )

    samples = []

    valid = df.loc[
        df["_lat"].notna()
        &
        df["_lon"].notna()
    ].copy()

    valid["_distance"] = valid.apply(
        lambda row:
        haversine_km(
            target_lat,
            target_lon,
            row["_lat"],
            row["_lon"]
        ),
        axis=1
    )

    valid = valid.loc[
        valid["_distance"].notna()
        &
        (
            valid["_distance"]
            <= MAX_DISTANCE_KM
        )
    ].copy()

    valid_count = int(
        (
            valid["_value"].notna()
            &
            np.isfinite(
                valid["_value"]
            )
        ).sum()
    )

    base[
        "valid_values"
    ] = valid_count

    if not valid.empty:

        nearest = valid.sort_values(
            "_distance"
        ).iloc[0]

        base[
            "nearest_source_latitude"
        ] = float(
            nearest["_lat"]
        )

        base[
            "nearest_source_longitude"
        ] = float(
            nearest["_lon"]
        )

        base[
            "nearest_source_distance_km"
        ] = float(
            nearest["_distance"]
        )

        valid_values = valid.loc[
            valid["_value"].notna()
            &
            np.isfinite(
                valid["_value"]
            )
        ].sort_values(
            "_distance"
        )

        if not valid_values.empty:

            base[
                "nearest_valid_value"
            ] = float(
                valid_values.iloc[0][
                    "_value"
                ]
            )

        if valid_count > 0:

            base["diagnosis"] = (
                "KD490_VALID_SOURCE_CELL_AVAILABLE"
            )

        else:

            base["diagnosis"] = (
                "KD490_SOURCE_CELLS_PRESENT_BUT_VALUES_INVALID"
            )

        for _, row in valid.head(50).iterrows():

            samples.append(
                {
                    "feature":
                        "Kd_490",
                    "target_date":
                        str(target_date),
                    "target_latitude":
                        target_lat,
                    "target_longitude":
                        target_lon,
                    "source_latitude":
                        row["_lat"],
                    "source_longitude":
                        row["_lon"],
                    "distance_km":
                        row["_distance"],
                    "raw_value":
                        row["_value"],
                    "valid_value":
                        bool(
                            pd.notna(
                                row["_value"]
                            )
                            and
                            np.isfinite(
                                row["_value"]
                            )
                        )
                }
            )

    else:

        base["diagnosis"] = (
            "KD490_NO_SOURCE_CELL_WITHIN_15KM"
        )

    return base, samples


# ======================================================================
# CURRENT SPEED DIAGNOSTIC
# ======================================================================

def diagnose_currents(
    target_date,
    target_lat,
    target_lon
):

    target_day = parse_date(
        target_date
    ).normalize()

    start_day = (
        target_day
        -
        pd.Timedelta(
            days=CURRENT_DATE_TOLERANCE_DAYS
        )
    )

    end_day = (
        target_day
        +
        pd.Timedelta(
            days=CURRENT_DATE_TOLERANCE_DAYS
        )
    )

    lon = convert_lon_20_420(
        target_lon
    )

    min_lat = max(
        -90,
        target_lat - 0.25
    )

    max_lat = min(
        90,
        target_lat + 0.25
    )

    min_lon = lon - 0.25
    max_lon = lon + 0.25

    start_text = (
        start_day.strftime(
            "%Y-%m-%dT00:00:00Z"
        )
    )

    end_text = (
        end_day.strftime(
            "%Y-%m-%dT00:00:00Z"
        )
    )

    depth = CURRENTSOURCE[
        "depth"
    ]

    expression_u = (
        "u"
        f"[({start_text}):({end_text})]"
        f"[({depth})]"
        f"[({min_lat}):({max_lat})]"
        f"[({min_lon}):({max_lon})]"
    )

    expression_v = (
        "v"
        f"[({start_text}):({end_text})]"
        f"[({depth})]"
        f"[({min_lat}):({max_lat})]"
        f"[({min_lon}):({max_lon})]"
    )

    expression = (
        expression_u
        +
        ","
        +
        expression_v
    )

    url = (
        f"{CURRENTSOURCE['server']}"
        "/griddap/"
        f"{CURRENTSOURCE['dataset']}"
        ".csv?"
        f"{expression}"
    )

    text, status = request_csv(
        url
    )

    base = {
        "feature":
            "current_speed",
        "source_dataset":
            CURRENTSOURCE["dataset"],
        "target_date":
            str(target_date),
        "target_latitude":
            target_lat,
        "target_longitude":
            target_lon,
        "source_rows":
            0,
        "valid_values":
            0,
        "nearest_source_latitude":
            np.nan,
        "nearest_source_longitude":
            np.nan,
        "nearest_source_distance_km":
            np.nan,
        "nearest_source_date":
            "",
        "nearest_valid_value":
            np.nan,
        "nearest_date_difference_days":
            np.nan,
        "diagnosis":
            "",
        "query_url":
            url,
    }

    if status != "SUCCESS":

        base["diagnosis"] = (
            "CURRENT_SPEED_REQUEST_FAILED"
        )

        return base, []

    df = parse_csv(
        text
    )

    if df is None or df.empty:

        base["diagnosis"] = (
            "CURRENT_SPEED_NO_SOURCE_ROWS"
        )

        return base, []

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
            "lon"
        ]
    )

    u_col = find_column(
        df,
        [
            "u",
            "uo"
        ]
    )

    v_col = find_column(
        df,
        [
            "v",
            "vo"
        ]
    )

    time_col = find_column(
        df,
        [
            "time",
            "date",
            "datetime"
        ]
    )

    base[
        "source_rows"
    ] = int(
        len(df)
    )

    if (
        lat_col is None
        or
        lon_col is None
        or
        u_col is None
        or
        v_col is None
    ):

        base["diagnosis"] = (
            "CURRENT_SPEED_REQUIRED_COLUMNS_MISSING"
        )

        return base, []

    df["_lat"] = pd.to_numeric(
        df[lat_col],
        errors="coerce"
    )

    df["_lon"] = pd.to_numeric(
        df[lon_col],
        errors="coerce"
    )

    df["_u"] = pd.to_numeric(
        df[u_col],
        errors="coerce"
    )

    df["_v"] = pd.to_numeric(
        df[v_col],
        errors="coerce"
    )

    df["_speed"] = np.sqrt(
        df["_u"] ** 2
        +
        df["_v"] ** 2
    )

    if time_col is not None:

        df["_time"] = pd.to_datetime(
            df[time_col],
            errors="coerce",
            utc=True,
            format="mixed"
        )

        df["_day"] = (
            df["_time"]
            .dt.normalize()
        )

        df[
            "_date_difference_days"
        ] = (
            (
                df["_day"]
                -
                target_day
            )
            .dt.total_seconds()
            .abs()
            /
            86400.0
        )

    else:

        df["_time"] = pd.NaT

        df[
            "_date_difference_days"
        ] = np.nan

    valid = df.loc[
        df["_lat"].notna()
        &
        df["_lon"].notna()
        &
        df["_date_difference_days"].notna()
    ].copy()

    valid["_distance"] = valid.apply(
        lambda row:
        haversine_km(
            target_lat,
            target_lon,
            row["_lat"],
            row["_lon"]
        ),
        axis=1
    )

    valid = valid.loc[
        valid["_distance"].notna()
        &
        (
            valid["_distance"]
            <= MAX_DISTANCE_KM
        )
        &
        (
            valid[
                "_date_difference_days"
            ]
            <=
            CURRENT_DATE_TOLERANCE_DAYS
        )
    ].copy()

    if valid.empty:

        base["diagnosis"] = (
            "CURRENT_SPEED_NO_ELIGIBLE_SOURCE_CELL"
        )

        return base, []

    valid_count = int(
        (
            valid["_speed"].notna()
            &
            np.isfinite(
                valid["_speed"]
            )
        ).sum()
    )

    base[
        "valid_values"
    ] = valid_count

    valid = valid.sort_values(
        [
            "_distance",
            "_date_difference_days"
        ]
    )

    nearest = valid.iloc[0]

    base[
        "nearest_source_latitude"
    ] = float(
        nearest["_lat"]
    )

    base[
        "nearest_source_longitude"
    ] = float(
        nearest["_lon"]
    )

    base[
        "nearest_source_distance_km"
    ] = float(
        nearest["_distance"]
    )

    base[
        "nearest_source_date"
    ] = str(
        nearest["_time"]
    )

    base[
        "nearest_date_difference_days"
    ] = float(
        nearest[
            "_date_difference_days"
        ]
    )

    valid_speed = valid.loc[
        valid["_speed"].notna()
        &
        np.isfinite(
            valid["_speed"]
        )
    ]

    samples = []

    for _, row in valid.head(50).iterrows():

        samples.append(
            {
                "feature":
                    "current_speed",
                "target_date":
                    str(target_date),
                "target_latitude":
                    target_lat,
                "target_longitude":
                    target_lon,
                "source_latitude":
                    row["_lat"],
                "source_longitude":
                    row["_lon"],
                "source_date":
                    str(
                        row["_time"]
                    ),
                "date_difference_days":
                    row[
                        "_date_difference_days"
                    ],
                "distance_km":
                    row[
                        "_distance"
                    ],
                "u":
                    row["_u"],
                "v":
                    row["_v"],
                "speed":
                    row["_speed"],
            }
        )

    if valid_count > 0:

        best = valid_speed.sort_values(
            [
                "_distance",
                "_date_difference_days"
            ]
        ).iloc[0]

        base[
            "nearest_valid_value"
        ] = float(
            best["_speed"]
        )

        base["diagnosis"] = (
            "CURRENT_SPEED_VALID_SOURCE_CELL_AVAILABLE"
        )

    else:

        base["diagnosis"] = (
            "CURRENT_SPEED_SOURCE_CELLS_PRESENT_BUT_VALUES_INVALID"
        )

    return base, samples


# ======================================================================
# MAIN
# ======================================================================

def main():

    banner(
        "SARGAWATCH STEP 43.2\n"
        "TARGETED NEGATIVE SOURCE AVAILABILITY DIAGNOSTIC"
    )

    print(
        f"""
DIAGNOSTIC SAFETY MODE

  Verified explicit ABSENT records only
  No labels created
  No labels changed
  No environmental values filled

  SST:
      NOAA/NCEI OISST exact target day

  Kd_490:
      Aqua MODIS exact target day

  Current speed:
      OSCAR within +/- {CURRENT_DATE_TOLERANCE_DAYS} days

  Maximum spatial distance:
      {MAX_DISTANCE_KM:.1f} km

  No interpolation
  No imputation
  No synthetic values
  No distance expansion
  No ML training
"""
    )

    negatives = load_verified_negatives()

    load_step43_1()

    banner(
        "3. DIAGNOSTIC OF EACH VERIFIED NEGATIVE"
    )

    diagnostic_rows = []

    sample_rows = []

    query_log_rows = []

    for _, negative in negatives.iterrows():

        negative_id = negative[
            "_negative_id"
        ]

        target_lat = safe_float(
            negative[
                "_latitude"
            ]
        )

        target_lon = safe_float(
            negative[
                "_longitude"
            ]
        )

        target_date = negative[
            "_event_date"
        ]

        print()
        print(
            "-" * 70
        )
        print(
            f"NEGATIVE: {negative_id}"
        )
        print(
            f"Coordinates: "
            f"{target_lat}, {target_lon}"
        )
        print(
            f"Event date : {target_date}"
        )
        print(
            "-" * 70
        )

        # ==============================================================
        # SST
        # ==============================================================

        sst_result, sst_samples = (
            diagnose_sst(
                target_date,
                target_lat,
                target_lon
            )
        )

        sst_result[
            "negative_id"
        ] = negative_id

        diagnostic_rows.append(
            sst_result
        )

        for row in sst_samples:

            row[
                "negative_id"
            ] = negative_id

            sample_rows.append(
                row
            )

        query_log_rows.append(
            {
                "negative_id":
                    negative_id,
                "feature":
                    "sst",
                "target_date":
                    str(target_date),
                "status":
                    sst_result[
                        "diagnosis"
                    ],
                "source":
                    "NOAA/NCEI OISST v2.1",
                "source_file":
                    sst_result[
                        "source_file"
                    ]
            }
        )

        print(
            f"SST diagnosis: "
            f"{sst_result['diagnosis']}"
        )

        if pd.notna(
            sst_result[
                "nearest_valid_value"
            ]
        ):

            print(
                "SST VALID VALUE FOUND:"
            )

            print(
                f"  value="
                f"{sst_result['nearest_valid_value']}"
            )

            print(
                f"  distance="
                f"{sst_result['nearest_valid_distance_km']:.3f} km"
            )

        # ==============================================================
        # KD490
        # ==============================================================

        kd_result, kd_samples = (
            diagnose_kd490(
                target_date,
                target_lat,
                target_lon
            )
        )

        kd_result[
            "negative_id"
        ] = negative_id

        diagnostic_rows.append(
            kd_result
        )

        for row in kd_samples:

            row[
                "negative_id"
            ] = negative_id

            sample_rows.append(
                row
            )

        query_log_rows.append(
            {
                "negative_id":
                    negative_id,
                "feature":
                    "Kd_490",
                "target_date":
                    str(target_date),
                "status":
                    kd_result[
                        "diagnosis"
                    ],
                "source":
                    KDSOURCE[
                        "dataset"
                    ],
                "source_file":
                    ""
            }
        )

        print(
            f"Kd_490 diagnosis: "
            f"{kd_result['diagnosis']}"
        )

        # ==============================================================
        # CURRENT SPEED
        # ==============================================================

        current_result, current_samples = (
            diagnose_currents(
                target_date,
                target_lat,
                target_lon
            )
        )

        current_result[
            "negative_id"
        ] = negative_id

        diagnostic_rows.append(
            current_result
        )

        for row in current_samples:

            row[
                "negative_id"
            ] = negative_id

            sample_rows.append(
                row
            )

        query_log_rows.append(
            {
                "negative_id":
                    negative_id,
                "feature":
                    "current_speed",
                "target_date":
                    str(target_date),
                "status":
                    current_result[
                        "diagnosis"
                    ],
                "source":
                    CURRENTSOURCE[
                        "dataset"
                    ],
                "source_file":
                    ""
            }
        )

        print(
            f"Current speed diagnosis: "
            f"{current_result['diagnosis']}"
        )

        print()

        time.sleep(
            REQUEST_DELAY_SECONDS
        )

    # ==================================================================
    # SAVE
    # ==================================================================

    banner(
        "4. SAVING STEP 43.2 DIAGNOSTIC OUTPUT"
    )

    diagnostic_df = pd.DataFrame(
        diagnostic_rows
    )

    sample_df = pd.DataFrame(
        sample_rows
    )

    query_log_df = pd.DataFrame(
        query_log_rows
    )

    diagnostic_df.to_csv(
        OUTPUT_FILE,
        index=False
    )

    sample_df.to_csv(
        SAMPLE_FILE,
        index=False
    )

    query_log_df.to_csv(
        QUERY_LOG_FILE,
        index=False
    )

    print(
        f"[SAVED] {OUTPUT_FILE}"
    )

    print(
        f"[SAVED] {SAMPLE_FILE}"
    )

    print(
        f"[SAVED] {QUERY_LOG_FILE}"
    )

    # ==================================================================
    # SUMMARY
    # ==================================================================

    banner(
        "5. SOURCE AVAILABILITY SUMMARY"
    )

    summary = {}

    for feature in [
        "sst",
        "Kd_490",
        "current_speed"
    ]:

        feature_df = diagnostic_df.loc[
            diagnostic_df[
                "feature"
            ]
            ==
            feature
        ].copy()

        valid_available = int(
            (
                feature_df[
                    "diagnosis"
                ]
                .astype(str)
                .str.contains(
                    "VALID_SOURCE_CELL_AVAILABLE"
                )
            ).sum()
        )

        summary[
            feature
        ] = {
            "negative_targets": int(
                len(feature_df)
            ),
            "valid_source_cells_available":
                valid_available
        }

        print(
            f"{feature:<18}"
            f"valid source available="
            f"{valid_available}/"
            f"{len(feature_df)}"
        )

    # ==================================================================
    # STATUS
    # ==================================================================

    status = {

        "step":
            "43.2",

        "step_name":
            "TARGETED NEGATIVE SOURCE "
            "AVAILABILITY DIAGNOSTIC",

        "timestamp_utc":
            utc_now(),

        "verified_negative_records":
            int(
                len(negatives)
            ),

        "max_distance_km":
            MAX_DISTANCE_KM,

        "current_date_tolerance_days":
            CURRENT_DATE_TOLERANCE_DAYS,

        "summary":
            summary,

        "scientific_safety":
            {
                "labels_created":
                    False,

                "labels_changed":
                    False,

                "negative_labels_created":
                    False,

                "missing_data_used_as_negative":
                    False,

                "no_record_used_as_negative":
                    False,

                "synthetic_values":
                    False,

                "random_values":
                    False,

                "imputation":
                    False,

                "interpolation":
                    False,

                "distance_expanded":
                    False,

                "step39_modified":
                    False,

                "step40_modified":
                    False,

                "step42_3_modified":
                    False,

                "step43_1_modified":
                    False,

                "ml_training":
                    False
            },

        "outputs":
            {
                "diagnostic":
                    str(
                        OUTPUT_FILE
                    ),
                "samples":
                    str(
                        SAMPLE_FILE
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
            indent=2,
            default=str
        )

    print(
        f"[SAVED] {STATUS_FILE}"
    )

    # ==================================================================
    # FINAL
    # ==================================================================

    banner(
        "STEP 43.2 FINAL STATUS"
    )

    for feature in [
        "sst",
        "Kd_490",
        "current_speed"
    ]:

        feature_rows = diagnostic_df.loc[
            diagnostic_df[
                "feature"
            ]
            ==
            feature
        ]

        diagnoses = (
            feature_rows[
                "diagnosis"
            ]
            .value_counts()
            .to_dict()
        )

        print()
        print(
            f"{feature}:"
        )

        for diagnosis, count in diagnoses.items():

            print(
                f"  {diagnosis}: "
                f"{count}"
            )

    print()
    print(
        "IMPORTANT:"
    )

    print(
        "This step did NOT fill any missing feature."
    )

    print(
        "This step did NOT create any label."
    )

    print(
        "This step did NOT modify previous datasets."
    )

    print(
        "Use the diagnosis to determine the next"
        " real-source recovery route."
    )

    print()
    print(
        "=" * 70
    )

    print(
        "STEP 43.2 COMPLETE"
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

        print()
        print(
            "[STOPPED] Step 43.2 interrupted."
        )

        sys.exit(1)

    except Exception as exc:

        print()
        print(
            "[ERROR] Step 43.2 failed:"
        )

        print(
            str(exc)
        )

        sys.exit(1)