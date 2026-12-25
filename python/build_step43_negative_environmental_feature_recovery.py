
"""
======================================================================
SARGAWATCH STEP 43
NEGATIVE ENVIRONMENTAL FEATURE RECOVERY
======================================================================

PURPOSE
-------
Attach REAL historical environmental observations to the independently
verified GBIF ABSENT records from Step 42.3.

STEP 43 DOES NOT:
    - create negative labels
    - create positive labels
    - change verified labels
    - create dates
    - guess dates
    - create synthetic values
    - impute missing values
    - interpolate values
    - use missing data as a value
    - use "no record" as a value
    - expand the 15 km scientific distance rule
    - modify Step 39
    - modify Step 40
    - modify Step 42.3
    - train the ML model

NEGATIVE INPUT
--------------
processed_data/
    step42_3_verified_gbif_negative_labels.csv

POSITIVE INPUT
--------------
processed_data/
    step39_historical_environmental_spatial_alignment.csv

ENVIRONMENTAL SOURCES
---------------------
Chlorophyll:
    NASA Aqua MODIS monthly ocean color
    ERDDAP:
        OceanWatch_aqua_chla_monthly

Kd_490:
    NASA Aqua MODIS daily Kd490
    ERDDAP:
        aqua_kd490_1d_2018_0

Current speed:
    OSCAR 5-day surface currents
    ERDDAP:
        yearly_336c_0b32_9cd3

SST:
    NOAA/NCEI OISST v2.1 daily AVHRR NetCDF
    THREDDS fileServer
    Existing Step 40 historical SST cache is reused first.

TEMPORAL RULES
--------------
SST:
    exact negative-record event day

Chlorophyll:
    same real year + month

Kd_490:
    exact negative-record event day

Current speed:
    nearest REAL OSCAR observation within
    CURRENT_DATE_TOLERANCE_DAYS

SPATIAL RULE
------------
REAL source coordinate must be <= MAX_DISTANCE_KM
from the negative record coordinate.

The environmental value is NEVER calculated from distance.

OUTPUTS
-------
processed_data/
    step43_negative_environmental_feature_recovery.csv
    step43_negative_environmental_feature_report.csv
    step43_negative_environmental_query_log.csv
    step43_negative_environmental_status.json

CACHE
-----
datasets/sst/historical_oisst/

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


# ======================================================================
# PATHS
# ======================================================================

BASE_DIR = Path(__file__).resolve().parent
PROCESSED_DIR = BASE_DIR / "processed_data"

STEP39_FILE = (
    PROCESSED_DIR
    / "step39_historical_environmental_spatial_alignment.csv"
)

STEP42_3_FILE = (
    PROCESSED_DIR
    / "step42_3_verified_gbif_negative_labels.csv"
)

OUTPUT_FILE = (
    PROCESSED_DIR
    / "step43_negative_environmental_feature_recovery.csv"
)

REPORT_FILE = (
    PROCESSED_DIR
    / "step43_negative_environmental_feature_report.csv"
)

QUERY_LOG_FILE = (
    PROCESSED_DIR
    / "step43_negative_environmental_query_log.csv"
)

STATUS_FILE = (
    PROCESSED_DIR
    / "step43_negative_environmental_status.json"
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

EXPECTED_POSITIVE_COUNT = 75
MAX_DISTANCE_KM = 15.0

DAILY_DATE_TOLERANCE_DAYS = 0
CURRENT_DATE_TOLERANCE_DAYS = 3

REQUEST_TIMEOUT_SECONDS = 90
MAX_REQUEST_RETRIES = 2
REQUEST_DELAY_SECONDS = 0.10

NCEI_BASE_URL = (
    "https://www.ncei.noaa.gov/thredds/fileServer/"
    "OisstBase/NetCDF/V2.1/AVHRR"
)


# ======================================================================
# SOURCE PERIODS
# ======================================================================
#
# These are eligibility gates only.
# No date is created from these values.
#
# Chlorophyll output observed previously through July 2018.
# February 2015 is therefore eligible.
#
# ======================================================================

SOURCE_PERIODS = {

    "chlorophyll": {
        "start": pd.Timestamp(
            "2002-07-01",
            tz="UTC"
        ),
        "end": pd.Timestamp(
            "2018-07-01",
            tz="UTC"
        ),
        "description":
            "NASA Aqua MODIS monthly chlorophyll archive"
    },

    "current_speed": {
        "start": pd.Timestamp(
            "1992-10-21",
            tz="UTC"
        ),
        "end": pd.Timestamp(
            "2018-11-21",
            tz="UTC"
        ),
        "description":
            "OSCAR 5-day historical surface currents"
    },

    "Kd_490": {
        "start": pd.Timestamp(
            "2002-07-04",
            tz="UTC"
        ),
        "end": pd.Timestamp(
            "2022-05-31",
            tz="UTC"
        ),
        "description":
            "NASA Aqua MODIS daily Kd490 archive"
    },

    "sst": {
        "start": pd.Timestamp(
            "1981-09-01",
            tz="UTC"
        ),
        "end": None,
        "description":
            "NOAA/NCEI OISST v2.1 daily historical archive"
    },
}


# ======================================================================
# SOURCE CONFIG
# ======================================================================

SOURCE_CONFIG = {

    "chlorophyll": {
        "server":
            "https://oceanwatch.pifsc.noaa.gov/erddap",
        "dataset":
            "OceanWatch_aqua_chla_monthly",
        "variable":
            "chla",
        "longitude_mode":
            "0_360",
        "temporal_mode":
            "monthly",
    },

    "current_speed": {
        "server":
            "https://oceanwatch.pifsc.noaa.gov/erddap",
        "dataset":
            "yearly_336c_0b32_9cd3",
        "variable_u":
            "u",
        "variable_v":
            "v",
        "longitude_mode":
            "20_420",
        "temporal_mode":
            "5day",
        "depth":
            "-15",
    },

    "Kd_490": {
        "server":
            "https://oceanwatch.pifsc.noaa.gov/erddap",
        "dataset":
            "aqua_kd490_1d_2018_0",
        "variable":
            "Kd_490",
        "longitude_mode":
            "0_360",
        "temporal_mode":
            "daily",
    },
}


FEATURES = [
    "chlorophyll",
    "sst",
    "current_speed",
    "Kd_490",
]


# ======================================================================
# HELPERS
# ======================================================================

def banner(title):
    print()
    print("=" * 70)
    print(title)
    print("=" * 70)


def line():
    print("-" * 70)


def utc_now():
    return datetime.now(
        timezone.utc
    ).isoformat()


def normalize_name(value):
    return (
        str(value)
        .strip()
        .lower()
        .replace("-", "_")
        .replace(" ", "_")
    )


def safe_float(value):
    try:
        value = float(value)

        if not np.isfinite(value):
            return np.nan

        return value

    except (
        TypeError,
        ValueError
    ):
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


def normalize_day(value):
    parsed = parse_date(value)

    if pd.isna(parsed):
        return pd.NaT

    return parsed.normalize()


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
        *
        math.cos(lat2)
        *
        math.sin(dlon / 2.0) ** 2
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


def find_column(
    df,
    candidates
):
    mapping = {
        normalize_name(column): column
        for column in df.columns
    }

    for candidate in candidates:
        key = normalize_name(candidate)

        if key in mapping:
            return mapping[key]

    return None


def longitude_for_source(
    longitude,
    mode
):
    lon = float(longitude)

    if mode == "0_360":
        while lon < 0:
            lon += 360.0

        while lon >= 360:
            lon -= 360.0

        return lon

    if mode == "20_420":
        while lon < 20:
            lon += 360.0

        while lon > 420:
            lon -= 360.0

        return lon

    return lon


def date_supported(
    feature,
    date_value
):
    day = normalize_day(date_value)

    if pd.isna(day):
        return (
            False,
            "INVALID_EVENT_DATE"
        )

    period = SOURCE_PERIODS[feature]

    if day < period["start"]:
        return (
            False,
            "EVENT_DATE_BEFORE_SOURCE_START"
        )

    if (
        period["end"] is not None
        and
        day > period["end"]
    ):
        return (
            False,
            "EVENT_DATE_AFTER_SOURCE_END"
        )

    return (
        True,
        "DATE_WITHIN_SOURCE_PERIOD"
    )


# ======================================================================
# LOAD POSITIVE DATA
# ======================================================================

def load_step39():
    banner(
        "1. LOADING STEP 39 POSITIVE DATA"
    )

    if not STEP39_FILE.exists():
        raise FileNotFoundError(
            f"Step 39 file not found:\n"
            f"{STEP39_FILE}"
        )

    df = pd.read_csv(
        STEP39_FILE,
        low_memory=False
    )

    print(
        f"Rows: {len(df):,}"
    )

    if len(df) != EXPECTED_POSITIVE_COUNT:
        raise ValueError(
            f"Expected {EXPECTED_POSITIVE_COUNT} "
            f"positive rows but found {len(df)}."
        )

    label_col = find_column(
        df,
        [
            "sargassum_label",
            "label"
        ]
    )

    if label_col is None:
        raise ValueError(
            "Positive label column not found."
        )

    labels = pd.to_numeric(
        df[label_col],
        errors="coerce"
    )

    positive_count = int(
        (labels == 1).sum()
    )

    negative_count = int(
        (labels == 0).sum()
    )

    print(
        f"Positive labels: {positive_count}"
    )

    print(
        f"Negative labels: {negative_count}"
    )

    return df


# ======================================================================
# LOAD VERIFIED NEGATIVES
# ======================================================================

def load_negative_records():
    banner(
        "2. LOADING VERIFIED NEGATIVE RECORDS"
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
        f"Verified negative rows: {len(df)}"
    )

    if df.empty:
        raise ValueError(
            "Step 42.3 contains no verified negatives."
        )

    status_col = find_column(
        df,
        [
            "occurrenceStatus",
            "occurrence_status"
        ]
    )

    lat_col = find_column(
        df,
        [
            "decimalLatitude",
            "latitude",
            "lat"
        ]
    )

    lon_col = find_column(
        df,
        [
            "decimalLongitude",
            "longitude",
            "lon"
        ]
    )

    date_col = find_column(
        df,
        [
            "eventDate",
            "event_date",
            "_event_date"
        ]
    )

    id_col = find_column(
        df,
        [
            "gbifID",
            "gbif_id",
            "key",
            "identifier"
        ]
    )

    dataset_col = find_column(
        df,
        [
            "datasetKey",
            "dataset_key",
            "datasetID"
        ]
    )

    if status_col is None:
        raise ValueError(
            "GBIF occurrenceStatus column not found."
        )

    if lat_col is None:
        raise ValueError(
            "GBIF latitude column not found."
        )

    if lon_col is None:
        raise ValueError(
            "GBIF longitude column not found."
        )

    if date_col is None:
        raise ValueError(
            "GBIF event date column not found."
        )

    status_normalized = (
        df[status_col]
        .astype(str)
        .str.strip()
        .str.upper()
    )

    invalid_status = (
        status_normalized != "ABSENT"
    )

    if invalid_status.any():
        raise RuntimeError(
            "Step 42.3 contains records that are "
            "not explicitly ABSENT."
        )

    df = df.copy()

    df["_negative_lat"] = pd.to_numeric(
        df[lat_col],
        errors="coerce"
    )

    df["_negative_lon"] = pd.to_numeric(
        df[lon_col],
        errors="coerce"
    )

    df["_negative_date"] = df[date_col].apply(
        parse_date
    )

    if df["_negative_lat"].isna().any():
        raise RuntimeError(
            "A verified negative record has invalid latitude."
        )

    if df["_negative_lon"].isna().any():
        raise RuntimeError(
            "A verified negative record has invalid longitude."
        )

    if df["_negative_date"].isna().any():
        raise RuntimeError(
            "A verified negative record has invalid event date."
        )

    df["_negative_id"] = (
        df[id_col].astype(str)
        if id_col is not None
        else
        np.arange(
            1,
            len(df) + 1
        ).astype(str)
    )

    df["_negative_dataset"] = (
        df[dataset_col].astype(str)
        if dataset_col is not None
        else
        ""
    )

    print(
        "All loaded negative records are "
        "explicitly ABSENT with coordinates and dates."
    )

    return df


# ======================================================================
# BUILD ERDDAP QUERY
# ======================================================================

def build_erddap_query(
    feature,
    event_date,
    lat,
    lon
):
    config = SOURCE_CONFIG[feature]

    source_lon = longitude_for_source(
        lon,
        config["longitude_mode"]
    )

    lat_radius = 0.25
    lon_radius = 0.25

    min_lat = max(
        -90.0,
        lat - lat_radius
    )

    max_lat = min(
        90.0,
        lat + lat_radius
    )

    min_lon = source_lon - lon_radius
    max_lon = source_lon + lon_radius

    day = normalize_day(
        event_date
    )

    mode = config["temporal_mode"]

    if mode == "daily":

        start = day.strftime(
            "%Y-%m-%dT00:00:00Z"
        )

        end = start

    elif mode == "monthly":

        month_start = day.replace(
            day=1
        )

        next_month = (
            month_start
            +
            pd.offsets.MonthBegin(1)
        )

        start = month_start.strftime(
            "%Y-%m-%dT00:00:00Z"
        )

        end = next_month.strftime(
            "%Y-%m-%dT00:00:00Z"
        )

    elif mode == "5day":

        start = (
            day
            -
            pd.Timedelta(
                days=CURRENT_DATE_TOLERANCE_DAYS
            )
        ).strftime(
            "%Y-%m-%dT00:00:00Z"
        )

        end = (
            day
            +
            pd.Timedelta(
                days=CURRENT_DATE_TOLERANCE_DAYS
            )
        ).strftime(
            "%Y-%m-%dT00:00:00Z"
        )

    else:
        raise ValueError(
            f"Unsupported temporal mode: {mode}"
        )

    if feature == "chlorophyll":

        expression = (
            "chla"
            f"[({start}):({end})]"
            f"[({min_lat}):({max_lat})]"
            f"[({min_lon}):({max_lon})]"
        )

    elif feature == "Kd_490":

        expression = (
            "Kd_490"
            f"[({start}):({end})]"
            f"[({min_lat}):({max_lat})]"
            f"[({min_lon}):({max_lon})]"
        )

    elif feature == "current_speed":

        depth = config["depth"]

        expression_u = (
            "u"
            f"[({start}):({end})]"
            f"[({depth})]"
            f"[({min_lat}):({max_lat})]"
            f"[({min_lon}):({max_lon})]"
        )

        expression_v = (
            "v"
            f"[({start}):({end})]"
            f"[({depth})]"
            f"[({min_lat}):({max_lat})]"
            f"[({min_lon}):({max_lon})]"
        )

        expression = (
            expression_u
            + ","
            + expression_v
        )

    else:
        raise ValueError(
            f"Unsupported ERDDAP feature: {feature}"
        )

    return (
        config["server"]
        +
        "/griddap/"
        +
        config["dataset"]
        +
        ".csv?"
        +
        expression
    )


# ======================================================================
# REQUEST
# ======================================================================

def request_csv(
    url
):
    headers = {
        "User-Agent":
            "SARGAWATCH/1.0 Step43"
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
                f"[WARNING] Request failed "
                f"(attempt {attempt}/"
                f"{MAX_REQUEST_RETRIES}): "
                f"{exc}"
            )

            if attempt < MAX_REQUEST_RETRIES:
                time.sleep(attempt)

    return (
        None,
        "REQUEST_FAILED"
    )


def parse_csv(
    text
):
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
# SOURCE EXTRACTION
# ======================================================================

def find_time_column(df):
    return find_column(
        df,
        [
            "time",
            "date",
            "datetime"
        ]
    )


def find_lat_lon(df):
    return (
        find_column(
            df,
            [
                "latitude",
                "lat"
            ]
        ),
        find_column(
            df,
            [
                "longitude",
                "lon"
            ]
        )
    )


def extract_source_values(
    feature,
    source_df
):
    if source_df is None:
        return None

    if source_df.empty:
        return None

    working = source_df.copy()

    lat_col, lon_col = find_lat_lon(
        working
    )

    if lat_col is None or lon_col is None:
        return None

    working["_source_lat"] = pd.to_numeric(
        working[lat_col],
        errors="coerce"
    )

    working["_source_lon"] = pd.to_numeric(
        working[lon_col],
        errors="coerce"
    )

    working = working.loc[
        working["_source_lat"].notna()
        &
        working["_source_lon"].notna()
    ].copy()

    if working.empty:
        return None

    time_col = find_time_column(
        working
    )

    if time_col is None:
        return None

    working["_source_time"] = pd.to_datetime(
        working[time_col],
        errors="coerce",
        utc=True
    )

    working = working.loc[
        working["_source_time"].notna()
    ].copy()

    if working.empty:
        return None

    if feature == "chlorophyll":

        value_col = find_column(
            working,
            [
                "chla",
                "chlor_a",
                "chlorophyll"
            ]
        )

        if value_col is None:
            return None

        working["_value"] = pd.to_numeric(
            working[value_col],
            errors="coerce"
        )

    elif feature == "Kd_490":

        value_col = find_column(
            working,
            [
                "Kd_490",
                "kd490",
                "kd_490"
            ]
        )

        if value_col is None:
            return None

        working["_value"] = pd.to_numeric(
            working[value_col],
            errors="coerce"
        )

    elif feature == "current_speed":

        u_col = find_column(
            working,
            [
                "u",
                "uo"
            ]
        )

        v_col = find_column(
            working,
            [
                "v",
                "vo"
            ]
        )

        if u_col is None or v_col is None:
            return None

        u = pd.to_numeric(
            working[u_col],
            errors="coerce"
        )

        v = pd.to_numeric(
            working[v_col],
            errors="coerce"
        )

        working["_value"] = np.sqrt(
            u ** 2
            +
            v ** 2
        )

    else:
        return None

    working = working.loc[
        working["_value"].notna()
        &
        np.isfinite(
            working["_value"]
        )
    ].copy()

    if working.empty:
        return None

    working["_source_day"] = (
        working["_source_time"]
        .dt.normalize()
    )

    return working


# ======================================================================
# CHOOSE REAL OBSERVATION
# ======================================================================

def choose_real_observation(
    feature,
    source_df,
    event_date,
    target_lat,
    target_lon
):
    working = extract_source_values(
        feature,
        source_df
    )

    if working is None:
        return None

    target_day = normalize_day(
        event_date
    )

    if feature == "chlorophyll":

        working = working.loc[
            (
                working["_source_day"].dt.year
                ==
                target_day.year
            )
            &
            (
                working["_source_day"].dt.month
                ==
                target_day.month
            )
        ].copy()

        if working.empty:
            return None

        working["_date_difference_days"] = (
            (
                working["_source_day"]
                -
                target_day
            )
            .dt.total_seconds()
            .abs()
            /
            86400.0
        )

    elif feature == "Kd_490":

        working["_date_difference_days"] = (
            (
                working["_source_day"]
                -
                target_day
            )
            .dt.total_seconds()
            .abs()
            /
            86400.0
        )

        working = working.loc[
            working["_date_difference_days"]
            <=
            DAILY_DATE_TOLERANCE_DAYS
        ].copy()

        if working.empty:
            return None

    elif feature == "current_speed":

        working["_date_difference_days"] = (
            (
                working["_source_day"]
                -
                target_day
            )
            .dt.total_seconds()
            .abs()
            /
            86400.0
        )

        working = working.loc[
            working["_date_difference_days"]
            <=
            CURRENT_DATE_TOLERANCE_DAYS
        ].copy()

        if working.empty:
            return None

    working["_distance_km"] = working.apply(
        lambda row:
        haversine_km(
            target_lat,
            target_lon,
            row["_source_lat"],
            row["_source_lon"]
        ),
        axis=1
    )

    working = working.loc[
        working["_distance_km"].notna()
        &
        (
            working["_distance_km"]
            <=
            MAX_DISTANCE_KM
        )
    ].copy()

    if working.empty:
        return None

    working = working.sort_values(
        [
            "_distance_km",
            "_date_difference_days"
        ]
    )

    best = working.iloc[0]

    return {
        "value":
            float(
                best["_value"]
            ),

        "source_latitude":
            float(
                best["_source_lat"]
            ),

        "source_longitude":
            float(
                best["_source_lon"]
            ),

        "source_date":
            str(
                best["_source_time"]
            ),

        "distance_km":
            float(
                best["_distance_km"]
            ),

        "date_difference_days":
            float(
                best["_date_difference_days"]
            )
    }


# ======================================================================
# SST FROM STEP 40 CACHE
# ======================================================================

def find_sst_file(event_date):
    day = normalize_day(
        event_date
    )

    if pd.isna(day):
        return None

    filename = (
        "oisst-avhrr-v02r01."
        +
        day.strftime("%Y%m%d")
        +
        ".nc"
    )

    path = SST_CACHE_DIR / filename

    if path.exists():
        return path

    return None


def recover_sst_from_cache(
    event_date,
    target_lat,
    target_lon
):
    """
    Read only a REAL NOAA/NCEI OISST grid cell.

    No interpolation.
    No averaging.
    No synthetic value.
    """

    try:
        import xarray as xr
    except ImportError:
        return None, "XARRAY_NOT_AVAILABLE"

    source_file = find_sst_file(
        event_date
    )

    if source_file is None:
        return None, "SST_CACHE_FILE_NOT_FOUND"

    try:
        ds = xr.open_dataset(
            source_file
        )
    except Exception:
        return None, "SST_FILE_OPEN_FAILED"

    try:

        if "sst" not in ds:
            return None, "SST_VARIABLE_NOT_FOUND"

        lat_values = np.asarray(
            ds["lat"].values,
            dtype=float
        )

        lon_values = np.asarray(
            ds["lon"].values,
            dtype=float
        )

        if lat_values.size == 0 or lon_values.size == 0:
            return None, "SST_GRID_EMPTY"

        # Select the nearest REAL source grid coordinate.
        nearest_lat = float(
            lat_values[
                np.argmin(
                    np.abs(
                        lat_values
                        -
                        float(target_lat)
                    )
                )
            ]
        )

        target_lon_360 = longitude_for_source(
            target_lon,
            "0_360"
        )

        nearest_lon = float(
            lon_values[
                np.argmin(
                    np.abs(
                        lon_values
                        -
                        target_lon_360
                    )
                )
            ]
        )

        source_lat_index = int(
            np.argmin(
                np.abs(
                    lat_values
                    -
                    nearest_lat
                )
            )
        )

        source_lon_index = int(
            np.argmin(
                np.abs(
                    lon_values
                    -
                    nearest_lon
                )
            )
        )

        value_array = (
            ds["sst"]
            .isel(
                time=0,
                zlev=0
            )
            .values
        )

        value = float(
            value_array[
                source_lat_index,
                source_lon_index
            ]
        )

        # NOAA OISST files commonly use fill/missing values.
        if not np.isfinite(value):
            return None, "REAL_SST_VALUE_MISSING"

        distance = haversine_km(
            target_lat,
            target_lon,
            nearest_lat,
            nearest_lon
        )

        if not np.isfinite(distance):
            return None, "SST_DISTANCE_INVALID"

        if distance > MAX_DISTANCE_KM:
            return None, "SST_SOURCE_DISTANCE_EXCEEDS_LIMIT"

        source_time = (
            pd.to_datetime(
                ds["time"].values[0],
                utc=True
            )
        )

        return {
            "value":
                value,

            "source_latitude":
                nearest_lat,

            "source_longitude":
                nearest_lon,

            "source_date":
                str(
                    source_time
                ),

            "distance_km":
                float(
                    distance
                ),

            "date_difference_days":
                float(
                    (
                        source_time.normalize()
                        -
                        normalize_day(
                            event_date
                        )
                    )
                    .total_seconds()
                    /
                    86400.0
                ),

            "source_file":
                str(
                    source_file
                )
        }, "REAL_NCEI_SST_MATCH"

    finally:
        try:
            ds.close()
        except Exception:
            pass


# ======================================================================
# CHECKPOINT
# ======================================================================

def save_outputs(
    negative_df,
    report_rows,
    query_rows,
    stage,
    complete_negative_count
):
    negative_df.to_csv(
        OUTPUT_FILE,
        index=False
    )

    pd.DataFrame(
        report_rows
    ).to_csv(
        REPORT_FILE,
        index=False
    )

    pd.DataFrame(
        query_rows
    ).to_csv(
        QUERY_LOG_FILE,
        index=False
    )

    status = {

        "step":
            43,

        "step_name":
            "NEGATIVE ENVIRONMENTAL FEATURE RECOVERY",

        "timestamp_utc":
            utc_now(),

        "stage":
            stage,

        "verified_negative_records":
            int(
                len(
                    negative_df
                )
            ),

        "negative_records_with_all_four_features":
            int(
                complete_negative_count
            ),

        "max_distance_km":
            MAX_DISTANCE_KM,

        "current_date_tolerance_days":
            CURRENT_DATE_TOLERANCE_DAYS,

        "scientific_safety":
            {
                "labels_created":
                    False,

                "negative_labels_created":
                    False,

                "dates_created":
                    False,

                "dates_guessed":
                    False,

                "synthetic_values":
                    False,

                "random_values":
                    False,

                "imputation":
                    False,

                "interpolation":
                    False,

                "missing_to_zero":
                    False,

                "spatial_averaging":
                    False,

                "distance_expanded":
                    False,

                "step39_modified":
                    False,

                "step40_modified":
                    False,

                "step42_3_modified":
                    False,

                "ml_training":
                    False
            },

        "outputs":
            {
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
            indent=2,
            default=str
        )

    print(
        f"[CHECKPOINT SAVED] {stage}"
    )


# ======================================================================
# MAIN
# ======================================================================

def main():

    banner(
        "SARGAWATCH STEP 43\n"
        "NEGATIVE ENVIRONMENTAL FEATURE RECOVERY"
    )

    print(
        f"""
SCIENTIFIC SAFETY MODE

  Verified GBIF ABSENT records only
  Existing positive labels preserved
  Existing negative labels preserved

  Real event dates only
  Real environmental observations only

  Maximum source-target distance:
      {MAX_DISTANCE_KM:.1f} km

  SST:
      REAL Step 40 / NOAA-NCEI cache

  Chlorophyll:
      REAL monthly observation

  Kd_490:
      REAL daily observation

  Current speed:
      REAL OSCAR observation within
      {CURRENT_DATE_TOLERANCE_DAYS} days

  No synthetic values
  No imputation
  No interpolation
  No spatial averaging
  No distance expansion

  Step 39 will NOT be modified
  Step 40 will NOT be modified
  Step 42.3 will NOT be modified
  ML training is NOT performed here
"""
    )

    # ==============================================================
    # 1. LOAD POSITIVES
    # ==============================================================

    positive_df = load_step39()

    # ==============================================================
    # 2. LOAD NEGATIVES
    # ==============================================================

    negative_df = load_negative_records()

    # ==============================================================
    # 3. INITIAL NEGATIVE STATUS
    # ==============================================================

    banner(
        "3. INITIAL NEGATIVE ENVIRONMENTAL STATUS"
    )

    for feature in FEATURES:

        if feature not in negative_df.columns:
            negative_df[feature] = np.nan

        available = int(
            pd.to_numeric(
                negative_df[feature],
                errors="coerce"
            ).notna().sum()
        )

        missing = int(
            len(negative_df)
            -
            available
        )

        print(
            f"{feature:<18}"
            f"available={available:3d}"
            f" missing={missing:3d}"
        )

    # ==============================================================
    # 4. RECOVERY
    # ==============================================================

    banner(
        "4. REAL HISTORICAL ENVIRONMENTAL RECOVERY"
    )

    report_rows = []
    query_rows = []

    response_cache = {}

    total_recovered = 0

    for feature in FEATURES:

        print()
        print(
            f"FEATURE: {feature}"
        )
        line()

        recovered = 0
        no_date = 0
        unsupported = 0
        request_failed = 0
        no_source_rows = 0
        no_observation = 0

        for index in negative_df.index:

            # ------------------------------------------------------
            # NEVER overwrite an existing environmental value
            # ------------------------------------------------------

            if pd.notna(
                negative_df.at[
                    index,
                    feature
                ]
            ):
                continue

            negative_id = (
                negative_df.at[
                    index,
                    "_negative_id"
                ]
            )

            target_lat = safe_float(
                negative_df.at[
                    index,
                    "_negative_lat"
                ]
            )

            target_lon = safe_float(
                negative_df.at[
                    index,
                    "_negative_lon"
                ]
            )

            event_date = negative_df.at[
                index,
                "_negative_date"
            ]

            # ------------------------------------------------------
            # BASIC DATE / COORDINATE VALIDATION
            # ------------------------------------------------------

            if (
                pd.isna(target_lat)
                or
                pd.isna(target_lon)
            ):

                query_rows.append({
                    "negative_id":
                        negative_id,
                    "feature":
                        feature,
                    "status":
                        "INVALID_COORDINATES"
                })

                continue

            if pd.isna(event_date):

                no_date += 1

                query_rows.append({
                    "negative_id":
                        negative_id,
                    "feature":
                        feature,
                    "status":
                        "NO_REAL_EVENT_DATE"
                })

                continue

            # ------------------------------------------------------
            # SOURCE PERIOD CHECK
            # ------------------------------------------------------

            supported, reason = date_supported(
                feature,
                event_date
            )

            if not supported and feature != "sst":

                unsupported += 1

                query_rows.append({
                    "negative_id":
                        negative_id,
                    "feature":
                        feature,
                    "event_date":
                        str(event_date),
                    "status":
                        reason
                })

                continue

            # ======================================================
            # SST
            # ======================================================

            if feature == "sst":

                result, status = recover_sst_from_cache(
                    event_date,
                    target_lat,
                    target_lon
                )

                if result is None:

                    query_rows.append({
                        "negative_id":
                            negative_id,
                        "feature":
                            feature,
                        "event_date":
                            str(event_date),
                        "target_latitude":
                            target_lat,
                        "target_longitude":
                            target_lon,
                        "status":
                            status
                    })

                    no_observation += 1

                    continue

                negative_df.at[
                    index,
                    "sst"
                ] = result["value"]

                total_recovered += 1
                recovered += 1

                query_rows.append({
                    "negative_id":
                        negative_id,
                    "feature":
                        feature,
                    "event_date":
                        str(event_date),
                    "target_latitude":
                        target_lat,
                    "target_longitude":
                        target_lon,
                    "status":
                        status,
                    "source_latitude":
                        result["source_latitude"],
                    "source_longitude":
                        result["source_longitude"],
                    "source_date":
                        result["source_date"],
                    "distance_km":
                        result["distance_km"],
                    "date_difference_days":
                        result["date_difference_days"],
                    "value":
                        result["value"],
                    "source_file":
                        result["source_file"]
                })

                print(
                    f"[RECOVERED] "
                    f"negative={negative_id} "
                    f"feature=sst "
                    f"value={result['value']:.8g} "
                    f"date={normalize_day(event_date).date()} "
                    f"distance={result['distance_km']:.3f} km"
                )

                continue

            # ======================================================
            # ERDDAP SOURCES
            # ======================================================

            url = build_erddap_query(
                feature,
                event_date,
                target_lat,
                target_lon
            )

            cache_key = (
                feature,
                str(
                    normalize_day(
                        event_date
                    )
                ),
                round(
                    target_lat,
                    6
                ),
                round(
                    target_lon,
                    6
                )
            )

            if cache_key in response_cache:

                source_df, status = (
                    response_cache[
                        cache_key
                    ]
                )

                print(
                    f"[CACHE] "
                    f"{feature} "
                    f"negative={negative_id}"
                )

            else:

                response_text, status = request_csv(
                    url
                )

                if status == "SUCCESS":

                    source_df = parse_csv(
                        response_text
                    )

                    if (
                        source_df is None
                        or
                        source_df.empty
                    ):
                        status = "NO_SOURCE_ROWS"

                else:

                    source_df = None

                response_cache[
                    cache_key
                ] = (
                    source_df,
                    status
                )

            if status == "REQUEST_FAILED":

                request_failed += 1

                query_rows.append({
                    "negative_id":
                        negative_id,
                    "feature":
                        feature,
                    "event_date":
                        str(event_date),
                    "target_latitude":
                        target_lat,
                    "target_longitude":
                        target_lon,
                    "status":
                        "REQUEST_FAILED",
                    "query_url":
                        url
                })

                continue

            if status == "NO_SOURCE_ROWS":

                no_source_rows += 1

                query_rows.append({
                    "negative_id":
                        negative_id,
                    "feature":
                        feature,
                    "event_date":
                        str(event_date),
                    "target_latitude":
                        target_lat,
                    "target_longitude":
                        target_lon,
                    "status":
                        "NO_SOURCE_ROWS",
                    "query_url":
                        url
                })

                continue

            result = choose_real_observation(
                feature,
                source_df,
                event_date,
                target_lat,
                target_lon
            )

            if result is None:

                no_observation += 1

                query_rows.append({
                    "negative_id":
                        negative_id,
                    "feature":
                        feature,
                    "event_date":
                        str(event_date),
                    "target_latitude":
                        target_lat,
                    "target_longitude":
                        target_lon,
                    "status":
                        "NO_ACCEPTABLE_REAL_OBSERVATION",
                    "query_url":
                        url
                })

                continue

            if (
                result["distance_km"]
                >
                MAX_DISTANCE_KM
            ):
                raise RuntimeError(
                    "Distance safety gate failed."
                )

            negative_df.at[
                index,
                feature
            ] = result["value"]

            recovered += 1
            total_recovered += 1

            query_rows.append({
                "negative_id":
                    negative_id,
                "feature":
                    feature,
                "event_date":
                    str(event_date),
                "target_latitude":
                    target_lat,
                "target_longitude":
                    target_lon,
                "status":
                    "REAL_SOURCE_MATCH",
                "query_url":
                    url,
                "source_latitude":
                    result["source_latitude"],
                "source_longitude":
                    result["source_longitude"],
                "source_date":
                    result["source_date"],
                "distance_km":
                    result["distance_km"],
                "date_difference_days":
                    result["date_difference_days"],
                "value":
                    result["value"]
            })

            print(
                f"[RECOVERED] "
                f"negative={negative_id} "
                f"feature={feature} "
                f"value={result['value']:.8g} "
                f"date={normalize_day(event_date).date()} "
                f"source_date={result['source_date']} "
                f"distance={result['distance_km']:.3f} km"
            )

        # ==========================================================
        # FEATURE REPORT
        # ==========================================================

        available_after = int(
            pd.to_numeric(
                negative_df[
                    feature
                ],
                errors="coerce"
            ).notna().sum()
        )

        missing_after = int(
            len(negative_df)
            -
            available_after
        )

        print()
        print(
            f"Recovered real values: "
            f"{recovered}"
        )

        print(
            f"Available after: "
            f"{available_after}/{len(negative_df)}"
        )

        print(
            f"Missing after: "
            f"{missing_after}"
        )

        print(
            f"Unsupported dates: "
            f"{unsupported}"
        )

        print(
            f"Request failures: "
            f"{request_failed}"
        )

        print(
            f"No source rows: "
            f"{no_source_rows}"
        )

        print(
            f"No acceptable real observation: "
            f"{no_observation}"
        )

        report_rows.append({
            "feature":
                feature,

            "negative_records":
                len(negative_df),

            "recovered_real_values":
                recovered,

            "available_after":
                available_after,

            "missing_after":
                missing_after,

            "no_real_event_date":
                no_date,

            "unsupported_dates":
                unsupported,

            "request_failures":
                request_failed,

            "no_source_rows":
                no_source_rows,

            "no_acceptable_real_observation":
                no_observation,

            "max_distance_km":
                MAX_DISTANCE_KM,

            "current_date_tolerance_days":
                (
                    CURRENT_DATE_TOLERANCE_DAYS
                    if feature
                    ==
                    "current_speed"
                    else 0
                ),

            "synthetic_values":
                0,

            "imputation":
                0,

            "interpolation":
                0,

            "distance_expansion":
                0
        })

        # ==========================================================
        # CHECKPOINT
        # ==========================================================

        complete_negative_count = int(
            negative_df[
                FEATURES
            ]
            .notna()
            .all(axis=1)
            .sum()
        )

        save_outputs(
            negative_df=
                negative_df,

            report_rows=
                report_rows,

            query_rows=
                query_rows,

            stage=
                f"AFTER_{feature}",

            complete_negative_count=
                complete_negative_count
        )

    # ==================================================================
    # 5. FINAL NEGATIVE DATASET
    # ==================================================================

    banner(
        "5. FINAL NEGATIVE ENVIRONMENTAL STATUS"
    )

    for feature in FEATURES:

        available = int(
            pd.to_numeric(
                negative_df[
                    feature
                ],
                errors="coerce"
            ).notna().sum()
        )

        missing = int(
            len(negative_df)
            -
            available
        )

        print(
            f"{feature:<18}"
            f"available={available:3d}"
            f" missing={missing:3d}"
        )

    complete_negative_mask = (
        negative_df[
            FEATURES
        ]
        .notna()
        .all(axis=1)
    )

    complete_negative_count = int(
        complete_negative_mask.sum()
    )

    print()
    print(
        "Verified negatives with all four "
        f"environmental features: "
        f"{complete_negative_count}/{len(negative_df)}"
    )

    # ==================================================================
    # 6. LABEL SAFETY
    # ==================================================================

    banner(
        "6. NEGATIVE LABEL SAFETY"
    )

    negative_status_col = find_column(
        negative_df,
        [
            "occurrenceStatus",
            "occurrence_status"
        ]
    )

    if negative_status_col is not None:

        status_values = (
            negative_df[
                negative_status_col
            ]
            .astype(str)
            .str.strip()
            .str.upper()
        )

        if not (
            status_values == "ABSENT"
        ).all():

            raise RuntimeError(
                "A negative record is not explicitly ABSENT."
            )

    if "sargassum_label" in negative_df.columns:

        existing_negative_labels = pd.to_numeric(
            negative_df[
                "sargassum_label"
            ],
            errors="coerce"
        )

        nonzero = (
            existing_negative_labels
            .notna()
            &
            (
                existing_negative_labels
                !=
                0
            )
        )

        if nonzero.any():
            raise RuntimeError(
                "A verified negative record "
                "does not have label 0."
            )

        negative_df[
            "sargassum_label"
        ] = 0

    else:

        negative_df[
            "sargassum_label"
        ] = 0

    print(
        "[PASS] Verified negative records retain "
        "class-0 label."
    )

    # ==================================================================
    # 7. ADD SOURCE AUDIT COLUMNS
    # ==================================================================

    negative_df[
        "step43_verified_negative"
    ] = True

    negative_df[
        "step43_environmental_complete"
    ] = (
        complete_negative_mask
    )

    negative_df[
        "step43_max_distance_km"
    ] = MAX_DISTANCE_KM

    # ==================================================================
    # 8. FINAL SAVE
    # ==================================================================

    banner(
        "8. FINAL STEP 43 SAVE"
    )

    positive_labels = pd.to_numeric(
        positive_df[
            "sargassum_label"
        ],
        errors="coerce"
    ) if "sargassum_label" in positive_df.columns else pd.Series(dtype=float)

    positive_count = int(
        (
            positive_labels
            ==
            1
        ).sum()
    )

    final_complete_negative_count = int(
        negative_df[
            FEATURES
        ]
        .notna()
        .all(axis=1)
        .sum()
    )

    save_outputs(
        negative_df=
            negative_df,

        report_rows=
            report_rows,

        query_rows=
            query_rows,

        stage=
            "FINAL",

        complete_negative_count=
            final_complete_negative_count
    )

    print(
        f"[SAVED] {OUTPUT_FILE}"
    )

    print(
        f"[SAVED] {REPORT_FILE}"
    )

    print(
        f"[SAVED] {QUERY_LOG_FILE}"
    )

    print(
        f"[SAVED] {STATUS_FILE}"
    )

    # ==================================================================
    # 9. FINAL STATUS
    # ==================================================================

    banner(
        "STEP 43 FINAL SCIENTIFIC STATUS"
    )

    print(
        f"Verified negative records        : "
        f"{len(negative_df)}"
    )

    print(
        f"Negative records complete        : "
        f"{final_complete_negative_count}/"
        f"{len(negative_df)}"
    )

    print(
        f"Total real environmental values  : "
        f"{total_recovered}"
    )

    print(
        f"Positive records available       : "
        f"{positive_count}"
    )

    print()
    print(
        "Explicit ABSENT labels preserved : YES"
    )

    print(
        "Synthetic negatives              : NO"
    )

    print(
        "Missing -> negative              : NO"
    )

    print(
        "No-record -> negative            : NO"
    )

    print(
        "Distance expansion               : NO"
    )

    print(
        "Synthetic environmental values   : NO"
    )

    print(
        "Imputation                       : NO"
    )

    print(
        "Interpolation                    : NO"
    )

    print(
        "Step 39 modified                 : NO"
    )

    print(
        "Step 40 modified                 : NO"
    )

    print(
        "Step 42.3 modified               : NO"
    )

    print(
        "ML training                      : NO"
    )

    print()

    if (
        final_complete_negative_count
        ==
        len(negative_df)
    ):

        print(
            "RESULT: ALL VERIFIED NEGATIVE "
            "RECORDS HAVE FOUR REAL "
            "ENVIRONMENTAL FEATURES."
        )

        print()
        print(
            "NEXT: RUN STEP 44 FINAL ML "
            "DATASET AUDIT."
        )

    else:

        print(
            "RESULT: VERIFIED NEGATIVE "
            "RECORDS STILL HAVE MISSING "
            "ENVIRONMENTAL FEATURES."
        )

        print()
        print(
            "ML training remains blocked "
            "until Step 44 determines "
            "what complete records are actually usable."
        )

    print()
    print(
        "=" * 70
    )

    print(
        "STEP 43 COMPLETE"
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
            "[STOPPED] Step 43 interrupted."
        )

        print(
            "Existing checkpoint output remains on disk."
        )

        sys.exit(1)

    except Exception as exc:

        print()
        print(
            "[ERROR] Step 43 failed:"
        )

        print(
            str(exc)
        )

        sys.exit(1)
