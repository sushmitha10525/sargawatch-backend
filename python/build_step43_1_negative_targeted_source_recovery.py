"""
======================================================================
SARGAWATCH STEP 43.1
NEGATIVE TARGETED REAL ENVIRONMENTAL SOURCE RECOVERY
======================================================================

PURPOSE
-------
Recover the missing environmental features for the TWO scientifically
verified GBIF explicit-absence records from Step 42.3.

TARGETS
-------
Only verified class-0 records from:

    processed_data/
        step42_3_verified_gbif_negative_labels.csv

SCIENTIFIC SAFETY RULES
-----------------------
1. Only Step 42.3 verified explicit ABSENT records are processed.
2. Existing class-0 labels are preserved.
3. Positive labels are never modified.
4. Original coordinates are preserved.
5. Original event dates are preserved.
6. No missing data is converted to negative.
7. No "no record" is converted to negative.
8. No synthetic environmental values.
9. No mean/median imputation.
10. No interpolation.
11. No spatial averaging.
12. No distance-based value calculation.
13. Source coordinate must be <= MAX_DISTANCE_KM.
14. Only real source observations are accepted.
15. SST uses real NOAA/NCEI OISST daily NetCDF.
16. Chlorophyll uses real monthly Aqua MODIS ERDDAP data.
17. Kd_490 uses real daily Aqua MODIS ERDDAP data.
18. Current speed uses real OSCAR u/v observations.
19. OSCAR depth is REAL DATASET DEPTH = +15 m.
20. Current speed is magnitude of the real source u/v pair.
21. No ML training.
22. Step 39 is never modified.
23. Step 40 is never modified.
24. Step 42.3 is never modified.

SPATIAL RULE
------------
Maximum accepted source-target distance:

    15.0 km

TEMPORAL RULES
--------------
SST:
    Exact target day.

Chlorophyll:
    Same target year/month.

Kd_490:
    Exact target day.

Current speed:
    Nearest REAL OSCAR observation within
    CURRENT_DATE_TOLERANCE_DAYS.

SOURCES
-------
SST:
    NOAA/NCEI OISST v2.1
    Daily AVHRR NetCDF
    THREDDS fileServer

Chlorophyll:
    NASA Aqua MODIS monthly
    NOAA OceanWatch ERDDAP

Kd_490:
    NASA Aqua MODIS daily
    NOAA OceanWatch ERDDAP

Current speed:
    OSCAR 5-day 1992-2018
    NOAA OceanWatch ERDDAP

OUTPUTS
-------
processed_data/
    step43_1_negative_targeted_source_recovery.csv
    step43_1_negative_targeted_source_recovery_report.csv
    step43_1_negative_targeted_source_recovery_query_log.csv
    step43_1_negative_targeted_source_recovery_status.json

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

STEP39_FILE = (
    PROCESSED_DIR
    / "step39_historical_environmental_spatial_alignment.csv"
)

STEP40_FILE = (
    PROCESSED_DIR
    / "step40_historical_sst_acquisition.csv"
)

STEP42_3_FILE = (
    PROCESSED_DIR
    / "step42_3_verified_gbif_negative_labels.csv"
)

STEP43_FILE = (
    PROCESSED_DIR
    / "step43_negative_environmental_feature_recovery.csv"
)

OUTPUT_FILE = (
    PROCESSED_DIR
    / "step43_1_negative_targeted_source_recovery.csv"
)

REPORT_FILE = (
    PROCESSED_DIR
    / "step43_1_negative_targeted_source_recovery_report.csv"
)

QUERY_LOG_FILE = (
    PROCESSED_DIR
    / "step43_1_negative_targeted_source_recovery_query_log.csv"
)

STATUS_FILE = (
    PROCESSED_DIR
    / "step43_1_negative_targeted_source_recovery_status.json"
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

EXPECTED_NEGATIVE_COUNT = 2

MAX_DISTANCE_KM = 15.0

DAILY_DATE_TOLERANCE_DAYS = 0

CURRENT_DATE_TOLERANCE_DAYS = 3

REQUEST_TIMEOUT_SECONDS = 90

MAX_REQUEST_RETRIES = 2

REQUEST_DELAY_SECONDS = 0.20

ERDDAP_LAT_RADIUS = 0.25
ERDDAP_LON_RADIUS = 0.25


# ======================================================================
# REAL SOURCE PERIODS
# ======================================================================

SOURCE_PERIODS = {

    "sst": {
        "start": pd.Timestamp(
            "1981-09-01",
            tz="UTC"
        ),
        "end": None,
    },

    "chlorophyll": {
        "start": pd.Timestamp(
            "2002-07-01",
            tz="UTC"
        ),
        "end": pd.Timestamp(
            "2018-07-01",
            tz="UTC"
        ),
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
    },
}


# ======================================================================
# REAL PUBLIC DATA SOURCES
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

        # IMPORTANT:
        # Official OSCAR dataset has ONLY ONE depth value:
        # +15.0 m.
        "depth":
            15.0,
    },
}


# ======================================================================
# FEATURES
# ======================================================================

FEATURES = [
    "chlorophyll",
    "sst",
    "current_speed",
    "Kd_490",
]


# ======================================================================
# GENERAL HELPERS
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
        result = float(value)

        if not np.isfinite(result):
            return np.nan

        return result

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
        math.sin(dlat / 2) ** 2
        +
        math.cos(lat1)
        * math.cos(lat2)
        * math.sin(dlon / 2) ** 2
    )

    c = (
        2
        * math.asin(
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
        normalize_name(column):
            column
        for column in df.columns
    }

    for candidate in candidates:

        key = normalize_name(candidate)

        if key in mapping:
            return mapping[key]

    return None


# ======================================================================
# SOURCE PERIOD CHECK
# ======================================================================

def source_date_is_supported(
    feature,
    target_date
):
    target_day = normalize_day(
        target_date
    )

    if pd.isna(target_day):
        return (
            False,
            "INVALID_TARGET_DATE"
        )

    period = SOURCE_PERIODS[
        feature
    ]

    if target_day < period["start"]:
        return (
            False,
            "TARGET_DATE_BEFORE_SOURCE_START"
        )

    if (
        period["end"] is not None
        and
        target_day > period["end"]
    ):
        return (
            False,
            "TARGET_DATE_AFTER_SOURCE_END"
        )

    return (
        True,
        "DATE_WITHIN_SOURCE_PERIOD"
    )


# ======================================================================
# LOAD VERIFIED NEGATIVES
# ======================================================================

def load_verified_negatives():
    banner(
        "1. LOADING STEP 42.3 VERIFIED NEGATIVES"
    )

    if not STEP42_3_FILE.exists():
        raise FileNotFoundError(
            f"Required Step 42.3 file not found:\n"
            f"{STEP42_3_FILE}"
        )

    df = pd.read_csv(
        STEP42_3_FILE,
        low_memory=False
    )

    print(
        f"Rows loaded: {len(df):,}"
    )

    print(
        f"Columns loaded: {len(df.columns):,}"
    )

    if len(df) == 0:
        raise ValueError(
            "No verified negative records found."
        )

    # --------------------------------------------------------------
    # IDENTIFICATION COLUMNS
    # --------------------------------------------------------------

    id_col = find_column(
        df,
        [
            "gbifID",
            "gbifid",
            "id",
            "key",
            "identifier",
            "occurrenceID"
        ]
    )

    lat_col = find_column(
        df,
        [
            "decimalLatitude",
            "latitude",
            "_latitude",
            "lat"
        ]
    )

    lon_col = find_column(
        df,
        [
            "decimalLongitude",
            "longitude",
            "_longitude",
            "lon"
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

    label_col = find_column(
        df,
        [
            "sargassum_label",
            "label"
        ]
    )

    status_col = find_column(
        df,
        [
            "occurrenceStatus"
        ]
    )

    if id_col is None:
        raise ValueError(
            "GBIF identifier column not found."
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

    if label_col is None:
        print(
            "[WARNING] Label column missing. "
            "Creating class-0 column from verified-negative input."
        )

        df["sargassum_label"] = 0
        label_col = "sargassum_label"

    # --------------------------------------------------------------
    # HARD SCIENTIFIC GATE
    # --------------------------------------------------------------

    labels = pd.to_numeric(
        df[label_col],
        errors="coerce"
    )

    invalid_label_mask = (
        labels != 0
    )

    if invalid_label_mask.any():
        raise RuntimeError(
            "Step 42.3 file contains non-zero labels. "
            "Step 43.1 requires verified class-0 records only."
        )

    # --------------------------------------------------------------
    # VALID COORDINATES / DATES
    # --------------------------------------------------------------

    df["_target_lat"] = pd.to_numeric(
        df[lat_col],
        errors="coerce"
    )

    df["_target_lon"] = pd.to_numeric(
        df[lon_col],
        errors="coerce"
    )

    df["_target_date"] = pd.to_datetime(
        df[date_col],
        errors="coerce",
        utc=True
    )

    if df["_target_lat"].isna().any():
        raise RuntimeError(
            "Verified negative record contains invalid latitude."
        )

    if df["_target_lon"].isna().any():
        raise RuntimeError(
            "Verified negative record contains invalid longitude."
        )

    if df["_target_date"].isna().any():
        raise RuntimeError(
            "Verified negative record contains invalid event date."
        )

    # --------------------------------------------------------------
    # PROJECT REGION
    # --------------------------------------------------------------

    inside_region = (
        df["_target_lat"].between(
            -40.0,
            30.0,
            inclusive="both"
        )
        &
        df["_target_lon"].between(
            40.0,
            120.0,
            inclusive="both"
        )
    )

    if not inside_region.all():
        raise RuntimeError(
            "A verified negative record is outside the "
            "SARGAWATCH project region."
        )

    print(
        f"Verified negative rows: {len(df)}"
    )

    print(
        f"Negative labels: "
        f"{int((labels == 0).sum())}"
    )

    print(
        f"Coordinates valid: "
        f"{int(df['_target_lat'].notna().sum())}/{len(df)}"
    )

    print(
        f"Dates valid: "
        f"{int(df['_target_date'].notna().sum())}/{len(df)}"
    )

    for idx, row in df.iterrows():

        identifier = row[id_col]

        print(
            f"  negative={identifier} "
            f"lat={row['_target_lat']} "
            f"lon={row['_target_lon']} "
            f"date={row['_target_date']}"
        )

    return (
        df,
        id_col
    )


# ======================================================================
# OPTIONAL CHLOROPHYLL PRESERVATION FROM STEP 43
# ======================================================================

def merge_existing_step43_values(
    negatives,
    id_col
):
    banner(
        "2. LOADING EXISTING STEP 43 REAL NEGATIVE FEATURES"
    )

    if not STEP43_FILE.exists():
        print(
            "[INFO] Step 43 file not found. "
            "Starting directly from Step 42.3 negatives."
        )
        return negatives

    try:
        step43 = pd.read_csv(
            STEP43_FILE,
            low_memory=False
        )

    except Exception as exc:
        print(
            f"[WARNING] Step 43 could not be loaded: {exc}"
        )
        return negatives

    step43_id_col = find_column(
        step43,
        [
            id_col,
            "gbifID",
            "gbifid",
            "id",
            "identifier",
            "key"
        ]
    )

    if step43_id_col is None:
        print(
            "[WARNING] Step 43 identifier column not found."
        )
        return negatives

    print(
        f"Step 43 rows found: {len(step43):,}"
    )

    feature_cols = [
        feature
        for feature in FEATURES
        if feature in step43.columns
    ]

    if not feature_cols:
        return negatives

    merge_columns = [
        step43_id_col
    ] + feature_cols

    existing = (
        step43[
            merge_columns
        ]
        .drop_duplicates(
            subset=[step43_id_col]
        )
        .copy()
    )

    existing = existing.rename(
        columns={
            step43_id_col:
                "__step43_id"
        }
    )

    temp_id = negatives[
        id_col
    ].astype(str)

    existing_id = existing[
        "__step43_id"
    ].astype(str)

    lookup = {
        key: row
        for key, row in existing.set_index(
            "__step43_id"
        ).iterrows()
    }

    transferred = 0

    for index in negatives.index:

        key = temp_id.loc[index]

        if key not in lookup:
            continue

        source_row = lookup[key]

        for feature in feature_cols:

            source_value = safe_float(
                source_row.get(
                    feature,
                    np.nan
                )
            )

            if pd.isna(source_value):
                continue

            negatives.at[
                index,
                feature
            ] = source_value

            transferred += 1

    print(
        f"Existing real negative feature values preserved: "
        f"{transferred}"
    )

    return negatives


# ======================================================================
# LONGITUDE CONVERSION
# ======================================================================

def convert_longitude(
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


# ======================================================================
# ERDDAP QUERY CONSTRUCTION
# ======================================================================

def build_erddap_query(
    feature,
    target_date,
    target_lat,
    target_lon
):
    config = SOURCE_CONFIG[
        feature
    ]

    server = config["server"]
    dataset = config["dataset"]

    lon = convert_longitude(
        target_lon,
        config["longitude_mode"]
    )

    min_lat = max(
        -90.0,
        target_lat - ERDDAP_LAT_RADIUS
    )

    max_lat = min(
        90.0,
        target_lat + ERDDAP_LAT_RADIUS
    )

    min_lon = lon - ERDDAP_LON_RADIUS
    max_lon = lon + ERDDAP_LON_RADIUS

    target_day = normalize_day(
        target_date
    )

    if feature == "chlorophyll":

        month_start = target_day.replace(
            day=1
        )

        next_month = (
            month_start
            +
            pd.offsets.MonthBegin(1)
        )

        start_text = month_start.strftime(
            "%Y-%m-%dT00:00:00Z"
        )

        end_text = next_month.strftime(
            "%Y-%m-%dT00:00:00Z"
        )

        expression = (
            "chla"
            f"[({start_text}):({end_text})]"
            f"[({min_lat}):({max_lat})]"
            f"[({min_lon}):({max_lon})]"
        )

    elif feature == "Kd_490":

        date_text = target_day.strftime(
            "%Y-%m-%dT00:00:00Z"
        )

        expression = (
            "Kd_490"
            f"[({date_text}):({date_text})]"
            f"[({min_lat}):({max_lat})]"
            f"[({min_lon}):({max_lon})]"
        )

    elif feature == "current_speed":

        start = (
            target_day
            -
            pd.Timedelta(
                days=CURRENT_DATE_TOLERANCE_DAYS
            )
        )

        end = (
            target_day
            +
            pd.Timedelta(
                days=CURRENT_DATE_TOLERANCE_DAYS
            )
        )

        start_text = start.strftime(
            "%Y-%m-%dT00:00:00Z"
        )

        end_text = end.strftime(
            "%Y-%m-%dT00:00:00Z"
        )

        depth = (
            SOURCE_CONFIG[
                feature
            ]["depth"]
        )

        # IMPORTANT:
        # OSCAR metadata states depth = +15.0 m.
        #
        # We query u and v SEPARATELY.
        # This avoids the earlier failing combined-vector request.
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

        return {
            "u":
                server
                + "/griddap/"
                + dataset
                + ".csv?"
                + expression_u,

            "v":
                server
                + "/griddap/"
                + dataset
                + ".csv?"
                + expression_v,
        }

    else:
        raise ValueError(
            f"Unsupported ERDDAP feature: {feature}"
        )

    return {
        "main":
            server
            + "/griddap/"
            + dataset
            + ".csv?"
            + expression
    }


# ======================================================================
# HTTP REQUEST
# ======================================================================

def request_text(url):
    headers = {
        "User-Agent":
            "SARGAWATCH/1.0 targeted negative source recovery"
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
                time.sleep(
                    attempt
                )

    return (
        None,
        "REQUEST_FAILED"
    )


def parse_csv_text(text):
    if text is None:
        return None

    if not text.strip():
        return None

    try:
        return pd.read_csv(
            StringIO(text)
        )

    except Exception as exc:
        print(
            f"[WARNING] CSV parsing failed: {exc}"
        )
        return None


# ======================================================================
# ERDDAP COLUMN FINDERS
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


# ======================================================================
# STANDARD SOURCE FILTER
# ======================================================================

def add_source_coordinates_and_time(
    df
):
    if df is None or df.empty:
        return None

    lat_col, lon_col = find_lat_lon(df)

    if (
        lat_col is None
        or
        lon_col is None
    ):
        return None

    df = df.copy()

    df["_source_lat"] = pd.to_numeric(
        df[lat_col],
        errors="coerce"
    )

    df["_source_lon"] = pd.to_numeric(
        df[lon_col],
        errors="coerce"
    )

    time_col = find_time_column(df)

    if time_col is None:
        df["_source_time"] = pd.NaT

    else:
        df["_source_time"] = pd.to_datetime(
            df[time_col],
            errors="coerce",
            utc=True
        )

    df = df.loc[
        df["_source_lat"].notna()
        &
        df["_source_lon"].notna()
    ].copy()

    return df


# ======================================================================
# CHOOSE STANDARD SCALAR SOURCE VALUE
# ======================================================================

def choose_scalar_source(
    feature,
    source_df,
    target_date,
    target_lat,
    target_lon
):
    if source_df is None:
        return None

    if source_df.empty:
        return None

    working = add_source_coordinates_and_time(
        source_df
    )

    if working is None:
        return None

    # --------------------------------------------------------------
    # VALUE COLUMN
    # --------------------------------------------------------------

    if feature == "chlorophyll":

        value_col = find_column(
            working,
            [
                "chla",
                "chlor_a",
                "chlorophyll"
            ]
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

    else:

        raise ValueError(
            f"Unsupported scalar feature: {feature}"
        )

    if value_col is None:
        return None

    working["_value"] = pd.to_numeric(
        working[value_col],
        errors="coerce"
    )

    working = working.loc[
        working["_value"].notna()
        &
        np.isfinite(
            working["_value"]
        )
    ].copy()

    if working.empty:
        return None

    # --------------------------------------------------------------
    # TIME FILTER
    # --------------------------------------------------------------

    target_day = normalize_day(
        target_date
    )

    if not working["_source_time"].notna().any():
        return None

    working["_source_day"] = (
        working["_source_time"]
        .dt.normalize()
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

    # --------------------------------------------------------------
    # SPATIAL DISTANCE
    # --------------------------------------------------------------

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
    ].copy()

    working = working.loc[
        working["_distance_km"]
        <=
        MAX_DISTANCE_KM
    ].copy()

    if working.empty:
        return None

    if feature == "chlorophyll":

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
                best[
                    "_date_difference_days"
                ]
            ),
    }


# ======================================================================
# OSCAR CURRENT SPEED
# ======================================================================

def recover_oscar_current_speed(
    target_date,
    target_lat,
    target_lon
):
    urls = build_erddap_query(
        "current_speed",
        target_date,
        target_lat,
        target_lon
    )

    # --------------------------------------------------------------
    # U QUERY
    # --------------------------------------------------------------

    u_text, u_status = request_text(
        urls["u"]
    )

    if u_status != "SUCCESS":
        return (
            None,
            {
                "u_url":
                    urls["u"],
                "v_url":
                    urls["v"],
                "status":
                    "REQUEST_FAILED_U"
            }
        )

    u_df = parse_csv_text(
        u_text
    )

    if u_df is None or u_df.empty:
        return (
            None,
            {
                "u_url":
                    urls["u"],
                "v_url":
                    urls["v"],
                "status":
                    "NO_SOURCE_ROWS_U"
            }
        )

    # --------------------------------------------------------------
    # V QUERY
    # --------------------------------------------------------------

    v_text, v_status = request_text(
        urls["v"]
    )

    if v_status != "SUCCESS":
        return (
            None,
            {
                "u_url":
                    urls["u"],
                "v_url":
                    urls["v"],
                "status":
                    "REQUEST_FAILED_V"
            }
        )

    v_df = parse_csv_text(
        v_text
    )

    if v_df is None or v_df.empty:
        return (
            None,
            {
                "u_url":
                    urls["u"],
                "v_url":
                    urls["v"],
                "status":
                    "NO_SOURCE_ROWS_V"
            }
        )

    # --------------------------------------------------------------
    # STANDARDIZE U/V
    # --------------------------------------------------------------

    u_df = add_source_coordinates_and_time(
        u_df
    )

    v_df = add_source_coordinates_and_time(
        v_df
    )

    if u_df is None or v_df is None:
        return (
            None,
            {
                "u_url":
                    urls["u"],
                "v_url":
                    urls["v"],
                "status":
                    "UNRESOLVED_SOURCE_COORDINATES"
            }
        )

    u_col = find_column(
        u_df,
        [
            "u",
            "uo"
        ]
    )

    v_col = find_column(
        v_df,
        [
            "v",
            "vo"
        ]
    )

    if u_col is None or v_col is None:
        return (
            None,
            {
                "u_url":
                    urls["u"],
                "v_url":
                    urls["v"],
                "status":
                    "UNRESOLVED_U_V_VARIABLES"
            }
        )

    u_df["_u_value"] = pd.to_numeric(
        u_df[u_col],
        errors="coerce"
    )

    v_df["_v_value"] = pd.to_numeric(
        v_df[v_col],
        errors="coerce"
    )

    u_df = u_df.loc[
        u_df["_u_value"].notna()
        &
        np.isfinite(u_df["_u_value"])
    ].copy()

    v_df = v_df.loc[
        v_df["_v_value"].notna()
        &
        np.isfinite(v_df["_v_value"])
    ].copy()

    if u_df.empty or v_df.empty:
        return (
            None,
            {
                "u_url":
                    urls["u"],
                "v_url":
                    urls["v"],
                "status":
                    "REAL_U_V_VALUES_MISSING"
            }
        )

    # --------------------------------------------------------------
    # MATCH ACTUAL SOURCE GRID CELLS
    # --------------------------------------------------------------

    u_df = u_df.rename(
        columns={
            "_u_value":
                "_u",
        }
    )

    v_df = v_df.rename(
        columns={
            "_v_value":
                "_v",
        }
    )

    key_cols = [
        "_source_time",
        "_source_lat",
        "_source_lon"
    ]

    u_small = u_df[
        key_cols + ["_u"]
    ].copy()

    v_small = v_df[
        key_cols + ["_v"]
    ].copy()

    merged = pd.merge(
        u_small,
        v_small,
        on=key_cols,
        how="inner"
    )

    if merged.empty:
        return (
            None,
            {
                "u_url":
                    urls["u"],
                "v_url":
                    urls["v"],
                "status":
                    "NO_MATCHING_U_V_SOURCE_CELLS"
            }
        )

    # --------------------------------------------------------------
    # REAL SOURCE CURRENT SPEED
    # --------------------------------------------------------------

    merged["_speed"] = np.sqrt(
        merged["_u"] ** 2
        +
        merged["_v"] ** 2
    )

    merged = merged.loc[
        merged["_speed"].notna()
        &
        np.isfinite(
            merged["_speed"]
        )
    ].copy()

    if merged.empty:
        return (
            None,
            {
                "u_url":
                    urls["u"],
                "v_url":
                    urls["v"],
                "status":
                    "REAL_CURRENT_SPEED_MISSING"
            }
        )

    target_day = normalize_day(
        target_date
    )

    merged["_source_day"] = (
        merged["_source_time"]
        .dt.normalize()
    )

    merged["_date_difference_days"] = (
        (
            merged["_source_day"]
            -
            target_day
        )
        .dt.total_seconds()
        .abs()
        /
        86400.0
    )

    merged = merged.loc[
        merged["_date_difference_days"]
        <=
        CURRENT_DATE_TOLERANCE_DAYS
    ].copy()

    if merged.empty:
        return (
            None,
            {
                "u_url":
                    urls["u"],
                "v_url":
                    urls["v"],
                "status":
                    "NO_REAL_OSCAR_DATE_WITHIN_TOLERANCE"
            }
        )

    merged["_distance_km"] = merged.apply(
        lambda row:
        haversine_km(
            target_lat,
            target_lon,
            row["_source_lat"],
            row["_source_lon"]
        ),
        axis=1
    )

    merged = merged.loc[
        merged["_distance_km"].notna()
    ].copy()

    merged = merged.loc[
        merged["_distance_km"]
        <=
        MAX_DISTANCE_KM
    ].copy()

    if merged.empty:
        return (
            None,
            {
                "u_url":
                    urls["u"],
                "v_url":
                    urls["v"],
                "status":
                    "SOURCE_DISTANCE_EXCEEDS_LIMIT"
            }
        )

    merged = merged.sort_values(
        [
            "_date_difference_days",
            "_distance_km"
        ]
    )

    best = merged.iloc[0]

    return (
        {
            "value":
                float(
                    best["_speed"]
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
                    best[
                        "_date_difference_days"
                    ]
                ),

            "u":
                float(
                    best["_u"]
                ),

            "v":
                float(
                    best["_v"]
                ),
        },
        {
            "u_url":
                urls["u"],
            "v_url":
                urls["v"],
            "status":
                "REAL_OSCAR_SOURCE_MATCH"
        }
    )


# ======================================================================
# SST FILE DOWNLOAD
# ======================================================================

NCEI_BASE_URL = (
    "https://www.ncei.noaa.gov/thredds/fileServer/"
    "OisstBase/NetCDF/V2.1/AVHRR"
)


def sst_filename(target_date):

    target_day = normalize_day(
        target_date
    )

    return (
        "oisst-avhrr-v02r01."
        +
        target_day.strftime(
            "%Y%m%d"
        )
        +
        ".nc"
    )


def sst_file_url(target_date):

    filename = sst_filename(
        target_date
    )

    year_month = normalize_day(
        target_date
    ).strftime(
        "%Y%m"
    )

    return (
        NCEI_BASE_URL
        + "/"
        + year_month
        + "/"
        + filename
    )


def ensure_sst_file(
    target_date
):
    SST_CACHE_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    filename = sst_filename(
        target_date
    )

    path = (
        SST_CACHE_DIR
        / filename
    )

    if path.exists():
        print(
            f"[SST CACHE] {filename}"
        )
        return (
            path,
            "CACHE"
        )

    url = sst_file_url(
        target_date
    )

    headers = {
        "User-Agent":
            "SARGAWATCH/1.0 targeted SST recovery"
    }

    for attempt in range(
        1,
        MAX_REQUEST_RETRIES + 1
    ):

        try:

            print(
                f"[SST DOWNLOAD] "
                f"{filename} "
                f"(attempt {attempt}/"
                f"{MAX_REQUEST_RETRIES})"
            )

            response = requests.get(
                url,
                headers=headers,
                timeout=REQUEST_TIMEOUT_SECONDS
            )

            response.raise_for_status()

            with open(
                path,
                "wb"
            ) as handle:
                handle.write(
                    response.content
                )

            print(
                f"[SST DOWNLOADED] {path}"
            )

            return (
                path,
                "DOWNLOADED"
            )

        except Exception as exc:

            print(
                f"[WARNING] SST download failed: "
                f"{exc}"
            )

            if attempt < MAX_REQUEST_RETRIES:
                time.sleep(
                    attempt
                )

    return (
        None,
        "DOWNLOAD_FAILED"
    )


# ======================================================================
# SST RECOVERY FROM REAL NCEI GRID
# ======================================================================

def recover_sst(
    target_date,
    target_lat,
    target_lon
):
    file_path, file_status = ensure_sst_file(
        target_date
    )

    if file_path is None:
        return (
            None,
            {
                "status":
                    "SST_DOWNLOAD_FAILED",
                "source_url":
                    sst_file_url(
                        target_date
                    )
            }
        )

    try:

        ds = xr.open_dataset(
            file_path
        )

    except Exception as exc:

        return (
            None,
            {
                "status":
                    "SST_NETCDF_OPEN_FAILED",
                "error":
                    str(exc)
            }
        )

    try:

        if "sst" not in ds.variables:
            return (
                None,
                {
                    "status":
                        "SST_VARIABLE_NOT_FOUND"
                }
            )

        if "time" not in ds.coords:
            return (
                None,
                {
                    "status":
                        "SST_TIME_COORDINATE_NOT_FOUND"
                }
            )

        if "lat" not in ds.coords:
            return (
                None,
                {
                    "status":
                        "SST_LAT_COORDINATE_NOT_FOUND"
                }
            )

        if "lon" not in ds.coords:
            return (
                None,
                {
                    "status":
                        "SST_LON_COORDINATE_NOT_FOUND"
                }
            )

        target_day = normalize_day(
            target_date
        )

        # ----------------------------------------------------------
        # EXACT REAL TARGET DAY
        # ----------------------------------------------------------

        actual_times = pd.to_datetime(
            ds["time"].values,
            utc=True
        )

        matching_indices = []

        for idx, value in enumerate(
            actual_times
        ):

            if (
                pd.Timestamp(value)
                .normalize()
                ==
                target_day
            ):
                matching_indices.append(
                    idx
                )

        if not matching_indices:
            return (
                None,
                {
                    "status":
                        "SST_EXACT_DAY_NOT_PRESENT"
                }
            )

        time_index = matching_indices[0]

        # ----------------------------------------------------------
        # REAL SOURCE GRID COORDINATE
        # ----------------------------------------------------------

        lat_values = np.asarray(
            ds["lat"].values,
            dtype=float
        )

        lon_values = np.asarray(
            ds["lon"].values,
            dtype=float
        )

        if lat_values.size == 0:
            return (
                None,
                {
                    "status":
                        "SST_EMPTY_LAT_GRID"
                }
            )

        if lon_values.size == 0:
            return (
                None,
                {
                    "status":
                        "SST_EMPTY_LON_GRID"
                }
            )

        lat_index = int(
            np.argmin(
                np.abs(
                    lat_values
                    -
                    target_lat
                )
            )
        )

        lon_index = int(
            np.argmin(
                np.abs(
                    lon_values
                    -
                    target_lon
                )
            )
        )

        source_lat = float(
            lat_values[
                lat_index
            ]
        )

        source_lon = float(
            lon_values[
                lon_index
            ]
        )

        distance = haversine_km(
            target_lat,
            target_lon,
            source_lat,
            source_lon
        )

        if (
            not np.isfinite(distance)
            or
            distance > MAX_DISTANCE_KM
        ):

            return (
                None,
                {
                    "status":
                        "SOURCE_DISTANCE_EXCEEDS_LIMIT",
                    "source_latitude":
                        source_lat,
                    "source_longitude":
                        source_lon,
                    "distance_km":
                        distance,
                    "source_file":
                        str(file_path)
                }
            )

        # ----------------------------------------------------------
        # REAL SST EXTRACTION
        # ----------------------------------------------------------

        da = ds["sst"]

        if "zlev" in da.dims:

            source_value = da.isel(
                time=time_index,
                zlev=0,
                lat=lat_index,
                lon=lon_index
            ).values

        else:

            source_value = da.isel(
                time=time_index,
                lat=lat_index,
                lon=lon_index
            ).values

        source_value = np.asarray(
            source_value
        ).squeeze()

        if source_value.size != 1:
            return (
                None,
                {
                    "status":
                        "SST_SOURCE_VALUE_UNRESOLVED"
                }
            )

        value = float(
            source_value
        )

        if not np.isfinite(value):
            return (
                None,
                {
                    "status":
                        "REAL_SST_VALUE_MISSING",
                    "source_latitude":
                        source_lat,
                    "source_longitude":
                        source_lon,
                    "distance_km":
                        distance
                }
            )

        source_time = pd.Timestamp(
            actual_times[
                time_index
            ]
        ).isoformat()

        return (
            {
                "value":
                    value,

                "source_latitude":
                    source_lat,

                "source_longitude":
                    source_lon,

                "source_date":
                    source_time,

                "distance_km":
                    float(distance),

                "date_difference_days":
                    0.0,

                "source_file":
                    str(file_path),

                "source_url":
                    sst_file_url(
                        target_date
                    )
            },
            {
                "status":
                    "REAL_NCEI_SST_MATCH"
            }
        )

    finally:

        try:
            ds.close()
        except Exception:
            pass


# ======================================================================
# ONE FEATURE RECOVERY
# ======================================================================

def recover_feature(
    feature,
    target_date,
    target_lat,
    target_lon
):
    supported, reason = (
        source_date_is_supported(
            feature,
            target_date
        )
    )

    if not supported:
        return (
            None,
            {
                "status":
                    reason
            }
        )

    # --------------------------------------------------------------
    # SST
    # --------------------------------------------------------------

    if feature == "sst":

        return recover_sst(
            target_date,
            target_lat,
            target_lon
        )

    # --------------------------------------------------------------
    # CURRENT SPEED
    # --------------------------------------------------------------

    if feature == "current_speed":

        return recover_oscar_current_speed(
            target_date,
            target_lat,
            target_lon
        )

    # --------------------------------------------------------------
    # CHLOROPHYLL / KD490
    # --------------------------------------------------------------

    queries = build_erddap_query(
        feature,
        target_date,
        target_lat,
        target_lon
    )

    url = queries["main"]

    response_text, request_status = request_text(
        url
    )

    if request_status != "SUCCESS":

        return (
            None,
            {
                "status":
                    "REQUEST_FAILED",
                "query_url":
                    url
            }
        )

    source_df = parse_csv_text(
        response_text
    )

    if (
        source_df is None
        or
        source_df.empty
    ):

        return (
            None,
            {
                "status":
                    "NO_SOURCE_ROWS",
                "query_url":
                    url
            }
        )

    result = choose_scalar_source(
        feature,
        source_df,
        target_date,
        target_lat,
        target_lon
    )

    if result is None:

        return (
            None,
            {
                "status":
                    "NO_ACCEPTABLE_REAL_OBSERVATION",
                "query_url":
                    url
            }
        )

    return (
        result,
        {
            "status":
                "REAL_SOURCE_MATCH",
            "query_url":
                url
        }
    )


# ======================================================================
# SAVE
# ======================================================================

def save_outputs(
    df,
    report_rows,
    query_rows,
    stage,
    completed=False
):
    try:

        df_to_save = df.copy()

        internal_columns = [
            "_target_lat",
            "_target_lon",
            "_target_date"
        ]

        output_columns = [
            column
            for column
            in df_to_save.columns
            if column not in internal_columns
        ]

        df_to_save[
            output_columns
        ].to_csv(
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

        labels = pd.to_numeric(
            df["sargassum_label"],
            errors="coerce"
        )

        complete_mask = (
            df[
                FEATURES
            ]
            .notna()
            .all(axis=1)
        )

        complete_count = int(
            complete_mask.sum()
        )

        status = {
            "step":
                "43.1",

            "step_name":
                "NEGATIVE TARGETED REAL "
                "ENVIRONMENTAL SOURCE RECOVERY",

            "timestamp_utc":
                utc_now(),

            "stage":
                stage,

            "completed":
                bool(completed),

            "verified_negative_targets":
                len(df),

            "positive_labels":
                int(
                    (labels == 1).sum()
                ),

            "negative_labels":
                int(
                    (labels == 0).sum()
                ),

            "negative_records_with_all_four_features":
                complete_count,

            "scientific_safety":
                {
                    "explicit_absent_only":
                        True,

                    "missing_to_negative":
                        False,

                    "no_record_to_negative":
                        False,

                    "synthetic_negatives":
                        False,

                    "random_negatives":
                        False,

                    "threshold_negatives":
                        False,

                    "distance_expanded":
                        False,

                    "synthetic_environmental_values":
                        False,

                    "imputation":
                        False,

                    "interpolation":
                        False,

                    "spatial_averaging":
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

            "spatial_rule":
                {
                    "max_distance_km":
                        MAX_DISTANCE_KM
                },

            "sources":
                {
                    "sst":
                        "NOAA/NCEI OISST v2.1 daily AVHRR",

                    "chlorophyll":
                        "NASA Aqua MODIS monthly via NOAA OceanWatch ERDDAP",

                    "Kd_490":
                        "NASA Aqua MODIS daily via NOAA OceanWatch ERDDAP",

                    "current_speed":
                        "OSCAR 5-day via NOAA OceanWatch ERDDAP"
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

    except Exception as exc:

        print(
            f"[WARNING] Output save failed: {exc}"
        )


# ======================================================================
# MAIN
# ======================================================================

def main():

    banner(
        "SARGAWATCH STEP 43.1\n"
        "NEGATIVE TARGETED REAL ENVIRONMENTAL "
        "SOURCE RECOVERY"
    )

    print(
        f"""
SCIENTIFIC SAFETY MODE

  Verified explicit ABSENT records only
  Class-0 labels preserved
  No new labels created

  Real target coordinates only
  Real target event dates only

  SST:
      NOAA/NCEI OISST daily NetCDF

  Chlorophyll:
      NASA Aqua MODIS monthly

  Kd_490:
      NASA Aqua MODIS daily

  Current speed:
      OSCAR 5-day
      REAL depth = +15.0 m

  Maximum source-target distance:
      {MAX_DISTANCE_KM:.1f} km

  No synthetic values
  No imputation
  No interpolation
  No spatial averaging
  No distance expansion

  Step 39 NOT modified
  Step 40 NOT modified
  Step 42.3 NOT modified

  NO ML TRAINING IN STEP 43.1
"""
    )

    # ==============================================================
    # 1. LOAD VERIFIED NEGATIVES
    # ==============================================================

    negatives, id_col = (
        load_verified_negatives()
    )

    # ==============================================================
    # 2. MERGE EXISTING STEP 43 REAL VALUES
    # ==============================================================

    negatives = merge_existing_step43_values(
        negatives,
        id_col
    )

    # Ensure all feature columns exist.
    for feature in FEATURES:

        if feature not in negatives.columns:

            negatives[
                feature
            ] = np.nan

    # ==============================================================
    # 3. INITIAL STATUS
    # ==============================================================

    banner(
        "3. INITIAL NEGATIVE ENVIRONMENTAL STATUS"
    )

    for feature in FEATURES:

        numeric = pd.to_numeric(
            negatives[feature],
            errors="coerce"
        )

        print(
            f"{feature:<18}"
            f"available={int(numeric.notna().sum()):2d}"
            f" missing={int(numeric.isna().sum()):2d}"
        )

    # ==============================================================
    # 4. RECOVERY
    # ==============================================================

    banner(
        "4. TARGETED REAL ENVIRONMENTAL RECOVERY"
    )

    report_rows = []
    query_rows = []

    total_recovered = 0

    response_cache = {}

    original_labels = (
        negatives[
            "sargassum_label"
        ].copy()
    )

    original_lat = (
        negatives[
            "_target_lat"
        ].copy()
    )

    original_lon = (
        negatives[
            "_target_lon"
        ].copy()
    )

    original_date = (
        negatives[
            "_target_date"
        ].copy()
    )

    for feature in FEATURES:

        print()
        print(
            f"FEATURE: {feature}"
        )

        line()

        recovered = 0
        request_failures = 0
        no_source_rows = 0
        no_observation = 0
        unsupported_dates = 0

        distances = []
        date_gaps = []

        for index in negatives.index:

            # ------------------------------------------------------
            # Never overwrite an already recovered real value.
            # ------------------------------------------------------

            if pd.notna(
                negatives.at[
                    index,
                    feature
                ]
            ):
                continue

            target_id = str(
                negatives.at[
                    index,
                    id_col
                ]
            )

            target_lat = safe_float(
                negatives.at[
                    index,
                    "_target_lat"
                ]
            )

            target_lon = safe_float(
                negatives.at[
                    index,
                    "_target_lon"
                ]
            )

            target_date = normalize_day(
                negatives.at[
                    index,
                    "_target_date"
                ]
            )

            supported, reason = (
                source_date_is_supported(
                    feature,
                    target_date
                )
            )

            if not supported:

                unsupported_dates += 1

                query_rows.append(
                    {
                        "negative_id":
                            target_id,

                        "feature":
                            feature,

                        "target_date":
                            str(
                                target_date
                            ),

                        "target_latitude":
                            target_lat,

                        "target_longitude":
                            target_lon,

                        "status":
                            reason,

                        "source_latitude":
                            np.nan,

                        "source_longitude":
                            np.nan,

                        "source_date":
                            "",

                        "distance_km":
                            np.nan,

                        "date_difference_days":
                            np.nan,

                        "value":
                            np.nan,

                        "u":
                            np.nan,

                        "v":
                            np.nan,

                        "query_url":
                            ""
                    }
                )

                continue

            # ------------------------------------------------------
            # CACHE KEY
            # ------------------------------------------------------

            cache_key = (
                feature,
                str(
                    target_date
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

                result, diagnostic = (
                    response_cache[
                        cache_key
                    ]
                )

                print(
                    f"[CACHE] "
                    f"{feature} "
                    f"negative={target_id}"
                )

            else:

                result, diagnostic = (
                    recover_feature(
                        feature,
                        target_date,
                        target_lat,
                        target_lon
                    )
                )

                response_cache[
                    cache_key
                ] = (
                    result,
                    diagnostic
                )

            status = diagnostic.get(
                "status",
                "UNKNOWN"
            )

            query_url = diagnostic.get(
                "query_url",
                ""
            )

            if feature == "current_speed":

                if diagnostic.get(
                    "u_url"
                ):
                    query_url = (
                        "U="
                        +
                        diagnostic[
                            "u_url"
                        ]
                        +
                        " | V="
                        +
                        diagnostic[
                            "v_url"
                        ]
                    )

            # ------------------------------------------------------
            # FAILURE
            # ------------------------------------------------------

            if result is None:

                if (
                    "REQUEST_FAILED"
                    in status
                ):
                    request_failures += 1

                elif (
                    "NO_SOURCE_ROWS"
                    in status
                ):
                    no_source_rows += 1

                else:
                    no_observation += 1

                query_rows.append(
                    {
                        "negative_id":
                            target_id,

                        "feature":
                            feature,

                        "target_date":
                            str(
                                target_date
                            ),

                        "target_latitude":
                            target_lat,

                        "target_longitude":
                            target_lon,

                        "status":
                            status,

                        "source_latitude":
                            np.nan,

                        "source_longitude":
                            np.nan,

                        "source_date":
                            "",

                        "distance_km":
                            diagnostic.get(
                                "distance_km",
                                np.nan
                            ),

                        "date_difference_days":
                            diagnostic.get(
                                "date_difference_days",
                                np.nan
                            ),

                        "value":
                            np.nan,

                        "u":
                            np.nan,

                        "v":
                            np.nan,

                        "query_url":
                            query_url,

                        "source_file":
                            diagnostic.get(
                                "source_file",
                                ""
                            )
                    }
                )

                continue

            # ------------------------------------------------------
            # FINAL DISTANCE GATE
            # ------------------------------------------------------

            if (
                not np.isfinite(
                    result[
                        "distance_km"
                    ]
                )
                or
                result[
                    "distance_km"
                ]
                >
                MAX_DISTANCE_KM
            ):

                raise RuntimeError(
                    "Scientific spatial gate failure."
                )

            # ------------------------------------------------------
            # ACCEPT REAL SOURCE VALUE
            # ------------------------------------------------------

            negatives.at[
                index,
                feature
            ] = result[
                "value"
            ]

            recovered += 1
            total_recovered += 1

            distances.append(
                result[
                    "distance_km"
                ]
            )

            date_gaps.append(
                result[
                    "date_difference_days"
                ]
            )

            query_rows.append(
                {
                    "negative_id":
                        target_id,

                    "feature":
                        feature,

                    "target_date":
                        str(
                            target_date
                        ),

                    "target_latitude":
                        target_lat,

                    "target_longitude":
                        target_lon,

                    "status":
                        (
                            "REAL_NCEI_SST_MATCH"
                            if feature == "sst"
                            else
                            (
                                "REAL_OSCAR_SOURCE_MATCH"
                                if feature
                                ==
                                "current_speed"
                                else
                                status
                            )
                        ),

                    "source_latitude":
                        result[
                            "source_latitude"
                        ],

                    "source_longitude":
                        result[
                            "source_longitude"
                        ],

                    "source_date":
                        result[
                            "source_date"
                        ],

                    "distance_km":
                        result[
                            "distance_km"
                        ],

                    "date_difference_days":
                        result[
                            "date_difference_days"
                        ],

                    "value":
                        result[
                            "value"
                        ],

                    "u":
                        result.get(
                            "u",
                            np.nan
                        ),

                    "v":
                        result.get(
                            "v",
                            np.nan
                        ),

                    "query_url":
                        query_url,

                    "source_file":
                        result.get(
                            "source_file",
                            ""
                        ),

                    "source_url":
                        result.get(
                            "source_url",
                            ""
                        )
                }
            )

            print(
                f"[RECOVERED] "
                f"negative={target_id} "
                f"feature={feature} "
                f"value={result['value']:.8g} "
                f"target_date={target_date.date()} "
                f"source_date={result['source_date']} "
                f"distance={result['distance_km']:.3f} km"
            )

            time.sleep(
                REQUEST_DELAY_SECONDS
            )

        # ==========================================================
        # FEATURE REPORT
        # ==========================================================

        available_after = int(
            pd.to_numeric(
                negatives[
                    feature
                ],
                errors="coerce"
            )
            .notna()
            .sum()
        )

        missing_after = (
            len(negatives)
            -
            available_after
        )

        print()
        print(
            f"Recovered real values: {recovered}"
        )

        print(
            f"Available after: "
            f"{available_after}/{len(negatives)}"
        )

        print(
            f"Missing after: "
            f"{missing_after}"
        )

        print(
            f"Unsupported dates: "
            f"{unsupported_dates}"
        )

        print(
            f"Request failures: "
            f"{request_failures}"
        )

        print(
            f"No source rows: "
            f"{no_source_rows}"
        )

        print(
            f"No acceptable real observation: "
            f"{no_observation}"
        )

        if distances:

            print(
                "Maximum recovered source distance: "
                f"{max(distances):.3f} km"
            )

        if date_gaps:

            print(
                "Maximum recovered date difference: "
                f"{max(date_gaps):.3f} days"
            )

        report_rows.append(
            {
                "feature":
                    feature,

                "negative_targets":
                    len(negatives),

                "recovered_real_values":
                    recovered,

                "available_after":
                    available_after,

                "missing_after":
                    missing_after,

                "unsupported_dates":
                    unsupported_dates,

                "request_failures":
                    request_failures,

                "no_source_rows":
                    no_source_rows,

                "no_acceptable_real_observation":
                    no_observation,

                "max_distance_km":
                    MAX_DISTANCE_KM,

                "max_current_date_tolerance_days":
                    (
                        CURRENT_DATE_TOLERANCE_DAYS
                        if feature
                        ==
                        "current_speed"
                        else
                        0
                    ),

                "max_recovered_distance_km":
                    (
                        max(distances)
                        if distances
                        else np.nan
                    ),

                "max_recovered_date_difference_days":
                    (
                        max(date_gaps)
                        if date_gaps
                        else np.nan
                    ),

                "synthetic_values":
                    0,

                "imputation":
                    0,

                "interpolation":
                    0,

                "distance_expansion":
                    0
            }
        )

        # ==========================================================
        # CHECKPOINT
        # ==========================================================

        save_outputs(
            negatives,
            report_rows,
            query_rows,
            stage=f"AFTER_{feature}",
            completed=False
        )

        print(
            f"[CHECKPOINT SAVED] AFTER_{feature}"
        )

    # ==============================================================
    # 5. FINAL SAFETY
    # ==============================================================

    banner(
        "5. FINAL SAFETY CHECKS"
    )

    # --------------------------------------------------------------
    # Labels
    # --------------------------------------------------------------

    if not (
        pd.to_numeric(
            negatives[
                "sargassum_label"
            ],
            errors="coerce"
        )
        == 0
    ).all():

        raise RuntimeError(
            "A verified negative label changed."
        )

    print(
        "[PASS] All verified negatives remain class-0."
    )

    # --------------------------------------------------------------
    # Coordinates
    # --------------------------------------------------------------

    if not np.allclose(
        negatives[
            "_target_lat"
        ].to_numpy(
            dtype=float
        ),
        original_lat.to_numpy(
            dtype=float
        ),
        equal_nan=True
    ):

        raise RuntimeError(
            "Negative target latitudes changed."
        )

    if not np.allclose(
        negatives[
            "_target_lon"
        ].to_numpy(
            dtype=float
        ),
        original_lon.to_numpy(
            dtype=float
        ),
        equal_nan=True
    ):

        raise RuntimeError(
            "Negative target longitudes changed."
        )

    print(
        "[PASS] Negative target coordinates preserved."
    )

    # --------------------------------------------------------------
    # Dates
    # --------------------------------------------------------------

    current_dates = pd.to_datetime(
        negatives[
            "_target_date"
        ],
        errors="coerce",
        utc=True
    )

    if not (
        current_dates
        ==
        original_date
    ).all():

        raise RuntimeError(
            "Negative target dates changed."
        )

    print(
        "[PASS] Negative target dates preserved."
    )

    # --------------------------------------------------------------
    # All source distances
    # --------------------------------------------------------------

    accepted_logs = [
        row
        for row in query_rows
        if str(
            row.get(
                "status",
                ""
            )
        ).startswith(
            "REAL_"
        )
        and
        pd.notna(
            row.get(
                "distance_km"
            )
        )
    ]

    if accepted_logs:

        maximum_distance = max(
            float(
                row[
                    "distance_km"
                ]
            )
            for row
            in accepted_logs
        )

        print(
            f"Maximum accepted source distance: "
            f"{maximum_distance:.3f} km"
        )

        if (
            maximum_distance
            >
            MAX_DISTANCE_KM
        ):

            raise RuntimeError(
                "A recovered source exceeds "
                "the 15 km scientific rule."
            )

        print(
            "[PASS] All recovered values obey the 15 km rule."
        )

    # ==============================================================
    # 6. FINAL FEATURE STATUS
    # ==============================================================

    banner(
        "6. FINAL NEGATIVE ENVIRONMENTAL STATUS"
    )

    for feature in FEATURES:

        numeric = pd.to_numeric(
            negatives[
                feature
            ],
            errors="coerce"
        )

        print(
            f"{feature:<18}"
            f"available="
            f"{int(numeric.notna().sum()):2d}"
            f" missing="
            f"{int(numeric.isna().sum()):2d}"
        )

    complete_mask = (
        negatives[
            FEATURES
        ]
        .notna()
        .all(axis=1)
    )

    complete_count = int(
        complete_mask.sum()
    )

    print()
    print(
        "Verified negatives with all four "
        f"features: {complete_count}/{len(negatives)}"
    )

    # ==============================================================
    # 7. FINAL SAVE
    # ==============================================================

    banner(
        "7. FINAL STEP 43.1 SAVE"
    )

    save_outputs(
        negatives,
        report_rows,
        query_rows,
        stage="FINAL",
        completed=True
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

    # ==============================================================
    # 8. FINAL STATUS
    # ==============================================================

    banner(
        "STEP 43.1 FINAL SCIENTIFIC STATUS"
    )

    print(
        f"Verified negative records : "
        f"{len(negatives)}"
    )

    print(
        f"Complete negative records : "
        f"{complete_count}/{len(negatives)}"
    )

    print(
        f"Real values recovered     : "
        f"{total_recovered}"
    )

    print()

    print(
        "Explicit ABSENT labels preserved : YES"
    )

    print(
        "Missing -> negative              : NO"
    )

    print(
        "No-record -> negative            : NO"
    )

    print(
        "Synthetic environmental values   : NO"
    )

    print(
        "Imputation                        : NO"
    )

    print(
        "Interpolation                     : NO"
    )

    print(
        "Spatial averaging                 : NO"
    )

    print(
        "15 km distance expanded           : NO"
    )

    print(
        "Step 39 modified                  : NO"
    )

    print(
        "Step 40 modified                  : NO"
    )

    print(
        "Step 42.3 modified                : NO"
    )

    print(
        "ML training                       : NO"
    )

    if complete_count == len(negatives):

        print()
        print(
            "RESULT: BOTH VERIFIED NEGATIVES "
            "ARE ENVIRONMENTALLY COMPLETE."
        )

        print(
            "Next: build Step 44 final ML dataset."
        )

    else:

        print()
        print(
            "RESULT: SOME VERIFIED NEGATIVES "
            "STILL HAVE MISSING FEATURES."
        )

        print(
            "Do NOT train yet."
        )

        print(
            "Use the Step 43.1 query log to determine "
            "which real source remains unavailable."
        )

    print()
    print(
        "=" * 70
    )

    print(
        "STEP 43.1 COMPLETE"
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
            "[STOPPED] Step 43.1 interrupted."
        )

        print(
            "[INFO] Previously saved checkpoints remain on disk."
        )

        sys.exit(1)

    except Exception as exc:

        print()
        print(
            "[ERROR] Step 43.1 failed:"
        )

        print(
            str(exc)
        )

        sys.exit(1)