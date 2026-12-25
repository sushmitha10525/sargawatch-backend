"""
======================================================================
SARGAWATCH STEP 39
HISTORICAL ENVIRONMENTAL SPATIAL + TEMPORAL ALIGNMENT
======================================================================

PURPOSE
-------
Recover missing environmental features for the verified Sargassum
targets using ONLY REAL historical environmental observations.

STEP 39 USES:

    Step 28:
        Original verified target dataset.

    Step 40:
        Real historical NOAA/NCEI OISST SST recovery.

    Step 32:
        Real target-date provenance.

    Step 38:
        Historical source coverage information.

REAL ENVIRONMENTAL SOURCES
---------------------------
SST:
    Step 40 output.
    NOAA/NCEI OISST v2.1 daily historical observations.

Chlorophyll:
    NOAA OceanWatch / NASA Aqua MODIS monthly chlorophyll.

Kd_490:
    NASA Aqua MODIS daily Kd490.

Current speed:
    NOAA OceanWatch OSCAR 5-day surface currents.
    Dataset depth coordinate = +15 m.

SCIENTIFIC SAFETY RULES
-----------------------
1. Target dates come ONLY from Step 32.
2. Existing environmental values are NEVER overwritten.
3. Step 40 recovered SST values are preserved.
4. Existing labels are NEVER changed.
5. No labels are created.
6. No negative labels are created.
7. No dates are guessed.
8. No synthetic values.
9. No mean/median imputation.
10. No interpolation.
11. No nearest-neighbour environmental filling.
12. No missing -> zero conversion.
13. No spatial averaging.
14. Distance is ONLY an eligibility test.
15. Only REAL source observations within MAX_DISTANCE_KM
    may be accepted.
16. Source-period checks happen BEFORE network requests.
17. Step 28 is never modified.
18. Step 40 is never modified.
19. Step 31 is never modified.
20. No ML training occurs in Step 39.

TEMPORAL RULES
--------------
SST:
    Step 40 already enforced exact real target day.

Chlorophyll:
    Same real year + month.
    Source is monthly.

Kd_490:
    Exact real target day.

Current speed:
    Nearest REAL OSCAR observation only when the
    real source observation is within CURRENT_DATE_TOLERANCE_DAYS.

SPATIAL RULE
------------
Actual source coordinate must be <= MAX_DISTANCE_KM
from the target coordinate.

IMPORTANT
---------
The environmental value is NEVER calculated from distance.

OUTPUTS
-------
processed_data/

    step39_historical_environmental_spatial_alignment.csv

    step39_historical_environmental_alignment_report.csv

    step39_historical_environmental_alignment_query_log.csv

    step39_historical_environmental_alignment_status.json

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

STEP28_FILE = (
    PROCESSED_DIR
    / "step28_environmental_feature_recovery.csv"
)

STEP32_FILE = (
    PROCESSED_DIR
    / "step32_target_temporal_provenance.csv"
)

STEP38_FILE = (
    PROCESSED_DIR
    / "step38_target_historical_coverage.csv"
)

STEP40_FILE = (
    PROCESSED_DIR
    / "step40_historical_sst_acquisition.csv"
)

OUTPUT_FILE = (
    PROCESSED_DIR
    / "step39_historical_environmental_spatial_alignment.csv"
)

REPORT_FILE = (
    PROCESSED_DIR
    / "step39_historical_environmental_alignment_report.csv"
)

QUERY_LOG_FILE = (
    PROCESSED_DIR
    / "step39_historical_environmental_alignment_query_log.csv"
)

STATUS_FILE = (
    PROCESSED_DIR
    / "step39_historical_environmental_alignment_status.json"
)


# ======================================================================
# SCIENTIFIC CONFIGURATION
# ======================================================================

EXPECTED_TARGET_COUNT = 75

MAX_DISTANCE_KM = 15.0

DAILY_DATE_TOLERANCE_DAYS = 0

CURRENT_DATE_TOLERANCE_DAYS = 3

REQUEST_TIMEOUT_SECONDS = 90

MAX_REQUEST_RETRIES = 2

REQUEST_DELAY_SECONDS = 0.10

SAVE_AFTER_EVERY_RECOVERY = True

SAVE_AFTER_EVERY_FEATURE = True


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
# REAL SOURCE PERIODS
# ======================================================================
#
# These are eligibility gates only.
# No values or dates are created from these bounds.
#
# Chlorophyll archived dataset metadata reports:
#   time_coverage_start = 2002-07-01
#   time_coverage_end   = 2018-07-01
#
# OSCAR metadata reports:
#   1992-10-21 through 2018-11-21
#
# Kd490 metadata reports approximately:
#   2002-07 onward through last archived observation in 2022.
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
            "NASA Aqua MODIS monthly chlorophyll archive",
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
            "OSCAR 5-day historical surface currents",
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
            "NASA Aqua MODIS daily Kd490 archive",
    },
}


# ======================================================================
# REAL PUBLIC SOURCES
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
        # Verified OSCAR metadata says the only depth coordinate
        # is +15.0 m.
        "depth":
            "15.0",
    },
}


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

    parsed = parse_date(
        value
    )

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

        lat1 = math.radians(
            float(lat1)
        )

        lon1 = math.radians(
            float(lon1)
        )

        lat2 = math.radians(
            float(lat2)
        )

        lon2 = math.radians(
            float(lon2)
        )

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


def find_column(
    df,
    candidates
):

    mapping = {
        normalize_name(column): column
        for column in df.columns
    }

    for candidate in candidates:

        key = normalize_name(
            candidate
        )

        if key in mapping:

            return mapping[key]

    return None


# ======================================================================
# SOURCE DATE GATE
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
# LOAD STEP 28
# ======================================================================

def load_step28():

    banner(
        "1. LOADING STEP 28 TARGET DATA"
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
        f"Rows loaded   : {len(df):,}"
    )

    print(
        f"Columns loaded: {len(df.columns):,}"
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

    label_col = find_column(
        df,
        [
            "sargassum_label",
            "label"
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

    print(
        f"Latitude column : {lat_col}"
    )

    print(
        f"Longitude column: {lon_col}"
    )

    if label_col is not None:

        print(
            f"Label column    : {label_col}"
        )

    return (
        df,
        lat_col,
        lon_col,
        label_col
    )


# ======================================================================
# LOAD STEP 32 TARGET DATES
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

    print(
        f"Provenance rows: {len(provenance):,}"
    )

    required = [
        "target_row",
        "source_date_value",
        "source_date_parseable"
    ]

    missing = [
        column
        for column in required
        if column not in provenance.columns
    ]

    if missing:

        raise ValueError(
            "Missing Step 32 columns:\n"
            +
            "\n".join(missing)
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

    parseable = provenance.loc[
        parseable_mask
    ].copy()

    parseable[
        "_parsed_date"
    ] = parseable[
        "source_date_value"
    ].apply(
        parse_date
    )

    parseable = parseable.loc[
        parseable[
            "_parsed_date"
        ].notna()
    ].copy()

    parseable[
        "_day"
    ] = parseable[
        "_parsed_date"
    ].dt.normalize()

    date_map = {}

    for _, row in parseable.iterrows():

        try:

            target_number = int(
                row["target_row"]
            )

        except Exception:

            continue

        day = row[
            "_day"
        ]

        if pd.isna(day):

            continue

        date_map.setdefault(
            target_number,
            set()
        )

        date_map[
            target_number
        ].add(
            day
        )

    unique_dates = sorted(
        {
            day
            for dates in date_map.values()
            for day in dates
        }
    )

    print(
        f"Parseable real provenance rows: "
        f"{len(parseable):,}"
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
            f"Earliest real target date: "
            f"{unique_dates[0]}"
        )

        print(
            f"Latest real target date: "
            f"{unique_dates[-1]}"
        )

    return date_map


# ======================================================================
# LOAD STEP 38
# ======================================================================

def load_step38():

    banner(
        "3. LOADING STEP 38 HISTORICAL COVERAGE"
    )

    if not STEP38_FILE.exists():

        print(
            "[WARNING] Step 38 file not found."
        )

        return None

    try:

        coverage = pd.read_csv(
            STEP38_FILE,
            low_memory=False
        )

    except Exception as exc:

        print(
            "[WARNING] Step 38 could not be loaded:"
        )

        print(
            exc
        )

        return None

    print(
        f"Coverage rows: {len(coverage):,}"
    )

    return coverage


# ======================================================================
# LOAD STEP 40 SST
# ======================================================================

def load_step40_sst(
    df,
    original_df,
    lat_col,
    lon_col
):

    banner(
        "4. MERGING STEP 40 REAL HISTORICAL SST"
    )

    if not STEP40_FILE.exists():

        raise FileNotFoundError(
            "Step 40 file not found.\n"
            f"{STEP40_FILE}\n\n"
            "Run Step 40 first."
        )

    step40 = pd.read_csv(
        STEP40_FILE,
        low_memory=False
    )

    if len(step40) != EXPECTED_TARGET_COUNT:

        raise ValueError(
            "Step 40 does not contain exactly "
            f"{EXPECTED_TARGET_COUNT} rows."
        )

    sst_col_40 = find_column(
        step40,
        [
            "sst"
        ]
    )

    lat_col_40 = find_column(
        step40,
        [
            "latitude",
            "lat"
        ]
    )

    lon_col_40 = find_column(
        step40,
        [
            "longitude",
            "lon",
            "lng"
        ]
    )

    if sst_col_40 is None:

        raise ValueError(
            "Step 40 SST column not found."
        )

    if lat_col_40 is None or lon_col_40 is None:

        raise ValueError(
            "Step 40 coordinates not found."
        )

    # --------------------------------------------------------------
    # Verify coordinates before using positional row alignment.
    # --------------------------------------------------------------

    if not step40[
        lat_col_40
    ].equals(
        original_df[
            lat_col
        ]
    ):

        raise RuntimeError(
            "Step 40 latitude values do not match Step 28."
        )

    if not step40[
        lon_col_40
    ].equals(
        original_df[
            lon_col
        ]
    ):

        raise RuntimeError(
            "Step 40 longitude values do not match Step 28."
        )

    print(
        "[PASS] Step 40 coordinates match Step 28."
    )

    step40_sst = pd.to_numeric(
        step40[
            sst_col_40
        ],
        errors="coerce"
    )

    current_sst = pd.to_numeric(
        df[
            "sst"
        ],
        errors="coerce"
    )

    step40_available = int(
        step40_sst.notna().sum()
    )

    print(
        f"Step 40 real SST available: "
        f"{step40_available}/{EXPECTED_TARGET_COUNT}"
    )

    transferred = 0

    # --------------------------------------------------------------
    # Transfer ONLY where Step 28 SST is missing.
    # Never replace an existing Step 28 SST.
    # --------------------------------------------------------------

    for index in df.index:

        if pd.notna(
            current_sst.loc[index]
        ):

            continue

        value = step40_sst.loc[
            index
        ]

        if pd.isna(value):

            continue

        df.at[
            index,
            "sst"
        ] = float(
            value
        )

        transferred += 1

    final_available = int(
        pd.to_numeric(
            df[
                "sst"
            ],
            errors="coerce"
        )
        .notna()
        .sum()
    )

    print(
        f"SST values transferred from Step 40: "
        f"{transferred}"
    )

    print(
        f"SST available after Step 40 merge: "
        f"{final_available}/{EXPECTED_TARGET_COUNT}"
    )

    # --------------------------------------------------------------
    # Verify no Step 28 SST values changed.
    # --------------------------------------------------------------

    old_sst = pd.to_numeric(
        original_df[
            "sst"
        ],
        errors="coerce"
    )

    new_sst = pd.to_numeric(
        df[
            "sst"
        ],
        errors="coerce"
    )

    existing_mask = old_sst.notna()

    changed = 0

    for index in df.index:

        if not existing_mask.loc[
            index
        ]:

            continue

        if not np.isclose(
            old_sst.loc[index],
            new_sst.loc[index],
            equal_nan=True
        ):

            changed += 1

    if changed != 0:

        raise RuntimeError(
            "Step 40 merge changed an existing "
            "Step 28 SST value."
        )

    print(
        "[PASS] Existing Step 28 SST values preserved."
    )

    return step40


# ======================================================================
# LONGITUDE CONVERSION
# ======================================================================

def convert_longitude(
    longitude,
    mode
):

    lon = float(
        longitude
    )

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
# BUILD ERDDAP QUERY
# ======================================================================

def build_query(
    feature,
    target_date,
    target_lat,
    target_lon
):

    config = SOURCE_CONFIG[
        feature
    ]

    server = config[
        "server"
    ]

    dataset = config[
        "dataset"
    ]

    lon = convert_longitude(
        target_lon,
        config[
            "longitude_mode"
        ]
    )

    lat_radius = 0.25
    lon_radius = 0.25

    min_lat = max(
        -90.0,
        target_lat - lat_radius
    )

    max_lat = min(
        90.0,
        target_lat + lat_radius
    )

    min_lon = lon - lon_radius
    max_lon = lon + lon_radius

    target_day = normalize_day(
        target_date
    )

    temporal_mode = config[
        "temporal_mode"
    ]

    # --------------------------------------------------------------
    # TEMPORAL WINDOW
    # --------------------------------------------------------------

    if temporal_mode == "daily":

        date_text = (
            target_day.strftime(
                "%Y-%m-%dT00:00:00Z"
            )
        )

        date_start = date_text
        date_end = date_text

    elif temporal_mode == "monthly":

        month_start = target_day.replace(
            day=1
        )

        next_month = (
            month_start
            +
            pd.offsets.MonthBegin(1)
        )

        date_start = (
            month_start.strftime(
                "%Y-%m-%dT00:00:00Z"
            )
        )

        date_end = (
            next_month.strftime(
                "%Y-%m-%dT00:00:00Z"
            )
        )

    elif temporal_mode == "5day":

        date_start = (
            target_day
            -
            pd.Timedelta(
                days=CURRENT_DATE_TOLERANCE_DAYS
            )
        ).strftime(
            "%Y-%m-%dT00:00:00Z"
        )

        date_end = (
            target_day
            +
            pd.Timedelta(
                days=CURRENT_DATE_TOLERANCE_DAYS
            )
        ).strftime(
            "%Y-%m-%dT00:00:00Z"
        )

    else:

        raise ValueError(
            f"Unsupported temporal mode: {temporal_mode}"
        )

    # --------------------------------------------------------------
    # CHLOROPHYLL
    # --------------------------------------------------------------

    if feature == "chlorophyll":

        expression = (
            "chla"
            f"[({date_start}):({date_end})]"
            f"[({min_lat}):({max_lat})]"
            f"[({min_lon}):({max_lon})]"
        )

    # --------------------------------------------------------------
    # KD490
    # --------------------------------------------------------------

    elif feature == "Kd_490":

        expression = (
            "Kd_490"
            f"[({date_start}):({date_end})]"
            f"[({min_lat}):({max_lat})]"
            f"[({min_lon}):({max_lon})]"
        )

    # --------------------------------------------------------------
    # CURRENT SPEED
    # --------------------------------------------------------------
    #
    # IMPORTANT:
    # OSCAR depth is +15.0 m, not -15.
    #
    # --------------------------------------------------------------

    elif feature == "current_speed":

        depth = config[
            "depth"
        ]

        expression_u = (
            "u"
            f"[({date_start}):({date_end})]"
            f"[({depth})]"
            f"[({min_lat}):({max_lat})]"
            f"[({min_lon}):({max_lon})]"
        )

        expression_v = (
            "v"
            f"[({date_start}):({date_end})]"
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

    else:

        raise ValueError(
            f"Unsupported feature: {feature}"
        )

    return (
        server
        +
        "/griddap/"
        +
        dataset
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
            "SARGAWATCH/1.0 scientific historical alignment"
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


# ======================================================================
# PARSE SOURCE CSV
# ======================================================================

def parse_source_csv(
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

    except Exception as exc:

        print(
            "[WARNING] Could not parse source CSV:"
        )

        print(
            exc
        )

        return None


# ======================================================================
# SOURCE COLUMNS
# ======================================================================

def find_time_column(
    df
):

    return find_column(
        df,
        [
            "time",
            "date",
            "datetime"
        ]
    )


def find_lat_lon(
    df
):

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

    return (
        lat_col,
        lon_col
    )


# ======================================================================
# EXTRACT REAL SOURCE VALUES
# ======================================================================

def extract_feature_values(
    feature,
    source_df
):

    working = source_df.copy(
        deep=True
    )

    lat_col, lon_col = find_lat_lon(
        working
    )

    if (
        lat_col is None
        or
        lon_col is None
    ):

        return None

    working[
        "_source_lat"
    ] = pd.to_numeric(
        working[
            lat_col
        ],
        errors="coerce"
    )

    working[
        "_source_lon"
    ] = pd.to_numeric(
        working[
            lon_col
        ],
        errors="coerce"
    )

    working = working.loc[
        working[
            "_source_lat"
        ].notna()
        &
        working[
            "_source_lon"
        ].notna()
    ].copy()

    if working.empty:

        return None

    time_col = find_time_column(
        working
    )

    if time_col is None:

        return None

    working[
        "_source_time"
    ] = pd.to_datetime(
        working[
            time_col
        ],
        errors="coerce",
        utc=True
    )

    # --------------------------------------------------------------
    # CHLOROPHYLL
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

        if value_col is None:

            return None

        working[
            "_value"
        ] = pd.to_numeric(
            working[
                value_col
            ],
            errors="coerce"
        )

    # --------------------------------------------------------------
    # KD490
    # --------------------------------------------------------------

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

        working[
            "_value"
        ] = pd.to_numeric(
            working[
                value_col
            ],
            errors="coerce"
        )

    # --------------------------------------------------------------
    # CURRENT SPEED
    # --------------------------------------------------------------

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

        if (
            u_col is None
            or
            v_col is None
        ):

            return None

        u = pd.to_numeric(
            working[
                u_col
            ],
            errors="coerce"
        )

        v = pd.to_numeric(
            working[
                v_col
            ],
            errors="coerce"
        )

        # Real OSCAR u/v vectors converted to vector speed.
        # No spatial interpolation.
        # No temporal interpolation.
        working[
            "_value"
        ] = np.sqrt(
            u ** 2
            +
            v ** 2
        )

    else:

        return None

    working = working.loc[
        working[
            "_value"
        ].notna()
        &
        np.isfinite(
            working[
                "_value"
            ]
        )
    ].copy()

    if working.empty:

        return None

    return working


# ======================================================================
# CHOOSE REAL SOURCE OBSERVATION
# ======================================================================

def choose_real_observation(
    feature,
    source_df,
    target_date,
    target_lat,
    target_lon
):

    working = extract_feature_values(
        feature,
        source_df
    )

    if working is None:

        return None

    if working.empty:

        return None

    target_day = normalize_day(
        target_date
    )

    working[
        "_source_day"
    ] = working[
        "_source_time"
    ].dt.normalize()

    # --------------------------------------------------------------
    # CHLOROPHYLL
    # --------------------------------------------------------------

    if feature == "chlorophyll":

        working = working.loc[
            (
                working[
                    "_source_day"
                ].dt.year
                ==
                target_day.year
            )
            &
            (
                working[
                    "_source_day"
                ].dt.month
                ==
                target_day.month
            )
        ].copy()

        if working.empty:

            return None

        working[
            "_date_difference_days"
        ] = (
            (
                working[
                    "_source_day"
                ]
                -
                target_day
            )
            .abs()
            .dt.total_seconds()
            /
            86400.0
        )

    # --------------------------------------------------------------
    # KD490
    # --------------------------------------------------------------

    elif feature == "Kd_490":

        working[
            "_date_difference_days"
        ] = (
            (
                working[
                    "_source_day"
                ]
                -
                target_day
            )
            .abs()
            .dt.total_seconds()
            /
            86400.0
        )

        working = working.loc[
            working[
                "_date_difference_days"
            ]
            <=
            DAILY_DATE_TOLERANCE_DAYS
        ].copy()

        if working.empty:

            return None

    # --------------------------------------------------------------
    # CURRENT
    # --------------------------------------------------------------

    elif feature == "current_speed":

        working[
            "_date_difference_days"
        ] = (
            (
                working[
                    "_source_day"
                ]
                -
                target_day
            )
            .abs()
            .dt.total_seconds()
            /
            86400.0
        )

        working = working.loc[
            working[
                "_date_difference_days"
            ]
            <=
            CURRENT_DATE_TOLERANCE_DAYS
        ].copy()

        if working.empty:

            return None

    else:

        return None

    # --------------------------------------------------------------
    # SPATIAL DISTANCE
    # --------------------------------------------------------------

    working[
        "_distance_km"
    ] = working.apply(
        lambda row:
        haversine_km(
            target_lat,
            target_lon,
            row[
                "_source_lat"
            ],
            row[
                "_source_lon"
            ]
        ),
        axis=1
    )

    working = working.loc[
        working[
            "_distance_km"
        ].notna()
    ].copy()

    working = working.loc[
        working[
            "_distance_km"
        ]
        <=
        MAX_DISTANCE_KM
    ].copy()

    if working.empty:

        return None

    # --------------------------------------------------------------
    # CHOOSE CLOSEST REAL SOURCE POINT
    # --------------------------------------------------------------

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
                best[
                    "_value"
                ]
            ),

        "source_latitude":
            float(
                best[
                    "_source_lat"
                ]
            ),

        "source_longitude":
            float(
                best[
                    "_source_lon"
                ]
            ),

        "distance_km":
            float(
                best[
                    "_distance_km"
                ]
            ),

        "source_date":
            str(
                best[
                    "_source_time"
                ]
            ),

        "date_difference_days":
            float(
                best[
                    "_date_difference_days"
                ]
            ),
    }


# ======================================================================
# CHECKPOINT SAVE
# ======================================================================

def save_checkpoint(
    df,
    report_rows,
    query_rows,
    date_map,
    total_recovered,
    stage,
    interrupted=False
):

    try:

        df.to_csv(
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
            df.get(
                "sargassum_label",
                pd.Series(
                    np.nan,
                    index=df.index
                )
            ),
            errors="coerce"
        )

        positive_count = int(
            (
                labels == 1
            ).sum()
        )

        negative_count = int(
            (
                labels == 0
            ).sum()
        )

        complete_count = int(
            df[
                FEATURES
            ]
            .notna()
            .all(
                axis=1
            )
            .sum()
        )

        any_feature_count = int(
            df[
                FEATURES
            ]
            .notna()
            .any(
                axis=1
            )
            .sum()
        )

        status = {

            "step":
                39,

            "step_name":
                "HISTORICAL ENVIRONMENTAL "
                "SPATIAL + TEMPORAL ALIGNMENT",

            "timestamp_utc":
                utc_now(),

            "stage":
                stage,

            "interrupted":
                bool(
                    interrupted
                ),

            "targets":
                EXPECTED_TARGET_COUNT,

            "targets_with_real_dates":
                len(
                    date_map
                ),

            "total_real_values_recovered":
                total_recovered,

            "targets_with_any_environmental_feature":
                any_feature_count,

            "targets_with_all_four_environmental_features":
                complete_count,

            "positive_labels":
                positive_count,

            "negative_labels":
                negative_count,

            "max_distance_km":
                MAX_DISTANCE_KM,

            "current_date_tolerance_days":
                CURRENT_DATE_TOLERANCE_DAYS,

            "sources":
                SOURCE_CONFIG,

            "source_periods":
                {
                    feature:
                    {
                        "start":
                            str(
                                SOURCE_PERIODS[
                                    feature
                                ]["start"]
                            ),

                        "end":
                            (
                                str(
                                    SOURCE_PERIODS[
                                        feature
                                    ]["end"]
                                )
                                if SOURCE_PERIODS[
                                    feature
                                ]["end"] is not None
                                else None
                            ),

                        "description":
                            SOURCE_PERIODS[
                                feature
                            ]["description"],
                    }

                    for feature
                    in SOURCE_PERIODS
                },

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

                    "nearest_neighbor_filling":
                        False,

                    "missing_to_zero":
                        False,

                    "spatial_averaging":
                        False,

                    "existing_environmental_values_overwritten":
                        False,

                    "step28_modified":
                        False,

                    "step40_modified":
                        False,

                    "step31_modified":
                        False,

                    "ml_training":
                        False,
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
                        ),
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
            "[WARNING] Checkpoint save failed:"
        )

        print(
            exc
        )


# ======================================================================
# MAIN
# ======================================================================

def main():

    banner(
        "SARGAWATCH STEP 39\n"
        "HISTORICAL ENVIRONMENTAL "
        "SPATIAL + TEMPORAL ALIGNMENT"
    )

    print(
        f"""
SCIENTIFIC SAFETY MODE

  Existing labels preserved
  No labels created
  No negative labels created

  Real target dates only
  Real historical observations only

  SST:
      Step 40 real historical SST only

  No SST network queries in Step 39

  No guessed dates
  No synthetic values
  No imputation
  No interpolation
  No nearest-neighbour filling
  No missing -> zero
  No spatial averaging

  Existing Step 28 values preserved
  Step 40 SST values preserved

  Step 28 will NOT be modified
  Step 40 will NOT be modified
  Step 31 will NOT be modified

SPATIAL RULE
  Maximum source-target distance:
      {MAX_DISTANCE_KM:.1f} km

TEMPORAL RULES

  Chlorophyll:
      same real year/month

  Kd_490:
      exact real target day

  Current speed:
      real OSCAR observation within
      {CURRENT_DATE_TOLERANCE_DAYS} days

ROBUSTNESS

  Step 40 SST merge
  Checkpoint after successful recovery
  Checkpoint after every feature
  Response cache enabled
  Unsupported dates are never queried

NO ML TRAINING IN STEP 39
"""
    )

    # ==============================================================
    # 1. STEP 28
    # ==============================================================

    (
        df,
        lat_col,
        lon_col,
        label_col
    ) = load_step28()

    original_df = df.copy(
        deep=True
    )

    # Ensure features exist.
    for feature in FEATURES:

        if feature not in df.columns:

            df[
                feature
            ] = np.nan

    # ==============================================================
    # 2. STEP 32
    # ==============================================================

    date_map = (
        load_target_date_map()
    )

    # ==============================================================
    # 3. STEP 38
    # ==============================================================

    coverage = (
        load_step38()
    )

    if coverage is not None:

        print(
            "[INFO] Step 38 coverage loaded."
        )

    # ==============================================================
    # 4. STEP 40 SST MERGE
    # ==============================================================

    load_step40_sst(
        df=df,
        original_df=original_df,
        lat_col=lat_col,
        lon_col=lon_col
    )

    # ==============================================================
    # 5. INITIAL FEATURE STATUS
    # ==============================================================

    banner(
        "5. INITIAL ENVIRONMENTAL FEATURE STATUS"
    )

    for feature in FEATURES:

        numeric = pd.to_numeric(
            df[
                feature
            ],
            errors="coerce"
        )

        available = int(
            numeric.notna().sum()
        )

        missing = int(
            numeric.isna().sum()
        )

        print(
            f"{feature:<18}"
            f"available={available:3d}"
            f" missing={missing:3d}"
        )

    # ==============================================================
    # 6. SOURCE PERIOD PRECHECK
    # ==============================================================

    banner(
        "6. STEP 39 SOURCE-PERIOD PRECHECK"
    )

    for feature in [
        "chlorophyll",
        "current_speed",
        "Kd_490"
    ]:

        period = SOURCE_PERIODS[
            feature
        ]

        end_text = (
            str(
                period[
                    "end"
                ]
            )
            if period[
                "end"
            ] is not None
            else
            "OPEN/CONTINUING"
        )

        print(
            f"{feature:<18}"
            f"{period['start']} "
            f"to "
            f"{end_text}"
        )

    # ==============================================================
    # 7. RECOVERY
    # ==============================================================

    banner(
        "7. HISTORICAL REAL-SOURCE RECOVERY"
    )

    report_rows = []

    query_rows = []

    total_recovered = 0

    response_cache = {}

    for feature in [
        "chlorophyll",
        "current_speed",
        "Kd_490"
    ]:

        print()
        print(
            f"FEATURE: {feature}"
        )

        line()

        missing_before = int(
            pd.to_numeric(
                df[
                    feature
                ],
                errors="coerce"
            )
            .isna()
            .sum()
        )

        recovered = 0

        no_date = 0

        unsupported_date = 0

        request_failures = 0

        no_source_rows = 0

        no_observation = 0

        invalid_coordinate = 0

        query_build_errors = 0

        recovered_distances = []

        recovered_date_gaps = []

        unsupported_examples = []

        # ----------------------------------------------------------
        # TARGET LOOP
        # ----------------------------------------------------------

        for index in df.index:

            # Never overwrite existing value.
            if pd.notna(
                df.at[
                    index,
                    feature
                ]
            ):

                continue

            target_number = (
                int(index) + 1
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
                pd.isna(
                    target_lat
                )
                or
                pd.isna(
                    target_lon
                )
            ):

                invalid_coordinate += 1

                query_rows.append(
                    {
                        "target_row":
                            target_number,

                        "feature":
                            feature,

                        "status":
                            "INVALID_TARGET_COORDINATES",
                    }
                )

                continue

            target_dates = sorted(
                date_map.get(
                    target_number,
                    set()
                )
            )

            if not target_dates:

                no_date += 1

                query_rows.append(
                    {
                        "target_row":
                            target_number,

                        "feature":
                            feature,

                        "status":
                            "NO_REAL_TARGET_DATE",
                    }
                )

                continue

            recovered_here = False

            # ------------------------------------------------------
            # TARGET DATE LOOP
            # ------------------------------------------------------

            for target_date in target_dates:

                supported, reason = (
                    source_date_is_supported(
                        feature,
                        target_date
                    )
                )

                if not supported:

                    unsupported_date += 1

                    if len(
                        unsupported_examples
                    ) < 10:

                        unsupported_examples.append(
                            {
                                "target_row":
                                    target_number,

                                "target_date":
                                    str(
                                        target_date
                                    ),

                                "reason":
                                    reason,
                            }
                        )

                    query_rows.append(
                        {
                            "target_row":
                                target_number,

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

                            "source_dataset":
                                SOURCE_CONFIG[
                                    feature
                                ]["dataset"],

                            "query_url":
                                "",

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
                        }
                    )

                    # Never query unsupported dates.
                    continue

                # --------------------------------------------------
                # BUILD QUERY
                # --------------------------------------------------

                try:

                    url = build_query(
                        feature,
                        target_date,
                        target_lat,
                        target_lon
                    )

                except Exception as exc:

                    query_build_errors += 1

                    query_rows.append(
                        {
                            "target_row":
                                target_number,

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
                                "QUERY_BUILD_ERROR",

                            "source_dataset":
                                SOURCE_CONFIG[
                                    feature
                                ]["dataset"],

                            "query_url":
                                "",

                            "error":
                                str(
                                    exc
                                )
                        }
                    )

                    continue

                # --------------------------------------------------
                # CACHE
                # --------------------------------------------------

                cache_key = (
                    feature,

                    str(
                        normalize_day(
                            target_date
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

                    source_df, request_status = (
                        response_cache[
                            cache_key
                        ]
                    )

                    print(
                        f"[CACHE] "
                        f"{feature} "
                        f"target={target_number} "
                        f"date={target_date.date()}"
                    )

                else:

                    response_text, request_status = (
                        request_csv(
                            url
                        )
                    )

                    if request_status == "SUCCESS":

                        source_df = parse_source_csv(
                            response_text
                        )

                        if (
                            source_df is None
                            or
                            source_df.empty
                        ):

                            request_status = (
                                "NO_SOURCE_ROWS"
                            )

                    else:

                        source_df = None

                    response_cache[
                        cache_key
                    ] = (
                        source_df,
                        request_status
                    )

                # --------------------------------------------------
                # REQUEST FAILURE
                # --------------------------------------------------

                if request_status == "REQUEST_FAILED":

                    request_failures += 1

                    query_rows.append(
                        {
                            "target_row":
                                target_number,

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
                                "REQUEST_FAILED",

                            "source_dataset":
                                SOURCE_CONFIG[
                                    feature
                                ]["dataset"],

                            "query_url":
                                url,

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
                        }
                    )

                    continue

                # --------------------------------------------------
                # NO SOURCE ROWS
                # --------------------------------------------------

                if request_status == "NO_SOURCE_ROWS":

                    no_source_rows += 1

                    query_rows.append(
                        {
                            "target_row":
                                target_number,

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
                                "NO_SOURCE_ROWS",

                            "source_dataset":
                                SOURCE_CONFIG[
                                    feature
                                ]["dataset"],

                            "query_url":
                                url,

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
                        }
                    )

                    continue

                # --------------------------------------------------
                # FIND REAL OBSERVATION
                # --------------------------------------------------

                result = (
                    choose_real_observation(
                        feature,
                        source_df,
                        target_date,
                        target_lat,
                        target_lon
                    )
                )

                if result is None:

                    no_observation += 1

                    query_rows.append(
                        {
                            "target_row":
                                target_number,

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
                                "NO_ACCEPTABLE_REAL_OBSERVATION",

                            "source_dataset":
                                SOURCE_CONFIG[
                                    feature
                                ]["dataset"],

                            "query_url":
                                url,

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
                        }
                    )

                    continue

                # --------------------------------------------------
                # FINAL SCIENTIFIC GATE
                # --------------------------------------------------

                if (
                    result[
                        "distance_km"
                    ]
                    >
                    MAX_DISTANCE_KM
                ):

                    raise RuntimeError(
                        "Distance safety gate failed."
                    )

                # --------------------------------------------------
                # ACCEPT REAL SOURCE VALUE
                # --------------------------------------------------

                df.at[
                    index,
                    feature
                ] = result[
                    "value"
                ]

                recovered += 1

                total_recovered += 1

                recovered_distances.append(
                    result[
                        "distance_km"
                    ]
                )

                recovered_date_gaps.append(
                    result[
                        "date_difference_days"
                    ]
                )

                query_rows.append(
                    {
                        "target_row":
                            target_number,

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
                            "REAL_SOURCE_MATCH",

                        "source_dataset":
                            SOURCE_CONFIG[
                                feature
                            ]["dataset"],

                        "query_url":
                            url,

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
                    }
                )

                print(
                    f"[RECOVERED] "
                    f"target={target_number} "
                    f"feature={feature} "
                    f"value={result['value']:.8g} "
                    f"target_date={target_date.date()} "
                    f"source_date={result['source_date']} "
                    f"distance={result['distance_km']:.3f} km"
                )

                # --------------------------------------------------
                # CHECKPOINT
                # --------------------------------------------------

                if SAVE_AFTER_EVERY_RECOVERY:

                    save_checkpoint(
                        df=df,
                        report_rows=report_rows,
                        query_rows=query_rows,
                        date_map=date_map,
                        total_recovered=total_recovered,
                        stage=(
                            f"{feature}: "
                            f"target {target_number} recovered"
                        ),
                        interrupted=False
                    )

                recovered_here = True

                break

            if not recovered_here:

                pass

        # ----------------------------------------------------------
        # FEATURE SUMMARY
        # ----------------------------------------------------------

        missing_after = int(
            pd.to_numeric(
                df[
                    feature
                ],
                errors="coerce"
            )
            .isna()
            .sum()
        )

        print()
        print(
            f"Missing before: "
            f"{missing_before}"
        )

        print(
            f"Recovered real values: "
            f"{recovered}"
        )

        print(
            f"Missing after: "
            f"{missing_after}"
        )

        print(
            f"No real target date: "
            f"{no_date}"
        )

        print(
            f"Target dates outside source period: "
            f"{unsupported_date}"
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

        print(
            f"Query build errors: "
            f"{query_build_errors}"
        )

        print(
            f"Invalid coordinates: "
            f"{invalid_coordinate}"
        )

        if unsupported_examples:

            print()
            print(
                "Examples of skipped unsupported dates:"
            )

            for item in unsupported_examples:

                print(
                    f"  target={item['target_row']} "
                    f"date={item['target_date']} "
                    f"reason={item['reason']}"
                )

        if recovered_distances:

            print(
                "Maximum recovered source distance: "
                f"{max(recovered_distances):.3f} km"
            )

        if recovered_date_gaps:

            print(
                "Maximum recovered date difference: "
                f"{max(recovered_date_gaps):.3f} days"
            )

        report_rows.append(
            {
                "feature":
                    feature,

                "missing_before":
                    missing_before,

                "recovered_real_values":
                    recovered,

                "missing_after":
                    missing_after,

                "targets_without_real_date":
                    no_date,

                "target_dates_outside_source_period":
                    unsupported_date,

                "request_failures":
                    request_failures,

                "no_source_rows":
                    no_source_rows,

                "no_acceptable_real_observation":
                    no_observation,

                "query_build_errors":
                    query_build_errors,

                "invalid_target_coordinates":
                    invalid_coordinate,

                "source_period_start":
                    str(
                        SOURCE_PERIODS[
                            feature
                        ]["start"]
                    ),

                "source_period_end":
                    (
                        str(
                            SOURCE_PERIODS[
                                feature
                            ]["end"]
                        )
                        if SOURCE_PERIODS[
                            feature
                        ]["end"] is not None
                        else ""
                    ),

                "max_distance_km":
                    MAX_DISTANCE_KM,

                "current_date_tolerance_days":
                    (
                        CURRENT_DATE_TOLERANCE_DAYS
                        if feature == "current_speed"
                        else 0
                    ),

                "min_recovered_distance_km":
                    (
                        min(
                            recovered_distances
                        )
                        if recovered_distances
                        else np.nan
                    ),

                "max_recovered_distance_km":
                    (
                        max(
                            recovered_distances
                        )
                        if recovered_distances
                        else np.nan
                    ),

                "max_recovered_date_difference_days":
                    (
                        max(
                            recovered_date_gaps
                        )
                        if recovered_date_gaps
                        else np.nan
                    ),

                "synthetic_values":
                    0,

                "imputation":
                    0,

                "interpolation":
                    0,

                "nearest_neighbour_filling":
                    0,

                "missing_to_zero":
                    0,

                "spatial_averaging":
                    0,
            }
        )

        # ----------------------------------------------------------
        # FEATURE CHECKPOINT
        # ----------------------------------------------------------

        if SAVE_AFTER_EVERY_FEATURE:

            save_checkpoint(
                df=df,
                report_rows=report_rows,
                query_rows=query_rows,
                date_map=date_map,
                total_recovered=total_recovered,
                stage=(
                    f"{feature}: feature completed"
                ),
                interrupted=False
            )

            print(
                f"[CHECKPOINT SAVED] "
                f"After feature: {feature}"
            )

    # ==============================================================
    # 8. SAFETY CHECKS
    # ==============================================================

    banner(
        "8. ROW / COORDINATE / LABEL SAFETY CHECKS"
    )

    if len(df) != len(
        original_df
    ):

        raise RuntimeError(
            "Row count changed."
        )

    print(
        "[PASS] Row count preserved."
    )

    if not df[
        lat_col
    ].equals(
        original_df[
            lat_col
        ]
    ):

        raise RuntimeError(
            "Latitude changed."
        )

    print(
        "[PASS] Latitude preserved."
    )

    if not df[
        lon_col
    ].equals(
        original_df[
            lon_col
        ]
    ):

        raise RuntimeError(
            "Longitude changed."
        )

    print(
        "[PASS] Longitude preserved."
    )

    if label_col is not None:

        if not df[
            label_col
        ].equals(
            original_df[
                label_col
            ]
        ):

            raise RuntimeError(
                "Sargassum labels changed."
            )

        print(
            "[PASS] Existing labels preserved."
        )

    # ==============================================================
    # 9. ENVIRONMENTAL VALUE PRESERVATION
    # ==============================================================

    banner(
        "9. EXISTING ENVIRONMENTAL VALUE PRESERVATION"
    )

    for feature in FEATURES:

        if feature not in original_df.columns:

            continue

        old_values = pd.to_numeric(
            original_df[
                feature
            ],
            errors="coerce"
        )

        new_values = pd.to_numeric(
            df[
                feature
            ],
            errors="coerce"
        )

        existing_mask = old_values.notna()

        changed = 0

        for index in df.index:

            if not existing_mask.loc[
                index
            ]:

                continue

            if not np.isclose(
                old_values.loc[index],
                new_values.loc[index],
                equal_nan=True
            ):

                changed += 1

        print(
            f"{feature:<18}"
            f"changed={changed}"
        )

        if changed != 0:

            raise RuntimeError(
                f"Existing {feature} values changed."
            )

    print(
        "[PASS] Existing environmental values preserved."
    )

    # ==============================================================
    # 10. FINAL FEATURE STATUS
    # ==============================================================

    banner(
        "10. FINAL ENVIRONMENTAL FEATURE STATUS"
    )

    for feature in FEATURES:

        numeric = pd.to_numeric(
            df[
                feature
            ],
            errors="coerce"
        )

        available = int(
            numeric.notna().sum()
        )

        missing = int(
            numeric.isna().sum()
        )

        infinite = int(
            np.isinf(
                numeric.to_numpy(
                    dtype=float
                )
            ).sum()
        )

        print(
            f"{feature:<18}"
            f"available={available:3d} "
            f"missing={missing:3d} "
            f"infinite={infinite}"
        )

        if infinite != 0:

            raise RuntimeError(
                f"Infinite values found in {feature}."
            )

    complete_mask = (
        df[
            FEATURES
        ]
        .notna()
        .all(
            axis=1
        )
    )

    complete_count = int(
        complete_mask.sum()
    )

    any_feature_count = int(
        df[
            FEATURES
        ]
        .notna()
        .any(
            axis=1
        )
        .sum()
    )

    print()

    print(
        f"Targets with any environmental feature: "
        f"{any_feature_count}/{EXPECTED_TARGET_COUNT}"
    )

    print(
        f"Targets with all four environmental features: "
        f"{complete_count}/{EXPECTED_TARGET_COUNT}"
    )

    # ==============================================================
    # 11. DISTANCE VALIDATION
    # ==============================================================

    banner(
        "11. REAL SOURCE DISTANCE VALIDATION"
    )

    recovered_logs = [
        row
        for row in query_rows
        if row.get(
            "status"
        )
        ==
        "REAL_SOURCE_MATCH"
        and
        pd.notna(
            row.get(
                "distance_km"
            )
        )
    ]

    if recovered_logs:

        maximum_distance = max(
            float(
                row[
                    "distance_km"
                ]
            )
            for row in recovered_logs
        )

        print(
            f"Maximum recovered source distance: "
            f"{maximum_distance:.3f} km"
        )

        if (
            maximum_distance
            >
            MAX_DISTANCE_KM
        ):

            raise RuntimeError(
                "A recovered observation exceeded "
                "the 15 km scientific limit."
            )

        print(
            "[PASS] All recovered source observations "
            f"are within {MAX_DISTANCE_KM:.1f} km."
        )

    else:

        print(
            "[INFO] No Step 39 source observations recovered."
        )

    # ==============================================================
    # 12. LABEL COUNTS
    # ==============================================================

    labels = pd.to_numeric(
        df.get(
            "sargassum_label",
            pd.Series(
                np.nan,
                index=df.index
            )
        ),
        errors="coerce"
    )

    positive_count = int(
        (
            labels == 1
        ).sum()
    )

    negative_count = int(
        (
            labels == 0
        ).sum()
    )

    # ==============================================================
    # 13. FINAL SAVE
    # ==============================================================

    banner(
        "12. FINAL STEP 39 SAVE"
    )

    save_checkpoint(
        df=df,
        report_rows=report_rows,
        query_rows=query_rows,
        date_map=date_map,
        total_recovered=total_recovered,
        stage="FINAL",
        interrupted=False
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
    # 14. FINAL STATUS
    # ==============================================================

    banner(
        "STEP 39 FINAL SCIENTIFIC STATUS"
    )

    print(
        f"Targets                         : "
        f"{EXPECTED_TARGET_COUNT}"
    )

    print(
        f"Targets with REAL dates         : "
        f"{len(date_map)}"
    )

    print(
        f"Real environmental values recovered in Step 39: "
        f"{total_recovered}"
    )

    print(
        f"Targets with any feature        : "
        f"{any_feature_count}/{EXPECTED_TARGET_COUNT}"
    )

    print(
        f"Complete four-feature targets   : "
        f"{complete_count}/{EXPECTED_TARGET_COUNT}"
    )

    print(
        f"Positive labels                 : "
        f"{positive_count}"
    )

    print(
        f"Negative labels                 : "
        f"{negative_count}"
    )

    print()

    print(
        "Step 40 SST transferred         : YES"
    )

    print(
        "Existing labels preserved       : YES"
    )

    print(
        "New labels created              : NO"
    )

    print(
        "Negative labels created         : NO"
    )

    print(
        "Dates guessed                   : NO"
    )

    print(
        "Synthetic values                : NO"
    )

    print(
        "Imputation                      : NO"
    )

    print(
        "Interpolation                   : NO"
    )

    print(
        "Nearest-neighbour filling       : NO"
    )

    print(
        "Missing -> zero                 : NO"
    )

    print(
        "Spatial averaging               : NO"
    )

    print(
        "Existing environmental values overwritten: NO"
    )

    print(
        "Step 28 modified                : NO"
    )

    print(
        "Step 40 modified                : NO"
    )

    print(
        "Step 31 modified                : NO"
    )

    print(
        "ML training                     : NO"
    )

    print()

    if complete_count > 0:

        print(
            "RESULT: REAL COMPLETE "
            "ENVIRONMENTAL TARGETS FOUND"
        )

        print(
            "Step 39 contains real environmental "
            "observations for complete targets."
        )

        print(
            "IMPORTANT: Negative-label recovery "
            "is still a separate task."
        )

    else:

        print(
            "RESULT: NO COMPLETE "
            "FOUR-FEATURE TARGETS FOUND"
        )

        print(
            "ML training must NOT begin from Step 39."
        )

    print()

    print(
        "=" * 70
    )

    print(
        "STEP 39 COMPLETE"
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
            "[STOPPED] Step 39 interrupted."
        )

        print(
            "[INFO] Last successful checkpoint "
            "remains on disk."
        )

        sys.exit(1)

    except Exception as exc:

        print()
        print(
            "[ERROR] Step 39 failed:"
        )

        print(
            str(exc)
        )

        sys.exit(1)