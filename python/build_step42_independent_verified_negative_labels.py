"""
======================================================================
SARGAWATCH STEP 42
INDEPENDENT VERIFIED NEGATIVE-LABEL RECOVERY
======================================================================

PURPOSE
-------
Recover REAL, independently documented Sargassum absence records.

STEP 42 DOES NOT:
    - create synthetic negative labels
    - label "no record" as absence
    - label missing environmental data as absence
    - use environmental thresholds to create negatives
    - use SST/chlorophyll/Kd490/current thresholds to create negatives
    - use model predictions to create negatives
    - increase spatial tolerance to manufacture negatives
    - overwrite existing positive labels
    - modify Step 28
    - modify Step 39
    - modify Step 40
    - train ML

NEGATIVE EVIDENCE RULE
----------------------
A record is eligible for class 0 ONLY when an independent source
explicitly documents Sargassum absence/non-detection.

Accepted evidence:
    1. OBIS occurrenceStatus = "absent"
    2. OBIS absence flag = true
    3. Equivalent explicit absence field supplied by the source

NOT accepted:
    - no Sargassum record found
    - empty search result
    - missing value
    - environmental threshold
    - "far from positive point"
    - arbitrary geographic sampling
    - random negative generation

SPATIAL RULE
------------
Negative evidence is retained with its REAL source coordinates.

This step does NOT enlarge the 15 km environmental source-distance
rule. Environmental matching for the negative records is a later
step.

OUTPUT
------
processed_data/
    step42_verified_negative_labels.csv
    step42_negative_evidence_report.csv
    step42_negative_evidence_query_log.csv
    step42_negative_label_status.json
    step42_ml_readiness_candidates.csv

IMPORTANT
---------
If explicit independent negative evidence is not found, the script
MUST report zero negatives and ML remains blocked.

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


# ======================================================================
# PATHS
# ======================================================================

BASE_DIR = Path(__file__).resolve().parent
PROCESSED_DIR = BASE_DIR / "processed_data"
DATASETS_DIR = BASE_DIR / "datasets"
OBIS_DIR = DATASETS_DIR / "obis"

STEP39_FILE = (
    PROCESSED_DIR
    / "step39_historical_environmental_spatial_alignment.csv"
)

STEP40_FILE = (
    PROCESSED_DIR
    / "step40_historical_sst_acquisition.csv"
)

STEP28_FILE = (
    PROCESSED_DIR
    / "step28_environmental_feature_recovery.csv"
)

LOCAL_OBIS_FILE = (
    OBIS_DIR
    / "sargassum_obis.csv"
)

OUTPUT_NEGATIVE_FILE = (
    PROCESSED_DIR
    / "step42_verified_negative_labels.csv"
)

REPORT_FILE = (
    PROCESSED_DIR
    / "step42_negative_evidence_report.csv"
)

QUERY_LOG_FILE = (
    PROCESSED_DIR
    / "step42_negative_evidence_query_log.csv"
)

STATUS_FILE = (
    PROCESSED_DIR
    / "step42_negative_label_status.json"
)

ML_CANDIDATE_FILE = (
    PROCESSED_DIR
    / "step42_ml_readiness_candidates.csv"
)


# ======================================================================
# SCIENTIFIC CONFIGURATION
# ======================================================================

EXPECTED_POSITIVE_COUNT = 75

# This is NOT a search radius used to create negatives.
# It is only retained for audit consistency with the project.
PROJECT_DISTANCE_LIMIT_KM = 15.0

REQUEST_TIMEOUT_SECONDS = 60
MAX_REQUEST_RETRIES = 3
REQUEST_DELAY_SECONDS = 0.25

OBIS_API = "https://api.obis.org"

# Search area: Indian Ocean / project region.
# These bounds are only used to discover candidate absence records.
MIN_LON = 40.0
MAX_LON = 120.0
MIN_LAT = -40.0
MAX_LAT = 30.0

# Target taxon.
TARGET_NAME = "Sargassum"

# Minimum amount of metadata required for a usable independent negative.
REQUIRE_COORDINATES = True
REQUIRE_DATE = True
REQUIRE_OCCURRENCE_ID = False

# Avoid keeping pathological duplicate records.
DEDUPLICATE_BY_COORD_DATE = True

# Optional maximum number of negatives to retain.
# None means keep all scientifically valid records.
MAX_NEGATIVE_RECORDS = None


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
        math.sin(dlat / 2) ** 2
        +
        math.cos(lat1)
        * math.cos(lat2)
        * math.sin(dlon / 2) ** 2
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

        key = normalize_name(candidate)

        if key in mapping:
            return mapping[key]

    return None


def truthy(value):
    return (
        str(value)
        .strip()
        .lower()
        in {
            "true",
            "1",
            "yes",
            "y",
            "t"
        }
    )


# ======================================================================
# LOAD EXISTING POSITIVE DATA
# ======================================================================

def load_positive_dataset():

    banner(
        "1. LOADING EXISTING VERIFIED POSITIVE DATA"
    )

    if STEP39_FILE.exists():

        source_file = STEP39_FILE

    elif STEP40_FILE.exists():

        source_file = STEP40_FILE

    elif STEP28_FILE.exists():

        source_file = STEP28_FILE

    else:

        raise FileNotFoundError(
            "No Step 39/40/28 dataset found."
        )

    df = pd.read_csv(
        source_file,
        low_memory=False
    )

    print(
        f"Source file: {source_file}"
    )

    print(
        f"Rows       : {len(df):,}"
    )

    if len(df) != EXPECTED_POSITIVE_COUNT:

        raise ValueError(
            f"Expected {EXPECTED_POSITIVE_COUNT} "
            f"positive target rows but found {len(df)}."
        )

    label_col = find_column(
        df,
        [
            "sargassum_label",
            "label",
            "target"
        ]
    )

    if label_col is None:

        raise ValueError(
            "Sargassum label column not found."
        )

    positive_count = int(
        (
            pd.to_numeric(
                df[label_col],
                errors="coerce"
            )
            == 1
        ).sum()
    )

    negative_count = int(
        (
            pd.to_numeric(
                df[label_col],
                errors="coerce"
            )
            == 0
        ).sum()
    )

    print(
        f"Positive labels: {positive_count}"
    )

    print(
        f"Negative labels: {negative_count}"
    )

    if negative_count > 0:

        print(
            "[INFO] Existing negative labels already present."
        )

    return (
        df,
        source_file,
        label_col
    )


# ======================================================================
# LOAD LOCAL OBIS DATASET
# ======================================================================

def load_local_obis():

    banner(
        "2. CHECKING LOCAL OBIS DATASET"
    )

    if not LOCAL_OBIS_FILE.exists():

        print(
            "[INFO] Local OBIS Sargassum file not found."
        )

        return None

    try:

        df = pd.read_csv(
            LOCAL_OBIS_FILE,
            low_memory=False
        )

    except Exception as exc:

        print(
            f"[WARNING] Could not load local OBIS file: {exc}"
        )

        return None

    print(
        f"Local OBIS rows: {len(df):,}"
    )

    print(
        "Columns:"
    )

    print(
        ", ".join(
            str(column)
            for column in df.columns
        )
    )

    return df


# ======================================================================
# EXPLICIT ABSENCE DETECTION
# ======================================================================

def detect_explicit_absence(df):

    if df is None or df.empty:
        return pd.DataFrame()

    working = df.copy()

    status_col = find_column(
        working,
        [
            "occurrenceStatus",
            "occurrence_status",
            "status"
        ]
    )

    absence_col = find_column(
        working,
        [
            "absence",
            "is_absence",
            "absence_flag"
        ]
    )

    explicit_mask = pd.Series(
        False,
        index=working.index
    )

    evidence_type = pd.Series(
        "",
        index=working.index,
        dtype="object"
    )

    # --------------------------------------------------------------
    # occurrenceStatus = absent
    # --------------------------------------------------------------

    if status_col is not None:

        status_text = (
            working[status_col]
            .astype(str)
            .str.strip()
            .str.lower()
        )

        mask = status_text.isin(
            [
                "absent",
                "absence",
                "not detected",
                "non-detection",
                "nondetection"
            ]
        )

        explicit_mask |= mask

        evidence_type.loc[mask] = (
            "occurrenceStatus_absent"
        )

    # --------------------------------------------------------------
    # explicit OBIS absence field
    # --------------------------------------------------------------

    if absence_col is not None:

        mask = working[
            absence_col
        ].apply(
            truthy
        )

        new_mask = (
            mask
            &
            (~explicit_mask)
        )

        explicit_mask |= mask

        evidence_type.loc[
            new_mask
        ] = (
            "absence_flag_true"
        )

    negatives = working.loc[
        explicit_mask
    ].copy()

    if negatives.empty:
        return pd.DataFrame()

    negatives[
        "_negative_evidence_type"
    ] = evidence_type.loc[
        explicit_mask
    ]

    return negatives


# ======================================================================
# NORMALIZE OBIS RECORD
# ======================================================================

def normalize_negative_records(
    df,
    source_name
):

    if df is None or df.empty:
        return pd.DataFrame()

    working = df.copy()

    lat_col = find_column(
        working,
        [
            "decimalLatitude",
            "decimal_latitude",
            "latitude",
            "lat"
        ]
    )

    lon_col = find_column(
        working,
        [
            "decimalLongitude",
            "decimal_longitude",
            "longitude",
            "lon"
        ]
    )

    date_col = find_column(
        working,
        [
            "eventDate",
            "event_date",
            "date",
            "date_start",
            "date_mid"
        ]
    )

    occurrence_id_col = find_column(
        working,
        [
            "occurrenceID",
            "occurrence_id",
            "id"
        ]
    )

    event_id_col = find_column(
        working,
        [
            "eventID",
            "event_id"
        ]
    )

    scientific_name_col = find_column(
        working,
        [
            "scientificName",
            "scientific_name"
        ]
    )

    basis_col = find_column(
        working,
        [
            "basisOfRecord",
            "basis_of_record"
        ]
    )

    if lat_col is None or lon_col is None:

        return pd.DataFrame()

    result = pd.DataFrame()

    result[
        "source"
    ] = source_name

    result[
        "source_latitude"
    ] = pd.to_numeric(
        working[lat_col],
        errors="coerce"
    )

    result[
        "source_longitude"
    ] = pd.to_numeric(
        working[lon_col],
        errors="coerce"
    )

    if date_col is not None:

        result[
            "source_date"
        ] = working[
            date_col
        ].apply(
            parse_date
        )

    else:

        result[
            "source_date"
        ] = pd.NaT

    if occurrence_id_col is not None:

        result[
            "occurrence_id"
        ] = (
            working[
                occurrence_id_col
            ]
            .astype(str)
            .replace(
                "nan",
                ""
            )
        )

    else:

        result[
            "occurrence_id"
        ] = ""

    if event_id_col is not None:

        result[
            "event_id"
        ] = (
            working[
                event_id_col
            ]
            .astype(str)
            .replace(
                "nan",
                ""
            )
        )

    else:

        result[
            "event_id"
        ] = ""

    if scientific_name_col is not None:

        result[
            "scientific_name"
        ] = (
            working[
                scientific_name_col
            ]
            .astype(str)
        )

    else:

        result[
            "scientific_name"
        ] = TARGET_NAME

    if basis_col is not None:

        result[
            "basis_of_record"
        ] = (
            working[
                basis_col
            ]
            .astype(str)
        )

    else:

        result[
            "basis_of_record"
        ] = ""

    result[
        "negative_evidence_type"
    ] = (
        working[
            "_negative_evidence_type"
        ]
        .astype(str)
    )

    result[
        "sargassum_label"
    ] = 0

    # --------------------------------------------------------------
    # Coordinate validation
    # --------------------------------------------------------------

    valid = (
        result[
            "source_latitude"
        ].notna()
        &
        result[
            "source_longitude"
        ].notna()
    )

    valid &= (
        result[
            "source_latitude"
        ]
        .between(
            -90,
            90
        )
    )

    valid &= (
        result[
            "source_longitude"
        ]
        .between(
            -180,
            360
        )
    )

    result = result.loc[
        valid
    ].copy()

    # --------------------------------------------------------------
    # Date requirement
    # --------------------------------------------------------------

    if REQUIRE_DATE:

        result = result.loc[
            result[
                "source_date"
            ].notna()
        ].copy()

    # --------------------------------------------------------------
    # Explicit evidence requirement
    # --------------------------------------------------------------

    result = result.loc[
        result[
            "negative_evidence_type"
        ].notna()
        &
        (
            result[
                "negative_evidence_type"
            ]
            !=
            ""
        )
    ].copy()

    # --------------------------------------------------------------
    # Indian Ocean spatial bounds
    # --------------------------------------------------------------

    lon_for_region = (
        result[
            "source_longitude"
        ]
        .copy()
    )

    lon_for_region = (
        lon_for_region
        .apply(
            lambda x:
            x + 360
            if x < 0
            else x
        )
    )

    regional = (
        lon_for_region.between(
            MIN_LON,
            MAX_LON
        )
        &
        result[
            "source_latitude"
        ].between(
            MIN_LAT,
            MAX_LAT
        )
    )

    result[
        "_region_longitude_0_360"
    ] = lon_for_region

    result = result.loc[
        regional
    ].copy()

    return result


# ======================================================================
# OBIS API QUERY
# ======================================================================

def request_obis_absence(
    params,
    description
):

    headers = {
        "User-Agent":
            "SARGAWATCH/1.0 independent negative evidence"
    }

    last_error = ""

    for attempt in range(
        1,
        MAX_REQUEST_RETRIES + 1
    ):

        try:

            response = requests.get(
                f"{OBIS_API}/occurrence",
                params=params,
                headers=headers,
                timeout=REQUEST_TIMEOUT_SECONDS
            )

            response.raise_for_status()

            data = response.json()

            return (
                data,
                "SUCCESS",
                response.url
            )

        except Exception as exc:

            last_error = str(exc)

            print(
                f"[WARNING] OBIS query failed "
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
        "REQUEST_FAILED",
        ""
    )


# ======================================================================
# PARSE OBIS RESPONSE
# ======================================================================

def parse_obis_records(
    data
):

    if data is None:
        return pd.DataFrame()

    # Different OBIS responses may expose records under
    # different keys. Handle the common forms.

    records = None

    if isinstance(
        data,
        dict
    ):

        if isinstance(
            data.get("results"),
            list
        ):

            records = data[
                "results"
            ]

        elif isinstance(
            data.get("data"),
            list
        ):

            records = data[
                "data"
            ]

        elif isinstance(
            data.get("features"),
            list
        ):

            records = []

            for feature in data[
                "features"
            ]:

                properties = (
                    feature.get(
                        "properties",
                        {}
                    )
                    if isinstance(
                        feature,
                        dict
                    )
                    else {}
                )

                geometry = (
                    feature.get(
                        "geometry",
                        {}
                    )
                    if isinstance(
                        feature,
                        dict
                    )
                    else {}
                )

                coords = (
                    geometry.get(
                        "coordinates"
                    )
                    if isinstance(
                        geometry,
                        dict
                    )
                    else None
                )

                row = {}

                if isinstance(
                    properties,
                    dict
                ):

                    row.update(
                        properties
                    )

                if (
                    isinstance(coords, list)
                    and
                    len(coords) >= 2
                ):

                    row[
                        "decimalLongitude"
                    ] = coords[0]

                    row[
                        "decimalLatitude"
                    ] = coords[1]

                records.append(
                    row
                )

    if records is None:

        return pd.DataFrame()

    if not records:

        return pd.DataFrame()

    return pd.DataFrame(
        records
    )


# ======================================================================
# SEARCH OBIS WITH MULTIPLE SAFE VARIANTS
# ======================================================================

def search_obis_for_absence():

    banner(
        "3. SEARCHING OBIS FOR EXPLICIT SARGASSUM ABSENCE"
    )

    query_rows = []

    all_candidates = []

    # --------------------------------------------------------------
    # Query 1: occurrenceStatus / absence
    # --------------------------------------------------------------

    query_variants = [

        (
            "OBIS explicit absence parameter",
            {
                "scientificname":
                    TARGET_NAME,
                "absence":
                    "true",
                "size":
                    1000,
                "minlatitude":
                    MIN_LAT,
                "maxlatitude":
                    MAX_LAT,
                "minlongitude":
                    MIN_LON,
                "maxlongitude":
                    MAX_LON
            }
        ),

        (
            "OBIS occurrenceStatus absent",
            {
                "scientificname":
                    TARGET_NAME,
                "occurrencestatus":
                    "absent",
                "size":
                    1000,
                "minlatitude":
                    MIN_LAT,
                "maxlatitude":
                    MAX_LAT,
                "minlongitude":
                    MIN_LON,
                "maxlongitude":
                    MAX_LON
            }
        ),

        (
            "OBIS absence + taxon",
            {
                "scientificname":
                    TARGET_NAME,
                "absence":
                    "true",
                "size":
                    1000
            }
        )
    ]

    for description, params in query_variants:

        print()
        print(
            f"[OBIS QUERY] {description}"
        )

        data, status, url = (
            request_obis_absence(
                params,
                description
            )
        )

        query_rows.append(
            {
                "source":
                    "OBIS",
                "description":
                    description,
                "status":
                    status,
                "query_url":
                    url,
                "timestamp_utc":
                    utc_now()
            }
        )

        if status != "SUCCESS":

            continue

        records = parse_obis_records(
            data
        )

        print(
            f"[OBIS RESPONSE] rows={len(records):,}"
        )

        if records.empty:
            continue

        explicit = detect_explicit_absence(
            records
        )

        print(
            f"[OBIS EXPLICIT ABSENCE] "
            f"rows={len(explicit):,}"
        )

        if explicit.empty:
            continue

        normalized = normalize_negative_records(
            explicit,
            "OBIS"
        )

        print(
            f"[OBIS VALID NEGATIVES] "
            f"rows={len(normalized):,}"
        )

        if not normalized.empty:

            all_candidates.append(
                normalized
            )

        time.sleep(
            REQUEST_DELAY_SECONDS
        )

    if not all_candidates:

        return (
            pd.DataFrame(),
            query_rows
        )

    combined = pd.concat(
        all_candidates,
        ignore_index=True
    )

    return (
        combined,
        query_rows
    )


# ======================================================================
# LOCAL OBIS SEARCH FIRST
# ======================================================================

def search_local_obis():

    local = load_local_obis()

    if local is None or local.empty:

        return pd.DataFrame()

    explicit = detect_explicit_absence(
        local
    )

    print(
        f"[LOCAL OBIS] Explicit absence rows: "
        f"{len(explicit):,}"
    )

    if explicit.empty:

        return pd.DataFrame()

    normalized = normalize_negative_records(
        explicit,
        "LOCAL_OBIS"
    )

    print(
        f"[LOCAL OBIS] Valid negative rows: "
        f"{len(normalized):,}"
    )

    return normalized


# ======================================================================
# DEDUPLICATION
# ======================================================================

def deduplicate_negatives(
    df
):

    if df.empty:
        return df

    working = df.copy()

    working[
        "source_day"
    ] = working[
        "source_date"
    ].apply(
        normalize_day
    )

    if DEDUPLICATE_BY_COORD_DATE:

        working[
            "_dedupe_lat"
        ] = working[
            "source_latitude"
        ].round(
            5
        )

        working[
            "_dedupe_lon"
        ] = working[
            "source_longitude"
        ].round(
            5
        )

        working = working.drop_duplicates(
            subset=[
                "_dedupe_lat",
                "_dedupe_lon",
                "source_day",
                "negative_evidence_type"
            ],
            keep="first"
        )

    return working.reset_index(
        drop=True
    )


# ======================================================================
# POSITIVE/NEGATIVE SPATIAL SEPARATION AUDIT
# ======================================================================

def audit_against_positive_targets(
    negatives,
    positives,
    lat_col,
    lon_col,
    label_col
):

    if negatives.empty:

        return negatives

    result = negatives.copy()

    positive_locations = []

    for _, row in positives.iterrows():

        label = pd.to_numeric(
            row[
                label_col
            ],
            errors="coerce"
        )

        if label != 1:
            continue

        lat = safe_float(
            row[
                lat_col
            ]
        )

        lon = safe_float(
            row[
                lon_col
            ]
        )

        if (
            pd.isna(lat)
            or
            pd.isna(lon)
        ):
            continue

        positive_locations.append(
            (
                lat,
                lon
            )
        )

    nearest_distances = []

    for _, row in result.iterrows():

        lat = safe_float(
            row[
                "source_latitude"
            ]
        )

        lon = safe_float(
            row[
                "source_longitude"
            ]
        )

        if (
            pd.isna(lat)
            or
            pd.isna(lon)
            or
            not positive_locations
        ):

            nearest_distances.append(
                np.nan
            )

            continue

        distances = [
            haversine_km(
                lat,
                lon,
                p_lat,
                p_lon
            )
            for p_lat, p_lon
            in positive_locations
        ]

        distances = [
            d
            for d in distances
            if pd.notna(d)
        ]

        if not distances:

            nearest_distances.append(
                np.nan
            )

        else:

            nearest_distances.append(
                min(
                    distances
                )
            )

    result[
        "nearest_positive_distance_km"
    ] = nearest_distances

    # This is ONLY an audit field.
    # We do NOT discard explicit absence evidence based on distance.
    # A real absence remains a real absence even if geographically
    # close to a positive observation.

    return result


# ======================================================================
# BUILD NEGATIVE LABEL FILE
# ======================================================================

def build_negative_output(
    negatives
):

    if negatives.empty:

        columns = [
            "negative_id",
            "sargassum_label",
            "source",
            "source_date",
            "source_latitude",
            "source_longitude",
            "scientific_name",
            "basis_of_record",
            "occurrence_id",
            "event_id",
            "negative_evidence_type",
            "nearest_positive_distance_km",
            "evidence_verified"
        ]

        return pd.DataFrame(
            columns=columns
        )

    result = negatives.copy()

    result = result.sort_values(
        [
            "source_date",
            "source_latitude",
            "source_longitude"
        ]
    ).reset_index(
        drop=True
    )

    result[
        "negative_id"
    ] = [
        f"NEG_{i:05d}"
        for i in range(
            1,
            len(result) + 1
        )
    ]

    result[
        "evidence_verified"
    ] = True

    result[
        "sargassum_label"
    ] = 0

    desired_columns = [
        "negative_id",
        "sargassum_label",
        "source",
        "source_date",
        "source_latitude",
        "source_longitude",
        "scientific_name",
        "basis_of_record",
        "occurrence_id",
        "event_id",
        "negative_evidence_type",
        "nearest_positive_distance_km",
        "evidence_verified"
    ]

    for column in desired_columns:

        if column not in result.columns:

            result[
                column
            ] = np.nan

    result = result[
        desired_columns
    ].copy()

    return result


# ======================================================================
# BUILD ML CANDIDATE REPORT
# ======================================================================

def build_ml_candidates(
    positives,
    negatives,
    lat_col,
    lon_col,
    label_col
):

    rows = []

    # --------------------------------------------------------------
    # Positive candidates
    # --------------------------------------------------------------

    for index, row in positives.iterrows():

        label = pd.to_numeric(
            row[
                label_col
            ],
            errors="coerce"
        )

        if label != 1:
            continue

        rows.append(
            {
                "candidate_id":
                    f"POS_{int(index) + 1:05d}",

                "sargassum_label":
                    1,

                "latitude":
                    safe_float(
                        row[
                            lat_col
                        ]
                    ),

                "longitude":
                    safe_float(
                        row[
                            lon_col
                        ]
                    ),

                "source":
                    "verified_positive_targets",

                "environmental_features_present":
                    int(
                        all(
                            pd.notna(
                                row.get(
                                    feature,
                                    np.nan
                                )
                            )
                            for feature in [
                                "chlorophyll",
                                "sst",
                                "current_speed",
                                "Kd_490"
                            ]
                        )
                    )
            }
        )

    # --------------------------------------------------------------
    # Negative candidates
    # --------------------------------------------------------------

    for _, row in negatives.iterrows():

        rows.append(
            {
                "candidate_id":
                    row[
                        "negative_id"
                    ],

                "sargassum_label":
                    0,

                "latitude":
                    row[
                        "source_latitude"
                    ],

                "longitude":
                    row[
                        "source_longitude"
                    ],

                "source":
                    row[
                        "source"
                    ],

                "environmental_features_present":
                    0
            }
        )

    return pd.DataFrame(
        rows
    )


# ======================================================================
# SAVE STATUS
# ======================================================================

def save_status(
    positive_count,
    negative_count,
    explicit_absence_count,
    query_rows,
    source_name,
    stage
):

    status = {

        "step":
            42,

        "step_name":
            "INDEPENDENT VERIFIED "
            "NEGATIVE-LABEL RECOVERY",

        "timestamp_utc":
            utc_now(),

        "stage":
            stage,

        "positive_labels":
            positive_count,

        "negative_labels":
            negative_count,

        "explicit_absence_records_found":
            explicit_absence_count,

        "ml_ready_from_label_balance":
            bool(
                positive_count > 0
                and
                negative_count > 0
            ),

        "negative_label_policy":
            {
                "explicit_absence_only":
                    True,

                "no_record_is_not_absence":
                    True,

                "missing_environment_is_not_absence":
                    True,

                "threshold_labels":
                    False,

                "synthetic_negatives":
                    False,

                "random_negatives":
                    False,

                "distance_expansion_to_create_negatives":
                    False
            },

        "scientific_safety":
            {
                "step28_modified":
                    False,

                "step39_modified":
                    False,

                "step40_modified":
                    False,

                "positive_labels_changed":
                    False,

                "negative_labels_created_from_missing_data":
                    False,

                "negative_labels_created_from_thresholds":
                    False,

                "synthetic_values":
                    False,

                "imputation":
                    False,

                "interpolation":
                    False,

                "ml_training":
                    False
            },

        "search_region":
            {
                "min_lat":
                    MIN_LAT,

                "max_lat":
                    MAX_LAT,

                "min_lon":
                    MIN_LON,

                "max_lon":
                    MAX_LON
            },

        "source":
            source_name,

        "query_count":
            len(
                query_rows
            ),

        "outputs":
            {
                "negative_labels":
                    str(
                        OUTPUT_NEGATIVE_FILE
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

                "ml_candidates":
                    str(
                        ML_CANDIDATE_FILE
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


# ======================================================================
# MAIN
# ======================================================================

def main():

    banner(
        "SARGAWATCH STEP 42\n"
        "INDEPENDENT VERIFIED NEGATIVE-LABEL RECOVERY"
    )

    print(
        f"""
SCIENTIFIC SAFETY MODE

  Explicit absence evidence ONLY
  No "no record" -> negative
  No missing data -> negative
  No environmental thresholds
  No synthetic negatives
  No random negatives
  No negative labels from model predictions

  Existing positive labels preserved
  Step 28 not modified
  Step 39 not modified
  Step 40 not modified

SEARCH REGION
  Latitude:
      {MIN_LAT} to {MAX_LAT}

  Longitude:
      {MIN_LON} to {MAX_LON}

IMPORTANT
  Project environmental-distance rule:
      {PROJECT_DISTANCE_LIMIT_KM:.1f} km

  This step does NOT increase that distance
  to manufacture negative labels.
"""
    )

    # ==================================================================
    # 1. LOAD POSITIVE DATA
    # ==================================================================

    (
        positives,
        positive_source,
        label_col
    ) = load_positive_dataset()

    lat_col = find_column(
        positives,
        [
            "latitude",
            "lat"
        ]
    )

    lon_col = find_column(
        positives,
        [
            "longitude",
            "lon",
            "lng"
        ]
    )

    if (
        lat_col is None
        or
        lon_col is None
    ):

        raise ValueError(
            "Positive latitude/longitude columns not found."
        )

    positive_labels = pd.to_numeric(
        positives[
            label_col
        ],
        errors="coerce"
    )

    positive_count = int(
        (
            positive_labels
            ==
            1
        ).sum()
    )

    existing_negative_count = int(
        (
            positive_labels
            ==
            0
        ).sum()
    )

    # ==================================================================
    # 2. LOCAL OBIS
    # ==================================================================

    local_negatives = search_local_obis()

    # ==================================================================
    # 3. REMOTE OBIS SEARCH
    # ==================================================================

    remote_negatives, query_rows = (
        search_obis_for_absence()
    )

    # ==================================================================
    # 4. COMBINE
    # ==================================================================

    banner(
        "4. COMBINING EXPLICIT ABSENCE EVIDENCE"
    )

    candidate_frames = []

    if not local_negatives.empty:

        candidate_frames.append(
            local_negatives
        )

    if not remote_negatives.empty:

        candidate_frames.append(
            remote_negatives
        )

    if candidate_frames:

        negatives = pd.concat(
            candidate_frames,
            ignore_index=True
        )

    else:

        negatives = pd.DataFrame()

    print(
        f"Raw explicit negative candidates: "
        f"{len(negatives):,}"
    )

    # ==================================================================
    # 5. DEDUPLICATION
    # ==================================================================

    banner(
        "5. DEDUPLICATING NEGATIVE EVIDENCE"
    )

    negatives = deduplicate_negatives(
        negatives
    )

    print(
        f"Unique explicit negative candidates: "
        f"{len(negatives):,}"
    )

    # ==================================================================
    # 6. AUDIT AGAINST POSITIVES
    # ==================================================================

    banner(
        "6. POSITIVE/NEGATIVE SPATIAL AUDIT"
    )

    negatives = audit_against_positive_targets(
        negatives,
        positives,
        lat_col,
        lon_col,
        label_col
    )

    if not negatives.empty:

        print(
            "Nearest positive distance summary:"
        )

        distances = pd.to_numeric(
            negatives[
                "nearest_positive_distance_km"
            ],
            errors="coerce"
        )

        print(
            f"Minimum: "
            f"{distances.min():.3f} km"
        )

        print(
            f"Maximum: "
            f"{distances.max():.3f} km"
        )

        print(
            "IMPORTANT:"
        )

        print(
            "Distance is reported for audit only."
        )

        print(
            "Explicit absence evidence is not converted "
            "into a label using distance."
        )

    else:

        print(
            "[INFO] No explicit negative evidence available."
        )

    # ==================================================================
    # 7. LIMIT OUTPUT
    # ==================================================================

    if (
        MAX_NEGATIVE_RECORDS is not None
        and
        len(negatives)
        >
        MAX_NEGATIVE_RECORDS
    ):

        negatives = (
            negatives
            .sort_values(
                [
                    "source_date",
                    "source_latitude",
                    "source_longitude"
                ]
            )
            .head(
                MAX_NEGATIVE_RECORDS
            )
            .copy()
        )

    # ==================================================================
    # 8. FINAL NEGATIVE LABEL DATASET
    # ==================================================================

    banner(
        "7. BUILDING VERIFIED NEGATIVE-LABEL DATASET"
    )

    negative_output = build_negative_output(
        negatives
    )

    negative_count = int(
        (
            negative_output[
                "sargassum_label"
            ]
            ==
            0
        ).sum()
    )

    print(
        f"Verified negative labels: "
        f"{negative_count}"
    )

    if negative_count > 0:

        print(
            "[PASS] Class-0 labels are backed by "
            "explicit independent absence evidence."
        )

    else:

        print(
            "[BLOCKED] No explicit independent "
            "negative evidence was found."
        )

    # ==================================================================
    # 9. BUILD ML CANDIDATES
    # ==================================================================

    banner(
        "8. BUILDING ML CANDIDATE INDEX"
    )

    ml_candidates = build_ml_candidates(
        positives,
        negative_output,
        lat_col,
        lon_col,
        label_col
    )

    print(
        f"Positive candidates: "
        f"{positive_count}"
    )

    print(
        f"Negative candidates: "
        f"{negative_count}"
    )

    # ==================================================================
    # 10. SAVE NEGATIVE DATA
    # ==================================================================

    banner(
        "9. SAVING VERIFIED NEGATIVE LABELS"
    )

    negative_output.to_csv(
        OUTPUT_NEGATIVE_FILE,
        index=False
    )

    print(
        f"[SAVED] {OUTPUT_NEGATIVE_FILE}"
    )

    # ==================================================================
    # 11. SAVE ML CANDIDATES
    # ==================================================================

    ml_candidates.to_csv(
        ML_CANDIDATE_FILE,
        index=False
    )

    print(
        f"[SAVED] {ML_CANDIDATE_FILE}"
    )

    # ==================================================================
    # 12. BUILD REPORT
    # ==================================================================

    banner(
        "10. BUILDING STEP 42 REPORT"
    )

    report_rows = [

        {
            "metric":
                "positive_labels",
            "value":
                positive_count
        },

        {
            "metric":
                "preexisting_negative_labels",
            "value":
                existing_negative_count
        },

        {
            "metric":
                "explicit_absence_records_found",
            "value":
                len(negatives)
        },

        {
            "metric":
                "verified_negative_labels",
            "value":
                negative_count
        },

        {
            "metric":
                "ml_label_balance_available",
            "value":
                (
                    "YES"
                    if
                    positive_count > 0
                    and
                    negative_count > 0
                    else
                    "NO"
                )
        },

        {
            "metric":
                "negative_from_missing_data",
            "value":
                0
        },

        {
            "metric":
                "negative_from_environmental_threshold",
            "value":
                0
        },

        {
            "metric":
                "synthetic_negative_labels",
            "value":
                0
        },

        {
            "metric":
                "random_negative_labels",
            "value":
                0
        },

        {
            "metric":
                "project_distance_limit_km",
            "value":
                PROJECT_DISTANCE_LIMIT_KM
        }
    ]

    report_df = pd.DataFrame(
        report_rows
    )

    report_df.to_csv(
        REPORT_FILE,
        index=False
    )

    print(
        f"[SAVED] {REPORT_FILE}"
    )

    # ==================================================================
    # 13. SAVE QUERY LOG
    # ==================================================================

    banner(
        "11. SAVING OBIS QUERY LOG"
    )

    query_df = pd.DataFrame(
        query_rows
    )

    if query_df.empty:

        query_df = pd.DataFrame(
            columns=[
                "source",
                "description",
                "status",
                "query_url",
                "timestamp_utc"
            ]
        )

    query_df.to_csv(
        QUERY_LOG_FILE,
        index=False
    )

    print(
        f"[SAVED] {QUERY_LOG_FILE}"
    )

    # ==================================================================
    # 14. INTEGRITY CHECK
    # ==================================================================

    banner(
        "12. DATA INTEGRITY CHECK"
    )

    if len(positives) != EXPECTED_POSITIVE_COUNT:

        raise RuntimeError(
            "Positive target row count changed."
        )

    print(
        "[PASS] Positive target row count preserved."
    )

    original_positive_labels = pd.to_numeric(
        positives[
            label_col
        ],
        errors="coerce"
    )

    if int(
        (
            original_positive_labels
            ==
            1
        ).sum()
    ) != positive_count:

        raise RuntimeError(
            "Positive label count inconsistency."
        )

    print(
        "[PASS] Existing positive labels preserved."
    )

    if negative_count > 0:

        invalid_negative_labels = int(
            (
                negative_output[
                    "sargassum_label"
                ]
                !=
                0
            ).sum()
        )

        if invalid_negative_labels != 0:

            raise RuntimeError(
                "Invalid negative label detected."
            )

        print(
            "[PASS] All generated class-0 records "
            "are explicitly verified negatives."
        )

    # ==================================================================
    # 15. ML READINESS AT LABEL LEVEL
    # ==================================================================

    banner(
        "13. LABEL-LEVEL ML READINESS"
    )

    total_training_labels = (
        positive_count
        +
        negative_count
    )

    print(
        f"Positive labels : "
        f"{positive_count}"
    )

    print(
        f"Negative labels : "
        f"{negative_count}"
    )

    print(
        f"Total label candidates: "
        f"{total_training_labels}"
    )

    label_ready = (
        positive_count > 0
        and
        negative_count > 0
    )

    if label_ready:

        print(
            "[PASS] Both classes are present."
        )

        print(
            "[INFO] ML is NOT yet automatically "
            "declared ready."
        )

        print(
            "Environmental feature completeness "
            "must still be checked for the negative records."
        )

    else:

        print(
            "[BLOCKED] ML cannot start."
        )

        print(
            "Reason: no scientifically verified "
            "class-0 records are available."
        )

    # ==================================================================
    # 16. STATUS
    # ==================================================================

    banner(
        "14. SAVING STEP 42 STATUS"
    )

    save_status(
        positive_count=positive_count,
        negative_count=negative_count,
        explicit_absence_count=len(negatives),
        query_rows=query_rows,
        source_name="OBIS",
        stage="FINAL"
    )

    print(
        f"[SAVED] {STATUS_FILE}"
    )

    # ==================================================================
    # 17. FINAL
    # ==================================================================

    banner(
        "STEP 42 FINAL SCIENTIFIC STATUS"
    )

    print(
        f"Positive labels                  : "
        f"{positive_count}"
    )

    print(
        f"Explicit absence records        : "
        f"{len(negatives)}"
    )

    print(
        f"Verified negative labels        : "
        f"{negative_count}"
    )

    print()

    print(
        "Negative from missing data      : NO"
    )

    print(
        "Negative from threshold         : NO"
    )

    print(
        "Synthetic negatives             : NO"
    )

    print(
        "Random negatives                : NO"
    )

    print(
        "Distance expanded for negatives : NO"
    )

    print(
        "Existing positives modified     : NO"
    )

    print(
        "Step 28 modified                : NO"
    )

    print(
        "Step 39 modified                : NO"
    )

    print(
        "Step 40 modified                : NO"
    )

    print(
        "ML training                     : NO"
    )

    print()

    if label_ready:

        print(
            "RESULT: TWO LABEL CLASSES FOUND"
        )

        print(
            "Next required step:"
        )

        print(
            "Retrieve/verify REAL environmental "
            "features for the negative records."
        )

        print(
            "Do not train yet."
        )

    else:

        print(
            "RESULT: VERIFIED NEGATIVE CLASS "
            "NOT AVAILABLE"
        )

        print(
            "ML training remains BLOCKED."
        )

        print(
            "Do NOT solve this by increasing the "
            "15 km distance limit."
        )

    print()
    print(
        "=" * 70
    )

    print(
        "STEP 42 COMPLETE"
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
            "[STOPPED] Step 42 interrupted."
        )

        sys.exit(1)

    except Exception as exc:

        print()
        print(
            "[ERROR] Step 42 failed:"
        )

        print(
            str(exc)
        )

        sys.exit(1)