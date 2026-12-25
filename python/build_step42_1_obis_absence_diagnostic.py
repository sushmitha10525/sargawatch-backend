"""
======================================================================
SARGAWATCH STEP 42.1
OBIS EXPLICIT ABSENCE DIAGNOSTIC
======================================================================

PURPOSE
-------
Diagnose exactly why the previous Step 42 search returned:

    OBIS RESPONSE              : many rows
    EXPLICIT ABSENCE ROWS      : many rows
    VALID NEGATIVE CANDIDATES  : 0

THIS STEP DOES NOT:
    - create labels
    - create negative labels
    - modify Step 39
    - modify Step 40
    - modify Step 28
    - modify Step 31
    - create synthetic data
    - use environmental thresholds
    - use missing data as absence
    - use "no record" as absence
    - train ML

IMPORTANT
---------
OBIS absence evidence must be investigated from the actual returned
Darwin Core / OBIS fields.

The diagnostic checks:
    occurrenceStatus
    absence
    scientificName
    species
    genus
    latitude
    longitude
    eventDate
    date_year
    basisOfRecord
    dataset_id
    occurrenceID
    dropped
    flags
    marine

The diagnostic also checks:
    - whether coordinates are usable
    - whether dates are usable
    - whether records are actually Sargassum-related
    - whether records fall inside the Indian Ocean search region
    - whether the absence field is actually boolean/string encoded
    - whether occurrenceStatus is really "absent"

OUTPUTS
-------
processed_data/

    step42_1_obis_absence_diagnostic_report.csv

    step42_1_obis_absence_sample.csv

    step42_1_obis_absence_status.json

    step42_1_obis_absence_query_log.csv

NO ML TRAINING IN STEP 42.1
======================================================================
"""

from pathlib import Path
from datetime import datetime, timezone
import json
import sys
import math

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

LOCAL_OBIS_FILE = (
    BASE_DIR
    / "datasets"
    / "obis"
    / "sargassum_obis.csv"
)

REPORT_FILE = (
    PROCESSED_DIR
    / "step42_1_obis_absence_diagnostic_report.csv"
)

SAMPLE_FILE = (
    PROCESSED_DIR
    / "step42_1_obis_absence_sample.csv"
)

STATUS_FILE = (
    PROCESSED_DIR
    / "step42_1_obis_absence_status.json"
)

QUERY_LOG_FILE = (
    PROCESSED_DIR
    / "step42_1_obis_absence_query_log.csv"
)


# ======================================================================
# CONFIGURATION
# ======================================================================

EXPECTED_POSITIVE_TARGETS = 75

API_BASE = (
    "https://api.obis.org/v3"
)

OCCURRENCE_ENDPOINT = (
    API_BASE
    + "/occurrence"
)

REQUEST_TIMEOUT_SECONDS = 90

MAX_REQUEST_RETRIES = 3

PAGE_SIZE = 1000

MAX_PAGES = 5

# Indian Ocean project search region.
MIN_LAT = -40.0
MAX_LAT = 30.0
MIN_LON = 40.0
MAX_LON = 120.0

# Diagnostic only.
# We are deliberately NOT applying the 15 km environmental rule here.
MAX_SAMPLE_ROWS = 2000


# ======================================================================
# SEARCH TAXA
# ======================================================================

SEARCH_NAMES = [
    "Sargassum",
    "Sargassum natans",
    "Sargassum fluitans",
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


def normalize_text(value):
    if pd.isna(value):
        return ""

    return (
        str(value)
        .strip()
        .lower()
    )


def truthy(value):
    """
    Conservative interpretation of boolean-like OBIS fields.
    """

    if pd.isna(value):
        return False

    text = normalize_text(value)

    return text in {
        "true",
        "1",
        "yes",
        "y",
        "t",
        "absent",
        "absence",
    }


def is_false(value):
    if pd.isna(value):
        return False

    text = normalize_text(value)

    return text in {
        "false",
        "0",
        "no",
        "n",
        "f",
        "present",
    }


def find_column(df, candidates):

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
        math.sin(
            dlat / 2
        ) ** 2

        +

        math.cos(lat1)
        *
        math.cos(lat2)
        *
        math.sin(
            dlon / 2
        ) ** 2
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


# ======================================================================
# LOAD STEP 39
# ======================================================================

def load_step39():

    banner(
        "1. LOADING STEP 39"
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
        f"Rows       : {len(df):,}"
    )

    print(
        f"Columns    : {len(df.columns):,}"
    )

    if len(df) != EXPECTED_POSITIVE_TARGETS:

        raise ValueError(
            f"Expected "
            f"{EXPECTED_POSITIVE_TARGETS} "
            f"Step 39 rows but found "
            f"{len(df)}."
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
            "Sargassum label column not found."
        )

    labels = pd.to_numeric(
        df[label_col],
        errors="coerce"
    )

    print(
        f"Positive labels: "
        f"{int((labels == 1).sum())}"
    )

    print(
        f"Negative labels: "
        f"{int((labels == 0).sum())}"
    )

    return df


# ======================================================================
# LOAD LOCAL OBIS
# ======================================================================

def load_local_obis():

    banner(
        "2. LOADING LOCAL OBIS DATA"
    )

    if not LOCAL_OBIS_FILE.exists():

        print(
            "[WARNING] Local OBIS file not found:"
        )

        print(
            LOCAL_OBIS_FILE
        )

        return None

    try:

        df = pd.read_csv(
            LOCAL_OBIS_FILE,
            low_memory=False
        )

    except Exception as exc:

        print(
            "[WARNING] Could not read local OBIS:"
        )

        print(
            exc
        )

        return None

    print(
        f"Local OBIS rows: "
        f"{len(df):,}"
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
# PRINT VALUE DISTRIBUTIONS
# ======================================================================

def print_distribution(
    df,
    column
):

    if column is None:

        print(
            "[NOT PRESENT]"
        )

        return

    series = df[column]

    print(
        f"Column: {column}"
    )

    print(
        f"Non-null: "
        f"{int(series.notna().sum()):,}"
    )

    values = (
        series
        .astype(str)
        .fillna("")
        .str.strip()
        .value_counts(
            dropna=False
        )
        .head(20)
    )

    for value, count in values.items():

        print(
            f"    {repr(value):<25}"
            f"{int(count):,}"
        )


# ======================================================================
# LOCAL OBIS DIAGNOSTIC
# ======================================================================

def diagnose_local_obis(
    df
):

    banner(
        "3. LOCAL OBIS FIELD DIAGNOSTIC"
    )

    if df is None:

        print(
            "[INFO] No local OBIS dataset."
        )

        return {}

    results = {}

    fields = [
        "occurrenceStatus",
        "absence",
        "scientificName",
        "species",
        "genus",
        "latitude",
        "longitude",
        "decimalLatitude",
        "decimalLongitude",
        "eventDate",
        "date_year",
        "basisOfRecord",
        "dataset_id",
        "occurrenceID",
        "dropped",
        "flags",
        "marine",
    ]

    for candidate in fields:

        column = find_column(
            df,
            [candidate]
        )

        results[
            candidate
        ] = column

    print()

    for requested, actual in results.items():

        print(
            f"{requested:<22}"
            f": "
            f"{actual}"
        )

    print()

    for candidate in [
        "occurrenceStatus",
        "absence",
        "scientificName",
        "species",
        "genus",
        "basisOfRecord",
        "dropped",
        "marine",
    ]:

        print()
        banner(
            f"VALUE DISTRIBUTION: {candidate}"
        )

        print_distribution(
            df,
            results.get(candidate)
        )

    return results


# ======================================================================
# LOCAL ABSENCE CANDIDATES
# ======================================================================

def local_absence_analysis(
    df,
    columns
):

    banner(
        "4. LOCAL OBIS ABSENCE ANALYSIS"
    )

    if df is None:

        return pd.DataFrame()

    status_col = columns.get(
        "occurrenceStatus"
    )

    absence_col = columns.get(
        "absence"
    )

    candidates = df.copy()

    if status_col is not None:

        status_absent = (
            candidates[
                status_col
            ]
            .astype(str)
            .str.strip()
            .str.lower()
            == "absent"
        )

    else:

        status_absent = pd.Series(
            False,
            index=candidates.index
        )

    if absence_col is not None:

        absence_true = (
            candidates[
                absence_col
            ].apply(
                truthy
            )
        )

    else:

        absence_true = pd.Series(
            False,
            index=candidates.index
        )

    explicit_mask = (
        status_absent
        |
        absence_true
    )

    explicit = candidates.loc[
        explicit_mask
    ].copy()

    print(
        f"occurrenceStatus == absent: "
        f"{int(status_absent.sum()):,}"
    )

    print(
        f"absence == TRUE-like: "
        f"{int(absence_true.sum()):,}"
    )

    print(
        f"Combined explicit absence rows: "
        f"{len(explicit):,}"
    )

    if explicit.empty:

        print(
            "[RESULT] Local OBIS contains no explicit absence rows."
        )

        return explicit

    # --------------------------------------------------------------
    # Coordinates
    # --------------------------------------------------------------

    lat_col = columns.get(
        "latitude"
    )

    lon_col = columns.get(
        "longitude"
    )

    if lat_col is None:

        lat_col = columns.get(
            "decimalLatitude"
        )

    if lon_col is None:

        lon_col = columns.get(
            "decimalLongitude"
        )

    if lat_col is None or lon_col is None:

        print(
            "[WARNING] Coordinates not available."
        )

        explicit["_valid_coordinates"] = False

    else:

        explicit[
            "_lat"
        ] = pd.to_numeric(
            explicit[
                lat_col
            ],
            errors="coerce"
        )

        explicit[
            "_lon"
        ] = pd.to_numeric(
            explicit[
                lon_col
            ],
            errors="coerce"
        )

        explicit[
            "_valid_coordinates"
        ] = (
            explicit["_lat"].notna()
            &
            explicit["_lon"].notna()
        )

    # --------------------------------------------------------------
    # Region
    # --------------------------------------------------------------

    if "_valid_coordinates" in explicit.columns:

        explicit[
            "_inside_project_region"
        ] = (
            explicit["_valid_coordinates"]
            &
            (explicit["_lat"] >= MIN_LAT)
            &
            (explicit["_lat"] <= MAX_LAT)
            &
            (explicit["_lon"] >= MIN_LON)
            &
            (explicit["_lon"] <= MAX_LON)
        )

    # --------------------------------------------------------------
    # Date
    # --------------------------------------------------------------

    date_col = columns.get(
        "eventDate"
    )

    if date_col is not None:

        explicit[
            "_event_date"
        ] = pd.to_datetime(
            explicit[
                date_col
            ],
            errors="coerce",
            utc=True
        )

        explicit[
            "_valid_date"
        ] = explicit[
            "_event_date"
        ].notna()

    else:

        explicit[
            "_valid_date"
        ] = False

    print()

    print(
        f"Explicit absence rows: "
        f"{len(explicit):,}"
    )

    print(
        f"With usable coordinates: "
        f"{int(explicit['_valid_coordinates'].sum()):,}"
    )

    if "_inside_project_region" in explicit.columns:

        print(
            f"Inside Indian Ocean project region: "
            f"{int(explicit['_inside_project_region'].sum()):,}"
        )

    print(
        f"With usable event date: "
        f"{int(explicit['_valid_date'].sum()):,}"
    )

    # --------------------------------------------------------------
    # Taxonomy
    # --------------------------------------------------------------

    scientific_col = columns.get(
        "scientificName"
    )

    species_col = columns.get(
        "species"
    )

    genus_col = columns.get(
        "genus"
    )

    taxon_mask = pd.Series(
        False,
        index=explicit.index
    )

    for col in [
        scientific_col,
        species_col,
        genus_col
    ]:

        if col is None:
            continue

        taxon_mask = (
            taxon_mask
            |
            explicit[
                col
            ]
            .astype(str)
            .str.lower()
            .str.contains(
                "sargassum",
                regex=False,
                na=False
            )
        )

    explicit[
        "_sargassum_taxon"
    ] = taxon_mask

    print(
        f"Sargassum-related explicit absence rows: "
        f"{int(taxon_mask.sum()):,}"
    )

    # --------------------------------------------------------------
    # Strong diagnostic eligibility
    # --------------------------------------------------------------

    eligible_mask = (
        explicit[
            "_sargassum_taxon"
        ]
        &
        explicit[
            "_valid_coordinates"
        ]
        &
        explicit[
            "_valid_date"
        ]
    )

    if "_inside_project_region" in explicit.columns:

        eligible_mask = (
            eligible_mask
            &
            explicit[
                "_inside_project_region"
            ]
        )

    explicit[
        "_diagnostic_eligible"
    ] = eligible_mask

    print(
        f"Diagnostic-eligible explicit absence rows: "
        f"{int(eligible_mask.sum()):,}"
    )

    return explicit


# ======================================================================
# BUILD OBIS QUERY
# ======================================================================

def build_obis_query(
    scientific_name,
    include_absence=True,
    offset=0
):

    geometry = (
        "POLYGON(("
        f"{MIN_LON} {MIN_LAT},"
        f"{MIN_LON} {MAX_LAT},"
        f"{MAX_LON} {MAX_LAT},"
        f"{MAX_LON} {MIN_LAT},"
        f"{MIN_LON} {MIN_LAT}"
        "))"
    )

    params = {

        "scientificname":
            scientific_name,

        "geometry":
            geometry,

        "size":
            PAGE_SIZE,

        "offset":
            offset,

        "fields":
            (
                "id,"
                "occurrenceID,"
                "scientificName,"
                "species,"
                "genus,"
                "family,"
                "eventDate,"
                "date_year,"
                "decimalLatitude,"
                "decimalLongitude,"
                "basisOfRecord,"
                "occurrenceStatus,"
                "absence,"
                "marine,"
                "dataset_id,"
                "dropped,"
                "flags"
            )
    }

    # OBIS documents absence records as an optional inclusion
    # capability. We test both absence-enabled and normal requests.
    if include_absence:

        params[
            "absence"
        ] = "include"

    return (
        OCCURRENCE_ENDPOINT,
        params
    )


# ======================================================================
# OBIS REQUEST
# ======================================================================

def request_obis(
    url,
    params
):

    headers = {
        "User-Agent":
            "SARGAWATCH/1.0 OBIS absence diagnostic",
        "Accept":
            "application/json"
    }

    for attempt in range(
        1,
        MAX_REQUEST_RETRIES + 1
    ):

        try:

            response = requests.get(
                url,
                params=params,
                headers=headers,
                timeout=REQUEST_TIMEOUT_SECONDS
            )

            response.raise_for_status()

            return (
                response,
                "SUCCESS"
            )

        except Exception as exc:

            print(
                f"[WARNING] OBIS request failed "
                f"(attempt "
                f"{attempt}/"
                f"{MAX_REQUEST_RETRIES}): "
                f"{exc}"
            )

            if attempt < MAX_REQUEST_RETRIES:

                import time

                time.sleep(
                    attempt
                )

    return (
        None,
        "REQUEST_FAILED"
    )


# ======================================================================
# PARSE OBIS RESPONSE
# ======================================================================

def parse_obis_response(
    response
):

    if response is None:

        return pd.DataFrame()

    try:

        payload = response.json()

    except Exception as exc:

        print(
            "[WARNING] OBIS response is not valid JSON:"
        )

        print(
            exc
        )

        print(
            response.text[:1000]
        )

        return pd.DataFrame()

    # --------------------------------------------------------------
    # Different API responses can expose records under different
    # keys. Detect them rather than assuming one structure.
    # --------------------------------------------------------------

    if isinstance(
        payload,
        list
    ):

        return pd.DataFrame(
            payload
        )

    if not isinstance(
        payload,
        dict
    ):

        return pd.DataFrame()

    for key in [
        "results",
        "data",
        "occurrences",
        "records"
    ]:

        value = payload.get(
            key
        )

        if isinstance(
            value,
            list
        ):

            return pd.DataFrame(
                value
            )

    return pd.DataFrame()


# ======================================================================
# API DIAGNOSTIC QUERY
# ======================================================================

def diagnose_api():

    banner(
        "5. FRESH OBIS API DIAGNOSTIC"
    )

    all_rows = []

    query_rows = []

    for scientific_name in SEARCH_NAMES:

        print()

        print(
            f"[OBIS QUERY] "
            f"{scientific_name}"
        )

        line()

        # ----------------------------------------------------------
        # Test A: absence explicitly included.
        # ----------------------------------------------------------

        for include_absence in [
            True,
            False
        ]:

            mode = (
                "ABSENCE_INCLUDE"
                if include_absence
                else
                "NORMAL"
            )

            endpoint, params = (
                build_obis_query(
                    scientific_name,
                    include_absence=include_absence,
                    offset=0
                )
            )

            print(
                f"[QUERY MODE] {mode}"
            )

            print(
                f"[URL BASE] {endpoint}"
            )

            print(
                f"[PARAMETERS] {params}"
            )

            response, status = (
                request_obis(
                    endpoint,
                    params
                )
            )

            query_rows.append(
                {
                    "query_name":
                        scientific_name,

                    "mode":
                        mode,

                    "status":
                        status,

                    "http_status":
                        (
                            response.status_code
                            if response is not None
                            else
                            np.nan
                        )
                }
            )

            if status != "SUCCESS":

                continue

            frame = (
                parse_obis_response(
                    response
                )
            )

            print(
                f"[OBIS RESPONSE] "
                f"rows={len(frame):,}"
            )

            if frame.empty:

                continue

            frame[
                "_query_name"
            ] = scientific_name

            frame[
                "_query_mode"
            ] = mode

            all_rows.append(
                frame
            )

            # ------------------------------------------------------
            # Print exact status distributions.
            # ------------------------------------------------------

            status_col = find_column(
                frame,
                [
                    "occurrenceStatus"
                ]
            )

            absence_col = find_column(
                frame,
                [
                    "absence"
                ]
            )

            scientific_col = find_column(
                frame,
                [
                    "scientificName"
                ]
            )

            print()

            if status_col is not None:

                print(
                    "[occurrenceStatus]"
                )

                print(
                    frame[
                        status_col
                    ]
                    .astype(str)
                    .str.strip()
                    .str.lower()
                    .value_counts(
                        dropna=False
                    )
                    .to_string()
                )

            else:

                print(
                    "[occurrenceStatus] "
                    "COLUMN NOT RETURNED"
                )

            print()

            if absence_col is not None:

                print(
                    "[absence]"
                )

                print(
                    frame[
                        absence_col
                    ]
                    .astype(str)
                    .str.strip()
                    .str.lower()
                    .value_counts(
                        dropna=False
                    )
                    .to_string()
                )

            else:

                print(
                    "[absence] "
                    "COLUMN NOT RETURNED"
                )

            print()

            if scientific_col is not None:

                print(
                    "[scientificName examples]"
                )

                print(
                    frame[
                        scientific_col
                    ]
                    .astype(str)
                    .drop_duplicates()
                    .head(30)
                    .to_string(
                        index=False
                    )
                )

            print()

            # ------------------------------------------------------
            # Coordinates
            # ------------------------------------------------------

            lat_col = find_column(
                frame,
                [
                    "decimalLatitude",
                    "latitude",
                    "lat"
                ]
            )

            lon_col = find_column(
                frame,
                [
                    "decimalLongitude",
                    "longitude",
                    "lon"
                ]
            )

            if (
                lat_col is not None
                and
                lon_col is not None
            ):

                lat = pd.to_numeric(
                    frame[
                        lat_col
                    ],
                    errors="coerce"
                )

                lon = pd.to_numeric(
                    frame[
                        lon_col
                    ],
                    errors="coerce"
                )

                valid_coordinates = (
                    lat.notna()
                    &
                    lon.notna()
                )

                inside_region = (
                    valid_coordinates
                    &
                    (lat >= MIN_LAT)
                    &
                    (lat <= MAX_LAT)
                    &
                    (lon >= MIN_LON)
                    &
                    (lon <= MAX_LON)
                )

                print(
                    f"[COORDINATES] valid="
                    f"{int(valid_coordinates.sum()):,} "
                    f"inside_region="
                    f"{int(inside_region.sum()):,}"
                )

            else:

                print(
                    "[COORDINATES] "
                    "latitude/longitude columns missing"
                )

            # ------------------------------------------------------
            # Dates
            # ------------------------------------------------------

            date_col = find_column(
                frame,
                [
                    "eventDate",
                    "event_date",
                    "date"
                ]
            )

            if date_col is not None:

                dates = pd.to_datetime(
                    frame[
                        date_col
                    ],
                    errors="coerce",
                    utc=True
                )

                print(
                    f"[DATES] valid="
                    f"{int(dates.notna().sum()):,}"
                )

            else:

                print(
                    "[DATES] eventDate column missing"
                )

            # ------------------------------------------------------
            # Explicit absence
            # ------------------------------------------------------

            explicit = pd.Series(
                False,
                index=frame.index
            )

            if status_col is not None:

                explicit = (
                    explicit
                    |
                    (
                        frame[
                            status_col
                        ]
                        .astype(str)
                        .str.strip()
                        .str.lower()
                        == "absent"
                    )
                )

            if absence_col is not None:

                explicit = (
                    explicit
                    |
                    frame[
                        absence_col
                    ].apply(
                        truthy
                    )
                )

            print(
                f"[EXPLICIT ABSENCE] "
                f"{int(explicit.sum()):,}"
            )

    if all_rows:

        combined = pd.concat(
            all_rows,
            ignore_index=True
        )

    else:

        combined = pd.DataFrame()

    return (
        combined,
        query_rows
    )


# ======================================================================
# CLASSIFY API ABSENCE RECORDS
# ======================================================================

def classify_api_records(
    df
):

    banner(
        "6. CLASSIFYING FRESH API ABSENCE RECORDS"
    )

    if df.empty:

        print(
            "[INFO] No fresh API records."
        )

        return pd.DataFrame()

    status_col = find_column(
        df,
        [
            "occurrenceStatus"
        ]
    )

    absence_col = find_column(
        df,
        [
            "absence"
        ]
    )

    scientific_col = find_column(
        df,
        [
            "scientificName",
            "species",
            "genus"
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
            "date"
        ]
    )

    result = df.copy()

    # --------------------------------------------------------------
    # Explicit absence
    # --------------------------------------------------------------

    result[
        "_status_absent"
    ] = False

    if status_col is not None:

        result[
            "_status_absent"
        ] = (
            result[
                status_col
            ]
            .astype(str)
            .str.strip()
            .str.lower()
            == "absent"
        )

    result[
        "_absence_true"
    ] = False

    if absence_col is not None:

        result[
            "_absence_true"
        ] = result[
            absence_col
        ].apply(
            truthy
        )

    result[
        "_explicit_absence"
    ] = (
        result[
            "_status_absent"
        ]
        |
        result[
            "_absence_true"
        ]
    )

    # --------------------------------------------------------------
    # Taxon
    # --------------------------------------------------------------

    if scientific_col is not None:

        result[
            "_sargassum_name"
        ] = (
            result[
                scientific_col
            ]
            .astype(str)
            .str.lower()
            .str.contains(
                "sargassum",
                regex=False,
                na=False
            )
        )

    else:

        result[
            "_sargassum_name"
        ] = False

    # --------------------------------------------------------------
    # Coordinates
    # --------------------------------------------------------------

    if (
        lat_col is not None
        and
        lon_col is not None
    ):

        result[
            "_lat"
        ] = pd.to_numeric(
            result[
                lat_col
            ],
            errors="coerce"
        )

        result[
            "_lon"
        ] = pd.to_numeric(
            result[
                lon_col
            ],
            errors="coerce"
        )

        result[
            "_valid_coordinates"
        ] = (
            result["_lat"].notna()
            &
            result["_lon"].notna()
        )

        result[
            "_inside_project_region"
        ] = (
            result[
                "_valid_coordinates"
            ]
            &
            (result["_lat"] >= MIN_LAT)
            &
            (result["_lat"] <= MAX_LAT)
            &
            (result["_lon"] >= MIN_LON)
            &
            (result["_lon"] <= MAX_LON)
        )

    else:

        result[
            "_valid_coordinates"
        ] = False

        result[
            "_inside_project_region"
        ] = False

    # --------------------------------------------------------------
    # Date
    # --------------------------------------------------------------

    if date_col is not None:

        result[
            "_event_date"
        ] = pd.to_datetime(
            result[
                date_col
            ],
            errors="coerce",
            utc=True
        )

        result[
            "_valid_date"
        ] = result[
            "_event_date"
        ].notna()

    else:

        result[
            "_valid_date"
        ] = False

    # --------------------------------------------------------------
    # Diagnostic eligibility
    # --------------------------------------------------------------

    result[
        "_diagnostic_eligible"
    ] = (
        result[
            "_explicit_absence"
        ]
        &
        result[
            "_sargassum_name"
        ]
        &
        result[
            "_valid_coordinates"
        ]
        &
        result[
            "_inside_project_region"
        ]
        &
        result[
            "_valid_date"
        ]
    )

    print(
        f"Total API rows                 : "
        f"{len(result):,}"
    )

    print(
        f"Explicit absence               : "
        f"{int(result['_explicit_absence'].sum()):,}"
    )

    print(
        f"Sargassum-related              : "
        f"{int(result['_sargassum_name'].sum()):,}"
    )

    print(
        f"Valid coordinates              : "
        f"{int(result['_valid_coordinates'].sum()):,}"
    )

    print(
        f"Inside project region          : "
        f"{int(result['_inside_project_region'].sum()):,}"
    )

    print(
        f"Valid event dates              : "
        f"{int(result['_valid_date'].sum()):,}"
    )

    print(
        f"Diagnostic-eligible candidates : "
        f"{int(result['_diagnostic_eligible'].sum()):,}"
    )

    return result


# ======================================================================
# SAVE DIAGNOSTIC OUTPUT
# ======================================================================

def save_outputs(
    combined,
    local_absence,
    classified,
    query_log
):

    banner(
        "7. SAVING STEP 42.1 DIAGNOSTIC OUTPUT"
    )

    report_rows = []

    def add_metric(
        source,
        metric,
        value
    ):

        report_rows.append(
            {
                "source":
                    source,

                "metric":
                    metric,

                "value":
                    value
            }
        )

    # --------------------------------------------------------------
    # Local metrics
    # --------------------------------------------------------------

    if local_absence is not None:

        add_metric(
            "LOCAL_OBIS",
            "explicit_absence_rows",
            len(local_absence)
        )

        if "_valid_coordinates" in local_absence.columns:

            add_metric(
                "LOCAL_OBIS",
                "valid_coordinates",
                int(
                    local_absence[
                        "_valid_coordinates"
                    ].sum()
                )
            )

        if "_valid_date" in local_absence.columns:

            add_metric(
                "LOCAL_OBIS",
                "valid_event_dates",
                int(
                    local_absence[
                        "_valid_date"
                    ].sum()
                )
            )

        if "_sargassum_taxon" in local_absence.columns:

            add_metric(
                "LOCAL_OBIS",
                "sargassum_related",
                int(
                    local_absence[
                        "_sargassum_taxon"
                    ].sum()
                )
            )

        if "_diagnostic_eligible" in local_absence.columns:

            add_metric(
                "LOCAL_OBIS",
                "diagnostic_eligible",
                int(
                    local_absence[
                        "_diagnostic_eligible"
                    ].sum()
                )
            )

    # --------------------------------------------------------------
    # API metrics
    # --------------------------------------------------------------

    if classified is not None and not classified.empty:

        add_metric(
            "FRESH_OBIS_API",
            "response_rows",
            len(classified)
        )

        for column, metric in [
            (
                "_explicit_absence",
                "explicit_absence"
            ),
            (
                "_sargassum_name",
                "sargassum_related"
            ),
            (
                "_valid_coordinates",
                "valid_coordinates"
            ),
            (
                "_inside_project_region",
                "inside_project_region"
            ),
            (
                "_valid_date",
                "valid_event_dates"
            ),
            (
                "_diagnostic_eligible",
                "diagnostic_eligible"
            )
        ]:

            if column in classified.columns:

                add_metric(
                    "FRESH_OBIS_API",
                    metric,
                    int(
                        classified[
                            column
                        ].sum()
                    )
                )

    # --------------------------------------------------------------
    # Save report
    # --------------------------------------------------------------

    pd.DataFrame(
        report_rows
    ).to_csv(
        REPORT_FILE,
        index=False
    )

    print(
        f"[SAVED] {REPORT_FILE}"
    )

    # --------------------------------------------------------------
    # Save sample
    # --------------------------------------------------------------

    sample_parts = []

    if (
        local_absence is not None
        and
        not local_absence.empty
    ):

        sample_parts.append(
            local_absence.head(
                MAX_SAMPLE_ROWS
            )
        )

    if (
        classified is not None
        and
        not classified.empty
    ):

        sample_parts.append(
            classified.head(
                MAX_SAMPLE_ROWS
            )
        )

    if sample_parts:

        sample = pd.concat(
            sample_parts,
            ignore_index=True,
            sort=False
        )

    else:

        sample = pd.DataFrame()

    sample.to_csv(
        SAMPLE_FILE,
        index=False
    )

    print(
        f"[SAVED] {SAMPLE_FILE}"
    )

    # --------------------------------------------------------------
    # Query log
    # --------------------------------------------------------------

    pd.DataFrame(
        query_log
    ).to_csv(
        QUERY_LOG_FILE,
        index=False
    )

    print(
        f"[SAVED] {QUERY_LOG_FILE}"
    )

    # --------------------------------------------------------------
    # Status
    # --------------------------------------------------------------

    status = {

        "step":
            "42.1",

        "step_name":
            "OBIS EXPLICIT ABSENCE DIAGNOSTIC",

        "timestamp_utc":
            utc_now(),

        "step39_modified":
            False,

        "step40_modified":
            False,

        "labels_created":
            False,

        "negative_labels_created":
            False,

        "ml_training":
            False,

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

        "scientific_safety":
            {
                "no_record_not_absence":
                    True,

                "missing_data_not_absence":
                    True,

                "threshold_not_absence":
                    True,

                "synthetic_negatives":
                    False,

                "random_negatives":
                    False,

                "model_predicted_negatives":
                    False,

                "distance_expanded":
                    False
            },

        "outputs":
            {
                "report":
                    str(
                        REPORT_FILE
                    ),

                "sample":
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

    if classified is not None and not classified.empty:

        status[
            "fresh_api_rows"
        ] = len(
            classified
        )

        status[
            "fresh_api_explicit_absence"
        ] = int(
            classified[
                "_explicit_absence"
            ].sum()
        )

        status[
            "fresh_api_diagnostic_eligible"
        ] = int(
            classified[
                "_diagnostic_eligible"
            ].sum()
        )

    if local_absence is not None:

        status[
            "local_explicit_absence"
        ] = len(
            local_absence
        )

        if "_diagnostic_eligible" in local_absence.columns:

            status[
                "local_diagnostic_eligible"
            ] = int(
                local_absence[
                    "_diagnostic_eligible"
                ].sum()
            )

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


# ======================================================================
# MAIN
# ======================================================================

def main():

    banner(
        "SARGAWATCH STEP 42.1\n"
        "OBIS EXPLICIT ABSENCE DIAGNOSTIC"
    )

    print(
        """
DIAGNOSTIC SAFETY MODE

  READ-ONLY
  No labels created
  No negative labels created
  No Step 39 modification
  No Step 40 modification
  No synthetic negatives
  No random negatives
  No missing-data negatives
  No "no record" negatives
  No threshold negatives
  No distance expansion
  No ML training

PURPOSE

  Determine exactly why the previous OBIS
  explicit-absence search produced zero
  scientifically usable negative records.
"""
    )

    # ============================================================== 
    # 1. STEP 39
    # ==============================================================

    step39 = load_step39()

    # ============================================================== 
    # 2. LOCAL OBIS
    # ==============================================================

    local_obis = load_local_obis()

    local_columns = diagnose_local_obis(
        local_obis
    )

    local_absence = local_absence_analysis(
        local_obis,
        local_columns
    )

    # ============================================================== 
    # 3. FRESH API
    # ==============================================================

    (
        api_rows,
        query_log
    ) = diagnose_api()

    # ============================================================== 
    # 4. CLASSIFICATION
    # ==============================================================

    classified = classify_api_records(
        api_rows
    )

    # ============================================================== 
    # 5. SAVE
    # ==============================================================

    save_outputs(
        api_rows,
        local_absence,
        classified,
        query_log
    )

    # ============================================================== 
    # 6. FINAL DIAGNOSTIC
    # ==============================================================

    banner(
        "STEP 42.1 FINAL DIAGNOSTIC"
    )

    local_count = (
        len(local_absence)
        if local_absence is not None
        else 0
    )

    local_eligible = 0

    if (
        local_absence is not None
        and
        "_diagnostic_eligible"
        in local_absence.columns
    ):

        local_eligible = int(
            local_absence[
                "_diagnostic_eligible"
            ].sum()
        )

    api_count = (
        int(
            classified[
                "_explicit_absence"
            ].sum()
        )
        if (
            classified is not None
            and
            not classified.empty
            and
            "_explicit_absence"
            in classified.columns
        )
        else 0
    )

    api_eligible = (
        int(
            classified[
                "_diagnostic_eligible"
            ].sum()
        )
        if (
            classified is not None
            and
            not classified.empty
            and
            "_diagnostic_eligible"
            in classified.columns
        )
        else 0
    )

    print(
        f"Local explicit absence rows : "
        f"{local_count}"
    )

    print(
        f"Local diagnostic candidates : "
        f"{local_eligible}"
    )

    print(
        f"Fresh API explicit absence   : "
        f"{api_count}"
    )

    print(
        f"Fresh API diagnostic eligible: "
        f"{api_eligible}"
    )

    print()

    if api_eligible > 0:

        print(
            "RESULT:"
        )

        print(
            "OBIS contains explicit absence "
            "records that pass the basic diagnostic."
        )

        print()

        print(
            "NEXT:"
        )

        print(
            "Use the diagnostic output to construct "
            "the verified-negative Step 42 dataset."
        )

    elif local_eligible > 0:

        print(
            "RESULT:"
        )

        print(
            "The local OBIS file contains "
            "potential explicit absence records."
        )

        print(
            "The next step should use those "
            "records after scientific validation."
        )

    else:

        print(
            "RESULT:"
        )

        print(
            "No diagnostic-eligible explicit "
            "absence records were identified."
        )

        print()

        print(
            "IMPORTANT:"
        )

        print(
            "Do NOT increase the 15 km rule."
        )

        print(
            "Do NOT manufacture negative labels."
        )

        print(
            "Inspect the saved diagnostic report "
            "to identify the exact filtering bottleneck."
        )

    print()

    print(
        "=" * 70
    )

    print(
        "STEP 42.1 COMPLETE"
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
            "[STOPPED] Step 42.1 interrupted."
        )

        sys.exit(1)

    except Exception as exc:

        print()
        print(
            "[ERROR] Step 42.1 failed:"
        )

        print(
            str(exc)
        )

        sys.exit(1)