"""
======================================================================
SARGAWATCH STEP 23
VERIFIED SARGASSUM LABEL DATASET
======================================================================

PURPOSE
-------
Create scientifically verified Sargassum labels for the verified
Step 21 target locations using REAL OBIS occurrence evidence.

STEP 21 CURRENT INPUT
---------------------
processed_data/step21_ml_ready_dataset.csv

Current known dataset:
    75 target rows

SCIENTIFIC SAFETY MODE
----------------------
1. Real OBIS evidence only.
2. Existing Step 21 targets are preserved.
3. Real OBIS occurrence evidence may support label 1.
4. Explicit OBIS absence evidence may support label 0.
5. No-record is NEVER interpreted as absence.
6. No environmental thresholds.
7. No chlorophyll-based labels.
8. No SST-based labels.
9. No current-based labels.
10. No turbidity-based labels.
11. No random labels.
12. No synthetic labels.
13. No interpolation.
14. No imputation.
15. No missing-to-zero conversion.
16. No threshold-based labels.
17. Conflicting evidence is NOT arbitrarily resolved.
18. Unverified targets remain unlabelled.
19. Every assigned label retains OBIS provenance.
20. No ML training occurs in Step 23.

MATCHING POLICY
---------------
OBIS records are searched locally around every Step 21 target.

Search window:
    +/- 0.20 degrees

Final scientific acceptance:
    Haversine distance <= 15.0 km

The rectangular API search window is ONLY a retrieval window.

A record outside 15 km is NOT accepted as target evidence.

LABEL POLICY
------------
For each Step 21 target:

    Presence evidence only
        -> label = 1

    Explicit absence evidence only
        -> label = 0

    No accepted evidence
        -> label = NaN
           label_status = UNVERIFIED

    Both presence and absence evidence
        -> label = NaN
           label_status = CONFLICT

No missing target is converted to class 0.

OUTPUT DIRECTORY
----------------
processed_data/step23_obis_sargassum/

OUTPUT FILES
------------
obis_sargassum_occurrences.csv
obis_sargassum_presence_records.csv
obis_sargassum_absence_records.csv
obis_sargassum_ambiguous_records.csv
obis_sargassum_conflicting_records.csv

step23_verified_sargassum_labels.csv
step23_label_provenance_audit.csv
step23_status.json

======================================================================
"""

from pathlib import Path
import json
import math
import re
import sys
import time

import pandas as pd
import requests


# ======================================================================
# CONFIGURATION
# ======================================================================

BASE_DIR = Path(__file__).resolve().parent

PROCESSED_DIR = BASE_DIR / "processed_data"

OUTPUT_DIR = (
    PROCESSED_DIR
    / "step23_obis_sargassum"
)


# ======================================================================
# STEP 21 INPUT
# ======================================================================

STEP21_PRIMARY = (
    PROCESSED_DIR
    / "step21_ml_ready_dataset.csv"
)

STEP21_CANDIDATES = [

    STEP21_PRIMARY,

    PROCESSED_DIR
    / "step21_verified_sargassum_targets.csv",

    PROCESSED_DIR
    / "step21_verified_sargassum_occurrences.csv",

    PROCESSED_DIR
    / "step21_verified_sargassum_labels.csv",

    PROCESSED_DIR
    / "step21_verified_targets.csv",
]


# ======================================================================
# OUTPUT FILES
# ======================================================================

OBIS_OCCURRENCE_FILE = (
    OUTPUT_DIR
    / "obis_sargassum_occurrences.csv"
)

PRESENCE_FILE = (
    OUTPUT_DIR
    / "obis_sargassum_presence_records.csv"
)

ABSENCE_FILE = (
    OUTPUT_DIR
    / "obis_sargassum_absence_records.csv"
)

AMBIGUOUS_FILE = (
    OUTPUT_DIR
    / "obis_sargassum_ambiguous_records.csv"
)

CONFLICT_FILE = (
    OUTPUT_DIR
    / "obis_sargassum_conflicting_records.csv"
)

LABEL_FILE = (
    OUTPUT_DIR
    / "step23_verified_sargassum_labels.csv"
)

AUDIT_FILE = (
    OUTPUT_DIR
    / "step23_label_provenance_audit.csv"
)

STATUS_FILE = (
    OUTPUT_DIR
    / "step23_status.json"
)


# ======================================================================
# OBIS CONFIGURATION
# ======================================================================

OBIS_API = (
    "https://api.obis.org/v3/occurrence"
)

SEARCH_TERMS = [
    "Sargassum",
]


# ======================================================================
# SCIENTIFIC MATCHING
# ======================================================================

MAX_MATCH_DISTANCE_KM = 15.0

SEARCH_WINDOW_DEGREES = 0.20


# ======================================================================
# API PAGINATION
# ======================================================================

PAGE_SIZE = 500

MAX_RECORDS_PER_TARGET_MODE = 5000

MAX_PAGES_PER_TARGET_MODE = (
    MAX_RECORDS_PER_TARGET_MODE
    // PAGE_SIZE
)


# ======================================================================
# REQUEST SETTINGS
# ======================================================================

REQUEST_TIMEOUT = 60

REQUEST_DELAY_SECONDS = 0.15

MAX_REQUEST_RETRIES = 3


# ======================================================================
# PRINTING
# ======================================================================

def print_line():
    print("=" * 70)


def print_section(title):
    print()
    print(title)
    print_line()


# ======================================================================
# GENERAL UTILITIES
# ======================================================================

def normalize_text(value):

    if value is None:
        return ""

    try:
        if pd.isna(value):
            return ""
    except Exception:
        pass

    text = str(value).strip().lower()

    if text in {
        "",
        "nan",
        "none",
        "null",
        "nat",
    }:
        return ""

    return text


def safe_float(value):

    try:

        if value is None:
            return None

        if isinstance(value, str):

            value = value.strip()

            if value == "":
                return None

        value = float(value)

        if not math.isfinite(value):
            return None

        return value

    except Exception:

        return None


def first_existing_column(df, candidates):

    for column in candidates:

        if column in df.columns:
            return column

    return None


def normalize_column_names(df):

    df = df.copy()

    df.columns = [
        str(column).strip()
        for column in df.columns
    ]

    return df


def clean_source_id(value):

    return normalize_text(value)


# ======================================================================
# STEP 21 LOADING
# ======================================================================

def load_step21():

    print_section(
        "1. DISCOVERING STEP 21 INPUT"
    )

    print(
        "Preferred Step 21 file:"
    )

    print(
        STEP21_PRIMARY
    )

    input_file = None

    # --------------------------------------------------------------
    # Prefer exact known Step 21 file.
    # --------------------------------------------------------------

    if STEP21_PRIMARY.exists():

        input_file = STEP21_PRIMARY

    else:

        for candidate in STEP21_CANDIDATES:

            if candidate.exists():

                input_file = candidate
                break

    if input_file is None:

        raise FileNotFoundError(
            "Step 21 verified target dataset not found."
        )

    print()
    print(
        "SELECTED STEP 21 INPUT:"
    )

    print(
        input_file
    )

    targets = pd.read_csv(
        input_file,
        low_memory=False,
    )

    targets = normalize_column_names(
        targets
    )

    print()
    print(
        f"Step 21 rows loaded: {len(targets)}"
    )

    print(
        f"Step 21 columns: {len(targets.columns)}"
    )

    # --------------------------------------------------------------
    # Latitude
    # --------------------------------------------------------------

    lat_col = first_existing_column(
        targets,
        [
            "target_latitude",
            "latitude",
            "decimalLatitude",
            "verbatimLatitude",
        ],
    )

    # --------------------------------------------------------------
    # Longitude
    # --------------------------------------------------------------

    lon_col = first_existing_column(
        targets,
        [
            "target_longitude",
            "longitude",
            "decimalLongitude",
            "verbatimLongitude",
        ],
    )

    if lat_col is None:

        raise RuntimeError(
            "Step 21 dataset does not contain a latitude column."
        )

    if lon_col is None:

        raise RuntimeError(
            "Step 21 dataset does not contain a longitude column."
        )

    print(
        f"Latitude column: {lat_col}"
    )

    print(
        f"Longitude column: {lon_col}"
    )

    # --------------------------------------------------------------
    # Standardized coordinates
    # --------------------------------------------------------------

    targets = targets.copy()

    targets[
        "target_latitude"
    ] = pd.to_numeric(
        targets[lat_col],
        errors="coerce",
    )

    targets[
        "target_longitude"
    ] = pd.to_numeric(
        targets[lon_col],
        errors="coerce",
    )

    # --------------------------------------------------------------
    # Target ID
    # --------------------------------------------------------------

    id_col = first_existing_column(
        targets,
        [
            "target_id",
            "id",
            "occurrenceID",
            "occurrence_id",
            "catalogNumber",
            "gbifID",
        ],
    )

    if id_col is not None:

        targets[
            "target_id"
        ] = (
            targets[id_col]
            .fillna("")
            .astype(str)
            .str.strip()
        )

    else:

        targets[
            "target_id"
        ] = [
            f"STEP21_TARGET_{i:06d}"
            for i in range(len(targets))
        ]

    # --------------------------------------------------------------
    # Repair empty target IDs
    # --------------------------------------------------------------

    empty_id_mask = (
        targets["target_id"]
        .apply(normalize_text)
        .eq("")
    )

    if empty_id_mask.any():

        for index in targets.index[
            empty_id_mask
        ]:

            targets.at[
                index,
                "target_id"
            ] = (
                f"STEP21_TARGET_{index:06d}"
            )

    # --------------------------------------------------------------
    # Scientific name
    # --------------------------------------------------------------

    name_col = first_existing_column(
        targets,
        [
            "target_scientific_name",
            "scientificName",
            "scientific_name",
            "species",
            "originalScientificName",
        ],
    )

    if name_col is not None:

        targets[
            "target_scientific_name"
        ] = (
            targets[name_col]
            .fillna("")
            .astype(str)
            .str.strip()
        )

    else:

        targets[
            "target_scientific_name"
        ] = "Sargassum"

    # --------------------------------------------------------------
    # Coordinate validation
    # --------------------------------------------------------------

    valid_coordinates = (

        targets["target_latitude"].notna()

        &

        targets["target_longitude"].notna()

        &

        targets["target_latitude"].between(
            -90,
            90,
        )

        &

        targets["target_longitude"].between(
            -180,
            180,
        )
    )

    invalid_count = int(
        (~valid_coordinates).sum()
    )

    if invalid_count > 0:

        print()
        print(
            "WARNING:"
        )

        print(
            f"Invalid target coordinates removed: "
            f"{invalid_count}"
        )

    targets = targets[
        valid_coordinates
    ].copy()

    targets.reset_index(
        drop=True,
        inplace=True,
    )

    print()
    print(
        f"Valid Step 21 targets: {len(targets)}"
    )

    if targets.empty:

        raise RuntimeError(
            "Step 21 contains no valid geographic targets."
        )

    return targets


# ======================================================================
# LOCAL SEARCH GEOMETRY
# ======================================================================

def build_local_geometry(
    latitude,
    longitude,
):

    min_lat = max(
        -90.0,
        latitude - SEARCH_WINDOW_DEGREES,
    )

    max_lat = min(
        90.0,
        latitude + SEARCH_WINDOW_DEGREES,
    )

    min_lon = max(
        -180.0,
        longitude - SEARCH_WINDOW_DEGREES,
    )

    max_lon = min(
        180.0,
        longitude + SEARCH_WINDOW_DEGREES,
    )

    return {
        "minLatitude": min_lat,
        "maxLatitude": max_lat,
        "minLongitude": min_lon,
        "maxLongitude": max_lon,
    }


def geometry_to_polygon(geometry):

    min_lat = geometry["minLatitude"]

    max_lat = geometry["maxLatitude"]

    min_lon = geometry["minLongitude"]

    max_lon = geometry["maxLongitude"]

    return (
        "POLYGON(("
        f"{min_lon} {min_lat},"
        f"{max_lon} {min_lat},"
        f"{max_lon} {max_lat},"
        f"{min_lon} {max_lat},"
        f"{min_lon} {min_lat}"
        "))"
    )


# ======================================================================
# OBIS REQUEST
# ======================================================================

def request_obis_page(params):

    last_error = None

    for attempt in range(
        1,
        MAX_REQUEST_RETRIES + 1,
    ):

        try:

            response = requests.get(
                OBIS_API,
                params=params,
                timeout=REQUEST_TIMEOUT,
                headers={
                    "User-Agent":
                        "SARGAWATCH-Step23/1.0"
                },
            )

            response.raise_for_status()

            return response.json()

        except Exception as exc:

            last_error = exc

            print(
                f"    OBIS request attempt "
                f"{attempt}/{MAX_REQUEST_RETRIES} "
                f"failed: {exc}"
            )

            if attempt < MAX_REQUEST_RETRIES:

                time.sleep(attempt)

    print(
        "    OBIS request failed after "
        f"{MAX_REQUEST_RETRIES} attempts."
    )

    print(
        f"    Last error: {last_error}"
    )

    return None


# ======================================================================
# OBIS LOCAL SEARCH
# ======================================================================

def search_obis_local(
    term,
    latitude,
    longitude,
    mode,
    target_number,
    total_targets,
):

    geometry = build_local_geometry(
        latitude,
        longitude,
    )

    polygon = geometry_to_polygon(
        geometry
    )

    print()
    print(
        f"Target {target_number}/{total_targets}"
    )

    print(
        f"  Coordinates: "
        f"{latitude:.6f}, "
        f"{longitude:.6f}"
    )

    print(
        f"  Search mode: {mode}"
    )

    print(
        f"  Search window: "
        f"{SEARCH_WINDOW_DEGREES:.2f} degrees"
    )

    records = []

    offset = 0

    page_number = 0

    while True:

        page_number += 1

        if (
            page_number
            >
            MAX_PAGES_PER_TARGET_MODE
        ):

            print(
                "  SAFETY STOP: maximum pages "
                "per target/mode reached."
            )

            break

        params = {

            "scientificname":
                term,

            "geometry":
                polygon,

            "size":
                PAGE_SIZE,

            "from":
                offset,
        }

        # ----------------------------------------------------------
        # Explicit absence query.
        # ----------------------------------------------------------

        if mode == "absence":

            params["absence"] = "true"

        data = request_obis_page(
            params
        )

        if data is None:
            break

        page = []

        if isinstance(data, dict):

            page = data.get(
                "results",
                [],
            )

        if not isinstance(page, list):

            page = []

        if not page:
            break

        # ----------------------------------------------------------
        # Preserve query mode for provenance.
        # ----------------------------------------------------------

        for record in page:

            if isinstance(record, dict):

                item = dict(record)

                item["_step23_query_mode"] = mode

                item["_step23_search_term"] = term

                item["_step23_target_number"] = (
                    target_number
                )

                records.append(item)

        print(
            f"  Offset {offset:,}: "
            f"{len(page)} records"
        )

        if (
            len(records)
            >=
            MAX_RECORDS_PER_TARGET_MODE
        ):

            print(
                "  SAFETY STOP: local query reached "
                f"{MAX_RECORDS_PER_TARGET_MODE:,} records."
            )

            records = records[
                :MAX_RECORDS_PER_TARGET_MODE
            ]

            break

        if len(page) < PAGE_SIZE:
            break

        offset += PAGE_SIZE

        time.sleep(
            REQUEST_DELAY_SECONDS
        )

    print(
        f"  Local {mode} records retrieved: "
        f"{len(records)}"
    )

    return records


# ======================================================================
# RECORD COORDINATES
# ======================================================================

def get_record_coordinate(
    record,
    latitude=True,
):

    if latitude:

        candidates = [
            "decimalLatitude",
            "latitude",
            "verbatimLatitude",
        ]

    else:

        candidates = [
            "decimalLongitude",
            "longitude",
            "verbatimLongitude",
        ]

    for field in candidates:

        if field in record:

            value = safe_float(
                record.get(field)
            )

            if value is not None:

                return value

    return None


# ======================================================================
# SOURCE ID
# ======================================================================

def get_source_id(record):

    candidates = [

        "id",

        "occurrenceID",

        "occurrence_id",

        "uuid",

        "catalogNumber",

        "catalog_number",
    ]

    for field in candidates:

        value = record.get(field)

        if value is not None:

            text = str(value).strip()

            if text:

                return text

    return ""


# ======================================================================
# SCIENTIFIC NAME
# ======================================================================

def get_scientific_name(record):

    candidates = [

        "scientificName",

        "originalScientificName",

        "verbatimIdentification",

        "species",
    ]

    for field in candidates:

        value = record.get(field)

        text = normalize_text(value)

        if text:

            return str(value).strip()

    return "Sargassum"


# ======================================================================
# BASIS OF RECORD
# ======================================================================

def get_basis_of_record(record):

    value = (

        record.get("basisOfRecord")

        or

        record.get("basis_of_record")

        or

        ""
    )

    return str(value).strip()


# ======================================================================
# OCCURRENCE STATUS
# ======================================================================

def get_occurrence_status(record):

    candidates = [

        "occurrenceStatus",

        "occurrence_status",

        "status",
    ]

    values = []

    for field in candidates:

        if field in record:

            value = record.get(field)

            text = normalize_text(value)

            if text:

                values.append(
                    str(value).strip()
                )

    return " | ".join(values)


# ======================================================================
# EXPLICIT ABSENCE
# ======================================================================

def contains_explicit_absence(record):

    fields = [

        "occurrenceStatus",

        "occurrence_status",

        "status",

        "absence",

        "obis_absence_raw",

        "_absence_text",

        "_status_text",
    ]

    values = []

    for field in fields:

        if field in record:

            value = normalize_text(
                record.get(field)
            )

            if value:

                values.append(value)

    combined = " ".join(values)

    explicit_patterns = [

        r"\babsent\b",

        r"\babsence\b",

        r"\bnot\s+present\b",

        r"\bnot\s+observed\b",

        r"\bnot\s+detected\b",

        r"\bnot\s+found\b",
    ]

    for pattern in explicit_patterns:

        if re.search(
            pattern,
            combined,
        ):

            return True

    return False


# ======================================================================
# EXPLICIT PRESENCE
# ======================================================================

def contains_explicit_presence(record):

    if contains_explicit_absence(record):

        return False

    # --------------------------------------------------------------
    # Explicit status fields.
    # --------------------------------------------------------------

    status_candidates = [

        record.get(
            "occurrenceStatus"
        ),

        record.get(
            "occurrence_status"
        ),

        record.get(
            "status"
        ),
    ]

    for value in status_candidates:

        text = normalize_text(value)

        if text in {
            "present",
            "presence",
            "true",
            "1",
        }:

            return True

    # --------------------------------------------------------------
    # A real occurrence returned from a Sargassum occurrence query
    # constitutes presence evidence unless explicit absence exists.
    #
    # IMPORTANT:
    # This is NOT treating "no record" as absence.
    #
    # There is an actual occurrence record here.
    # --------------------------------------------------------------

    source_id = get_source_id(record)

    scientific_name = normalize_text(
        get_scientific_name(record)
    )

    if source_id or scientific_name:

        return True

    return False


# ======================================================================
# NORMALIZE OBIS RECORDS
# ======================================================================

def normalize_obis_records(raw_records):

    normalized = []

    for record in raw_records:

        if not isinstance(record, dict):
            continue

        latitude = get_record_coordinate(
            record,
            latitude=True,
        )

        longitude = get_record_coordinate(
            record,
            latitude=False,
        )

        if latitude is None:
            continue

        if longitude is None:
            continue

        if not (
            -90
            <= latitude
            <= 90
        ):
            continue

        if not (
            -180
            <= longitude
            <= 180
        ):
            continue

        item = dict(record)

        item["latitude"] = latitude

        item["longitude"] = longitude

        item["obis_source_id"] = (
            get_source_id(record)
        )

        item["evidence_scientific_name"] = (
            get_scientific_name(record)
        )

        item["basis_of_record"] = (
            get_basis_of_record(record)
        )

        item["occurrence_status_raw"] = (
            get_occurrence_status(record)
        )

        explicit_absence = (
            contains_explicit_absence(record)
        )

        explicit_presence = (
            contains_explicit_presence(record)
        )

        if explicit_absence:

            explicit_presence = False

        item["explicit_absence"] = bool(
            explicit_absence
        )

        item["explicit_presence"] = bool(
            explicit_presence
        )

        if (
            explicit_presence
            and
            not explicit_absence
        ):

            evidence_class = "presence"

        elif (
            explicit_absence
            and
            not explicit_presence
        ):

            evidence_class = "absence"

        else:

            evidence_class = "ambiguous"

        item["evidence_class"] = (
            evidence_class
        )

        item["evidence_status"] = (
            evidence_class
        )

        normalized.append(item)

    if not normalized:

        return pd.DataFrame(
            columns=[
                "latitude",
                "longitude",
                "obis_source_id",
                "evidence_scientific_name",
                "basis_of_record",
                "occurrence_status_raw",
                "explicit_absence",
                "explicit_presence",
                "evidence_class",
                "evidence_status",
            ]
        )

    return pd.DataFrame(normalized)


# ======================================================================
# HAVERSINE DISTANCE
# ======================================================================

def haversine_km(
    lat1,
    lon1,
    lat2,
    lon2,
):

    radius = 6371.0088

    lat1_rad = math.radians(lat1)

    lon1_rad = math.radians(lon1)

    lat2_rad = math.radians(lat2)

    lon2_rad = math.radians(lon2)

    dlat = (
        lat2_rad
        -
        lat1_rad
    )

    dlon = (
        lon2_rad
        -
        lon1_rad
    )

    a = (

        math.sin(
            dlat / 2
        ) ** 2

        +

        math.cos(lat1_rad)

        *

        math.cos(lat2_rad)

        *

        math.sin(
            dlon / 2
        ) ** 2
    )

    a = min(
        1.0,
        max(
            0.0,
            a,
        ),
    )

    c = (
        2
        *
        math.atan2(
            math.sqrt(a),
            math.sqrt(
                1.0 - a
            ),
        )
    )

    return radius * c


# ======================================================================
# DEDUPLICATION
# ======================================================================

def deduplicate_obis(records):

    if records.empty:

        return records.copy()

    records = records.copy()

    records[
        "_clean_source_id"
    ] = (
        records[
            "obis_source_id"
        ]
        .fillna("")
        .astype(str)
        .str.strip()
    )

    has_source = (
        records[
            "_clean_source_id"
        ]
        != ""
    )

    with_source = (
        records[
            has_source
        ]
        .drop_duplicates(
            subset=[
                "_clean_source_id"
            ],
            keep="first",
        )
        .copy()
    )

    without_source = (
        records[
            ~has_source
        ]
        .drop_duplicates(
            subset=[
                "latitude",
                "longitude",
                "evidence_class",
                "evidence_scientific_name",
                "occurrence_status_raw",
            ],
            keep="first",
        )
        .copy()
    )

    result = pd.concat(
        [
            with_source,
            without_source,
        ],
        ignore_index=True,
    )

    if "_clean_source_id" in result.columns:

        result.drop(
            columns=[
                "_clean_source_id"
            ],
            inplace=True,
        )

    return result


# ======================================================================
# SPLIT EVIDENCE
# ======================================================================

def split_evidence(records):

    if records.empty:

        empty = records.copy()

        return (
            empty.copy(),
            empty.copy(),
            empty.copy(),
            empty.copy(),
        )

    presence = records[
        records[
            "evidence_class"
        ]
        == "presence"
    ].copy()

    absence = records[
        records[
            "evidence_class"
        ]
        == "absence"
    ].copy()

    ambiguous = records[
        records[
            "evidence_class"
        ]
        == "ambiguous"
    ].copy()

    # --------------------------------------------------------------
    # Detect identical source IDs carrying both evidence classes.
    # --------------------------------------------------------------

    presence_ids = set(
        presence[
            "obis_source_id"
        ]
        .apply(clean_source_id)
    )

    absence_ids = set(
        absence[
            "obis_source_id"
        ]
        .apply(clean_source_id)
    )

    presence_ids.discard("")

    absence_ids.discard("")

    conflict_ids = (
        presence_ids
        &
        absence_ids
    )

    if conflict_ids:

        conflict_mask = (
            records[
                "obis_source_id"
            ]
            .apply(clean_source_id)
            .isin(conflict_ids)
        )

        conflict = records[
            conflict_mask
        ].copy()

        presence = presence[
            ~presence[
                "obis_source_id"
            ]
            .apply(clean_source_id)
            .isin(conflict_ids)
        ].copy()

        absence = absence[
            ~absence[
                "obis_source_id"
            ]
            .apply(clean_source_id)
            .isin(conflict_ids)
        ].copy()

    else:

        conflict = records.iloc[
            0:0
        ].copy()

    return (
        presence,
        absence,
        ambiguous,
        conflict,
    )


# ======================================================================
# SAVE EVIDENCE
# ======================================================================

def save_obis_evidence(
    normalized,
    presence,
    absence,
    ambiguous,
    conflict,
):

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    normalized.to_csv(
        OBIS_OCCURRENCE_FILE,
        index=False,
    )

    presence.to_csv(
        PRESENCE_FILE,
        index=False,
    )

    absence.to_csv(
        ABSENCE_FILE,
        index=False,
    )

    ambiguous.to_csv(
        AMBIGUOUS_FILE,
        index=False,
    )

    conflict.to_csv(
        CONFLICT_FILE,
        index=False,
    )

    print()
    print(
        "OBIS evidence files saved."
    )


# ======================================================================
# EVIDENCE WITHIN 15 KM
# ======================================================================

def evidence_within_distance(
    target_lat,
    target_lon,
    evidence_df,
):

    if evidence_df.empty:

        return []

    matches = []

    for index, row in evidence_df.iterrows():

        latitude = safe_float(
            row.get("latitude")
        )

        longitude = safe_float(
            row.get("longitude")
        )

        if latitude is None:
            continue

        if longitude is None:
            continue

        distance = haversine_km(
            target_lat,
            target_lon,
            latitude,
            longitude,
        )

        if (
            distance
            <=
            MAX_MATCH_DISTANCE_KM
        ):

            matches.append(
                (
                    index,
                    distance,
                )
            )

    matches.sort(
        key=lambda item: item[1]
    )

    return matches


# ======================================================================
# FORMAT MATCH PROVENANCE
# ======================================================================

def format_match_ids(
    evidence_df,
    matches,
):

    ids = []

    for index, distance in matches:

        source_id = (
            evidence_df
            .loc[index, "obis_source_id"]
        )

        source_id = str(
            source_id
        ).strip()

        if source_id:

            ids.append(source_id)

    # Remove duplicate IDs while preserving order.

    unique_ids = []

    seen = set()

    for source_id in ids:

        if source_id not in seen:

            seen.add(source_id)

            unique_ids.append(
                source_id
            )

    return unique_ids


def format_distances(
    matches,
):

    values = []

    for index, distance in matches:

        values.append(
            f"{distance:.3f}"
        )

    return values


# ======================================================================
# TARGET MATCHING
# ======================================================================

def match_targets(
    targets,
    presence,
    absence,
):

    print_section(
        "7. MATCHING REAL OBIS EVIDENCE TO STEP 21 TARGETS"
    )

    labels = targets.copy()

    # --------------------------------------------------------------
    # Initialize label/provenance fields.
    #
    # IMPORTANT:
    # label starts as NaN.
    #
    # Therefore an unverified target is NOT class 0.
    # --------------------------------------------------------------

    labels["label"] = float("nan")

    labels["label_status"] = (
        "UNVERIFIED"
    )

    labels["label_source"] = (
        "NONE"
    )

    labels["label_reason"] = (
        "No accepted OBIS evidence within 15 km."
    )

    labels["obis_presence_match_count"] = 0

    labels["obis_absence_match_count"] = 0

    labels["obis_presence_source_ids"] = ""

    labels["obis_absence_source_ids"] = ""

    labels["obis_presence_distances_km"] = ""

    labels["obis_absence_distances_km"] = ""

    labels["nearest_presence_distance_km"] = float(
        "nan"
    )

    labels["nearest_absence_distance_km"] = float(
        "nan"
    )

    labels["verified_by_obis"] = False

    labels["step23_environmental_features_used"] = False

    labels["step23_synthetic_label"] = False

    labels["step23_interpolated_label"] = False

    labels["step23_imputed_label"] = False

    labels["step23_random_label"] = False

    labels["step23_threshold_label"] = False

    labels["step23_conflict_unresolved"] = False

    # --------------------------------------------------------------
    # Match every target independently.
    # --------------------------------------------------------------

    for target_index, target in labels.iterrows():

        target_id = str(
            target["target_id"]
        )

        target_lat = safe_float(
            target["target_latitude"]
        )

        target_lon = safe_float(
            target["target_longitude"]
        )

        print()
        print(
            f"Target {target_index + 1}/{len(labels)}"
        )

        print(
            f"  Target ID: {target_id}"
        )

        print(
            f"  Coordinates: "
            f"{target_lat:.6f}, "
            f"{target_lon:.6f}"
        )

        # ----------------------------------------------------------
        # Presence matches.
        # ----------------------------------------------------------

        presence_matches = (
            evidence_within_distance(
                target_lat,
                target_lon,
                presence,
            )
        )

        # ----------------------------------------------------------
        # Absence matches.
        # ----------------------------------------------------------

        absence_matches = (
            evidence_within_distance(
                target_lat,
                target_lon,
                absence,
            )
        )

        presence_ids = format_match_ids(
            presence,
            presence_matches,
        )

        absence_ids = format_match_ids(
            absence,
            absence_matches,
        )

        presence_distances = format_distances(
            presence_matches,
        )

        absence_distances = format_distances(
            absence_matches,
        )

        labels.at[
            target_index,
            "obis_presence_match_count"
        ] = len(presence_matches)

        labels.at[
            target_index,
            "obis_absence_match_count"
        ] = len(absence_matches)

        labels.at[
            target_index,
            "obis_presence_source_ids"
        ] = ";".join(
            presence_ids
        )

        labels.at[
            target_index,
            "obis_absence_source_ids"
        ] = ";".join(
            absence_ids
        )

        labels.at[
            target_index,
            "obis_presence_distances_km"
        ] = ";".join(
            presence_distances
        )

        labels.at[
            target_index,
            "obis_absence_distances_km"
        ] = ";".join(
            absence_distances
        )

        if presence_matches:

            labels.at[
                target_index,
                "nearest_presence_distance_km"
            ] = presence_matches[0][1]

        if absence_matches:

            labels.at[
                target_index,
                "nearest_absence_distance_km"
            ] = absence_matches[0][1]

        # ----------------------------------------------------------
        # CONFLICT
        # ----------------------------------------------------------

        if (
            presence_matches
            and
            absence_matches
        ):

            labels.at[
                target_index,
                "label"
            ] = float("nan")

            labels.at[
                target_index,
                "label_status"
            ] = "CONFLICT"

            labels.at[
                target_index,
                "label_source"
            ] = "OBIS"

            labels.at[
                target_index,
                "label_reason"
            ] = (
                "Both real OBIS presence and explicit "
                "absence evidence occur within 15 km; "
                "conflict intentionally left unlabelled."
            )

            labels.at[
                target_index,
                "verified_by_obis"
            ] = False

            labels.at[
                target_index,
                "step23_conflict_unresolved"
            ] = True

            print(
                "  RESULT: CONFLICT"
            )

            print(
                "  Presence matches: "
                f"{len(presence_matches)}"
            )

            print(
                "  Absence matches: "
                f"{len(absence_matches)}"
            )

            print(
                "  Label: UNLABELLED"
            )

            continue

        # ----------------------------------------------------------
        # PRESENCE ONLY
        # ----------------------------------------------------------

        if presence_matches:

            labels.at[
                target_index,
                "label"
            ] = 1

            labels.at[
                target_index,
                "label_status"
            ] = "VERIFIED_PRESENCE"

            labels.at[
                target_index,
                "label_source"
            ] = "OBIS"

            labels.at[
                target_index,
                "label_reason"
            ] = (
                "Real OBIS Sargassum occurrence evidence "
                "within 15 km."
            )

            labels.at[
                target_index,
                "verified_by_obis"
            ] = True

            print(
                "  RESULT: VERIFIED PRESENCE"
            )

            print(
                "  Matches: "
                f"{len(presence_matches)}"
            )

            print(
                "  Nearest distance: "
                f"{presence_matches[0][1]:.3f} km"
            )

            print(
                "  Label: 1"
            )

            continue

        # ----------------------------------------------------------
        # ABSENCE ONLY
        # ----------------------------------------------------------

        if absence_matches:

            labels.at[
                target_index,
                "label"
            ] = 0

            labels.at[
                target_index,
                "label_status"
            ] = "VERIFIED_ABSENCE"

            labels.at[
                target_index,
                "label_source"
            ] = "OBIS"

            labels.at[
                target_index,
                "label_reason"
            ] = (
                "Explicit real OBIS absence evidence "
                "within 15 km."
            )

            labels.at[
                target_index,
                "verified_by_obis"
            ] = True

            print(
                "  RESULT: VERIFIED ABSENCE"
            )

            print(
                "  Matches: "
                f"{len(absence_matches)}"
            )

            print(
                "  Nearest distance: "
                f"{absence_matches[0][1]:.3f} km"
            )

            print(
                "  Label: 0"
            )

            continue

        # ----------------------------------------------------------
        # NO ACCEPTED EVIDENCE
        # ----------------------------------------------------------

        labels.at[
            target_index,
            "label"
        ] = float("nan")

        labels.at[
            target_index,
            "label_status"
        ] = "UNVERIFIED"

        labels.at[
            target_index,
            "label_source"
        ] = "NONE"

        labels.at[
            target_index,
            "label_reason"
        ] = (
            "No accepted real OBIS evidence within 15 km. "
            "No-record is not interpreted as absence."
        )

        labels.at[
            target_index,
            "verified_by_obis"
        ] = False

        print(
            "  RESULT: UNVERIFIED"
        )

        print(
            "  No accepted OBIS evidence within 15 km."
        )

        print(
            "  Label: UNLABELLED"
        )

    return labels


# ======================================================================
# DISTRIBUTION
# ======================================================================

def calculate_distribution(labels):

    if labels.empty:

        return (
            0,
            0,
            0,
            0,
        )

    label_series = pd.to_numeric(
        labels["label"],
        errors="coerce",
    )

    positives = int(
        (label_series == 1).sum()
    )

    negatives = int(
        (label_series == 0).sum()
    )

    conflicts = int(
        labels[
            "label_status"
        ]
        .eq("CONFLICT")
        .sum()
    )

    unverified = int(
        labels[
            "label_status"
        ]
        .eq("UNVERIFIED")
        .sum()
    )

    return (
        positives,
        negatives,
        unverified,
        conflicts,
    )


def print_distribution(labels):

    print_section(
        "9. VERIFIED LABEL DISTRIBUTION"
    )

    (
        positives,
        negatives,
        unverified,
        conflicts,
    ) = calculate_distribution(
        labels
    )

    print(
        f"Verified presence labels (1): "
        f"{positives}"
    )

    print(
        f"Verified absence labels (0): "
        f"{negatives}"
    )

    print(
        f"Unverified targets: "
        f"{unverified}"
    )

    print(
        f"Conflicting targets: "
        f"{conflicts}"
    )

    print()
    print(
        f"Total targets: "
        f"{len(labels)}"
    )

    return (
        positives,
        negatives,
        unverified,
        conflicts,
    )


# ======================================================================
# LABEL VALIDATION
# ======================================================================

def validate_labels(labels):

    print_section(
        "8. VALIDATING LABEL DATASET"
    )

    required_columns = [

        "target_id",

        "target_latitude",

        "target_longitude",

        "label",

        "label_status",

        "label_source",

        "verified_by_obis",
    ]

    missing_columns = [

        column
        for column in required_columns
        if column not in labels.columns
    ]

    if missing_columns:

        print(
            "FAIL: missing required columns:"
        )

        for column in missing_columns:
            print(
                f"  {column}"
            )

        return False

    # --------------------------------------------------------------
    # Coordinates.
    # --------------------------------------------------------------

    invalid_coordinates = (

        labels["target_latitude"].isna()

        |

        labels["target_longitude"].isna()

        |

        ~labels["target_latitude"].between(
            -90,
            90,
        )

        |

        ~labels["target_longitude"].between(
            -180,
            180,
        )
    )

    if invalid_coordinates.any():

        print(
            "FAIL: invalid target coordinates remain."
        )

        return False

    # --------------------------------------------------------------
    # Labels must only be 0, 1, or NaN.
    # --------------------------------------------------------------

    numeric_labels = pd.to_numeric(
        labels["label"],
        errors="coerce",
    )

    invalid_label_values = (
        labels["label"].notna()
        &
        ~numeric_labels.isin(
            [0, 1]
        )
    )

    if invalid_label_values.any():

        print(
            "FAIL: invalid label values detected."
        )

        print(
            labels.loc[
                invalid_label_values,
                [
                    "target_id",
                    "label",
                ],
            ]
        )

        return False

    # --------------------------------------------------------------
    # Presence must be label 1.
    # --------------------------------------------------------------

    presence_status = labels[
        "label_status"
    ].eq(
        "VERIFIED_PRESENCE"
    )

    if not (
        numeric_labels[presence_status]
        .eq(1)
        .all()
    ):

        print(
            "FAIL: presence status is not label 1."
        )

        return False

    # --------------------------------------------------------------
    # Absence must be label 0.
    # --------------------------------------------------------------

    absence_status = labels[
        "label_status"
    ].eq(
        "VERIFIED_ABSENCE"
    )

    if not (
        numeric_labels[absence_status]
        .eq(0)
        .all()
    ):

        print(
            "FAIL: absence status is not label 0."
        )

        return False

    # --------------------------------------------------------------
    # Unverified must remain NaN.
    # --------------------------------------------------------------

    unverified_status = labels[
        "label_status"
    ].eq(
        "UNVERIFIED"
    )

    if numeric_labels[
        unverified_status
    ].notna().any():

        print(
            "FAIL: unverified target was assigned a label."
        )

        return False

    # --------------------------------------------------------------
    # Conflict must remain NaN.
    # --------------------------------------------------------------

    conflict_status = labels[
        "label_status"
    ].eq(
        "CONFLICT"
    )

    if numeric_labels[
        conflict_status
    ].notna().any():

        print(
            "FAIL: conflicting target was assigned a label."
        )

        return False

    # --------------------------------------------------------------
    # Only OBIS can be source of verified labels.
    # --------------------------------------------------------------

    verified_mask = (
        numeric_labels.notna()
    )

    invalid_sources = labels[
        verified_mask
    ][
        "label_source"
    ].apply(
        normalize_text
    ).ne(
        "obis"
    )

    if invalid_sources.any():

        print(
            "FAIL: verified labels have non-OBIS provenance."
        )

        return False

    # --------------------------------------------------------------
    # Verified-by-OBIS flag.
    # --------------------------------------------------------------

    if not (
        labels.loc[
            verified_mask,
            "verified_by_obis"
        ].astype(bool).all()
    ):

        print(
            "FAIL: verified labels are not marked "
            "verified_by_obis."
        )

        return False

    # --------------------------------------------------------------
    # Safety flags.
    # --------------------------------------------------------------

    safety_columns = [

        "step23_environmental_features_used",

        "step23_synthetic_label",

        "step23_interpolated_label",

        "step23_imputed_label",

        "step23_random_label",

        "step23_threshold_label",
    ]

    for column in safety_columns:

        if column in labels.columns:

            if labels[column].astype(bool).any():

                print(
                    f"FAIL: safety violation in {column}"
                )

                return False

    print(
        "PASS: label structure is valid."
    )

    return True


# ======================================================================
# SOURCE VALIDATION
# ======================================================================

def source_validation(labels):

    print_section(
        "10. VALIDATING LABEL PROVENANCE"
    )

    verified = labels[
        pd.to_numeric(
            labels["label"],
            errors="coerce",
        ).notna()
    ].copy()

    if verified.empty:

        print(
            "No verified labels currently exist."
        )

        print(
            "This is valid; all targets may remain unverified."
        )

        return True

    invalid = verified[
        verified[
            "label_source"
        ]
        .apply(normalize_text)
        .ne("obis")
    ]

    if not invalid.empty:

        print(
            "FAIL: verified labels without OBIS provenance."
        )

        return False

    invalid_status = verified[
        ~verified[
            "label_status"
        ].isin(
            [
                "VERIFIED_PRESENCE",
                "VERIFIED_ABSENCE",
            ]
        )
    ]

    if not invalid_status.empty:

        print(
            "FAIL: verified labels have invalid status."
        )

        return False

    print(
        f"PASS: {len(verified)} verified labels "
        "have OBIS provenance."
    )

    return True


# ======================================================================
# LABEL LOGIC
# ======================================================================

def validate_label_logic(labels):

    print_section(
        "11. VALIDATING SCIENTIFIC LABEL LOGIC"
    )

    numeric_labels = pd.to_numeric(
        labels["label"],
        errors="coerce",
    )

    # --------------------------------------------------------------
    # Label 1 requires presence evidence.
    # --------------------------------------------------------------

    label_one = numeric_labels.eq(1)

    if (
        labels.loc[
            label_one,
            "obis_presence_match_count"
        ]
        <= 0
    ).any():

        print(
            "FAIL: label 1 without accepted presence evidence."
        )

        return False

    # --------------------------------------------------------------
    # Label 0 requires absence evidence.
    # --------------------------------------------------------------

    label_zero = numeric_labels.eq(0)

    if (
        labels.loc[
            label_zero,
            "obis_absence_match_count"
        ]
        <= 0
    ).any():

        print(
            "FAIL: label 0 without accepted absence evidence."
        )

        return False

    # --------------------------------------------------------------
    # Label 1 cannot have absence evidence.
    # --------------------------------------------------------------

    if (
        labels.loc[
            label_one,
            "obis_absence_match_count"
        ]
        > 0
    ).any():

        print(
            "FAIL: label 1 has absence evidence."
        )

        return False

    # --------------------------------------------------------------
    # Label 0 cannot have presence evidence.
    # --------------------------------------------------------------

    if (
        labels.loc[
            label_zero,
            "obis_presence_match_count"
        ]
        > 0
    ).any():

        print(
            "FAIL: label 0 has presence evidence."
        )

        return False

    # --------------------------------------------------------------
    # Conflicts must remain unlabelled.
    # --------------------------------------------------------------

    conflicts = labels[
        labels["label_status"]
        .eq("CONFLICT")
    ]

    if not conflicts.empty:

        if pd.to_numeric(
            conflicts["label"],
            errors="coerce",
        ).notna().any():

            print(
                "FAIL: conflict received a label."
            )

            return False

    print(
        "PASS: scientific label logic validated."
    )

    return True


# ======================================================================
# ARTIFICIAL LABEL SAFETY
# ======================================================================

def artificial_label_safety():

    print_section(
        "12. ARTIFICIAL LABEL SAFETY CHECK"
    )

    print(
        "Artificial labels created: NO"
    )

    print(
        "Threshold labels created: NO"
    )

    print(
        "Random labels created: NO"
    )

    print(
        "Synthetic labels created: NO"
    )

    print(
        "Interpolation used: NO"
    )

    print(
        "Imputation used: NO"
    )

    print(
        "No-record interpreted as absence: NO"
    )

    print(
        "Environmental features used for labels: NO"
    )

    print(
        "PASS: artificial-label safety rules active."
    )


# ======================================================================
# ML READINESS
# ======================================================================

def check_ml_readiness(
    positives,
    negatives,
):

    print_section(
        "13. ML LABEL READINESS"
    )

    print(
        f"Verified positive labels: {positives}"
    )

    print(
        f"Verified negative labels: {negatives}"
    )

    if (
        positives > 0
        and
        negatives > 0
    ):

        print()
        print(
            "PASS: both classes have verified real labels."
        )

        print(
            "Step 23 label dataset is ML-label-ready."
        )

        return True

    print()

    if positives > 0 and negatives == 0:

        print(
            "ML BLOCKED:"
        )

        print(
            "Verified positive labels exist, but "
            "no verified negative labels are available."
        )

    elif positives == 0 and negatives > 0:

        print(
            "ML BLOCKED:"
        )

        print(
            "Verified negative labels exist, but "
            "no verified positive labels are available."
        )

    else:

        print(
            "ML BLOCKED:"
        )

        print(
            "Both verified classes are unavailable."
        )

    print()
    print(
        "IMPORTANT:"
    )

    print(
        "No artificial negative labels will be created."
    )

    print(
        "No-record will NOT be converted into class 0."
    )

    return False


# ======================================================================
# PROVENANCE AUDIT
# ======================================================================

def save_provenance_audit(labels):

    print_section(
        "14. SAVING STEP 23 PROVENANCE AUDIT"
    )

    audit_columns = [

        "target_id",

        "target_latitude",

        "target_longitude",

        "label",

        "label_status",

        "label_source",

        "label_reason",

        "verified_by_obis",

        "obis_presence_match_count",

        "obis_absence_match_count",

        "obis_presence_source_ids",

        "obis_absence_source_ids",

        "obis_presence_distances_km",

        "obis_absence_distances_km",

        "nearest_presence_distance_km",

        "nearest_absence_distance_km",

        "step23_environmental_features_used",

        "step23_synthetic_label",

        "step23_interpolated_label",

        "step23_imputed_label",

        "step23_random_label",

        "step23_threshold_label",

        "step23_conflict_unresolved",
    ]

    available_columns = [

        column
        for column in audit_columns
        if column in labels.columns
    ]

    audit = labels[
        available_columns
    ].copy()

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    audit.to_csv(
        AUDIT_FILE,
        index=False,
    )

    print(
        f"Saved: {AUDIT_FILE}"
    )

    print(
        f"Audit rows: {len(audit)}"
    )

    return audit


# ======================================================================
# SAVE FINAL LABEL FILE
# ======================================================================

def save_labels(labels):

    print_section(
        "15. SAVING FINAL STEP 23 LABEL FILE"
    )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    # --------------------------------------------------------------
    # IMPORTANT:
    # Save ALL Step 21 targets.
    #
    # Unverified rows are retained with NaN label.
    #
    # This prevents loss of target provenance and avoids creating
    # false negatives.
    # --------------------------------------------------------------

    labels.to_csv(
        LABEL_FILE,
        index=False,
    )

    if not LABEL_FILE.exists():

        raise RuntimeError(
            "Step 23 label file was not created."
        )

    print(
        "SUCCESS:"
    )

    print(
        LABEL_FILE
    )

    print(
        f"File size: "
        f"{LABEL_FILE.stat().st_size:,} bytes"
    )

    print(
        f"Rows saved: "
        f"{len(labels)}"
    )

    return labels


# ======================================================================
# SAVE STATUS
# ======================================================================

def save_status(
    targets,
    raw_records,
    normalized_records,
    presence_records,
    absence_records,
    ambiguous_records,
    conflict_records,
    labels,
    targets_searched,
    presence_queries,
    absence_queries,
    ml_ready,
):

    print_section(
        "16. SAVING STEP 23 STATUS"
    )

    (
        positives,
        negatives,
        unverified,
        conflicts,
    ) = calculate_distribution(
        labels
    )

    status = {

        "step": 23,

        "step_name":
            "verified_sargassum_labels",

        "source":
            "OBIS",

        "target_input":
            str(STEP21_PRIMARY),

        "target_rows":
            int(len(targets)),

        "targets_searched":
            int(targets_searched),

        "presence_queries_completed":
            int(presence_queries),

        "absence_queries_completed":
            int(absence_queries),

        "raw_obis_records":
            int(raw_records),

        "normalized_obis_records":
            int(normalized_records),

        "explicit_obis_presence_records":
            int(presence_records),

        "explicit_obis_absence_records":
            int(absence_records),

        "ambiguous_obis_records":
            int(ambiguous_records),

        "conflicting_obis_records":
            int(conflict_records),

        "verified_sargassum_presence":
            int(positives),

        "verified_sargassum_absence":
            int(negatives),

        "unverified_targets":
            int(unverified),

        "conflicting_targets":
            int(conflicts),

        "maximum_match_distance_km":
            MAX_MATCH_DISTANCE_KM,

        "local_search_window_degrees":
            SEARCH_WINDOW_DEGREES,

        "artificial_labels_created":
            False,

        "threshold_labels_created":
            False,

        "random_labels_created":
            False,

        "synthetic_labels_created":
            False,

        "interpolation_used":
            False,

        "imputation_used":
            False,

        "no_record_interpreted_as_absence":
            False,

        "environmental_features_used_for_labels":
            False,

        "conflicting_evidence_arbitrarily_resolved":
            False,

        "labels_based_only_on_real_obis_evidence":
            True,

        "obis_presence_query":
            "scientificname=Sargassum + local target geometry",

        "obis_absence_query":
            "scientificname=Sargassum + local target geometry + absence=true",

        "obis_page_size":
            PAGE_SIZE,

        "max_records_per_target_mode":
            MAX_RECORDS_PER_TARGET_MODE,

        "both_positive_and_negative_labels_available":
            bool(
                positives > 0
                and
                negatives > 0
            ),

        "ml_label_ready":
            bool(ml_ready),

        "result":
            (
                "STEP23_READY_FOR_ML"
                if ml_ready
                else
                "STEP23_NO_VERIFIED_NEGATIVE_LABELS"
            ),
    }

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    with open(
        STATUS_FILE,
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            status,
            file,
            indent=2,
        )

    print(
        f"Saved: {STATUS_FILE}"
    )

    return status


# ======================================================================
# FINAL FILE CHECK
# ======================================================================

def final_file_check():

    print_section(
        "17. FINAL STEP 23 FILE CHECK"
    )

    files = [

        OBIS_OCCURRENCE_FILE,

        PRESENCE_FILE,

        ABSENCE_FILE,

        AMBIGUOUS_FILE,

        CONFLICT_FILE,

        LABEL_FILE,

        AUDIT_FILE,

        STATUS_FILE,
    ]

    all_ok = True

    for file in files:

        if file.exists():

            print(
                f"PASS: {file.name} "
                f"({file.stat().st_size:,} bytes)"
            )

        else:

            print(
                f"FAIL: {file.name}"
            )

            all_ok = False

    if not all_ok:

        raise RuntimeError(
            "One or more Step 23 output files were not created."
        )

    print()
    print(
        "PASS: all Step 23 output files exist."
    )


# ======================================================================
# MAIN
# ======================================================================

def main():

    print_line()

    print(
        "SARGAWATCH STEP 23"
    )

    print(
        "VERIFIED SARGASSUM LABEL DATASET"
    )

    print(
        "SOURCE: OBIS"
    )

    print_line()

    print()
    print(
        "SCIENTIFIC SAFETY MODE"
    )

    print(
        "  Real OBIS evidence only"
    )

    print(
        "  Existing Step 21 targets preserved"
    )

    print(
        "  Local target-level OBIS searches"
    )

    print(
        "  Maximum evidence distance: "
        f"{MAX_MATCH_DISTANCE_KM} km"
    )

    print(
        "  Explicit/real occurrence evidence -> label 1"
    )

    print(
        "  Explicit absence evidence -> label 0"
    )

    print(
        "  No record != absence"
    )

    print(
        "  No environmental thresholds"
    )

    print(
        "  No random labels"
    )

    print(
        "  No synthetic labels"
    )

    print(
        "  No interpolation"
    )

    print(
        "  No imputation"
    )

    print(
        "  Conflicts remain unlabelled"
    )

    print(
        "  No ML training"
    )

    print_line()

    # ==================================================================
    # STEP 1 - LOAD TARGETS
    # ==================================================================

    targets = load_step21()

    # ==================================================================
    # STEP 2 - LOCAL OBIS SEARCH
    # ==================================================================

    print_section(
        "2. QUERYING REAL OBIS EVIDENCE"
    )

    total_targets = len(targets)

    all_raw_records = []

    successful_presence_queries = 0

    successful_absence_queries = 0

    # --------------------------------------------------------------
    # Search every target individually.
    # --------------------------------------------------------------

    for target_number, (
        index,
        target
    ) in enumerate(
        targets.iterrows(),
        start=1,
    ):

        target_lat = safe_float(
            target["target_latitude"]
        )

        target_lon = safe_float(
            target["target_longitude"]
        )

        if (
            target_lat is None
            or
            target_lon is None
        ):

            continue

        # ----------------------------------------------------------
        # PRESENCE SEARCH
        # ----------------------------------------------------------

        target_presence_records = []

        for term in SEARCH_TERMS:

            records = search_obis_local(
                term=term,
                latitude=target_lat,
                longitude=target_lon,
                mode="presence",
                target_number=target_number,
                total_targets=total_targets,
            )

            target_presence_records.extend(
                records
            )

        if target_presence_records:

            successful_presence_queries += 1

        all_raw_records.extend(
            target_presence_records
        )

        # ----------------------------------------------------------
        # ABSENCE SEARCH
        # ----------------------------------------------------------

        target_absence_records = []

        for term in SEARCH_TERMS:

            records = search_obis_local(
                term=term,
                latitude=target_lat,
                longitude=target_lon,
                mode="absence",
                target_number=target_number,
                total_targets=total_targets,
            )

            target_absence_records.extend(
                records
            )

        if target_absence_records:

            successful_absence_queries += 1

        all_raw_records.extend(
            target_absence_records
        )

    print()
    print_line()

    print(
        "LOCAL OBIS SEARCH COMPLETE"
    )

    print(
        f"Targets processed: "
        f"{total_targets}"
    )

    print(
        f"Raw OBIS records retrieved: "
        f"{len(all_raw_records):,}"
    )

    print(
        f"Presence queries returning records: "
        f"{successful_presence_queries}"
    )

    print(
        f"Absence queries returning records: "
        f"{successful_absence_queries}"
    )

    # ==================================================================
    # STEP 3 - NORMALIZE
    # ==================================================================

    print_section(
        "3. NORMALIZING REAL OBIS RECORDS"
    )

    normalized = normalize_obis_records(
        all_raw_records
    )

    print(
        f"Valid normalized records: "
        f"{len(normalized):,}"
    )

    # ==================================================================
    # STEP 4 - DEDUPLICATE
    # ==================================================================

    print_section(
        "4. DEDUPLICATING OBIS RECORDS"
    )

    before_dedup = len(normalized)

    normalized = deduplicate_obis(
        normalized
    )

    print(
        f"Before deduplication: "
        f"{before_dedup:,}"
    )

    print(
        f"After deduplication: "
        f"{len(normalized):,}"
    )

    # ==================================================================
    # STEP 5 - CLASSIFY
    # ==================================================================

    print_section(
        "5. CLASSIFYING OBIS EVIDENCE"
    )

    (
        presence,
        absence,
        ambiguous,
        conflict,
    ) = split_evidence(
        normalized
    )

    print(
        f"Presence records: "
        f"{len(presence):,}"
    )

    print(
        f"Absence records: "
        f"{len(absence):,}"
    )

    print(
        f"Ambiguous records: "
        f"{len(ambiguous):,}"
    )

    print(
        f"Conflicting records: "
        f"{len(conflict):,}"
    )

    # ==================================================================
    # STEP 6 - SAVE EVIDENCE
    # ==================================================================

    save_obis_evidence(
        normalized=normalized,
        presence=presence,
        absence=absence,
        ambiguous=ambiguous,
        conflict=conflict,
    )

    # ==================================================================
    # STEP 7 - MATCH TARGETS
    # ==================================================================

    labels = match_targets(
        targets=targets,
        presence=presence,
        absence=absence,
    )

    # ==================================================================
    # STEP 8 - VALIDATION
    # ==================================================================

    if not validate_labels(labels):

        raise RuntimeError(
            "Step 23 basic label validation failed."
        )

    # ==================================================================
    # STEP 9 - DISTRIBUTION
    # ==================================================================

    (
        positives,
        negatives,
        unverified,
        conflicts,
    ) = print_distribution(
        labels
    )

    # ==================================================================
    # STEP 10 - PROVENANCE
    # ==================================================================

    provenance_ok = source_validation(
        labels
    )

    if not provenance_ok:

        raise RuntimeError(
            "Step 23 provenance validation failed."
        )

    # ==================================================================
    # STEP 11 - LOGIC
    # ==================================================================

    logic_ok = validate_label_logic(
        labels
    )

    if not logic_ok:

        raise RuntimeError(
            "Step 23 label logic validation failed."
        )

    # ==================================================================
    # STEP 12 - ARTIFICIAL LABEL SAFETY
    # ==================================================================

    artificial_label_safety()

    # ==================================================================
    # STEP 13 - ML READINESS
    # ==================================================================

    ml_ready = check_ml_readiness(
        positives,
        negatives,
    )

    # ==================================================================
    # STEP 14 - AUDIT
    # ==================================================================

    save_provenance_audit(
        labels
    )

    # ==================================================================
    # STEP 15 - FINAL LABEL FILE
    # ==================================================================

    labels = save_labels(
        labels
    )

    # ==================================================================
    # STEP 16 - STATUS
    # ==================================================================

    save_status(

        targets=targets,

        raw_records=len(
            all_raw_records
        ),

        normalized_records=len(
            normalized
        ),

        presence_records=len(
            presence
        ),

        absence_records=len(
            absence
        ),

        ambiguous_records=len(
            ambiguous
        ),

        conflict_records=len(
            conflict
        ),

        labels=labels,

        targets_searched=total_targets,

        presence_queries=successful_presence_queries,

        absence_queries=successful_absence_queries,

        ml_ready=ml_ready,
    )

    # ==================================================================
    # STEP 17 - FILE CHECK
    # ==================================================================

    final_file_check()

    # ==================================================================
    # FINAL SUMMARY
    # ==================================================================

    print()
    print_line()

    print(
        "SARGAWATCH STEP 23 COMPLETE"
    )

    print_line()

    print(
        f"Step 21 targets: "
        f"{len(targets)}"
    )

    print(
        f"Raw OBIS records: "
        f"{len(all_raw_records):,}"
    )

    print(
        f"Normalized OBIS records: "
        f"{len(normalized):,}"
    )

    print(
        f"OBIS presence records: "
        f"{len(presence):,}"
    )

    print(
        f"OBIS absence records: "
        f"{len(absence):,}"
    )

    print(
        f"Ambiguous records: "
        f"{len(ambiguous):,}"
    )

    print(
        f"Conflicting records: "
        f"{len(conflict):,}"
    )

    print()

    print(
        f"Verified presence labels: "
        f"{positives}"
    )

    print(
        f"Verified absence labels: "
        f"{negatives}"
    )

    print(
        f"Unverified targets: "
        f"{unverified}"
    )

    print(
        f"Conflicting targets: "
        f"{conflicts}"
    )

    print()

    print(
        "Artificial labels created: NO"
    )

    print(
        "Threshold labels created: NO"
    )

    print(
        "Random labels created: NO"
    )

    print(
        "Synthetic labels created: NO"
    )

    print(
        "Interpolation used: NO"
    )

    print(
        "Imputation used: NO"
    )

    print(
        "No-record interpreted as absence: NO"
    )

    print(
        "Environmental features used for labels: NO"
    )

    print(
        "Conflicting evidence arbitrarily resolved: NO"
    )

    print(
        "Labels based only on real OBIS evidence: YES"
    )

    print()

    print(
        "Local search window: "
        f"{SEARCH_WINDOW_DEGREES} degrees"
    )

    print(
        "Maximum accepted evidence distance: "
        f"{MAX_MATCH_DISTANCE_KM} km"
    )

    print()

    print(
        "ML label ready: "
        +
        (
            "YES"
            if ml_ready
            else "NO"
        )
    )

    print()

    print(
        "FINAL LABEL FILE:"
    )

    print(
        LABEL_FILE
    )

    print_line()

    if ml_ready:

        print(
            "SARGAWATCH_RESULT="
            "STEP23_READY_FOR_ML"
        )

    else:

        print(
            "SARGAWATCH_RESULT="
            "STEP23_NO_VERIFIED_NEGATIVE_LABELS"
        )

    print_line()


# ======================================================================
# RUN
# ======================================================================

if __name__ == "__main__":

    try:

        main()

    except KeyboardInterrupt:

        print()
        print(
            "Step 23 interrupted by user."
        )

        sys.exit(1)

    except Exception as exc:

        print()
        print_line()

        print(
            "SARGAWATCH STEP 23 FAILED"
        )

        print_line()

        print(
            f"ERROR: {exc}"
        )

        print_line()

        raise