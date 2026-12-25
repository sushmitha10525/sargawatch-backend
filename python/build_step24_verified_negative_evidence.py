"""
======================================================================
SARGAWATCH STEP 24
VERIFIED NEGATIVE EVIDENCE DATASET
SOURCE: OBIS
======================================================================

PURPOSE
-------
Investigate whether OBIS contains REAL, EXPLICIT ABSENCE evidence
for Sargassum that can be geographically matched to the verified
target locations.

SCIENTIFIC SAFETY MODE
----------------------

This step is READ-ONLY with respect to previous datasets.

1. NO random labels.
2. NO synthetic labels.
3. NO pseudo-negative labels.
4. NO environmental threshold labels.
5. NO chlorophyll/SST/current/Kd labels.
6. NO "no record = absence".
7. NO "different species = Sargassum absence".
8. NO interpolation.
9. NO spatial averaging.
10. NO nearest-neighbor expansion beyond the declared tolerance.
11. NO modification of Step 21.
12. NO modification of Step 23.
13. A negative label is created ONLY when:

       a) OBIS explicitly reports absence,
       b) the returned record contains valid coordinates,
       c) the returned record contains defensible source identity,
       d) the evidence is within MAX_MATCH_DISTANCE_KM,
       e) the evidence is matched to a target,
       f) the same absence evidence is not assigned to multiple targets.

IMPORTANT
---------
An OBIS query returning zero records does NOT mean absence.

If OBIS returns no defensible explicit-absence evidence, this step
successfully completes with ZERO verified negative labels.

OUTPUTS
-------

processed_data/
    step24_verified_negative/

        step24_negative_evidence_candidates.csv
        step24_verified_negative_labels.csv
        step24_verified_negative_status.json

The candidate file contains ONLY explicit-absence records that
passed source/coordinate validation.

No candidate is converted to a negative label unless it also passes
the geographic matching rules.

======================================================================
"""

from pathlib import Path
import json
import time
import math
import hashlib

import requests
import pandas as pd
import numpy as np


# ======================================================================
# CONFIGURATION
# ======================================================================

BASE_DIR = Path(__file__).resolve().parent


# ----------------------------------------------------------------------
# Step 21 input
# ----------------------------------------------------------------------

STEP21_FILE = (
    BASE_DIR
    / "processed_data"
    / "step21_ml_ready_dataset.csv"
)


# ----------------------------------------------------------------------
# Step 23 verified positive labels
# ----------------------------------------------------------------------

STEP23_LABEL_FILE = (
    BASE_DIR
    / "processed_data"
    / "step23_verified_sargassum"
    / "step23_verified_sargassum_labels.csv"
)


# ----------------------------------------------------------------------
# Step 24 output directory
# ----------------------------------------------------------------------

OUTPUT_DIR = (
    BASE_DIR
    / "processed_data"
    / "step24_verified_negative"
)


CANDIDATE_FILE = (
    OUTPUT_DIR
    / "step24_negative_evidence_candidates.csv"
)


NEGATIVE_FILE = (
    OUTPUT_DIR
    / "step24_verified_negative_labels.csv"
)


STATUS_FILE = (
    OUTPUT_DIR
    / "step24_verified_negative_status.json"
)


# ----------------------------------------------------------------------
# OBIS API
# ----------------------------------------------------------------------

OBIS_URL = (
    "https://api.obis.org/v3/occurrence"
)


# ----------------------------------------------------------------------
# Scientific matching tolerance
# ----------------------------------------------------------------------

MAX_MATCH_DISTANCE_KM = 25.0


# ----------------------------------------------------------------------
# OBIS search-region buffer
# ----------------------------------------------------------------------

REGION_BUFFER_DEG = 2.0


# ----------------------------------------------------------------------
# OBIS pagination
# ----------------------------------------------------------------------

PAGE_SIZE = 500
MAX_PAGES = 100


# ----------------------------------------------------------------------
# Request controls
# ----------------------------------------------------------------------

REQUEST_DELAY_SECONDS = 0.5
REQUEST_TIMEOUT_SECONDS = 90
REQUEST_RETRIES = 3


# ----------------------------------------------------------------------
# Sargassum search terms
# ----------------------------------------------------------------------

SARGASSUM_SEARCH_TERMS = [
    "Sargassum",
    "Sargassum natans",
    "Sargassum fluitans",
]


# ======================================================================
# PRINT HELPERS
# ======================================================================

def print_line():
    print("=" * 70)


def print_section(title):
    print()
    print_line()
    print(title)
    print_line()


# ======================================================================
# GENERAL HELPERS
# ======================================================================

def safe_float(value):
    """
    Convert a value to float safely.

    Invalid values become NaN.
    """

    try:

        if value is None:
            return np.nan

        if isinstance(value, str):

            value = value.strip()

            if value == "":
                return np.nan

            if value.lower() in {
                "nan",
                "none",
                "null",
                "na",
                "n/a",
            }:
                return np.nan

        return float(value)

    except Exception:

        return np.nan


def normalize_text(value):
    """
    Normalize text for exact safety comparisons.
    """

    if pd.isna(value):
        return ""

    text = str(value).strip().lower()

    text = (
        text
        .replace("_", " ")
        .replace("-", " ")
    )

    return " ".join(text.split())


def first_existing_column(df, candidates):
    """
    Return the actual dataframe column matching the first candidate.
    Matching is case-insensitive.
    """

    lower_map = {
        str(column).lower(): column
        for column in df.columns
    }

    for candidate in candidates:

        if candidate.lower() in lower_map:
            return lower_map[candidate.lower()]

    return None


def haversine_km(
    lat1,
    lon1,
    lat2,
    lon2,
):
    """
    Great-circle distance in kilometers.
    """

    lat1 = math.radians(float(lat1))
    lon1 = math.radians(float(lon1))

    lat2 = math.radians(float(lat2))
    lon2 = math.radians(float(lon2))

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

    a = min(
        1.0,
        max(0.0, a),
    )

    return (
        6371.0088
        *
        2.0
        *
        math.asin(math.sqrt(a))
    )


def create_fallback_source_id(
    record,
    search_term="",
):
    """
    Create a deterministic fallback identifier only when OBIS does not
    provide a conventional identifier.

    IMPORTANT:
    This is not synthetic scientific evidence.

    It is only a deterministic audit identifier for the returned
    OBIS record.
    """

    fields = [
        search_term,
        record.get("scientificName"),
        record.get("decimalLatitude"),
        record.get("decimalLongitude"),
        record.get("eventDate"),
        record.get("datasetKey"),
        record.get("datasetName"),
        record.get("institutionCode"),
        record.get("collectionCode"),
    ]

    raw = "|".join(
        "" if value is None else str(value)
        for value in fields
    )

    digest = hashlib.sha256(
        raw.encode("utf-8")
    ).hexdigest()[:24]

    return f"OBIS_RECORD_HASH_{digest}"


def get_record_source_id(
    record,
    search_term="",
):
    """
    Extract a source identifier from the OBIS record.

    Preference order follows common Darwin Core identifiers.
    """

    candidate_fields = [
        "id",
        "occurrenceID",
        "occurrenceId",
        "catalogNumber",
        "catalogNumberText",
        "recordID",
    ]

    for field in candidate_fields:

        value = record.get(field)

        if value is None:
            continue

        text = str(value).strip()

        if text:
            return text

    return create_fallback_source_id(
        record,
        search_term,
    )


def is_valid_coordinate_pair(
    latitude,
    longitude,
):
    """
    Validate geographic coordinates.
    """

    lat = safe_float(latitude)
    lon = safe_float(longitude)

    if pd.isna(lat) or pd.isna(lon):
        return False

    if not -90 <= lat <= 90:
        return False

    if not -180 <= lon <= 180:
        return False

    return True


# ======================================================================
# LOAD STEP 21
# ======================================================================

def load_step21():

    print_section(
        "1. CHECKING STEP 21 DATASET"
    )

    if not STEP21_FILE.exists():

        raise FileNotFoundError(
            f"Step 21 dataset not found:\n"
            f"{STEP21_FILE}"
        )

    print(
        "Step 21 dataset found:"
    )

    print(STEP21_FILE)

    df = pd.read_csv(
        STEP21_FILE
    )

    print()
    print(
        f"Rows loaded: {len(df)}"
    )

    print(
        f"Columns loaded: {len(df.columns)}"
    )

    lat_col = first_existing_column(
        df,
        [
            "latitude",
            "lat",
            "decimalLatitude",
        ],
    )

    lon_col = first_existing_column(
        df,
        [
            "longitude",
            "lon",
            "decimalLongitude",
        ],
    )

    if lat_col is None or lon_col is None:

        raise ValueError(
            "Step 21 does not contain usable "
            "latitude/longitude columns."
        )

    df["target_latitude"] = pd.to_numeric(
        df[lat_col],
        errors="coerce",
    )

    df["target_longitude"] = pd.to_numeric(
        df[lon_col],
        errors="coerce",
    )

    before = len(df)

    df = df.dropna(
        subset=[
            "target_latitude",
            "target_longitude",
        ]
    ).copy()

    df = df[
        df["target_latitude"].between(
            -90,
            90,
        )
        &
        df["target_longitude"].between(
            -180,
            180,
        )
    ].copy()

    df.reset_index(
        drop=True,
        inplace=True,
    )

    df["target_id"] = np.arange(
        1,
        len(df) + 1,
    )

    print()
    print(
        f"Rows before coordinate validation: {before}"
    )

    print(
        f"Valid target locations: {len(df)}"
    )

    if df.empty:

        raise ValueError(
            "Step 21 contains no valid target coordinates."
        )

    print(
        "PASS: Step 21 target locations loaded."
    )

    return df


# ======================================================================
# LOAD STEP 23
# ======================================================================

def load_step23():

    print_section(
        "2. CHECKING STEP 23 VERIFIED SARGASSUM LABELS"
    )

    if not STEP23_LABEL_FILE.exists():

        raise FileNotFoundError(
            "Step 23 label file not found:\n"
            f"{STEP23_LABEL_FILE}"
        )

    print(
        "Step 23 label file found:"
    )

    print(STEP23_LABEL_FILE)

    df = pd.read_csv(
        STEP23_LABEL_FILE
    )

    print(
        f"Step 23 rows: {len(df)}"
    )

    if "sargassum_label" not in df.columns:

        raise ValueError(
            "Step 23 does not contain "
            "'sargassum_label'."
        )

    labels = pd.to_numeric(
        df["sargassum_label"],
        errors="coerce",
    )

    positives = int(
        (labels == 1).sum()
    )

    negatives = int(
        (labels == 0).sum()
    )

    print(
        f"Step 23 verified positives: {positives}"
    )

    print(
        f"Step 23 verified negatives: {negatives}"
    )

    print(
        "Step 23 will NOT be modified."
    )

    return df


# ======================================================================
# BUILD SEARCH REGION
# ======================================================================

def build_region(targets):

    print_section(
        "3. BUILDING OBIS SEARCH REGION"
    )

    min_lat = float(
        targets["target_latitude"].min()
    )

    max_lat = float(
        targets["target_latitude"].max()
    )

    min_lon = float(
        targets["target_longitude"].min()
    )

    max_lon = float(
        targets["target_longitude"].max()
    )

    obis_min_lat = max(
        -90.0,
        min_lat - REGION_BUFFER_DEG,
    )

    obis_max_lat = min(
        90.0,
        max_lat + REGION_BUFFER_DEG,
    )

    obis_min_lon = max(
        -180.0,
        min_lon - REGION_BUFFER_DEG,
    )

    obis_max_lon = min(
        180.0,
        max_lon + REGION_BUFFER_DEG,
    )

    print(
        f"Target latitude range: "
        f"{min_lat:.6f} to {max_lat:.6f}"
    )

    print(
        f"Target longitude range: "
        f"{min_lon:.6f} to {max_lon:.6f}"
    )

    print(
        f"OBIS latitude range: "
        f"{obis_min_lat:.6f} to {obis_max_lat:.6f}"
    )

    print(
        f"OBIS longitude range: "
        f"{obis_min_lon:.6f} to {obis_max_lon:.6f}"
    )

    geometry = (
        "POLYGON (("
        f"{obis_min_lon} {obis_min_lat}, "
        f"{obis_max_lon} {obis_min_lat}, "
        f"{obis_max_lon} {obis_max_lat}, "
        f"{obis_min_lon} {obis_max_lat}, "
        f"{obis_min_lon} {obis_min_lat}"
        "))"
    )

    print()
    print("OBIS geometry:")
    print(geometry)

    return geometry


# ======================================================================
# OBIS REQUEST
# ======================================================================

def request_obis(
    params,
    retries=REQUEST_RETRIES,
):
    """
    Request OBIS data with retry handling.

    Returns:
        dict
        or None when the request fails.
    """

    for attempt in range(
        1,
        retries + 1,
    ):

        try:

            response = requests.get(
                OBIS_URL,
                params=params,
                timeout=REQUEST_TIMEOUT_SECONDS,
                headers={
                    "User-Agent":
                        "SARGAWATCH/1.0 "
                        "(scientific research)",
                    "Accept":
                        "application/json",
                },
            )

            response.raise_for_status()

            data = response.json()

            if not isinstance(
                data,
                dict,
            ):

                raise ValueError(
                    "OBIS response is not a JSON object."
                )

            return data

        except Exception as exc:

            print(
                f"OBIS request failed "
                f"(attempt {attempt}/{retries}): "
                f"{exc}"
            )

            if attempt < retries:

                time.sleep(
                    3 * attempt
                )

    return None


# ======================================================================
# SEARCH OBIS EXPLICIT ABSENCE
# ======================================================================

def search_explicit_absence(
    term,
    geometry,
):
    """
    Query OBIS for the requested Sargassum taxon with the explicit
    absence parameter.

    IMPORTANT:
    The API query parameter itself is NOT accepted as proof.

    Every returned record must independently contain explicit absence
    information before it can become negative evidence.
    """

    print_section(
        f"OBIS EXPLICIT ABSENCE SEARCH: {term}"
    )

    print(
        "Search mode: EXPLICIT ABSENCE ONLY"
    )

    print(
        "OBIS query parameter: absence=true"
    )

    print(
        "No-records will NOT be interpreted as absence."
    )

    records = []

    seen_ids = set()

    offset = 0

    for page_number in range(
        1,
        MAX_PAGES + 1,
    ):

        params = {
            "scientificname": term,
            "geometry": geometry,
            "limit": PAGE_SIZE,
            "from": offset,
            "absence": "true",
        }

        data = request_obis(
            params
        )

        if data is None:

            print(
                "No usable OBIS response."
            )

            break

        page = data.get(
            "results",
            [],
        )

        if not isinstance(
            page,
            list,
        ):

            page = []

        total = data.get(
            "total"
        )

        new_records = 0

        for record in page:

            if not isinstance(
                record,
                dict,
            ):
                continue

            source_id = get_record_source_id(
                record,
                term,
            )

            if source_id in seen_ids:
                continue

            seen_ids.add(
                source_id
            )

            record[
                "_step24_search_term"
            ] = term

            record[
                "_step24_search_mode"
            ] = "explicit_absence_query"

            record[
                "_step24_source_id"
            ] = source_id

            records.append(
                record
            )

            new_records += 1

        print(
            f"page={page_number} | "
            f"offset={offset} | "
            f"records={len(page)} | "
            f"new={new_records} | "
            f"unique={len(records)}"
            +
            (
                f" / {total}"
                if total is not None
                else ""
            )
        )

        if not page:
            break

        if total is not None:

            try:

                if (
                    offset + len(page)
                    >= int(total)
                ):

                    print(
                        "Reached OBIS reported total."
                    )

                    break

            except Exception:
                pass

        if len(page) < PAGE_SIZE:
            break

        offset += PAGE_SIZE

        time.sleep(
            REQUEST_DELAY_SECONDS
        )

    print()
    print(
        f"Raw records returned for "
        f"'{term}': {len(records)}"
    )

    return records


# ======================================================================
# EXPLICIT ABSENCE VALIDATION
# ======================================================================

def validate_explicit_absence_record(
    record,
):
    """
    Independently verify that the returned record itself contains
    explicit absence evidence.

    Returns:
        (True, evidence_field, evidence_value)
        or
        (False, "", "")
    """

    absence_fields = [
        "absence",
        "obis_absence",
        "presence",
    ]

    occurrence_fields = [
        "occurrenceStatus",
        "occurrence_status",
    ]

    explicit_absence_values = {
        "true",
        "1",
        "yes",
        "absent",
        "absence",
        "not present",
        "notpresent",
    }

    for field in absence_fields:

        if field not in record:
            continue

        value = normalize_text(
            record.get(field)
        )

        if value in explicit_absence_values:

            return (
                True,
                field,
                value,
            )

    for field in occurrence_fields:

        if field not in record:
            continue

        value = normalize_text(
            record.get(field)
        )

        if value in {
            "absent",
            "absence",
            "not present",
            "notpresent",
        }:

            return (
                True,
                field,
                value,
            )

    return (
        False,
        "",
        "",
    )


# ======================================================================
# NORMALIZE ABSENCE RECORDS
# ======================================================================

def normalize_absence_records(
    records,
):

    print_section(
        "4. VALIDATING EXPLICIT ABSENCE RECORDS"
    )

    if not records:

        print(
            "OBIS returned zero records."
        )

        print(
            "IMPORTANT: zero records do NOT mean absence."
        )

        return pd.DataFrame()

    validated = []

    counters = {
        "raw": 0,
        "valid_coordinates": 0,
        "explicit_absence": 0,
        "valid_source": 0,
        "accepted": 0,
    }

    for record in records:

        counters["raw"] += 1

        if not isinstance(
            record,
            dict,
        ):
            continue

        latitude = safe_float(
            record.get(
                "decimalLatitude"
            )
        )

        longitude = safe_float(
            record.get(
                "decimalLongitude"
            )
        )

        if not is_valid_coordinate_pair(
            latitude,
            longitude,
        ):
            continue

        counters[
            "valid_coordinates"
        ] += 1

        (
            absence_confirmed,
            evidence_field,
            evidence_value,
        ) = validate_explicit_absence_record(
            record
        )

        if not absence_confirmed:
            continue

        counters[
            "explicit_absence"
        ] += 1

        source_id = str(
            record.get(
                "_step24_source_id",
                "",
            )
        ).strip()

        if not source_id:

            source_id = get_record_source_id(
                record,
                record.get(
                    "_step24_search_term",
                    "",
                ),
            )

        if not source_id:
            continue

        counters[
            "valid_source"
        ] += 1

        normalized = dict(
            record
        )

        normalized[
            "latitude"
        ] = latitude

        normalized[
            "longitude"
        ] = longitude

        normalized[
            "step24_explicit_absence"
        ] = True

        normalized[
            "step24_absence_evidence_field"
        ] = evidence_field

        normalized[
            "step24_absence_evidence_value"
        ] = evidence_value

        normalized[
            "step24_negative_evidence_type"
        ] = "OBIS_EXPLICIT_ABSENCE"

        normalized[
            "step24_source_id"
        ] = source_id

        normalized[
            "step24_candidate_status"
        ] = "VALID_EXPLICIT_ABSENCE_EVIDENCE"

        normalized[
            "negative_label_created"
        ] = False

        validated.append(
            normalized
        )

        counters[
            "accepted"
        ] += 1

    print(
        f"Raw records: {counters['raw']}"
    )

    print(
        "Records with valid coordinates: "
        f"{counters['valid_coordinates']}"
    )

    print(
        "Records independently confirming "
        f"explicit absence: {counters['explicit_absence']}"
    )

    print(
        "Records with valid source identity: "
        f"{counters['valid_source']}"
    )

    print(
        "Final explicit-absence evidence records: "
        f"{counters['accepted']}"
    )

    if not validated:

        print()
        print(
            "PASS: No defensible explicit OBIS "
            "absence evidence was found."
        )

        return pd.DataFrame()

    df = pd.DataFrame(
        validated
    )

    # --------------------------------------------------------------
    # Remove duplicate evidence records.
    # --------------------------------------------------------------

    df = df.drop_duplicates(
        subset=[
            "step24_source_id",
        ],
        keep="first",
    ).reset_index(
        drop=True
    )

    print(
        "Unique explicit-absence evidence records: "
        f"{len(df)}"
    )

    return df


# ======================================================================
# MATCH EXPLICIT ABSENCE TO TARGETS
# ======================================================================

def match_explicit_absence(
    targets,
    absence_records,
):
    """
    Match each explicit absence record to the nearest target within
    the declared maximum distance.

    Each absence source record can be used for AT MOST ONE target.

    This prevents one OBIS evidence record from generating multiple
    negative labels.
    """

    print_section(
        "5. MATCHING EXPLICIT ABSENCE TO TARGET LOCATIONS"
    )

    output = targets.copy()

    output[
        "step24_negative_label"
    ] = np.nan

    output[
        "step24_label_source"
    ] = ""

    output[
        "step24_obis_source_id"
    ] = ""

    output[
        "step24_evidence_distance_km"
    ] = np.nan

    output[
        "step24_evidence_status"
    ] = ""

    if absence_records.empty:

        print(
            "No validated explicit absence records available."
        )

        return output

    # --------------------------------------------------------------
    # Build all valid target/evidence pairs.
    # --------------------------------------------------------------

    candidate_matches = []

    for target_index, target in output.iterrows():

        target_lat = safe_float(
            target[
                "target_latitude"
            ]
        )

        target_lon = safe_float(
            target[
                "target_longitude"
            ]
        )

        if (
            pd.isna(target_lat)
            or
            pd.isna(target_lon)
        ):
            continue

        for absence_index, record in (
            absence_records.iterrows()
        ):

            record_lat = safe_float(
                record.get(
                    "latitude"
                )
            )

            record_lon = safe_float(
                record.get(
                    "longitude"
                )
            )

            if (
                pd.isna(record_lat)
                or
                pd.isna(record_lon)
            ):
                continue

            distance = haversine_km(
                target_lat,
                target_lon,
                record_lat,
                record_lon,
            )

            if distance <= MAX_MATCH_DISTANCE_KM:

                source_id = str(
                    record.get(
                        "step24_source_id",
                        "",
                    )
                ).strip()

                if not source_id:
                    continue

                candidate_matches.append(
                    {
                        "target_index":
                            target_index,

                        "absence_index":
                            absence_index,

                        "source_id":
                            source_id,

                        "distance_km":
                            distance,
                    }
                )

    if not candidate_matches:

        print(
            "No explicit absence evidence "
            f"was within {MAX_MATCH_DISTANCE_KM:g} km "
            "of any target."
        )

        return output

    # --------------------------------------------------------------
    # Sort closest evidence first.
    # --------------------------------------------------------------

    candidate_matches.sort(
        key=lambda item: (
            item["distance_km"],
            item["target_index"],
            item["source_id"],
        )
    )

    assigned_targets = set()
    assigned_sources = set()

    accepted_matches = []

    for match in candidate_matches:

        target_index = match[
            "target_index"
        ]

        source_id = match[
            "source_id"
        ]

        if target_index in assigned_targets:
            continue

        if source_id in assigned_sources:
            continue

        assigned_targets.add(
            target_index
        )

        assigned_sources.add(
            source_id
        )

        accepted_matches.append(
            match
        )

    # --------------------------------------------------------------
    # Write accepted matches.
    # --------------------------------------------------------------

    for match in accepted_matches:

        target_index = match[
            "target_index"
        ]

        absence_index = match[
            "absence_index"
        ]

        source_id = match[
            "source_id"
        ]

        distance = match[
            "distance_km"
        ]

        record = absence_records.loc[
            absence_index
        ]

        # ----------------------------------------------------------
        # Final source-level safety validation.
        # ----------------------------------------------------------

        explicit_absence = bool(
            record.get(
                "step24_explicit_absence",
                False,
            )
        )

        evidence_type = str(
            record.get(
                "step24_negative_evidence_type",
                "",
            )
        ).strip()

        if not explicit_absence:
            continue

        if evidence_type != "OBIS_EXPLICIT_ABSENCE":
            continue

        if distance > MAX_MATCH_DISTANCE_KM:
            continue

        if not source_id:
            continue

        output.at[
            target_index,
            "step24_negative_label",
        ] = 0

        output.at[
            target_index,
            "step24_label_source",
        ] = "OBIS_EXPLICIT_ABSENCE"

        output.at[
            target_index,
            "step24_obis_source_id",
        ] = source_id

        output.at[
            target_index,
            "step24_evidence_distance_km",
        ] = distance

        output.at[
            target_index,
            "step24_evidence_status",
        ] = (
            "EXPLICIT_OBIS_ABSENCE_WITHIN_"
            f"{MAX_MATCH_DISTANCE_KM:g}KM"
        )

    matched = int(
        (
            output[
                "step24_negative_label"
            ]
            == 0
        ).sum()
    )

    print(
        "Valid target/evidence matches: "
        f"{matched}"
    )

    print(
        "Each OBIS absence source used at most once: YES"
    )

    return output


# ======================================================================
# VALIDATE FINAL NEGATIVE LABELS
# ======================================================================

def validate_negative_labels(
    labels,
):
    """
    Strict final validation.

    Only rows with step24_negative_label == 0 are tested.
    """

    print_section(
        "6. VALIDATING STEP 24 NEGATIVE LABELS"
    )

    if labels.empty:

        print(
            "No negative labels exist."
        )

        print(
            "PASS: Step 24 contains zero "
            "verified negative labels."
        )

        return True

    required_columns = [
        "step24_negative_label",
        "step24_label_source",
        "step24_obis_source_id",
        "step24_evidence_distance_km",
        "step24_evidence_status",
    ]

    missing_columns = [
        column
        for column in required_columns
        if column not in labels.columns
    ]

    if missing_columns:

        print(
            "FAIL: Required validation columns missing:"
        )

        for column in missing_columns:
            print(
                f"  - {column}"
            )

        return False

    verified = labels[
        labels[
            "step24_negative_label"
        ] == 0
    ].copy()

    if verified.empty:

        print(
            "PASS: Zero verified negative labels."
        )

        return True

    invalid_label = int(
        (
            verified[
                "step24_negative_label"
            ] != 0
        ).sum()
    )

    missing_source = int(
        verified[
            "step24_obis_source_id"
        ]
        .astype(str)
        .str.strip()
        .isin(
            [
                "",
                "nan",
                "None",
            ]
        )
        .sum()
    )

    missing_distance = int(
        verified[
            "step24_evidence_distance_km"
        ]
        .isna()
        .sum()
    )

    invalid_distance = int(
        (
            verified[
                "step24_evidence_distance_km"
            ]
            > MAX_MATCH_DISTANCE_KM
        ).sum()
    )

    invalid_source = int(
        (
            verified[
                "step24_label_source"
            ]
            != "OBIS_EXPLICIT_ABSENCE"
        ).sum()
    )

    missing_status = int(
        verified[
            "step24_evidence_status"
        ]
        .astype(str)
        .str.strip()
        .eq("")
        .sum()
    )

    duplicate_source_ids = int(
        verified[
            "step24_obis_source_id"
        ]
        .astype(str)
        .duplicated()
        .sum()
    )

    print(
        f"Verified negative labels: {len(verified)}"
    )

    print(
        f"Invalid labels: {invalid_label}"
    )

    print(
        f"Missing OBIS source IDs: {missing_source}"
    )

    print(
        f"Missing evidence distances: {missing_distance}"
    )

    print(
        f"Evidence beyond "
        f"{MAX_MATCH_DISTANCE_KM:g} km: "
        f"{invalid_distance}"
    )

    print(
        f"Invalid evidence source: {invalid_source}"
    )

    print(
        f"Missing evidence status: {missing_status}"
    )

    print(
        f"Duplicate OBIS source IDs: "
        f"{duplicate_source_ids}"
    )

    valid = (
        invalid_label == 0
        and
        missing_source == 0
        and
        missing_distance == 0
        and
        invalid_distance == 0
        and
        invalid_source == 0
        and
        missing_status == 0
        and
        duplicate_source_ids == 0
    )

    if valid:

        print()
        print(
            "PASS: Every negative label has:"
        )

        print(
            "  - explicit OBIS absence evidence"
        )

        print(
            "  - a source identifier"
        )

        print(
            "  - valid geographic distance"
        )

        print(
            "  - distance within allowed tolerance"
        )

        print(
            "  - valid evidence source"
        )

    else:

        print()
        print(
            "FAIL: Step 24 negative evidence "
            "validation failed."
        )

    return valid


# ======================================================================
# SCIENTIFIC SAFETY CHECK
# ======================================================================

def safety_check():

    print_section(
        "7. SCIENTIFIC SAFETY CHECK"
    )

    checks = {

        "Random labels":
            "NO",

        "Synthetic labels":
            "NO",

        "Artificial labels":
            "NO",

        "Environmental threshold labels":
            "NO",

        "Chlorophyll used for labels":
            "NO",

        "SST used for labels":
            "NO",

        "Current speed used for labels":
            "NO",

        "Kd_490 used for labels":
            "NO",

        "No-record converted to absence":
            "NO",

        "Different species converted to absence":
            "NO",

        "Marine observation converted to absence":
            "NO",

        "Interpolation":
            "NO",

        "Spatial averaging":
            "NO",

        "Synthetic distance expansion":
            "NO",

        "Step 21 modified":
            "NO",

        "Step 23 modified":
            "NO",

        "Negative labels require explicit OBIS absence":
            "YES",

        "Negative labels require geographic match":
            "YES",

        "Maximum geographic distance enforced":
            "YES",

        "One OBIS source assigned to multiple targets":
            "NO",
    }

    for key, value in checks.items():

        print(
            f"{key}: {value}"
        )

    return checks


# ======================================================================
# SAVE CANDIDATE EVIDENCE
# ======================================================================

def save_candidates(
    candidates,
):
    """
    Save only validated explicit-absence evidence.

    This is an AUDIT file.

    It does not mean every row is a negative label.
    """

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    if candidates.empty:

        candidates = pd.DataFrame(
            columns=[
                "step24_source_id",
                "latitude",
                "longitude",
                "step24_explicit_absence",
                "step24_absence_evidence_field",
                "step24_absence_evidence_value",
                "step24_negative_evidence_type",
                "step24_candidate_status",
                "negative_label_created",
            ]
        )

    candidates.to_csv(
        CANDIDATE_FILE,
        index=False,
    )

    print()
    print(
        "Validated explicit-absence evidence file saved:"
    )

    print(
        CANDIDATE_FILE
    )


# ======================================================================
# SAVE VERIFIED NEGATIVE LABELS
# ======================================================================

def save_negative_labels(
    labels,
):
    """
    Save only rows with verified negative label == 0.

    If none exist, a valid empty CSV with the expected schema is
    still created.
    """

    verified = labels[
        labels[
            "step24_negative_label"
        ] == 0
    ].copy()

    verified.to_csv(
        NEGATIVE_FILE,
        index=False,
    )

    print()
    print(
        "Verified negative label file saved:"
    )

    print(
        NEGATIVE_FILE
    )

    print(
        f"Verified negative rows: {len(verified)}"
    )

    return verified


# ======================================================================
# SAVE STATUS JSON
# ======================================================================

def save_status(
    targets,
    explicit_absence_records,
    verified_negatives,
    step23,
    validation_passed,
):
    """
    Save complete machine-readable Step 24 status.
    """

    print_section(
        "8. SAVING STEP 24 STATUS"
    )

    status = {

        "step":
            24,

        "step_name":
            "verified_negative_evidence",

        "source":
            "OBIS",

        "scientific_safety_mode":
            True,

        "target_rows":
            int(
                len(targets)
            ),

        "step23_rows_checked":
            int(
                len(step23)
            ),

        "explicit_obis_absence_records":
            int(
                len(
                    explicit_absence_records
                )
            ),

        "verified_negative_targets":
            int(
                len(
                    verified_negatives
                )
            ),

        "maximum_match_distance_km":
            float(
                MAX_MATCH_DISTANCE_KM
            ),

        "region_buffer_degrees":
            float(
                REGION_BUFFER_DEG
            ),

        "obis_page_size":
            int(
                PAGE_SIZE
            ),

        "obis_max_pages":
            int(
                MAX_PAGES
            ),

        "sargassum_search_terms":
            SARGASSUM_SEARCH_TERMS,

        "artificial_labels_created":
            False,

        "random_labels_created":
            False,

        "synthetic_labels_created":
            False,

        "threshold_labels_created":
            False,

        "environmental_features_used":
            False,

        "no_record_interpreted_as_absence":
            False,

        "different_species_interpreted_as_absence":
            False,

        "marine_observation_interpreted_as_absence":
            False,

        "interpolation_used":
            False,

        "spatial_averaging_used":
            False,

        "step21_modified":
            False,

        "step23_modified":
            False,

        "negative_labels_require_explicit_obis_absence":
            True,

        "negative_labels_require_geographic_match":
            True,

        "one_source_record_used_for_multiple_targets":
            False,

        "validation_passed":
            bool(
                validation_passed
            ),

        "negative_labels_available":
            bool(
                len(
                    verified_negatives
                ) > 0
            ),

        "result":
            (
                "STEP24_VERIFIED_NEGATIVES_FOUND"
                if len(
                    verified_negatives
                ) > 0
                else
                "STEP24_NO_EXPLICIT_NEGATIVE_EVIDENCE"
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
        "Status saved:"
    )

    print(
        STATUS_FILE
    )

    return status


# ======================================================================
# MAIN
# ======================================================================

def main():

    print_line()

    print(
        "SARGAWATCH STEP 24"
    )

    print(
        "VERIFIED NEGATIVE EVIDENCE DATASET"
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
        "  Existing labels preserved"
    )

    print(
        "  No artificial labels"
    )

    print(
        "  No random labels"
    )

    print(
        "  No synthetic labels"
    )

    print(
        "  No environmental labels"
    )

    print(
        "  No no-record = absence"
    )

    print(
        "  No different-species = absence"
    )

    print(
        "  Explicit OBIS absence required"
    )

    print(
        "  Geographic match required"
    )

    print(
        "  Maximum distance: "
        f"{MAX_MATCH_DISTANCE_KM:g} km"
    )

    print_line()

    # ------------------------------------------------------------------
    # 1. LOAD STEP 21
    # ------------------------------------------------------------------

    targets = load_step21()

    # ------------------------------------------------------------------
    # 2. LOAD STEP 23
    # ------------------------------------------------------------------

    step23 = load_step23()

    # ------------------------------------------------------------------
    # 3. BUILD SEARCH REGION
    # ------------------------------------------------------------------

    geometry = build_region(
        targets
    )

    # ------------------------------------------------------------------
    # 4. SEARCH OBIS EXPLICIT ABSENCE
    # ------------------------------------------------------------------

    print_section(
        "4. QUERYING OBIS FOR EXPLICIT NEGATIVE EVIDENCE"
    )

    explicit_absence_records = []

    for term in SARGASSUM_SEARCH_TERMS:

        records = search_explicit_absence(
            term,
            geometry,
        )

        explicit_absence_records.extend(
            records
        )

    print()
    print(
        "Raw explicit absence-query records: "
        f"{len(explicit_absence_records)}"
    )

    # ------------------------------------------------------------------
    # 5. VALIDATE EXPLICIT ABSENCE
    # ------------------------------------------------------------------

    absence_df = normalize_absence_records(
        explicit_absence_records
    )

    # ------------------------------------------------------------------
    # 6. SAVE AUDIT EVIDENCE
    # ------------------------------------------------------------------

    save_candidates(
        absence_df
    )

    # ------------------------------------------------------------------
    # 7. MATCH TO TARGETS
    # ------------------------------------------------------------------

    labels = match_explicit_absence(
        targets,
        absence_df,
    )

    # ------------------------------------------------------------------
    # 8. EXTRACT VERIFIED NEGATIVES
    # ------------------------------------------------------------------

    verified_negatives = labels[
        labels[
            "step24_negative_label"
        ] == 0
    ].copy()

    # ------------------------------------------------------------------
    # 9. VALIDATE
    # ------------------------------------------------------------------

    validation_passed = validate_negative_labels(
        verified_negatives
    )

    if not validation_passed:

        raise RuntimeError(
            "Step 24 negative evidence "
            "validation failed."
        )

    # ------------------------------------------------------------------
    # 10. SCIENTIFIC SAFETY CHECK
    # ------------------------------------------------------------------

    safety_check()

    # ------------------------------------------------------------------
    # 11. SAVE VERIFIED NEGATIVES
    # ------------------------------------------------------------------

    verified_negatives = save_negative_labels(
        labels
    )

    # ------------------------------------------------------------------
    # 12. SAVE STATUS
    # ------------------------------------------------------------------

    status = save_status(
        targets=targets,
        explicit_absence_records=absence_df,
        verified_negatives=verified_negatives,
        step23=step23,
        validation_passed=validation_passed,
    )

    # ==================================================================
    # FINAL REPORT
    # ==================================================================

    print()
    print_line()

    print(
        "SARGAWATCH STEP 24 COMPLETE"
    )

    print_line()

    print(
        f"Target locations: "
        f"{len(targets)}"
    )

    print(
        "Raw explicit-absence query records: "
        f"{len(explicit_absence_records)}"
    )

    print(
        "Validated explicit-absence evidence: "
        f"{len(absence_df)}"
    )

    print(
        "Verified negative targets: "
        f"{len(verified_negatives)}"
    )

    print()

    print(
        "Artificial labels created: NO"
    )

    print(
        "Random labels created: NO"
    )

    print(
        "Synthetic labels created: NO"
    )

    print(
        "Threshold labels created: NO"
    )

    print(
        "Environmental features used: NO"
    )

    print(
        "No-record interpreted as absence: NO"
    )

    print(
        "Different species interpreted as absence: NO"
    )

    print(
        "Marine observations interpreted as absence: NO"
    )

    print(
        "Interpolation used: NO"
    )

    print(
        "Spatial averaging used: NO"
    )

    print(
        "Step 21 modified: NO"
    )

    print(
        "Step 23 modified: NO"
    )

    print(
        "Negative labels require explicit OBIS absence: YES"
    )

    print(
        "Geographic matching required: YES"
    )

    print(
        f"Maximum matching distance: "
        f"{MAX_MATCH_DISTANCE_KM:g} km"
    )

    print_line()

    if len(verified_negatives) > 0:

        print(
            "SARGAWATCH_RESULT="
            "STEP24_VERIFIED_NEGATIVES_FOUND"
        )

        print()

        print(
            "Defensible explicit OBIS absence evidence "
            "was found and geographically matched "
            "to target locations."
        )

    else:

        print(
            "SARGAWATCH_RESULT="
            "STEP24_NO_EXPLICIT_NEGATIVE_EVIDENCE"
        )

        print()

        print(
            "OBIS did not provide sufficient explicit "
            "negative evidence for the verified targets."
        )

        print(
            "This is a VALID scientific result."
        )

        print(
            "No artificial class-0 labels were created."
        )

        print(
            "No-records were not interpreted as absence."
        )

        print(
            "Different-species observations were not "
            "interpreted as absence."
        )

        print(
            "Step 24 therefore produces ZERO "
            "verified negative labels."
        )

    print_line()

    print()
    print(
        "STATUS FILE:"
    )

    print(
        STATUS_FILE
    )

    print()

    print(
        "NEGATIVE LABEL FILE:"
    )

    print(
        NEGATIVE_FILE
    )

    print()

    print(
        "AUDIT EVIDENCE FILE:"
    )

    print(
        CANDIDATE_FILE
    )

    print_line()


# ======================================================================
# ENTRY POINT
# ======================================================================

if __name__ == "__main__":
    main()