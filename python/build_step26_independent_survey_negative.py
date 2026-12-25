"""
======================================================================
SARGAWATCH STEP 26
INDEPENDENT OBIS SURVEY ABSENCE TARGET DISCOVERY
======================================================================

PURPOSE
-------
Step 23 contains:

    75 verified Sargassum PRESENCE labels
    0 verified NEGATIVE labels

Step 25 investigated GBIF explicit ABSENT records but produced:

    4 explicit GBIF ABSENT records
    0 target matches
    0 negative labels

Step 26 independently investigates OBIS for REAL, EXPLICIT
Sargassum ABSENCE records.

CRITICAL SCIENTIFIC RULE
------------------------
A record becomes a negative target ONLY when the ACTUAL OBIS
response contains:

    occurrenceStatus = "absent"

The API request parameter is NOT treated as proof.

The returned record itself must prove the absence.

SCIENTIFIC SAFETY RULES
-----------------------
1. Step 23 positives are preserved.
2. Step 25 is read-only.
3. Step 21 is read-only.
4. No positive target is converted to negative.
5. No random points are created.
6. No pseudo-absence points are created.
7. No environmental threshold is used.
8. No-record is NOT interpreted as absence.
9. Another species is NOT interpreted as Sargassum absence.
10. individualCount=0 is NOT interpreted as absence.
11. Missing occurrenceStatus is NOT interpreted as absence.
12. "present" is NOT interpreted as absence.
13. "presence" is NOT interpreted as absence.
14. Only actual occurrenceStatus="absent" creates class-0 evidence.
15. Negative targets must have real coordinates.
16. Negative targets must have a real OBIS source identifier.
17. Sampling-event duplicates are removed.
18. Step 23 positive locations are checked for conflicts.
19. No environmental features are used.
20. No ML training is performed.

IMPORTANT
---------
The OBIS API may return records even when occurrenceStatus=absent
is supplied as a query parameter.

Therefore this script performs an INDEPENDENT POST-RESPONSE
VALIDATION of the actual returned occurrenceStatus field.

OUTPUT
------
processed_data/
    step26_independent_survey_negative/

        step26_obis_absence_records.csv
        step26_candidate_negative_targets.csv
        step26_verified_negative_targets.csv
        step26_independent_survey_status.json
======================================================================
"""

from pathlib import Path
import json
import math
import time

import numpy as np
import pandas as pd
import requests


# ======================================================================
# CONFIGURATION
# ======================================================================

BASE_DIR = Path(__file__).resolve().parent


# ======================================================================
# INPUT FILES
# ======================================================================

STEP21_FILE = (
    BASE_DIR
    / "processed_data"
    / "step21_ml_ready_dataset.csv"
)

STEP23_FILE = (
    BASE_DIR
    / "processed_data"
    / "step23_verified_sargassum"
    / "step23_verified_sargassum_labels.csv"
)

STEP25_FILE = (
    BASE_DIR
    / "processed_data"
    / "step25_independent_negative"
    / "step25_gbif_negative_records.csv"
)


# ======================================================================
# OUTPUT DIRECTORY
# ======================================================================

OUTPUT_DIR = (
    BASE_DIR
    / "processed_data"
    / "step26_independent_survey_negative"
)

RAW_ABSENCE_FILE = (
    OUTPUT_DIR
    / "step26_obis_absence_records.csv"
)

CANDIDATE_FILE = (
    OUTPUT_DIR
    / "step26_candidate_negative_targets.csv"
)

VERIFIED_NEGATIVE_FILE = (
    OUTPUT_DIR
    / "step26_verified_negative_targets.csv"
)

STATUS_FILE = (
    OUTPUT_DIR
    / "step26_independent_survey_status.json"
)


# ======================================================================
# OBIS API
# ======================================================================

OBIS_API_URL = (
    "https://api.obis.org/v3/occurrence"
)


# ======================================================================
# PROJECT REGION
# ======================================================================

MIN_LON = 40.0
MAX_LON = 120.0

MIN_LAT = -40.0
MAX_LAT = 30.0


# ======================================================================
# SEARCH TAXA
# ======================================================================

SEARCH_NAMES = [
    "Sargassum",
    "Sargassum natans",
    "Sargassum fluitans",
]


# ======================================================================
# API SETTINGS
# ======================================================================

PAGE_SIZE = 500

MAX_PAGES_PER_QUERY = 100

REQUEST_TIMEOUT = 90

REQUEST_RETRIES = 3

REQUEST_DELAY_SECONDS = 0.5


# ======================================================================
# SCIENTIFIC SAFETY
# ======================================================================

VALID_OCCURRENCE_STATUS_ABSENCE = {
    "absent",
}


# A negative target within this distance from a verified
# positive is rejected as a potential conflict.

POSITIVE_CONFLICT_DISTANCE_KM = 1.0


# ======================================================================
# HELPER FUNCTIONS
# ======================================================================

def print_line():
    print("=" * 70)


def safe_float(value):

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

    except (TypeError, ValueError):

        return np.nan


def normalize_text(value):

    if pd.isna(value):
        return ""

    return str(value).strip().lower()


def first_existing_column(df, candidates):

    lower_map = {
        str(column).strip().lower(): column
        for column in df.columns
    }

    for candidate in candidates:

        key = str(candidate).strip().lower()

        if key in lower_map:
            return lower_map[key]

    return None


def haversine_km(
    lat1,
    lon1,
    lat2,
    lon2,
):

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
        * math.cos(lat2)
        * math.sin(dlon / 2.0) ** 2
    )

    a = min(
        1.0,
        max(0.0, a),
    )

    return (
        6371.0088
        * 2.0
        * math.asin(
            math.sqrt(a)
        )
    )


# ======================================================================
# OBIS REQUEST
# ======================================================================

def request_obis(params):

    for attempt in range(
        1,
        REQUEST_RETRIES + 1,
    ):

        try:

            response = requests.get(
                OBIS_API_URL,
                params=params,
                timeout=REQUEST_TIMEOUT,
                headers={
                    "User-Agent": (
                        "SARGAWATCH/1.0 "
                        "(scientific research)"
                    ),
                    "Accept": "application/json",
                },
            )

            response.raise_for_status()

            data = response.json()

            if not isinstance(data, dict):

                print(
                    "OBIS returned a non-dictionary response."
                )

                return None

            return data

        except requests.RequestException as exc:

            print(
                f"OBIS request failed "
                f"(attempt {attempt}/"
                f"{REQUEST_RETRIES}): {exc}"
            )

        except ValueError as exc:

            print(
                f"OBIS JSON decoding failed "
                f"(attempt {attempt}/"
                f"{REQUEST_RETRIES}): {exc}"
            )

        except Exception as exc:

            print(
                f"Unexpected OBIS error "
                f"(attempt {attempt}/"
                f"{REQUEST_RETRIES}): {exc}"
            )

        if attempt < REQUEST_RETRIES:

            time.sleep(
                3 * attempt
            )

    return None


# ======================================================================
# LOAD STEP 21
# ======================================================================

def load_step21():

    print()
    print("1. CHECKING STEP 21")
    print_line()

    if not STEP21_FILE.exists():

        raise FileNotFoundError(
            f"Step 21 file not found:\n"
            f"{STEP21_FILE}"
        )

    df = pd.read_csv(
        STEP21_FILE
    )

    print(
        f"Step 21 rows: {len(df)}"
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
            "Step 21 does not contain "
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

    valid = (
        df["target_latitude"].between(-90, 90)
        &
        df["target_longitude"].between(-180, 180)
    )

    df = df[
        valid
    ].copy()

    df.reset_index(
        drop=True,
        inplace=True,
    )

    print(
        f"Valid Step 21 targets: {len(df)}"
    )

    return df


# ======================================================================
# LOAD STEP 23
# ======================================================================

def load_step23():

    print()
    print("2. CHECKING STEP 23")
    print_line()

    if not STEP23_FILE.exists():

        raise FileNotFoundError(
            f"Step 23 file not found:\n"
            f"{STEP23_FILE}"
        )

    df = pd.read_csv(
        STEP23_FILE
    )

    if "sargassum_label" not in df.columns:

        raise ValueError(
            "Step 23 does not contain "
            "sargassum_label."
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
        f"Step 23 rows: {len(df)}"
    )

    print(
        f"Step 23 positives: {positives}"
    )

    print(
        f"Step 23 negatives: {negatives}"
    )

    return df


# ======================================================================
# CHECK STEP 25
# ======================================================================

def check_step25():

    print()
    print("3. CHECKING STEP 25")
    print_line()

    if not STEP25_FILE.exists():

        print(
            "Step 25 file not found."
        )

        print(
            "This is acceptable."
        )

        return {
            "exists": False,
            "rows": 0,
        }

    try:

        df = pd.read_csv(
            STEP25_FILE
        )

        print(
            f"Step 25 verified records: "
            f"{len(df)}"
        )

        print(
            "Step 25 is READ ONLY."
        )

        return {
            "exists": True,
            "rows": int(len(df)),
        }

    except Exception as exc:

        print(
            f"Could not read Step 25: {exc}"
        )

        return {
            "exists": True,
            "rows": 0,
        }


# ======================================================================
# BUILD GEOMETRY
# ======================================================================

def build_geometry():

    print()
    print(
        "4. BUILDING INDIAN OCEAN SEARCH REGION"
    )
    print_line()

    geometry = (
        "POLYGON(("
        f"{MIN_LON} {MIN_LAT},"
        f"{MAX_LON} {MIN_LAT},"
        f"{MAX_LON} {MAX_LAT},"
        f"{MIN_LON} {MAX_LAT},"
        f"{MIN_LON} {MIN_LAT}"
        "))"
    )

    print(
        "OBIS geometry:"
    )

    print(
        geometry
    )

    return geometry


# ======================================================================
# SEARCH OBIS
# ======================================================================

def search_obis(
    scientific_name,
    geometry,
):

    print()
    print_line()

    print(
        "OBIS SEARCH"
    )

    print(
        f"Taxon: {scientific_name}"
    )

    print(
        "Requested occurrenceStatus: absent"
    )

    print(
        "IMPORTANT:"
    )

    print(
        "Returned records will be independently "
        "validated using their actual occurrenceStatus."
    )

    print_line()

    records = []

    seen_ids = set()

    after = None

    for page_number in range(
        1,
        MAX_PAGES_PER_QUERY + 1,
    ):

        params = {
            "scientificname": scientific_name,
            "geometry": geometry,

            # Request-side filter.
            # This is NOT treated as proof.
            "occurrenceStatus": "absent",

            "size": PAGE_SIZE,
        }

        if after:

            params["after"] = after

        print(
            f"Requesting page {page_number}..."
        )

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

        print(
            f"Records returned: {len(page)}"
        )

        if not page:

            break

        new_records = 0

        for record in page:

            if not isinstance(
                record,
                dict,
            ):

                continue

            source_id = (
                record.get("id")
                or record.get("occurrenceID")
                or record.get("key")
            )

            if source_id is None:

                source_id = (
                    f"{scientific_name}|"
                    f"{record.get('decimalLatitude')}|"
                    f"{record.get('decimalLongitude')}|"
                    f"{record.get('eventDate')}|"
                    f"{record.get('eventID')}"
                )

            source_id = str(
                source_id
            )

            if source_id in seen_ids:

                continue

            seen_ids.add(
                source_id
            )

            record[
                "_step26_source_id"
            ] = source_id

            record[
                "_step26_search_name"
            ] = scientific_name

            records.append(
                record
            )

            new_records += 1

        print(
            f"New unique records: {new_records}"
        )

        last_id = page[-1].get(
            "id"
        )

        if last_id is None:

            print(
                "No final record ID available "
                "for cursor pagination."
            )

            break

        last_id = str(
            last_id
        )

        if (
            after is not None
            and last_id == after
        ):

            print(
                "Pagination cursor did not advance."
            )

            break

        after = last_id

        if len(page) < PAGE_SIZE:

            break

        time.sleep(
            REQUEST_DELAY_SECONDS
        )

    print()

    print(
        f"Total raw OBIS records collected: "
        f"{len(records)}"
    )

    return records


# ======================================================================
# VALIDATE ACTUAL OBIS RESPONSE
# ======================================================================

def normalize_records(records):

    print()
    print(
        "5. VALIDATING ACTUAL OBIS ABSENCE EVIDENCE"
    )
    print_line()

    if not records:

        print(
            "No OBIS records returned."
        )

        return pd.DataFrame()

    df = pd.DataFrame(
        records
    )

    print(
        f"Raw records entering validation: "
        f"{len(df)}"
    )

    # --------------------------------------------------------------
    # FIND COORDINATES
    # --------------------------------------------------------------

    lat_col = first_existing_column(
        df,
        [
            "decimalLatitude",
            "latitude",
        ],
    )

    lon_col = first_existing_column(
        df,
        [
            "decimalLongitude",
            "longitude",
        ],
    )

    # --------------------------------------------------------------
    # FIND ACTUAL OCCURRENCE STATUS
    # --------------------------------------------------------------

    status_col = first_existing_column(
        df,
        [
            "occurrenceStatus",
        ],
    )

    if lat_col is None:

        print(
            "CRITICAL:"
        )

        print(
            "No latitude field returned."
        )

        return pd.DataFrame()

    if lon_col is None:

        print(
            "CRITICAL:"
        )

        print(
            "No longitude field returned."
        )

        return pd.DataFrame()

    if status_col is None:

        print()
        print(
            "CRITICAL SCIENTIFIC SAFETY FAILURE"
        )

        print(
            "OBIS did not return occurrenceStatus."
        )

        print(
            "Therefore ZERO negative labels "
            "will be created."
        )

        return pd.DataFrame()

    # --------------------------------------------------------------
    # NORMALIZE COORDINATES
    # --------------------------------------------------------------

    df["latitude"] = pd.to_numeric(
        df[lat_col],
        errors="coerce",
    )

    df["longitude"] = pd.to_numeric(
        df[lon_col],
        errors="coerce",
    )

    # --------------------------------------------------------------
    # PRESERVE RAW STATUS
    # --------------------------------------------------------------

    df[
        "obis_occurrence_status_raw"
    ] = df[status_col]

    df[
        "obis_occurrence_status_normalized"
    ] = (
        df[
            "obis_occurrence_status_raw"
        ]
        .apply(normalize_text)
    )

    # --------------------------------------------------------------
    # COORDINATE VALIDATION
    # --------------------------------------------------------------

    valid_coordinates = (
        df["latitude"].between(-90, 90)
        &
        df["longitude"].between(-180, 180)
    )

    invalid_coordinates = int(
        (~valid_coordinates).sum()
    )

    print(
        f"Invalid/missing coordinates: "
        f"{invalid_coordinates}"
    )

    df = df[
        valid_coordinates
    ].copy()

    # --------------------------------------------------------------
    # DIAGNOSTIC
    # --------------------------------------------------------------

    print()
    print(
        "ACTUAL OBIS occurrenceStatus VALUES:"
    )
    print_line()

    status_counts = (
        df[
            "obis_occurrence_status_raw"
        ]
        .astype(str)
        .value_counts(
            dropna=False
        )
    )

    print(
        status_counts.head(30)
    )

    # --------------------------------------------------------------
    # CRITICAL SCIENTIFIC FILTER
    # --------------------------------------------------------------

    explicit_absence = (
        df[
            "obis_occurrence_status_normalized"
        ]
        == "absent"
    )

    df[
        "explicit_absence"
    ] = explicit_absence

    verified = df[
        explicit_absence
    ].copy()

    print()
    print_line()

    print(
        "STRICT ABSENCE VALIDATION"
    )

    print_line()

    print(
        "Only actual returned:"
    )

    print(
        "occurrenceStatus = absent"
    )

    print(
        "is accepted."
    )

    print()

    print(
        f"Explicit OBIS absence records: "
        f"{len(verified)}"
    )

    # --------------------------------------------------------------
    # REJECTION DIAGNOSTICS
    # --------------------------------------------------------------

    rejected_present = int(
        (
            df[
                "obis_occurrence_status_normalized"
            ]
            == "present"
        ).sum()
    )

    rejected_presence = int(
        (
            df[
                "obis_occurrence_status_normalized"
            ]
            == "presence"
        ).sum()
    )

    missing_status = int(
        (
            df[
                "obis_occurrence_status_normalized"
            ]
            == ""
        ).sum()
    )

    print()
    print(
        "Rejected non-absence records:"
    )

    print(
        f"  present: {rejected_present}"
    )

    print(
        f"  presence: {rejected_presence}"
    )

    print(
        f"  missing status: {missing_status}"
    )

    print()
    print(
        "No-record = absence: NO"
    )

    print(
        "Other species = absence: NO"
    )

    print(
        "individualCount=0 = absence: NO"
    )

    print(
        "Missing occurrenceStatus = absence: NO"
    )

    print(
        "present = absence: NO"
    )

    print(
        "presence = absence: NO"
    )

    return verified.reset_index(
        drop=True
    )


# ======================================================================
# DEDUPLICATE
# ======================================================================

def deduplicate_records(df):

    print()
    print(
        "6. DEDUPLICATING VERIFIED ABSENCE EVENTS"
    )
    print_line()

    if df.empty:

        return df

    before = len(df)

    # --------------------------------------------------------------
    # SOURCE ID
    # --------------------------------------------------------------

    if "_step26_source_id" in df.columns:

        df = df.drop_duplicates(
            subset=[
                "_step26_source_id"
            ],
            keep="first",
        )

    # --------------------------------------------------------------
    # EVENT
    # --------------------------------------------------------------

    event_col = first_existing_column(
        df,
        [
            "eventID",
            "event_id",
        ],
    )

    date_col = first_existing_column(
        df,
        [
            "eventDate",
            "date_start",
        ],
    )

    if event_col is not None:

        dedup_columns = [
            event_col,
            "latitude",
            "longitude",
        ]

        if date_col is not None:

            dedup_columns.append(
                date_col
            )

        df = df.drop_duplicates(
            subset=dedup_columns,
            keep="first",
        )

    else:

        fallback_columns = [
            "latitude",
            "longitude",
        ]

        if date_col is not None:

            fallback_columns.append(
                date_col
            )

        df = df.drop_duplicates(
            subset=fallback_columns,
            keep="first",
        )

    removed = (
        before
        - len(df)
    )

    print(
        f"Duplicate records/events removed: "
        f"{removed}"
    )

    print(
        f"Unique verified absence events: "
        f"{len(df)}"
    )

    return df.reset_index(
        drop=True
    )


# ======================================================================
# SAVE ABSENCE EVIDENCE
# ======================================================================

def save_absence_records(df):

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    df.to_csv(
        RAW_ABSENCE_FILE,
        index=False,
    )

    print()
    print(
        "Verified OBIS absence evidence saved:"
    )

    print(
        RAW_ABSENCE_FILE
    )


# ======================================================================
# CREATE NEGATIVE CANDIDATES
# ======================================================================

def create_candidates(
    absence_records
):

    print()
    print(
        "7. BUILDING NEGATIVE TARGET CANDIDATES"
    )
    print_line()

    columns = [
        "negative_target_id",
        "latitude",
        "longitude",
        "sargassum_label",
        "label_status",
        "label_source",
        "evidence_class",
        "evidence_status",
        "obis_source_id",
        "occurrence_id",
        "event_id",
        "dataset_id",
        "scientific_name",
        "event_date",
        "basis_of_record",
        "sampling_protocol",
        "occurrence_status",
    ]

    if absence_records.empty:

        print(
            "No explicit OBIS absence records."
        )

        empty = pd.DataFrame(
            columns=columns
        )

        OUTPUT_DIR.mkdir(
            parents=True,
            exist_ok=True,
        )

        empty.to_csv(
            CANDIDATE_FILE,
            index=False,
        )

        return empty

    candidates = []

    for index, record in absence_records.iterrows():

        lat = safe_float(
            record.get(
                "latitude"
            )
        )

        lon = safe_float(
            record.get(
                "longitude"
            )
        )

        if pd.isna(lat) or pd.isna(lon):

            continue

        source_id = str(
            record.get(
                "_step26_source_id",
                "",
            )
        ).strip()

        if source_id == "":

            continue

        candidates.append(
            {
                "negative_target_id":
                    f"STEP26_OBIS_ABSENCE_{index + 1:05d}",

                "latitude":
                    lat,

                "longitude":
                    lon,

                "sargassum_label":
                    0,

                "label_status":
                    "VERIFIED_ABSENCE",

                "label_source":
                    "OBIS_OCCURRENCE_STATUS_ABSENT",

                "evidence_class":
                    "absence",

                "evidence_status":
                    "explicit_absence",

                "obis_source_id":
                    source_id,

                "occurrence_id":
                    record.get(
                        "occurrenceID",
                        "",
                    ),

                "event_id":
                    record.get(
                        "eventID",
                        "",
                    ),

                "dataset_id":
                    record.get(
                        "datasetID",
                        record.get(
                            "dataset_id",
                            "",
                        ),
                    ),

                "scientific_name":
                    record.get(
                        "scientificName",
                        "",
                    ),

                "event_date":
                    record.get(
                        "eventDate",
                        record.get(
                            "date_start",
                            "",
                        ),
                    ),

                "basis_of_record":
                    record.get(
                        "basisOfRecord",
                        "",
                    ),

                "sampling_protocol":
                    record.get(
                        "samplingProtocol",
                        "",
                    ),

                "occurrence_status":
                    record.get(
                        "obis_occurrence_status_raw",
                        "",
                    ),
            }
        )

    candidate_df = pd.DataFrame(
        candidates,
        columns=columns,
    )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    candidate_df.to_csv(
        CANDIDATE_FILE,
        index=False,
    )

    print(
        f"Candidate negative targets: "
        f"{len(candidate_df)}"
    )

    print(
        CANDIDATE_FILE
    )

    return candidate_df


# ======================================================================
# VALIDATE NEGATIVE TARGETS
# ======================================================================

def validate_negative_targets(
    candidates
):

    print()
    print(
        "8. FINAL NEGATIVE TARGET SAFETY VALIDATION"
    )
    print_line()

    if candidates.empty:

        print(
            "No negative targets available."
        )

        candidates.to_csv(
            VERIFIED_NEGATIVE_FILE,
            index=False,
        )

        return candidates

    df = candidates.copy()

    invalid = pd.Series(
        False,
        index=df.index,
    )

    # Coordinates

    invalid |= ~(
        df["latitude"].between(
            -90,
            90,
        )
        &
        df["longitude"].between(
            -180,
            180,
        )
    )

    # Label

    invalid |= (
        df["sargassum_label"] != 0
    )

    # Source

    invalid |= (
        df["label_source"].astype(str)
        !=
        "OBIS_OCCURRENCE_STATUS_ABSENT"
    )

    # Evidence class

    invalid |= (
        df["evidence_class"].astype(str)
        != "absence"
    )

    # Evidence status

    invalid |= (
        df["evidence_status"].astype(str)
        != "explicit_absence"
    )

    # OBIS source

    invalid |= (
        df["obis_source_id"]
        .astype(str)
        .str.strip()
        == ""
    )

    # Actual occurrenceStatus

    normalized_status = (
        df["occurrence_status"]
        .apply(normalize_text)
    )

    invalid |= ~(
        normalized_status.isin(
            VALID_OCCURRENCE_STATUS_ABSENCE
        )
    )

    valid = df[
        ~invalid
    ].copy()

    print(
        f"Input candidates: {len(df)}"
    )

    print(
        f"Invalid candidates rejected: "
        f"{int(invalid.sum())}"
    )

    print(
        f"Verified negative targets: "
        f"{len(valid)}"
    )

    if len(valid) > 0:

        print()
        print(
            "SAFETY VALIDATION: PASS"
        )

        print(
            "Every negative target contains:"
        )

        print(
            "  REAL OBIS source"
        )

        print(
            "  occurrenceStatus = absent"
        )

        print(
            "  REAL coordinates"
        )

        print(
            "  label = 0"
        )

    valid.to_csv(
        VERIFIED_NEGATIVE_FILE,
        index=False,
    )

    print()
    print(
        VERIFIED_NEGATIVE_FILE
    )

    return valid.reset_index(
        drop=True
    )


# ======================================================================
# POSITIVE CONFLICT CHECK
# ======================================================================

def check_positive_conflicts(
    positives,
    negatives,
):

    print()
    print(
        "9. POSITIVE / NEGATIVE CONFLICT CHECK"
    )
    print_line()

    if negatives.empty:

        return {
            "conflicts": 0,
            "removed": 0,
            "final_df": negatives,
        }

    positive_coords = []

    for _, row in positives.iterrows():

        lat = safe_float(
            row.get(
                "target_latitude",
                row.get(
                    "latitude"
                ),
            )
        )

        lon = safe_float(
            row.get(
                "target_longitude",
                row.get(
                    "longitude"
                ),
            )
        )

        label = safe_float(
            row.get(
                "sargassum_label"
            )
        )

        if (
            label == 1
            and
            not pd.isna(lat)
            and
            not pd.isna(lon)
        ):

            positive_coords.append(
                (
                    lat,
                    lon,
                )
            )

    if not positive_coords:

        print(
            "No valid Step 23 positive coordinates."
        )

        return {
            "conflicts": 0,
            "removed": 0,
            "final_df": negatives,
        }

    keep_rows = []

    conflict_count = 0

    for index, negative in negatives.iterrows():

        nlat = safe_float(
            negative["latitude"]
        )

        nlon = safe_float(
            negative["longitude"]
        )

        conflict = False

        for plat, plon in positive_coords:

            distance = haversine_km(
                nlat,
                nlon,
                plat,
                plon,
            )

            if (
                distance
                <
                POSITIVE_CONFLICT_DISTANCE_KM
            ):

                conflict = True
                break

        if conflict:

            conflict_count += 1

        else:

            keep_rows.append(
                index
            )

    final_df = negatives.loc[
        keep_rows
    ].copy()

    removed = (
        len(negatives)
        -
        len(final_df)
    )

    print(
        f"Potential positive conflicts "
        f"(< {POSITIVE_CONFLICT_DISTANCE_KM} km): "
        f"{conflict_count}"
    )

    print(
        f"Negative targets retained: "
        f"{len(final_df)}"
    )

    print(
        "Step 23 positive labels were NOT modified."
    )

    return {
        "conflicts": conflict_count,
        "removed": removed,
        "final_df": final_df.reset_index(
            drop=True
        ),
    }


# ======================================================================
# SAVE STATUS
# ======================================================================

def save_status(
    step21,
    step23,
    step25_info,
    raw_count,
    verified_count,
    candidate_count,
    negative_count,
    conflict_count,
):

    print()
    print(
        "10. SAVING STEP 26 STATUS"
    )
    print_line()

    labels = pd.to_numeric(
        step23[
            "sargassum_label"
        ],
        errors="coerce",
    )

    status = {

        "step": 26,

        "step_name":
            "independent_obis_survey_absence_target_discovery",

        "purpose":
            (
                "Discover new class-0 targets only from "
                "actual OBIS records whose returned "
                "occurrenceStatus equals absent."
            ),

        "step21_targets":
            int(len(step21)),

        "step23_positive_labels":
            int(
                (labels == 1).sum()
            ),

        "step23_negative_labels":
            int(
                (labels == 0).sum()
            ),

        "raw_obis_records":
            int(raw_count),

        "verified_obis_absence_records":
            int(verified_count),

        "candidate_negative_targets":
            int(candidate_count),

        "verified_negative_targets":
            int(negative_count),

        "positive_negative_conflicts":
            int(conflict_count),

        "search_names":
            SEARCH_NAMES,

        "search_region":
            {
                "min_lat": MIN_LAT,
                "max_lat": MAX_LAT,
                "min_lon": MIN_LON,
                "max_lon": MAX_LON,
            },

        "request_occurrence_status":
            "absent",

        "actual_returned_occurrence_status_required":
            "absent",

        "no_record_interpreted_as_absence":
            False,

        "other_species_interpreted_as_absence":
            False,

        "individual_count_zero_interpreted_as_absence":
            False,

        "missing_occurrence_status_interpreted_as_absence":
            False,

        "present_interpreted_as_absence":
            False,

        "presence_interpreted_as_absence":
            False,

        "environmental_features_used":
            False,

        "random_labels_created":
            False,

        "synthetic_labels_created":
            False,

        "threshold_labels_created":
            False,

        "step21_modified":
            False,

        "step23_modified":
            False,

        "step25_modified":
            False,

        "ml_training_performed":
            False,

        "step25_information":
            step25_info,
    }

    if negative_count > 0:

        status["result"] = (
            "STEP26_VERIFIED_NEGATIVE_TARGETS_FOUND"
        )

        status["ml_status"] = (
            "NEGATIVE_CLASS_AVAILABLE_FOR_NEXT "
            "ENVIRONMENTAL_RECOVERY_STEP"
        )

    else:

        status["result"] = (
            "STEP26_NO_VERIFIED_NEGATIVE_TARGETS"
        )

        status["ml_status"] = (
            "STILL_MISSING_SCIENTIFIC_CLASS_0_EVIDENCE"
        )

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
            default=str,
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
        "SARGAWATCH STEP 26"
    )

    print(
        "INDEPENDENT OBIS SURVEY "
        "ABSENCE TARGET DISCOVERY"
    )

    print_line()

    print()
    print(
        "SCIENTIFIC SAFETY MODE"
    )

    print_line()

    print(
        "Real OBIS records: YES"
    )

    print(
        "OBIS request occurrenceStatus=absent: YES"
    )

    print(
        "ACTUAL returned occurrenceStatus=absent: REQUIRED"
    )

    print(
        "No-record = absence: NO"
    )

    print(
        "Other species = absence: NO"
    )

    print(
        "individualCount=0 = absence: NO"
    )

    print(
        "Missing occurrenceStatus = absence: NO"
    )

    print(
        "present = absence: NO"
    )

    print(
        "presence = absence: NO"
    )

    print(
        "Environmental labels: NO"
    )

    print(
        "Random negatives: NO"
    )

    print(
        "Synthetic negatives: NO"
    )

    print(
        "Step 21 modification: NO"
    )

    print(
        "Step 23 modification: NO"
    )

    print(
        "Step 25 modification: NO"
    )

    print(
        "ML training: NO"
    )

    print_line()

    # --------------------------------------------------------------
    # STEP 21
    # --------------------------------------------------------------

    step21 = load_step21()

    # --------------------------------------------------------------
    # STEP 23
    # --------------------------------------------------------------

    step23 = load_step23()

    # --------------------------------------------------------------
    # STEP 25
    # --------------------------------------------------------------

    step25_info = check_step25()

    # --------------------------------------------------------------
    # GEOMETRY
    # --------------------------------------------------------------

    geometry = build_geometry()

    # --------------------------------------------------------------
    # OBIS SEARCH
    # --------------------------------------------------------------

    print()
    print(
        "5. SEARCHING OBIS"
    )

    print_line()

    all_records = []

    for scientific_name in SEARCH_NAMES:

        records = search_obis(
            scientific_name,
            geometry,
        )

        all_records.extend(
            records
        )

    print()
    print_line()

    print(
        "RAW OBIS SEARCH TOTAL"
    )

    print_line()

    print(
        f"Raw records: "
        f"{len(all_records)}"
    )

    # --------------------------------------------------------------
    # VALIDATE ACTUAL RETURNED STATUS
    # --------------------------------------------------------------

    absence_records = normalize_records(
        all_records
    )

    # --------------------------------------------------------------
    # DEDUPLICATE
    # --------------------------------------------------------------

    absence_records = deduplicate_records(
        absence_records
    )

    # --------------------------------------------------------------
    # SAVE ABSENCE EVIDENCE
    # --------------------------------------------------------------

    save_absence_records(
        absence_records
    )

    # --------------------------------------------------------------
    # CREATE CANDIDATES
    # --------------------------------------------------------------

    candidates = create_candidates(
        absence_records
    )

    # --------------------------------------------------------------
    # VALIDATE
    # --------------------------------------------------------------

    verified_negatives = (
        validate_negative_targets(
            candidates
        )
    )

    # --------------------------------------------------------------
    # POSITIVE CONFLICT CHECK
    # --------------------------------------------------------------

    conflict_result = (
        check_positive_conflicts(
            step23,
            verified_negatives,
        )
    )

    final_negatives = (
        conflict_result[
            "final_df"
        ]
    )

    conflict_count = int(
        conflict_result[
            "conflicts"
        ]
    )

    # --------------------------------------------------------------
    # FINAL SAVE
    # --------------------------------------------------------------

    final_negatives.to_csv(
        VERIFIED_NEGATIVE_FILE,
        index=False,
    )

    # --------------------------------------------------------------
    # STATUS
    # --------------------------------------------------------------

    save_status(
        step21=step21,
        step23=step23,
        step25_info=step25_info,
        raw_count=len(all_records),
        verified_count=len(
            absence_records
        ),
        candidate_count=len(
            candidates
        ),
        negative_count=len(
            final_negatives
        ),
        conflict_count=conflict_count,
    )

    # --------------------------------------------------------------
    # FINAL SUMMARY
    # --------------------------------------------------------------

    print()
    print_line()

    print(
        "SARGAWATCH STEP 26 COMPLETE"
    )

    print_line()

    labels = pd.to_numeric(
        step23[
            "sargassum_label"
        ],
        errors="coerce",
    )

    print(
        f"Step 21 targets: "
        f"{len(step21)}"
    )

    print(
        f"Step 23 positives: "
        f"{int((labels == 1).sum())}"
    )

    print(
        f"Step 23 negatives: "
        f"{int((labels == 0).sum())}"
    )

    print(
        f"Raw OBIS records: "
        f"{len(all_records)}"
    )

    print(
        f"Explicit OBIS absence records: "
        f"{len(absence_records)}"
    )

    print(
        f"Candidate negative targets: "
        f"{len(candidates)}"
    )

    print(
        f"Positive conflict records removed: "
        f"{conflict_count}"
    )

    print(
        f"FINAL verified negative targets: "
        f"{len(final_negatives)}"
    )

    print()

    print(
        "CRITICAL ABSENCE DEFINITION:"
    )

    print(
        "Actual returned occurrenceStatus == 'absent'"
    )

    print()

    print(
        "No-record = absence: NO"
    )

    print(
        "Other species = absence: NO"
    )

    print(
        "individualCount=0 = absence: NO"
    )

    print(
        "Missing occurrenceStatus = absence: NO"
    )

    print(
        "present = absence: NO"
    )

    print(
        "presence = absence: NO"
    )

    print(
        "Environmental features used: NO"
    )

    print(
        "Random labels: NO"
    )

    print(
        "Synthetic labels: NO"
    )

    print(
        "Step 21 modified: NO"
    )

    print(
        "Step 23 modified: NO"
    )

    print(
        "Step 25 modified: NO"
    )

    print(
        "ML training: NO"
    )

    print_line()

    if len(final_negatives) > 0:

        print(
            "SARGAWATCH_RESULT="
            "STEP26_VERIFIED_NEGATIVE_TARGETS_FOUND"
        )

        print()

        print(
            "SUCCESS"
        )

        print(
            "Real OBIS records with actual "
            "occurrenceStatus=absent were found."
        )

        print()

        print(
            "The 75 Step 23 positive targets "
            "were NOT changed."
        )

        print()

        print(
            "NEXT STEP:"
        )

        print(
            "Recover REAL environmental features "
            "for positive and negative targets."
        )

    else:

        print(
            "SARGAWATCH_RESULT="
            "STEP26_NO_VERIFIED_NEGATIVE_TARGETS"
        )

        print()

        print(
            "No actual OBIS occurrenceStatus=absent "
            "records were available after validation."
        )

        print()

        print(
            "NO artificial negatives were created."
        )

        print(
            "The ML dataset remains missing "
            "independently verified class-0 evidence."
        )

        print()

        print(
            "NEXT STEP:"
        )

        print(
            "Investigate another independent "
            "real survey/absence source."
        )

    print_line()


# ======================================================================
# ENTRY POINT
# ======================================================================

if __name__ == "__main__":

    main()