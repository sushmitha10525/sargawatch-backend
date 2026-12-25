"""
======================================================================
SARGAWATCH STEP 46
INDEPENDENT VERIFIED NEGATIVE ACQUISITION
======================================================================

PURPOSE
-------
Find ADDITIONAL scientifically usable negative candidates from GBIF
using EXPLICIT occurrenceStatus = ABSENT records.

This step is intentionally independent of the two negative records
already discovered in Step 42.3.

SCIENTIFIC SAFETY RULES
-----------------------
1. Explicit occurrenceStatus = ABSENT is required.
2. "No record" is NEVER treated as absence.
3. Missing data is NEVER treated as absence.
4. individualCount = 0 alone is NOT accepted.
5. Random negatives are NEVER created.
6. Synthetic negatives are NEVER created.
7. Environmental thresholds are NEVER used to create negatives.
8. Existing positive records are never changed.
9. Existing verified negative records are never changed.
10. No environmental values are filled in this step.
11. No labels are assigned in this step.
12. No ML training is performed.
13. Real coordinates are required.
14. Real event date is required.
15. A real dataset/source identity is required.
16. The candidate must be Sargassum-related.
17. Candidates already present in Step 42.3 are excluded.
18. Duplicate GBIF identifiers are removed.
19. Duplicate occurrence IDs are removed.
20. Only records inside the project region are retained.

IMPORTANT
---------
This step ACQUIRES AND VERIFIES NEGATIVE CANDIDATES.

It does NOT make the final class-0 ML dataset.

After Step 46:

    Step 46
        ↓
    Environmental recovery
        ↓
    Final ML assembly
        ↓
    ML training only when both classes are complete

PROJECT REGION
--------------
Latitude:
    -40.0 to 30.0

Longitude:
    40.0 to 120.0

INPUTS
------
processed_data/
    step42_3_verified_gbif_negative_labels.csv

    step39_historical_environmental_spatial_alignment.csv

    obis/
        optional -- not used to create labels

OUTPUTS
-------
processed_data/
    step46_independent_verified_negative_candidates.csv

    step46_negative_acquisition_audit.csv

    step46_gbif_query_log.csv

    step46_negative_acquisition_status.json

NO FILE ABOVE CHANGES
--------------------
Step 39 is read-only.
Step 42.3 is read-only.
No previous label file is modified.

GBIF SOURCE
-----------
GBIF Occurrence Search API:

    https://api.gbif.org/v1/occurrence/search

GBIF explicitly documents occurrenceStatus as the field describing
presence/absence. :contentReference[oaicite:1]{index=1}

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

STEP42_3_FILE = (
    PROCESSED_DIR
    / "step42_3_verified_gbif_negative_labels.csv"
)

STEP39_FILE = (
    PROCESSED_DIR
    / "step39_historical_environmental_spatial_alignment.csv"
)

OUTPUT_CANDIDATES_FILE = (
    PROCESSED_DIR
    / "step46_independent_verified_negative_candidates.csv"
)

OUTPUT_AUDIT_FILE = (
    PROCESSED_DIR
    / "step46_negative_acquisition_audit.csv"
)

OUTPUT_QUERY_LOG_FILE = (
    PROCESSED_DIR
    / "step46_gbif_query_log.csv"
)

OUTPUT_STATUS_FILE = (
    PROCESSED_DIR
    / "step46_negative_acquisition_status.json"
)


# ======================================================================
# PROJECT CONFIGURATION
# ======================================================================

MIN_LAT = -40.0
MAX_LAT = 30.0

MIN_LON = 40.0
MAX_LON = 120.0

GBIF_API = (
    "https://api.gbif.org/v1/occurrence/search"
)

REQUEST_TIMEOUT_SECONDS = 60

MAX_REQUEST_RETRIES = 3

REQUEST_DELAY_SECONDS = 0.25

GBIF_PAGE_SIZE = 300

# Maximum number of GBIF pages to inspect for each query.
# This is deliberately bounded so a malformed query cannot run forever.
MAX_PAGES_PER_QUERY = 20

# Stop once this many NEW explicit-absence candidates have been found.
TARGET_NEW_CANDIDATES = 20

# We do not accept inferred absences.
REQUIRE_EXPLICIT_ABSENT = True


# ======================================================================
# SEARCH TAXA
# ======================================================================
#
# Searching multiple taxonomic phrases gives the acquisition stage
# several independent paths to discover new explicit-absence records.
#
# We still require every returned record to be Sargassum-related.
# ======================================================================

SEARCH_TAXA = [
    "Sargassum",
    "Sargassum natans",
    "Sargassum fluitans",
]


# ======================================================================
# GBIF FIELDS
# ======================================================================

GBIF_FIELDS = [
    "key",
    "datasetKey",
    "datasetName",
    "publishingOrgKey",
    "basisOfRecord",
    "occurrenceStatus",
    "individualCount",
    "scientificName",
    "acceptedScientificName",
    "genus",
    "species",
    "taxonRank",
    "taxonomicStatus",
    "decimalLatitude",
    "decimalLongitude",
    "coordinateUncertaintyInMeters",
    "eventDate",
    "year",
    "month",
    "day",
    "eventID",
    "parentEventID",
    "samplingProtocol",
    "samplingEffort",
    "sampleSizeValue",
    "sampleSizeUnit",
    "occurrenceRemarks",
    "locationRemarks",
    "recordedBy",
    "identifiedBy",
    "references",
    "license",
    "country",
    "countryCode",
    "locality",
    "stateProvince",
    "waterBody",
    "habitat",
    "depth",
    "geodeticDatum",
    "occurrenceID",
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
        result = float(value)

        if not np.isfinite(result):
            return np.nan

        return result

    except (TypeError, ValueError):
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
    lon2,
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
                math.sqrt(a),
            )
        )
    )

    return 6371.0088 * c


def is_valid_coordinate(
    lat,
    lon,
):

    return (
        pd.notna(lat)
        and pd.notna(lon)
        and
        MIN_LAT <= lat <= MAX_LAT
        and
        MIN_LON <= lon <= MAX_LON
    )


def normalize_status(value):

    if pd.isna(value):
        return ""

    return (
        str(value)
        .strip()
        .upper()
    )


def is_explicit_absent(value):

    return (
        normalize_status(value)
        == "ABSENT"
    )


def is_sargassum_related(row):

    fields = [
        row.get("scientificName", ""),
        row.get("acceptedScientificName", ""),
        row.get("genus", ""),
        row.get("species", ""),
    ]

    for value in fields:

        text = str(value).strip().lower()

        if "sargassum" in text:
            return True

    return False


def unique_key_from_row(row):

    key = row.get("key")

    if pd.notna(key):
        return f"GBIF_KEY:{str(key).strip()}"

    occurrence_id = row.get(
        "occurrenceID"
    )

    if pd.notna(occurrence_id):

        text = (
            str(
                occurrence_id
            )
            .strip()
        )

        if text:
            return f"OCCURRENCE_ID:{text}"

    return ""


# ======================================================================
# LOAD EXISTING VERIFIED NEGATIVES
# ======================================================================

def load_existing_negative_keys():

    banner(
        "1. LOADING EXISTING VERIFIED NEGATIVES"
    )

    existing_keys = set()

    if not STEP42_3_FILE.exists():

        print(
            "[INFO] Step 42.3 verified-negative file "
            "not found."
        )

        print(
            "No previous negative keys will be excluded."
        )

        return existing_keys

    df = pd.read_csv(
        STEP42_3_FILE,
        low_memory=False,
    )

    print(
        f"Step 42.3 rows: {len(df)}"
    )

    id_col = find_column(
        df,
        [
            "gbifID",
            "gbif_id",
            "key",
            "id",
            "identifier",
        ],
    )

    occurrence_col = find_column(
        df,
        [
            "occurrenceID",
            "occurrence_id",
        ],
    )

    for _, row in df.iterrows():

        if id_col is not None:

            value = row[id_col]

            if pd.notna(value):

                existing_keys.add(
                    f"GBIF_KEY:{str(value).strip()}"
                )

        if occurrence_col is not None:

            value = row[occurrence_col]

            if pd.notna(value):

                text = (
                    str(value)
                    .strip()
                )

                if text:

                    existing_keys.add(
                        f"OCCURRENCE_ID:{text}"
                    )

    print(
        f"Existing negative identifiers excluded: "
        f"{len(existing_keys)}"
    )

    return existing_keys


# ======================================================================
# LOAD STEP 39 COORDINATES FOR POSITIVE AUDIT
# ======================================================================

def load_positive_data():

    if not STEP39_FILE.exists():

        print(
            "[WARNING] Step 39 file not found."
        )

        return None

    try:

        df = pd.read_csv(
            STEP39_FILE,
            low_memory=False,
        )

    except Exception as exc:

        print(
            f"[WARNING] Could not load Step 39: {exc}"
        )

        return None

    return df


# ======================================================================
# BUILD GBIF QUERY
# ======================================================================

def build_query(
    taxon_name,
    offset,
):

    params = {

        "scientificName":
            taxon_name,

        "geometry":
            (
                f"POLYGON(("
                f"{MIN_LON} {MIN_LAT},"
                f"{MIN_LON} {MAX_LAT},"
                f"{MAX_LON} {MAX_LAT},"
                f"{MAX_LON} {MIN_LAT},"
                f"{MIN_LON} {MIN_LAT}"
                f"))"
            ),

        "occurrenceStatus":
            "absent",

        "limit":
            GBIF_PAGE_SIZE,

        "offset":
            offset,

        "fields":
            ",".join(
                GBIF_FIELDS
            ),
    }

    return params


# ======================================================================
# REQUEST GBIF
# ======================================================================

def request_gbif(
    params,
):

    headers = {
        "User-Agent":
            "SARGAWATCH/1.0 "
            "independent verified-negative acquisition"
    }

    for attempt in range(
        1,
        MAX_REQUEST_RETRIES + 1,
    ):

        try:

            response = requests.get(
                GBIF_API,
                params=params,
                headers=headers,
                timeout=REQUEST_TIMEOUT_SECONDS,
            )

            response.raise_for_status()

            payload = response.json()

            return (
                payload,
                "SUCCESS",
                response.url,
            )

        except Exception as exc:

            print(
                f"[WARNING] GBIF request failed "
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
        "",
    )


# ======================================================================
# CLASSIFY RECORD
# ======================================================================

def classify_record(
    row,
    existing_keys,
):

    record_key = unique_key_from_row(
        row
    )

    occurrence_status = normalize_status(
        row.get(
            "occurrenceStatus"
        )
    )

    lat = safe_float(
        row.get(
            "decimalLatitude"
        )
    )

    lon = safe_float(
        row.get(
            "decimalLongitude"
        )
    )

    event_date = parse_date(
        row.get(
            "eventDate"
        )
    )

    dataset_key = row.get(
        "datasetKey"
    )

    dataset_name = row.get(
        "datasetName"
    )

    scientific_name = row.get(
        "scientificName"
    )

    occurrence_id = row.get(
        "occurrenceID"
    )

    individual_count = row.get(
        "individualCount"
    )

    # --------------------------------------------------------------
    # Required evidence
    # --------------------------------------------------------------

    if not is_explicit_absent(
        occurrence_status
    ):

        return (
            False,
            "NOT_EXPLICIT_ABSENT",
            {}
        )

    if not is_sargassum_related(
        row
    ):

        return (
            False,
            "NOT_SARGASSUM_RELATED",
            {}
        )

    if not is_valid_coordinate(
        lat,
        lon,
    ):

        return (
            False,
            "INVALID_OR_OUTSIDE_PROJECT_COORDINATE",
            {}
        )

    if pd.isna(event_date):

        return (
            False,
            "MISSING_EVENT_DATE",
            {}
        )

    if pd.isna(dataset_key) or not str(
        dataset_key
    ).strip():

        return (
            False,
            "MISSING_DATASET_IDENTITY",
            {}
        )

    if pd.isna(dataset_name) or not str(
        dataset_name
    ).strip():

        return (
            False,
            "MISSING_DATASET_NAME",
            {}
        )

    # --------------------------------------------------------------
    # Exclude already verified negatives
    # --------------------------------------------------------------

    if record_key and record_key in existing_keys:

        return (
            False,
            "ALREADY_IN_STEP42_3",
            {}
        )

    # --------------------------------------------------------------
    # Make sure this is NOT accepted only because count = 0.
    #
    # Explicit ABSENT remains the required evidence.
    # --------------------------------------------------------------

    if not is_explicit_absent(
        occurrence_status
    ):

        return (
            False,
            "ABSENCE_NOT_EXPLICIT",
            {}
        )

    # --------------------------------------------------------------
    # Build verified candidate record
    # --------------------------------------------------------------

    candidate = {

        "gbif_key":
            row.get("key"),

        "occurrenceID":
            occurrence_id,

        "datasetKey":
            dataset_key,

        "datasetName":
            dataset_name,

        "publishingOrgKey":
            row.get(
                "publishingOrgKey"
            ),

        "scientificName":
            scientific_name,

        "acceptedScientificName":
            row.get(
                "acceptedScientificName"
            ),

        "genus":
            row.get(
                "genus"
            ),

        "species":
            row.get(
                "species"
            ),

        "taxonRank":
            row.get(
                "taxonRank"
            ),

        "basisOfRecord":
            row.get(
                "basisOfRecord"
            ),

        "occurrenceStatus":
            "ABSENT",

        "individualCount":
            individual_count,

        "latitude":
            lat,

        "longitude":
            lon,

        "coordinateUncertaintyInMeters":
            row.get(
                "coordinateUncertaintyInMeters"
            ),

        "eventDate":
            event_date.isoformat(),

        "year":
            row.get(
                "year"
            ),

        "month":
            row.get(
                "month"
            ),

        "day":
            row.get(
                "day"
            ),

        "eventID":
            row.get(
                "eventID"
            ),

        "parentEventID":
            row.get(
                "parentEventID"
            ),

        "samplingProtocol":
            row.get(
                "samplingProtocol"
            ),

        "samplingEffort":
            row.get(
                "samplingEffort"
            ),

        "sampleSizeValue":
            row.get(
                "sampleSizeValue"
            ),

        "sampleSizeUnit":
            row.get(
                "sampleSizeUnit"
            ),

        "occurrenceRemarks":
            row.get(
                "occurrenceRemarks"
            ),

        "locationRemarks":
            row.get(
                "locationRemarks"
            ),

        "recordedBy":
            row.get(
                "recordedBy"
            ),

        "identifiedBy":
            row.get(
                "identifiedBy"
            ),

        "references":
            row.get(
                "references"
            ),

        "license":
            row.get(
                "license"
            ),

        "country":
            row.get(
                "country"
            ),

        "countryCode":
            row.get(
                "countryCode"
            ),

        "locality":
            row.get(
                "locality"
            ),

        "stateProvince":
            row.get(
                "stateProvince"
            ),

        "waterBody":
            row.get(
                "waterBody"
            ),

        "habitat":
            row.get(
                "habitat"
            ),

        "depth":
            row.get(
                "depth"
            ),

        "geodeticDatum":
            row.get(
                "geodeticDatum"
            ),

        "_verification":
            "EXPLICIT_GBIF_ABSENT",

        "_verified_by":
            "SARGAWATCH_STEP_46",

        "_record_key":
            record_key,
    }

    return (
        True,
        "VALID_EXPLICIT_ABSENCE",
        candidate,
    )


# ======================================================================
# QUERY ONE TAXON
# ======================================================================

def search_taxon(
    taxon_name,
    existing_keys,
    query_log,
    accepted_records,
    seen_keys,
):

    banner(
        f"GBIF SEARCH: {taxon_name}"
    )

    total_retrieved = 0

    total_candidates = 0

    total_new = 0

    for page_number in range(
        1,
        MAX_PAGES_PER_QUERY + 1,
    ):

        offset = (
            (page_number - 1)
            *
            GBIF_PAGE_SIZE
        )

        params = build_query(
            taxon_name,
            offset,
        )

        print(
            f"[QUERY] page={page_number} "
            f"offset={offset}"
        )

        payload, status, request_url = (
            request_gbif(
                params
            )
        )

        query_log.append(
            {
                "taxon":
                    taxon_name,

                "page":
                    page_number,

                "offset":
                    offset,

                "limit":
                    GBIF_PAGE_SIZE,

                "status":
                    status,

                "request_url":
                    request_url,

                "timestamp_utc":
                    utc_now(),
            }
        )

        if status != "SUCCESS":

            print(
                "[FAILED] GBIF query."
            )

            break

        results = payload.get(
            "results",
            []
        )

        count = payload.get(
            "count",
            0
        )

        returned = len(
            results
        )

        total_retrieved += returned

        print(
            f"[RESPONSE] rows={returned} "
            f"total_available={count}"
        )

        if returned == 0:
            break

        for row in results:

            total_candidates += 1

            (
                accepted,
                reason,
                candidate,
            ) = classify_record(
                row,
                existing_keys,
            )

            if not accepted:

                continue

            record_key = candidate[
                "_record_key"
            ]

            if not record_key:

                continue

            if record_key in seen_keys:

                continue

            seen_keys.add(
                record_key
            )

            accepted_records.append(
                candidate
            )

            total_new += 1

            print(
                f"[NEW VERIFIED CANDIDATE] "
                f"gbif={candidate['gbif_key']} "
                f"date={candidate['eventDate']} "
                f"lat={candidate['latitude']} "
                f"lon={candidate['longitude']} "
                f"dataset={candidate['datasetName']}"
            )

            if (
                len(
                    accepted_records
                )
                >= TARGET_NEW_CANDIDATES
            ):

                print(
                    "[STOP] Target number of "
                    "new candidates reached."
                )

                return {
                    "retrieved":
                        total_retrieved,

                    "rows_examined":
                        total_candidates,

                    "new_candidates":
                        total_new,
                }

        # --------------------------------------------------------------
        # GBIF pagination safety
        # --------------------------------------------------------------

        if (
            returned
            < GBIF_PAGE_SIZE
        ):

            break

        if (
            offset
            + returned
            >= count
        ):

            break

        time.sleep(
            REQUEST_DELAY_SECONDS
        )

    print(
        f"[SUMMARY] retrieved={total_retrieved} "
        f"examined={total_candidates} "
        f"new={total_new}"
    )

    return {
        "retrieved":
            total_retrieved,

        "rows_examined":
            total_candidates,

        "new_candidates":
            total_new,
    }


# ======================================================================
# SPATIAL / DUPLICATE AUDIT
# ======================================================================

def audit_candidates(
    candidates,
):

    banner(
        "4. INDEPENDENT NEGATIVE-CANDIDATE AUDIT"
    )

    if not candidates:

        print(
            "[INFO] No new explicit absence candidates."
        )

        return (
            pd.DataFrame(),
            0,
        )

    df = pd.DataFrame(
        candidates
    )

    # --------------------------------------------------------------
    # Normalize dates
    # --------------------------------------------------------------

    df["_parsed_event_date"] = (
        df["eventDate"]
        .apply(parse_date)
    )

    # --------------------------------------------------------------
    # Coordinate audit
    # --------------------------------------------------------------

    df["_valid_coordinates"] = (
        df["latitude"].apply(
            safe_float
        )
        .notna()
        &
        df["longitude"].apply(
            safe_float
        ).notna()
        &
        df["latitude"].apply(
            safe_float
        ).between(
            MIN_LAT,
            MAX_LAT,
        )
        &
        df["longitude"].apply(
            safe_float
        ).between(
            MIN_LON,
            MAX_LON,
        )
    )

    # --------------------------------------------------------------
    # Date audit
    # --------------------------------------------------------------

    df["_valid_event_date"] = (
        df["_parsed_event_date"]
        .notna()
    )

    # --------------------------------------------------------------
    # Explicit absence audit
    # --------------------------------------------------------------

    df["_explicit_absent"] = (
        df["occurrenceStatus"]
        .apply(
            is_explicit_absent
        )
    )

    # --------------------------------------------------------------
    # Taxon audit
    # --------------------------------------------------------------

    df["_sargassum_related"] = (
        df.apply(
            is_sargassum_related,
            axis=1,
        )
    )

    # --------------------------------------------------------------
    # Dataset identity audit
    # --------------------------------------------------------------

    df["_dataset_identity_valid"] = (
        df["datasetKey"]
        .notna()
        &
        (
            df["datasetKey"]
            .astype(str)
            .str.strip()
            != ""
        )
        &
        df["datasetName"]
        .notna()
        &
        (
            df["datasetName"]
            .astype(str)
            .str.strip()
            != ""
        )
    )

    # --------------------------------------------------------------
    # Final verified status
    # --------------------------------------------------------------

    df["_verified_candidate"] = (
        df["_explicit_absent"]
        &
        df["_sargassum_related"]
        &
        df["_valid_coordinates"]
        &
        df["_valid_event_date"]
        &
        df["_dataset_identity_valid"]
    )

    duplicate_key_mask = (
        df["_record_key"]
        .duplicated(
            keep=False
        )
    )

    df["_duplicate_record"] = (
        duplicate_key_mask
    )

    verified_count = int(
        df["_verified_candidate"]
        .sum()
    )

    print(
        f"Candidate rows received : {len(df)}"
    )

    print(
        f"Explicit ABSENT          : "
        f"{int(df['_explicit_absent'].sum())}"
    )

    print(
        f"Sargassum related        : "
        f"{int(df['_sargassum_related'].sum())}"
    )

    print(
        f"Valid coordinates        : "
        f"{int(df['_valid_coordinates'].sum())}"
    )

    print(
        f"Valid event dates        : "
        f"{int(df['_valid_event_date'].sum())}"
    )

    print(
        f"Dataset identity valid   : "
        f"{int(df['_dataset_identity_valid'].sum())}"
    )

    print(
        f"Verified candidates      : "
        f"{verified_count}"
    )

    return (
        df,
        verified_count,
    )


# ======================================================================
# NEAREST POSITIVE AUDIT
# ======================================================================
#
# This distance is INFORMATIONAL ONLY.
#
# It is NOT used to reject the negative candidate and does not create
# a negative label.
# ======================================================================

def calculate_nearest_positive_distance(
    candidates_df,
    positive_df,
):

    if (
        candidates_df.empty
        or
        positive_df is None
        or
        positive_df.empty
    ):

        return candidates_df

    positive_lat_col = find_column(
        positive_df,
        [
            "latitude",
            "decimalLatitude",
            "lat",
        ],
    )

    positive_lon_col = find_column(
        positive_df,
        [
            "longitude",
            "decimalLongitude",
            "lon",
        ],
    )

    if (
        positive_lat_col is None
        or
        positive_lon_col is None
    ):

        return candidates_df

    positive_points = []

    for _, row in positive_df.iterrows():

        lat = safe_float(
            row[
                positive_lat_col
            ]
        )

        lon = safe_float(
            row[
                positive_lon_col
            ]
        )

        if pd.notna(lat) and pd.notna(lon):

            positive_points.append(
                (
                    lat,
                    lon,
                )
            )

    if not positive_points:
        return candidates_df

    nearest_distances = []

    for _, row in candidates_df.iterrows():

        lat = safe_float(
            row["latitude"]
        )

        lon = safe_float(
            row["longitude"]
        )

        if (
            pd.isna(lat)
            or
            pd.isna(lon)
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
                p_lon,
            )
            for p_lat, p_lon in positive_points
        ]

        distances = [
            value
            for value in distances
            if pd.notna(value)
        ]

        if distances:

            nearest_distances.append(
                min(
                    distances
                )
            )

        else:

            nearest_distances.append(
                np.nan
            )

    candidates_df[
        "distance_to_nearest_positive_km"
    ] = nearest_distances

    return candidates_df


# ======================================================================
# BUILD FINAL CANDIDATE TABLE
# ======================================================================

def build_final_candidate_table(
    audit_df,
):

    banner(
        "5. BUILDING FINAL VERIFIED NEGATIVE CANDIDATES"
    )

    if audit_df.empty:

        return pd.DataFrame()

    verified = audit_df.loc[
        audit_df[
            "_verified_candidate"
        ]
    ].copy()

    # --------------------------------------------------------------
    # One row per GBIF record.
    # --------------------------------------------------------------

    verified = verified.drop_duplicates(
        subset=[
            "_record_key"
        ],
        keep="first",
    )

    # --------------------------------------------------------------
    # Explicit candidate-level scientific fields
    # --------------------------------------------------------------

    verified[
        "sargassum_label"
    ] = 0

    verified[
        "negative_evidence_type"
    ] = "EXPLICIT_GBIF_ABSENT"

    verified[
        "negative_verification"
    ] = "STEP46_EXPLICIT_ABSENCE"

    verified[
        "environmental_recovery_status"
    ] = "NOT_YET_PERFORMED"

    verified[
        "ml_ready"
    ] = False

    # --------------------------------------------------------------
    # Remove internal columns
    # --------------------------------------------------------------

    keep_columns = [
        "gbif_key",
        "occurrenceID",
        "datasetKey",
        "datasetName",
        "publishingOrgKey",
        "scientificName",
        "acceptedScientificName",
        "genus",
        "species",
        "taxonRank",
        "basisOfRecord",
        "occurrenceStatus",
        "individualCount",
        "latitude",
        "longitude",
        "coordinateUncertaintyInMeters",
        "eventDate",
        "year",
        "month",
        "day",
        "eventID",
        "parentEventID",
        "samplingProtocol",
        "samplingEffort",
        "sampleSizeValue",
        "sampleSizeUnit",
        "occurrenceRemarks",
        "locationRemarks",
        "recordedBy",
        "identifiedBy",
        "references",
        "license",
        "country",
        "countryCode",
        "locality",
        "stateProvince",
        "waterBody",
        "habitat",
        "depth",
        "geodeticDatum",
        "distance_to_nearest_positive_km",
        "sargassum_label",
        "negative_evidence_type",
        "negative_verification",
        "environmental_recovery_status",
        "ml_ready",
    ]

    keep_columns = [
        column
        for column in keep_columns
        if column in verified.columns
    ]

    verified = verified[
        keep_columns
    ].copy()

    print(
        f"Final new verified candidates: "
        f"{len(verified)}"
    )

    return verified


# ======================================================================
# REPORT
# ======================================================================

def build_report(
    query_log,
    audit_df,
    final_candidates,
):

    report_rows = []

    report_rows.append(
        {
            "metric":
                "gbif_queries",
            "value":
                len(query_log),
            "status":
                "INFO",
        }
    )

    report_rows.append(
        {
            "metric":
                "raw_candidate_rows",
            "value":
                (
                    len(audit_df)
                    if audit_df is not None
                    else 0
                ),
            "status":
                "INFO",
        }
    )

    if audit_df is not None and not audit_df.empty:

        report_rows.extend(
            [
                {
                    "metric":
                        "explicit_absent",
                    "value":
                        int(
                            audit_df[
                                "_explicit_absent"
                            ].sum()
                        ),
                    "status":
                        "PASS",
                },
                {
                    "metric":
                        "sargassum_related",
                    "value":
                        int(
                            audit_df[
                                "_sargassum_related"
                            ].sum()
                        ),
                    "status":
                        "PASS",
                },
                {
                    "metric":
                        "valid_coordinates",
                    "value":
                        int(
                            audit_df[
                                "_valid_coordinates"
                            ].sum()
                        ),
                    "status":
                        "PASS",
                },
                {
                    "metric":
                        "valid_event_dates",
                    "value":
                        int(
                            audit_df[
                                "_valid_event_date"
                            ].sum()
                        ),
                    "status":
                        "PASS",
                },
                {
                    "metric":
                        "dataset_identity_valid",
                    "value":
                        int(
                            audit_df[
                                "_dataset_identity_valid"
                            ].sum()
                        ),
                    "status":
                        "PASS",
                },
                {
                    "metric":
                        "verified_candidates",
                    "value":
                        int(
                            audit_df[
                                "_verified_candidate"
                            ].sum()
                        ),
                    "status":
                        "PASS",
                },
            ]
        )

    final_count = (
        len(final_candidates)
        if final_candidates is not None
        else 0
    )

    report_rows.append(
        {
            "metric":
                "new_verified_negative_candidates",
            "value":
                final_count,
            "status":
                (
                    "PASS"
                    if final_count > 0
                    else "BLOCKED"
                ),
        }
    )

    report_rows.append(
        {
            "metric":
                "ml_training",
            "value":
                "NOT_PERFORMED",
            "status":
                "SAFE",
        }
    )

    return pd.DataFrame(
        report_rows
    )


# ======================================================================
# MAIN
# ======================================================================

def main():

    banner(
        "SARGAWATCH STEP 46\n"
        "INDEPENDENT VERIFIED NEGATIVE ACQUISITION"
    )

    print(
        f"""
SCIENTIFIC SAFETY MODE

  Explicit GBIF ABSENT only
  No missing-data negatives
  No no-record negatives
  No zero-count-only negatives
  No random negatives
  No synthetic negatives

  Real coordinates required
  Real event date required
  Real dataset identity required
  Sargassum-related taxon required

  Existing Step 42.3 negatives are excluded

PROJECT REGION
  Latitude : {MIN_LAT} to {MAX_LAT}
  Longitude: {MIN_LON} to {MAX_LON}

TARGET
  New explicit-absence candidates:
      {TARGET_NEW_CANDIDATES}

ML TRAINING
  NOT PERFORMED IN STEP 46
"""
    )

    # ==================================================================
    # 1. EXISTING NEGATIVES
    # ==================================================================

    existing_negative_keys = (
        load_existing_negative_keys()
    )

    # ==================================================================
    # 2. POSITIVE DATA
    # ==================================================================

    positive_df = load_positive_data()

    if positive_df is not None:

        print(
            f"[INFO] Step 39 positive rows loaded: "
            f"{len(positive_df)}"
        )

    # ==================================================================
    # 3. GBIF SEARCH
    # ==================================================================

    banner(
        "2. SEARCHING GBIF FOR NEW EXPLICIT ABSENCE"
    )

    accepted_records = []

    seen_keys = set(
        existing_negative_keys
    )

    query_log = []

    search_summaries = []

    for taxon_name in SEARCH_TAXA:

        if len(
            accepted_records
        ) >= TARGET_NEW_CANDIDATES:

            break

        summary = search_taxon(
            taxon_name=taxon_name,
            existing_keys=existing_negative_keys,
            query_log=query_log,
            accepted_records=accepted_records,
            seen_keys=seen_keys,
        )

        search_summaries.append(
            {
                "taxon":
                    taxon_name,

                **summary,
            }
        )

    print()
    print(
        f"NEW explicit absence candidates found: "
        f"{len(accepted_records)}"
    )

    # ==================================================================
    # 4. AUDIT
    # ==================================================================

    audit_df, verified_count = (
        audit_candidates(
            accepted_records
        )
    )

    # ==================================================================
    # 5. NEAREST POSITIVE DISTANCE
    # ==================================================================

    if not audit_df.empty:

        audit_df = (
            calculate_nearest_positive_distance(
                audit_df,
                positive_df,
            )
        )

    # ==================================================================
    # 6. FINAL CANDIDATES
    # ==================================================================

    final_candidates = (
        build_final_candidate_table(
            audit_df
        )
    )

    # ==================================================================
    # 7. REPORT
    # ==================================================================

    report_df = build_report(
        query_log,
        audit_df,
        final_candidates,
    )

    # ==================================================================
    # 8. SAVE
    # ==================================================================

    banner(
        "6. SAVING STEP 46 OUTPUTS"
    )

    final_candidates.to_csv(
        OUTPUT_CANDIDATES_FILE,
        index=False,
    )

    print(
        f"[SAVED] {OUTPUT_CANDIDATES_FILE}"
    )

    if audit_df.empty:

        pd.DataFrame().to_csv(
            OUTPUT_AUDIT_FILE,
            index=False,
        )

    else:

        audit_save = audit_df.copy()

        audit_save.to_csv(
            OUTPUT_AUDIT_FILE,
            index=False,
        )

    print(
        f"[SAVED] {OUTPUT_AUDIT_FILE}"
    )

    pd.DataFrame(
        query_log
    ).to_csv(
        OUTPUT_QUERY_LOG_FILE,
        index=False,
    )

    print(
        f"[SAVED] {OUTPUT_QUERY_LOG_FILE}"
    )

    report_df.to_csv(
        PROCESSED_DIR
        / "step46_negative_acquisition_report.csv",
        index=False,
    )

    print(
        f"[SAVED] "
        f"{PROCESSED_DIR / 'step46_negative_acquisition_report.csv'}"
    )

    # ==================================================================
    # 9. STATUS
    # ==================================================================

    positive_count = (
        len(positive_df)
        if positive_df is not None
        else 0
    )

    status = {

        "step":
            46,

        "step_name":
            "INDEPENDENT VERIFIED NEGATIVE ACQUISITION",

        "timestamp_utc":
            utc_now(),

        "search_region":
            {
                "min_lat":
                    MIN_LAT,

                "max_lat":
                    MAX_LAT,

                "min_lon":
                    MIN_LON,

                "max_lon":
                    MAX_LON,
            },

        "search_taxa":
            SEARCH_TAXA,

        "gbif_api":
            GBIF_API,

        "existing_verified_negative_keys_excluded":
            len(
                existing_negative_keys
            ),

        "positive_reference_records":
            positive_count,

        "raw_verified_candidates":
            len(
                accepted_records
            ),

        "final_new_verified_candidates":
            len(
                final_candidates
            ),

        "search_summaries":
            search_summaries,

        "scientific_safety":
            {
                "explicit_absent_required":
                    True,

                "missing_data_used_as_negative":
                    False,

                "no_record_used_as_negative":
                    False,

                "zero_count_only_used_as_negative":
                    False,

                "random_negatives":
                    False,

                "synthetic_negatives":
                    False,

                "threshold_negatives":
                    False,

                "environmental_values_created":
                    False,

                "imputation":
                    False,

                "interpolation":
                    False,

                "spatial_averaging":
                    False,

                "distance_expanded":
                    False,

                "step39_modified":
                    False,

                "step42_3_modified":
                    False,

                "ml_training":
                    False,
            },

        "outputs":
            {
                "candidates":
                    str(
                        OUTPUT_CANDIDATES_FILE
                    ),

                "audit":
                    str(
                        OUTPUT_AUDIT_FILE
                    ),

                "query_log":
                    str(
                        OUTPUT_QUERY_LOG_FILE
                    ),

                "report":
                    str(
                        PROCESSED_DIR
                        / "step46_negative_acquisition_report.csv"
                    ),

                "status":
                    str(
                        OUTPUT_STATUS_FILE
                    ),
            },
    }

    with open(
        OUTPUT_STATUS_FILE,
        "w",
        encoding="utf-8",
    ) as handle:

        json.dump(
            status,
            handle,
            indent=2,
            default=str,
        )

    print(
        f"[SAVED] {OUTPUT_STATUS_FILE}"
    )

    # ==================================================================
    # FINAL STATUS
    # ==================================================================

    banner(
        "STEP 46 FINAL SCIENTIFIC STATUS"
    )

    print(
        f"Existing verified negatives : "
        f"{len(existing_negative_keys)} identifiers excluded"
    )

    print(
        f"New explicit ABSENT candidates: "
        f"{len(final_candidates)}"
    )

    print()

    print(
        "Explicit ABSENT required      : YES"
    )

    print(
        "No-record -> negative         : NO"
    )

    print(
        "Missing-data -> negative      : NO"
    )

    print(
        "Zero-count-only -> negative   : NO"
    )

    print(
        "Synthetic negatives           : NO"
    )

    print(
        "Random negatives              : NO"
    )

    print(
        "Environmental values created : NO"
    )

    print(
        "15 km distance expanded       : NO"
    )

    print(
        "ML training                   : NO"
    )

    if len(final_candidates) > 0:

        print()
        print(
            "RESULT: NEW VERIFIED EXPLICIT "
            "ABSENCE CANDIDATES FOUND"
        )

        print()
        print(
            "NEXT:"
        )

        print(
            "Use these candidates for the next "
            "real environmental recovery step."
        )

    else:

        print()
        print(
            "RESULT: NO NEW EXPLICIT ABSENCE "
            "CANDIDATES FOUND"
        )

        print()
        print(
            "The negative-label acquisition blocker "
            "remains unresolved."
        )

        print(
            "Do NOT create negatives from missing "
            "records or zero search results."
        )

    print()
    print(
        "=" * 70
    )

    print(
        "STEP 46 COMPLETE"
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
            "[STOPPED] Step 46 interrupted."
        )

        sys.exit(1)

    except Exception as exc:

        print()
        print(
            "[ERROR] Step 46 failed:"
        )

        print(
            str(exc)
        )

        sys.exit(1)