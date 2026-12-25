"""
======================================================================
SARGAWATCH STEP 47
SAMPLING-EVENT NEGATIVE ACQUISITION
======================================================================

PURPOSE
-------
Search GBIF sampling-event context for ADDITIONAL scientifically
usable negative candidates.

IMPORTANT:
This step DOES NOT create negative labels.

A sampling event is only a CANDIDATE when:

    1. It comes from a real GBIF record.
    2. It has real event/sampling context.
    3. It belongs to the project region.
    4. A related GBIF record explicitly states:
           occurrenceStatus = ABSENT
    5. The record is Sargassum-related.
    6. Real coordinates are available.
    7. A real event date is available.
    8. Dataset/source identity is available.
    9. It is not one of the already verified Step 42.3 negatives.

CRITICAL SCIENTIFIC RULES
--------------------------
1. "No Sargassum occurrence" is NOT absence.
2. A sampling event with zero returned Sargassum records is NOT
   converted to a negative.
3. individualCount = 0 alone is NOT sufficient here.
4. Explicit occurrenceStatus = ABSENT is required.
5. Missing records are never negative.
6. Random negatives are never created.
7. Synthetic negatives are never created.
8. Environmental thresholds are never used.
9. Distance expansion is never used.
10. Existing positives are never modified.
11. Existing verified negatives are never modified.
12. No environmental values are filled here.
13. No labels are written as final ML labels.
14. No ML training occurs here.

WORKFLOW
--------
Step 39
    verified positive environmental data
        |
Step 42.3
    two verified explicit negatives
        |
Step 46
    no additional direct explicit negatives found
        |
Step 47  <-- THIS SCRIPT
    discover sampling-event context
        |
    inspect related event records
        |
    accept ONLY explicit ABSENT records
        |
Step 48
    verify new candidates
        |
Step 49
    recover real environmental features
        |
Step 50
    final ML assembly
        |
Step 51
    ML training

PROJECT REGION
--------------
Latitude:
    -40 to +30

Longitude:
    40 to 120

GBIF API
--------
https://api.gbif.org/v1/occurrence/search

OUTPUTS
-------
processed_data/
    step47_sampling_event_negative_candidates.csv

    step47_sampling_event_audit.csv

    step47_sampling_event_query_log.csv

    step47_sampling_event_report.csv

    step47_sampling_event_status.json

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

OUTPUT_CANDIDATE_FILE = (
    PROCESSED_DIR
    / "step47_sampling_event_negative_candidates.csv"
)

OUTPUT_AUDIT_FILE = (
    PROCESSED_DIR
    / "step47_sampling_event_audit.csv"
)

OUTPUT_QUERY_LOG_FILE = (
    PROCESSED_DIR
    / "step47_sampling_event_query_log.csv"
)

OUTPUT_REPORT_FILE = (
    PROCESSED_DIR
    / "step47_sampling_event_report.csv"
)

OUTPUT_STATUS_FILE = (
    PROCESSED_DIR
    / "step47_sampling_event_status.json"
)


# ======================================================================
# PROJECT REGION
# ======================================================================

MIN_LAT = -40.0
MAX_LAT = 30.0

MIN_LON = 40.0
MAX_LON = 120.0


# ======================================================================
# GBIF CONFIGURATION
# ======================================================================

GBIF_API = (
    "https://api.gbif.org/v1/occurrence/search"
)

REQUEST_TIMEOUT_SECONDS = 60

MAX_REQUEST_RETRIES = 3

REQUEST_DELAY_SECONDS = 0.20

GBIF_PAGE_SIZE = 300

MAX_PAGES_PER_TAXON = 10

# Maximum number of event records we will inspect.
MAX_EVENT_CONTEXT_RECORDS = 500

# Maximum number of explicit candidates to keep.
TARGET_CANDIDATES = 50


# ======================================================================
# SEARCH TAXA
# ======================================================================

SEARCH_TAXA = [
    "Sargassum",
    "Sargassum natans",
    "Sargassum fluitans",
]


# ======================================================================
# FIELDS
# ======================================================================

SEARCH_FIELDS = [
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

    except (
        TypeError,
        ValueError,
    ):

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


def is_inside_region(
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


def find_column(
    df,
    candidates,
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


def is_sargassum_related(row):

    fields = [
        row.get(
            "scientificName",
            ""
        ),

        row.get(
            "acceptedScientificName",
            ""
        ),

        row.get(
            "genus",
            ""
        ),

        row.get(
            "species",
            ""
        ),
    ]

    for value in fields:

        text = (
            str(value)
            .strip()
            .lower()
        )

        if "sargassum" in text:
            return True

    return False


def build_record_key(row):

    gbif_key = row.get(
        "key"
    )

    if pd.notna(gbif_key):

        text = str(
            gbif_key
        ).strip()

        if text:

            return (
                "GBIF_KEY:"
                + text
            )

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

            return (
                "OCCURRENCE_ID:"
                + text
            )

    return ""


# ======================================================================
# LOAD EXISTING VERIFIED NEGATIVES
# ======================================================================

def load_existing_negative_keys():

    banner(
        "1. LOADING EXISTING VERIFIED NEGATIVES"
    )

    keys = set()

    if not STEP42_3_FILE.exists():

        print(
            "[WARNING] Step 42.3 negative file not found."
        )

        return keys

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

    if id_col is not None:

        for value in df[id_col]:

            if pd.notna(value):

                text = str(
                    value
                ).strip()

                if text:

                    keys.add(
                        "GBIF_KEY:"
                        + text
                    )

    if occurrence_col is not None:

        for value in df[
            occurrence_col
        ]:

            if pd.notna(value):

                text = str(
                    value
                ).strip()

                if text:

                    keys.add(
                        "OCCURRENCE_ID:"
                        + text
                    )

    print(
        f"Existing negative identifiers: "
        f"{len(keys)}"
    )

    return keys


# ======================================================================
# LOAD STEP 39 POSITIVES
# ======================================================================

def load_step39():

    if not STEP39_FILE.exists():

        print(
            "[WARNING] Step 39 not found."
        )

        return None

    try:

        df = pd.read_csv(
            STEP39_FILE,
            low_memory=False,
        )

    except Exception as exc:

        print(
            f"[WARNING] Step 39 load failed: "
            f"{exc}"
        )

        return None

    return df


# ======================================================================
# GBIF REQUEST
# ======================================================================

def gbif_request(
    params,
):

    headers = {
        "User-Agent":
            "SARGAWATCH/1.0 "
            "sampling-event-negative-acquisition"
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
# BASE SEARCH:
# FIND SARGASSUM RECORDS WITH EVENT CONTEXT
# ======================================================================

def search_sargassum_event_context(
    taxon_name,
    query_log,
):

    banner(
        f"2. EVENT-CONTEXT SEARCH: {taxon_name}"
    )

    records = []

    for page in range(
        1,
        MAX_PAGES_PER_TAXON + 1,
    ):

        offset = (
            (page - 1)
            * GBIF_PAGE_SIZE
        )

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

            "limit":
                GBIF_PAGE_SIZE,

            "offset":
                offset,

            "fields":
                ",".join(
                    SEARCH_FIELDS
                ),
        }

        print(
            f"[QUERY] page={page} "
            f"offset={offset}"
        )

        payload, status, request_url = (
            gbif_request(
                params
            )
        )

        query_log.append(
            {
                "stage":
                    "EVENT_CONTEXT_SEARCH",

                "taxon":
                    taxon_name,

                "page":
                    page,

                "offset":
                    offset,

                "event_id":
                    "",

                "status":
                    status,

                "request_url":
                    request_url,

                "timestamp_utc":
                    utc_now(),
            }
        )

        if status != "SUCCESS":

            break

        results = payload.get(
            "results",
            []
        )

        total = payload.get(
            "count",
            0
        )

        print(
            f"[RESPONSE] rows={len(results)} "
            f"total={total}"
        )

        if not results:
            break

        for row in results:

            event_id = row.get(
                "eventID"
            )

            parent_event_id = row.get(
                "parentEventID"
            )

            sampling_protocol = row.get(
                "samplingProtocol"
            )

            sampling_effort = row.get(
                "samplingEffort"
            )

            event_date = parse_date(
                row.get(
                    "eventDate"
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

            # ----------------------------------------------------------
            # We are looking only for actual survey/event context.
            # A normal occurrence without event context is not enough.
            # ----------------------------------------------------------

            has_event_context = (
                (
                    pd.notna(event_id)
                    and
                    str(
                        event_id
                    ).strip()
                    != ""
                )
                or
                (
                    pd.notna(parent_event_id)
                    and
                    str(
                        parent_event_id
                    ).strip()
                    != ""
                )
            )

            has_sampling_context = (
                (
                    pd.notna(
                        sampling_protocol
                    )
                    and
                    str(
                        sampling_protocol
                    ).strip()
                    != ""
                )
                or
                (
                    pd.notna(
                        sampling_effort
                    )
                    and
                    str(
                        sampling_effort
                    ).strip()
                    != ""
                )
            )

            if not has_event_context:
                continue

            if not has_sampling_context:

                # Keep event records even if samplingProtocol is
                # missing, because eventID itself can be useful.
                pass

            if pd.isna(event_date):
                continue

            if not is_inside_region(
                lat,
                lon,
            ):
                continue

            record = {
                "gbif_key":
                    row.get("key"),

                "datasetKey":
                    row.get("datasetKey"),

                "datasetName":
                    row.get("datasetName"),

                "scientificName":
                    row.get("scientificName"),

                "acceptedScientificName":
                    row.get(
                        "acceptedScientificName"
                    ),

                "eventID":
                    (
                        str(event_id).strip()
                        if pd.notna(event_id)
                        else ""
                    ),

                "parentEventID":
                    (
                        str(
                            parent_event_id
                        ).strip()
                        if pd.notna(
                            parent_event_id
                        )
                        else ""
                    ),

                "samplingProtocol":
                    sampling_protocol,

                "samplingEffort":
                    sampling_effort,

                "sampleSizeValue":
                    row.get(
                        "sampleSizeValue"
                    ),

                "sampleSizeUnit":
                    row.get(
                        "sampleSizeUnit"
                    ),

                "eventDate":
                    event_date.isoformat(),

                "latitude":
                    lat,

                "longitude":
                    lon,

                "basisOfRecord":
                    row.get(
                        "basisOfRecord"
                    ),

                "occurrenceStatus":
                    normalize_status(
                        row.get(
                            "occurrenceStatus"
                        )
                    ),
            }

            records.append(
                record
            )

            if len(records) >= (
                MAX_EVENT_CONTEXT_RECORDS
            ):

                print(
                    "[STOP] Event-context "
                    "record limit reached."
                )

                return records

        if (
            len(results)
            < GBIF_PAGE_SIZE
        ):
            break

        if (
            offset
            + len(results)
            >= total
        ):
            break

        time.sleep(
            REQUEST_DELAY_SECONDS
        )

    print(
        f"[EVENT CONTEXT] retained records: "
        f"{len(records)}"
    )

    return records


# ======================================================================
# EXTRACT UNIQUE EVENT IDENTIFIERS
# ======================================================================

def build_event_index(
    context_records,
):

    banner(
        "3. BUILDING UNIQUE SAMPLING-EVENT INDEX"
    )

    events = {}

    for record in context_records:

        event_id = str(
            record.get(
                "eventID",
                ""
            )
        ).strip()

        parent_event_id = str(
            record.get(
                "parentEventID",
                ""
            )
        ).strip()

        # Prefer eventID.
        # If absent, use parentEventID.
        if event_id:

            event_key = (
                "EVENT_ID:"
                + event_id
            )

        elif parent_event_id:

            event_key = (
                "PARENT_EVENT_ID:"
                + parent_event_id
            )

        else:

            continue

        if event_key not in events:

            events[
                event_key
            ] = {
                "event_key":
                    event_key,

                "eventID":
                    event_id,

                "parentEventID":
                    parent_event_id,

                "datasetKey":
                    record.get(
                        "datasetKey"
                    ),

                "datasetName":
                    record.get(
                        "datasetName"
                    ),

                "eventDate":
                    record.get(
                        "eventDate"
                    ),

                "latitude":
                    record.get(
                        "latitude"
                    ),

                "longitude":
                    record.get(
                        "longitude"
                    ),

                "samplingProtocol":
                    record.get(
                        "samplingProtocol"
                    ),

                "samplingEffort":
                    record.get(
                        "samplingEffort"
                    ),
            }

    event_records = list(
        events.values()
    )

    print(
        f"Unique event contexts found: "
        f"{len(event_records)}"
    )

    return event_records


# ======================================================================
# QUERY AN EVENT FOR EXPLICIT ABSENCE
# ======================================================================

def query_event_for_explicit_absence(
    event_record,
    query_log,
):

    event_id = (
        event_record[
            "eventID"
        ]
    )

    parent_event_id = (
        event_record[
            "parentEventID"
        ]
    )

    query_identifier = (
        event_id
        if event_id
        else parent_event_id
    )

    if not query_identifier:

        return []

    # --------------------------------------------------------------
    # We query only explicit occurrenceStatus=absent.
    # --------------------------------------------------------------

    params = {

        "occurrenceStatus":
            "absent",

        "eventID":
            query_identifier,

        "limit":
            GBIF_PAGE_SIZE,

        "offset":
            0,

        "fields":
            ",".join(
                SEARCH_FIELDS
            ),
    }

    print(
        f"[EVENT QUERY] "
        f"{query_identifier}"
    )

    payload, status, request_url = (
        gbif_request(
            params
        )
    )

    query_log.append(
        {
            "stage":
                "EVENT_ABSENCE_SEARCH",

            "taxon":
                "",

            "page":
                1,

            "offset":
                0,

            "event_id":
                query_identifier,

            "status":
                status,

            "request_url":
                request_url,

            "timestamp_utc":
                utc_now(),
        }
    )

    if status != "SUCCESS":

        return []

    results = payload.get(
        "results",
        []
    )

    if not results:

        print(
            "[EVENT RESULT] "
            "No explicit ABSENT record."
        )

        return []

    print(
        f"[EVENT RESULT] "
        f"explicit records={len(results)}"
    )

    return results


# ======================================================================
# VERIFY EVENT ABSENCE RECORD
# ======================================================================

def verify_absence_record(
    row,
    event_record,
    existing_keys,
):

    # --------------------------------------------------------------
    # 1. Explicit status
    # --------------------------------------------------------------

    if not is_explicit_absent(
        row.get(
            "occurrenceStatus"
        )
    ):

        return (
            False,
            "NOT_EXPLICIT_ABSENT",
            {}
        )

    # --------------------------------------------------------------
    # 2. Sargassum taxon
    # --------------------------------------------------------------

    if not is_sargassum_related(
        row
    ):

        return (
            False,
            "NOT_SARGASSUM_RELATED",
            {}
        )

    # --------------------------------------------------------------
    # 3. Coordinates
    # --------------------------------------------------------------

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

    if not is_inside_region(
        lat,
        lon,
    ):

        return (
            False,
            "INVALID_OR_OUTSIDE_REGION",
            {}
        )

    # --------------------------------------------------------------
    # 4. Event date
    # --------------------------------------------------------------

    event_date = parse_date(
        row.get(
            "eventDate"
        )
    )

    if pd.isna(event_date):

        event_date = parse_date(
            event_record.get(
                "eventDate"
            )
        )

    if pd.isna(event_date):

        return (
            False,
            "MISSING_EVENT_DATE",
            {}
        )

    # --------------------------------------------------------------
    # 5. Dataset identity
    # --------------------------------------------------------------

    dataset_key = row.get(
        "datasetKey"
    )

    dataset_name = row.get(
        "datasetName"
    )

    if (
        pd.isna(dataset_key)
        or
        not str(
            dataset_key
        ).strip()
    ):

        dataset_key = (
            event_record.get(
                "datasetKey"
            )
        )

    if (
        pd.isna(dataset_name)
        or
        not str(
            dataset_name
        ).strip()
    ):

        dataset_name = (
            event_record.get(
                "datasetName"
            )
        )

    if (
        pd.isna(dataset_key)
        or
        not str(
            dataset_key
        ).strip()
    ):

        return (
            False,
            "MISSING_DATASET_KEY",
            {}
        )

    if (
        pd.isna(dataset_name)
        or
        not str(
            dataset_name
        ).strip()
    ):

        return (
            False,
            "MISSING_DATASET_NAME",
            {}
        )

    # --------------------------------------------------------------
    # 6. Existing negative exclusion
    # --------------------------------------------------------------

    record_key = build_record_key(
        row
    )

    if (
        record_key
        and
        record_key in existing_keys
    ):

        return (
            False,
            "ALREADY_VERIFIED_IN_STEP42_3",
            {}
        )

    # --------------------------------------------------------------
    # 7. Event context confirmation
    # --------------------------------------------------------------

    event_id = row.get(
        "eventID"
    )

    parent_event_id = row.get(
        "parentEventID"
    )

    if pd.isna(event_id):

        event_id = event_record.get(
            "eventID"
        )

    if pd.isna(parent_event_id):

        parent_event_id = (
            event_record.get(
                "parentEventID"
            )
        )

    event_id = (
        str(
            event_id
        ).strip()
        if pd.notna(event_id)
        else ""
    )

    parent_event_id = (
        str(
            parent_event_id
        ).strip()
        if pd.notna(
            parent_event_id
        )
        else ""
    )

    if (
        not event_id
        and
        not parent_event_id
    ):

        return (
            False,
            "NO_EVENT_CONTEXT",
            {}
        )

    # --------------------------------------------------------------
    # 8. Build candidate
    # --------------------------------------------------------------

    candidate = {

        "gbif_key":
            row.get(
                "key"
            ),

        "occurrenceID":
            row.get(
                "occurrenceID"
            ),

        "datasetKey":
            dataset_key,

        "datasetName":
            dataset_name,

        "publishingOrgKey":
            row.get(
                "publishingOrgKey"
            ),

        "scientificName":
            row.get(
                "scientificName"
            ),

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
            row.get(
                "individualCount"
            ),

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
            event_id,

        "parentEventID":
            parent_event_id,

        "samplingProtocol":
            (
                row.get(
                    "samplingProtocol"
                )
                if pd.notna(
                    row.get(
                        "samplingProtocol"
                    )
                )
                else event_record.get(
                    "samplingProtocol"
                )
            ),

        "samplingEffort":
            (
                row.get(
                    "samplingEffort"
                )
                if pd.notna(
                    row.get(
                        "samplingEffort"
                    )
                )
                else event_record.get(
                    "samplingEffort"
                )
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

        "negative_evidence_type":
            (
                "EXPLICIT_GBIF_ABSENT_"
                "WITH_SAMPLING_EVENT_CONTEXT"
            ),

        "verification_status":
            "STEP47_CANDIDATE_ONLY",

        "environmental_recovery_status":
            "NOT_PERFORMED",

        "ml_ready":
            False,

        "_record_key":
            record_key,

        "_event_context_key":
            (
                event_id
                if event_id
                else parent_event_id
            ),
    }

    return (
        True,
        "VALID_EVENT_EXPLICIT_ABSENCE",
        candidate,
    )


# ======================================================================
# AUDIT CANDIDATES
# ======================================================================

def audit_candidates(
    candidates,
):

    banner(
        "5. SAMPLING-EVENT NEGATIVE CANDIDATE AUDIT"
    )

    if not candidates:

        print(
            "[INFO] No explicit event-based "
            "negative candidates found."
        )

        return pd.DataFrame()

    df = pd.DataFrame(
        candidates
    )

    df[
        "_explicit_absent"
    ] = (
        df[
            "occurrenceStatus"
        ]
        .apply(
            is_explicit_absent
        )
    )

    df[
        "_valid_coordinates"
    ] = df.apply(
        lambda row:
        is_inside_region(
            safe_float(
                row["latitude"]
            ),
            safe_float(
                row["longitude"]
            ),
        ),
        axis=1,
    )

    df[
        "_valid_event_date"
    ] = (
        df[
            "eventDate"
        ]
        .apply(parse_date)
        .notna()
    )

    df[
        "_has_event_context"
    ] = (
        df["eventID"].astype(str).str.strip()
        .ne("")
        |
        df[
            "parentEventID"
        ].astype(str).str.strip().ne("")
    )

    df[
        "_has_dataset_identity"
    ] = (
        df[
            "datasetKey"
        ].notna()
        &
        df[
            "datasetName"
        ].notna()
        &
        (
            df[
                "datasetKey"
            ]
            .astype(str)
            .str.strip()
            .ne("")
        )
        &
        (
            df[
                "datasetName"
            ]
            .astype(str)
            .str.strip()
            .ne("")
        )
    )

    df[
        "_sargassum_related"
    ] = df.apply(
        is_sargassum_related,
        axis=1,
    )

    df[
        "_duplicate_record"
    ] = df[
        "_record_key"
    ].duplicated(
        keep=False
    )

    df[
        "_verified_candidate"
    ] = (
        df[
            "_explicit_absent"
        ]
        &
        df[
            "_valid_coordinates"
        ]
        &
        df[
            "_valid_event_date"
        ]
        &
        df[
            "_has_event_context"
        ]
        &
        df[
            "_has_dataset_identity"
        ]
        &
        df[
            "_sargassum_related"
        ]
        &
        ~df[
            "_duplicate_record"
        ]
    )

    print(
        f"Raw event-absence records: "
        f"{len(df)}"
    )

    print(
        f"Explicit ABSENT: "
        f"{int(df['_explicit_absent'].sum())}"
    )

    print(
        f"Valid coordinates: "
        f"{int(df['_valid_coordinates'].sum())}"
    )

    print(
        f"Valid dates: "
        f"{int(df['_valid_event_date'].sum())}"
    )

    print(
        f"Event context present: "
        f"{int(df['_has_event_context'].sum())}"
    )

    print(
        f"Dataset identity present: "
        f"{int(df['_has_dataset_identity'].sum())}"
    )

    print(
        f"Sargassum related: "
        f"{int(df['_sargassum_related'].sum())}"
    )

    print(
        f"Verified event candidates: "
        f"{int(df['_verified_candidate'].sum())}"
    )

    return df


# ======================================================================
# BUILD FINAL TABLE
# ======================================================================

def build_final_candidates(
    audit_df,
):

    banner(
        "6. BUILDING FINAL STEP 47 CANDIDATES"
    )

    if audit_df.empty:

        return pd.DataFrame()

    final_df = audit_df.loc[
        audit_df[
            "_verified_candidate"
        ]
    ].copy()

    if final_df.empty:

        return pd.DataFrame()

    final_df = final_df.drop_duplicates(
        subset=[
            "_record_key"
        ],
        keep="first",
    )

    final_df[
        "sargassum_label"
    ] = 0

    final_df[
        "negative_evidence_type"
    ] = (
        "EXPLICIT_GBIF_ABSENT_"
        "WITH_SAMPLING_EVENT_CONTEXT"
    )

    final_df[
        "verification_status"
    ] = (
        "STEP47_CANDIDATE_REQUIRES_STEP48_VERIFICATION"
    )

    final_df[
        "environmental_recovery_status"
    ] = "NOT_PERFORMED"

    final_df[
        "ml_ready"
    ] = False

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

        "country",
        "countryCode",
        "locality",
        "stateProvince",
        "waterBody",
        "habitat",
        "depth",
        "geodeticDatum",

        "negative_evidence_type",
        "verification_status",
        "environmental_recovery_status",
        "ml_ready",

        "sargassum_label",
    ]

    keep_columns = [
        column
        for column in keep_columns
        if column in final_df.columns
    ]

    final_df = final_df[
        keep_columns
    ].copy()

    print(
        f"Final Step 47 candidates: "
        f"{len(final_df)}"
    )

    return final_df


# ======================================================================
# SAVE
# ======================================================================

def save_outputs(
    final_df,
    audit_df,
    query_log,
    context_count,
):

    banner(
        "7. SAVING STEP 47 OUTPUTS"
    )

    final_df.to_csv(
        OUTPUT_CANDIDATE_FILE,
        index=False,
    )

    print(
        f"[SAVED] {OUTPUT_CANDIDATE_FILE}"
    )

    if audit_df.empty:

        pd.DataFrame().to_csv(
            OUTPUT_AUDIT_FILE,
            index=False,
        )

    else:

        audit_df.to_csv(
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

    report_rows = [

        {
            "metric":
                "event_context_records",
            "value":
                context_count,
            "status":
                "INFO",
        },

        {
            "metric":
                "event_absence_queries",
            "value":
                sum(
                    1
                    for row in query_log
                    if row.get(
                        "stage"
                    )
                    ==
                    "EVENT_ABSENCE_SEARCH"
                ),
            "status":
                "INFO",
        },

        {
            "metric":
                "final_candidates",
            "value":
                len(final_df),
            "status":
                (
                    "PASS"
                    if len(final_df) > 0
                    else "BLOCKED"
                ),
        },

        {
            "metric":
                "labels_created",
            "value":
                "NO_FINAL_ML_LABEL_CREATED",
            "status":
                "SAFE",
        },

        {
            "metric":
                "environmental_recovery",
            "value":
                "NOT_PERFORMED",
            "status":
                "SAFE",
        },

        {
            "metric":
                "ml_training",
            "value":
                "NOT_PERFORMED",
            "status":
                "SAFE",
        },
    ]

    report_df = pd.DataFrame(
        report_rows
    )

    report_df.to_csv(
        OUTPUT_REPORT_FILE,
        index=False,
    )

    print(
        f"[SAVED] {OUTPUT_REPORT_FILE}"
    )


# ======================================================================
# MAIN
# ======================================================================

def main():

    banner(
        "SARGAWATCH STEP 47\n"
        "SAMPLING-EVENT NEGATIVE ACQUISITION"
    )

    print(
        f"""
SCIENTIFIC SAFETY MODE

  Explicit GBIF ABSENT only
  Sampling-event context required
  Real coordinates required
  Real event date required
  Real dataset identity required

  NO RECORD -> NEGATIVE:
      NO

  MISSING DATA -> NEGATIVE:
      NO

  individualCount = 0 alone:
      NO

  Synthetic negatives:
      NO

  Random negatives:
      NO

  Existing Step 42.3 negatives:
      EXCLUDED

PROJECT REGION
  Latitude : {MIN_LAT} to {MAX_LAT}
  Longitude: {MIN_LON} to {MAX_LON}

TARGET NEW CANDIDATES
  {TARGET_CANDIDATES}

ML TRAINING
  NOT PERFORMED
"""
    )

    # ==================================================================
    # 1. EXISTING NEGATIVES
    # ==================================================================

    existing_negative_keys = (
        load_existing_negative_keys()
    )

    # ==================================================================
    # 2. LOAD POSITIVES
    # ==================================================================

    positive_df = load_step39()

    if positive_df is not None:

        print(
            f"[INFO] Step 39 positive rows: "
            f"{len(positive_df)}"
        )

    # ==================================================================
    # 3. SEARCH EVENT CONTEXT
    # ==================================================================

    banner(
        "2. SEARCHING REAL SARGASSUM "
        "SAMPLING-EVENT CONTEXT"
    )

    query_log = []

    context_records = []

    for taxon_name in SEARCH_TAXA:

        if len(
            context_records
        ) >= MAX_EVENT_CONTEXT_RECORDS:

            break

        records = (
            search_sargassum_event_context(
                taxon_name,
                query_log,
            )
        )

        context_records.extend(
            records
        )

        if len(
            context_records
        ) >= MAX_EVENT_CONTEXT_RECORDS:

            context_records = (
                context_records[
                    :MAX_EVENT_CONTEXT_RECORDS
                ]
            )

            break

    print(
        f"Total event-context records: "
        f"{len(context_records)}"
    )

    # ==================================================================
    # 4. UNIQUE EVENTS
    # ==================================================================

    event_records = (
        build_event_index(
            context_records
        )
    )

    # ==================================================================
    # 5. QUERY EVENTS FOR EXPLICIT ABSENCE
    # ==================================================================

    banner(
        "4. SEARCHING RELATED EVENTS FOR "
        "EXPLICIT ABSENCE"
    )

    raw_absence_rows = []

    seen_event_queries = set()

    for event_record in event_records:

        event_identifier = (
            event_record[
                "eventID"
            ]
            or
            event_record[
                "parentEventID"
            ]
        )

        if not event_identifier:

            continue

        event_identifier = str(
            event_identifier
        ).strip()

        if (
            event_identifier
            in seen_event_queries
        ):

            continue

        seen_event_queries.add(
            event_identifier
        )

        results = (
            query_event_for_explicit_absence(
                event_record,
                query_log,
            )
        )

        for row in results:

            raw_absence_rows.append(
                (
                    row,
                    event_record,
                )
            )

            if len(
                raw_absence_rows
            ) >= TARGET_CANDIDATES:

                print(
                    "[STOP] Target candidate "
                    "limit reached."
                )

                break

        if len(
            raw_absence_rows
        ) >= TARGET_CANDIDATES:

            break

        time.sleep(
            REQUEST_DELAY_SECONDS
        )

    print(
        f"Explicit event absence rows returned: "
        f"{len(raw_absence_rows)}"
    )

    # ==================================================================
    # 6. VERIFY
    # ==================================================================

    banner(
        "5. VERIFYING EVENT ABSENCE RECORDS"
    )

    candidates = []

    rejection_counts = {}

    seen_candidate_keys = set(
        existing_negative_keys
    )

    for row, event_record in (
        raw_absence_rows
    ):

        (
            valid,
            reason,
            candidate,
        ) = verify_absence_record(
            row,
            event_record,
            existing_negative_keys,
        )

        if not valid:

            rejection_counts[
                reason
            ] = (
                rejection_counts.get(
                    reason,
                    0
                )
                + 1
            )

            continue

        record_key = candidate[
            "_record_key"
        ]

        if not record_key:

            rejection_counts[
                "MISSING_RECORD_IDENTIFIER"
            ] = (
                rejection_counts.get(
                    "MISSING_RECORD_IDENTIFIER",
                    0
                )
                + 1
            )

            continue

        if record_key in (
            seen_candidate_keys
        ):

            rejection_counts[
                "DUPLICATE_OR_EXISTING"
            ] = (
                rejection_counts.get(
                    "DUPLICATE_OR_EXISTING",
                    0
                )
                + 1
            )

            continue

        seen_candidate_keys.add(
            record_key
        )

        candidates.append(
            candidate
        )

        print(
            f"[VERIFIED EVENT CANDIDATE] "
            f"gbif={candidate['gbif_key']} "
            f"date={candidate['eventDate']} "
            f"lat={candidate['latitude']} "
            f"lon={candidate['longitude']} "
            f"event={candidate['eventID'] or candidate['parentEventID']} "
            f"dataset={candidate['datasetName']}"
        )

        if len(
            candidates
        ) >= TARGET_CANDIDATES:

            break

    print(
        f"Verified event-based candidates: "
        f"{len(candidates)}"
    )

    # ==================================================================
    # 7. AUDIT
    # ==================================================================

    audit_df = (
        audit_candidates(
            candidates
        )
    )

    # ==================================================================
    # 8. FINAL CANDIDATES
    # ==================================================================

    final_df = (
        build_final_candidates(
            audit_df
        )
    )

    # ==================================================================
    # 9. SAVE
    # ==================================================================

    save_outputs(
        final_df=final_df,
        audit_df=audit_df,
        query_log=query_log,
        context_count=len(
            context_records
        ),
    )

    # ==================================================================
    # 10. STATUS
    # ==================================================================

    positive_count = (
        len(
            positive_df
        )
        if positive_df is not None
        else 0
    )

    status = {

        "step":
            47,

        "step_name":
            "SAMPLING-EVENT NEGATIVE ACQUISITION",

        "timestamp_utc":
            utc_now(),

        "project_region":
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

        "positive_reference_rows":
            positive_count,

        "existing_verified_negative_identifiers_excluded":
            len(
                existing_negative_keys
            ),

        "event_context_records":
            len(
                context_records
            ),

        "unique_event_contexts":
            len(
                event_records
            ),

        "event_absence_queries":
            sum(
                1
                for row in query_log
                if row.get(
                    "stage"
                )
                ==
                "EVENT_ABSENCE_SEARCH"
            ),

        "raw_event_absence_rows":
            len(
                raw_absence_rows
            ),

        "verified_candidates":
            len(
                final_df
            ),

        "rejection_counts":
            rejection_counts,

        "scientific_safety":
            {

                "explicit_absent_required":
                    True,

                "sampling_event_context_required":
                    True,

                "missing_data_used_as_negative":
                    False,

                "no_record_used_as_negative":
                    False,

                "individual_count_zero_alone_used_as_negative":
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
                        OUTPUT_CANDIDATE_FILE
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
                        OUTPUT_REPORT_FILE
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
    # 11. FINAL
    # ==================================================================

    banner(
        "STEP 47 FINAL SCIENTIFIC STATUS"
    )

    print(
        f"Sampling-event context records : "
        f"{len(context_records)}"
    )

    print(
        f"Unique event contexts          : "
        f"{len(event_records)}"
    )

    print(
        f"Event absence queries          : "
        f"{sum(1 for row in query_log if row.get('stage') == 'EVENT_ABSENCE_SEARCH')}"
    )

    print(
        f"Explicit event ABSENT rows     : "
        f"{len(raw_absence_rows)}"
    )

    print(
        f"New verified candidates        : "
        f"{len(final_df)}"
    )

    print()

    print(
        "Explicit ABSENT required       : YES"
    )

    print(
        "Sampling context required      : YES"
    )

    print(
        "No-record -> negative          : NO"
    )

    print(
        "Missing-data -> negative       : NO"
    )

    print(
        "Zero-count-only -> negative    : NO"
    )

    print(
        "Synthetic negatives            : NO"
    )

    print(
        "Random negatives               : NO"
    )

    print(
        "Environmental values created  : NO"
    )

    print(
        "ML training                    : NO"
    )

    if len(final_df) > 0:

        print()
        print(
            "RESULT: SAMPLING-EVENT "
            "EXPLICIT ABSENCE CANDIDATES FOUND"
        )

        print()
        print(
            "NEXT:"
        )

        print(
            "Run Step 48 to independently verify "
            "these candidate records before using "
            "them as class-0 data."
        )

    else:

        print()
        print(
            "RESULT: NO NEW SAMPLING-EVENT "
            "EXPLICIT ABSENCE CANDIDATES FOUND"
        )

        print()
        print(
            "No negative label has been created."
        )

        print(
            "Do NOT convert ordinary survey "
            "non-occurrence into class 0."
        )

    print()
    print(
        "=" * 70
    )

    print(
        "STEP 47 COMPLETE"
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
            "[STOPPED] Step 47 interrupted."
        )

        sys.exit(1)

    except Exception as exc:

        print()
        print(
            "[ERROR] Step 47 failed:"
        )

        print(
            str(exc)
        )

        sys.exit(1)