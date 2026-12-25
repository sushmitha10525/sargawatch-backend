"""
======================================================================
SARGAWATCH STEP 42.2
INDEPENDENT GBIF / SURVEY ABSENCE DIAGNOSTIC
======================================================================

PURPOSE
-------
Investigate whether independent GBIF records contain scientifically
usable Sargassum absence / non-detection evidence.

THIS STEP DOES NOT:
    - create artificial negative labels
    - convert "no occurrence" into absence
    - convert missing data into absence
    - create random negatives
    - create threshold negatives
    - expand the 15 km environmental rule
    - modify Step 28
    - modify Step 39
    - modify Step 40
    - train ML

IMPORTANT SCIENTIFIC PRINCIPLE
------------------------------
A missing Sargassum occurrence record is NOT itself an absence.

A candidate negative may only come from source evidence indicating
absence / non-detection within a documented sampling context.

PRIMARY EVIDENCE
----------------
1. occurrenceStatus = absent
2. Source-derived zero-count evidence:
       individualCount = 0
   This is recorded separately and must pass additional survey-context
   checks before it can become a verified negative.

SAMPLING-EVENT CONTEXT
----------------------
The code searches for records containing evidence such as:
    eventID
    parentEventID
    samplingProtocol
    samplingEffort
    sampleSizeValue
    sampleSizeUnit
    eventType
    occurrenceStatus
    individualCount
    organismQuantity
    occurrenceRemarks
    eventRemarks

GEOGRAPHIC REGION
-----------------
Indian Ocean project region:

    latitude  = -40 to 30
    longitude = 40 to 120

SPATIAL RULE
------------
The project's environmental spatial rule remains:

    MAX_DISTANCE_KM = 15 km

This step NEVER increases that rule to manufacture negatives.

OUTPUTS
-------
processed_data/
    step42_2_gbif_survey_absence_diagnostic.csv
    step42_2_gbif_survey_absence_candidates.csv
    step42_2_gbif_survey_absence_query_log.csv
    step42_2_gbif_survey_absence_status.json

IMPORTANT
---------
This is a DIAGNOSTIC / VERIFICATION step.

If verified negatives are found, a later step should construct the
final positive + negative ML dataset only after checking temporal,
spatial, survey-method, and environmental-feature availability.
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

STEP39_FILE = (
    PROCESSED_DIR
    / "step39_historical_environmental_spatial_alignment.csv"
)

OUTPUT_REPORT = (
    PROCESSED_DIR
    / "step42_2_gbif_survey_absence_diagnostic.csv"
)

OUTPUT_CANDIDATES = (
    PROCESSED_DIR
    / "step42_2_gbif_survey_absence_candidates.csv"
)

OUTPUT_QUERY_LOG = (
    PROCESSED_DIR
    / "step42_2_gbif_survey_absence_query_log.csv"
)

OUTPUT_STATUS = (
    PROCESSED_DIR
    / "step42_2_gbif_survey_absence_status.json"
)


# ======================================================================
# SCIENTIFIC CONFIGURATION
# ======================================================================

EXPECTED_POSITIVE_TARGETS = 75

MAX_DISTANCE_KM = 15.0

MIN_LAT = -40.0
MAX_LAT = 30.0

MIN_LON = 40.0
MAX_LON = 120.0

REQUEST_TIMEOUT_SECONDS = 60

MAX_REQUEST_RETRIES = 3

REQUEST_DELAY_SECONDS = 0.30

GBIF_BASE_URL = (
    "https://api.gbif.org/v1/occurrence/search"
)

# GBIF occurrence search maximum page size is constrained by API.
PAGE_SIZE = 300

# Diagnostic search pages.
MAX_PAGES_PER_QUERY = 10


# ======================================================================
# SEARCH TAXA
# ======================================================================
#
# We deliberately include broad Sargassum and the two commonly known
# pelagic Sargassum species because the project investigates
# Sargassum blooms rather than a single species only.
#
# These are SEARCH TERMS only. They do NOT create labels.
# ======================================================================

SEARCH_TAXA = [
    "Sargassum",
    "Sargassum natans",
    "Sargassum fluitans",
]


# ======================================================================
# CANDIDATE STATUS VALUES
# ======================================================================

ABSENT_VALUES = {
    "absent",
    "absence",
}

PRESENT_VALUES = {
    "present",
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


def normalize_text(value):
    if pd.isna(value):
        return ""

    return str(value).strip().lower()


def parse_date(value):
    if value is None:
        return pd.NaT

    try:
        return pd.to_datetime(
            value,
            errors="coerce",
            utc=True,
        )

    except Exception:
        return pd.NaT


def normalize_date(value):
    parsed = parse_date(value)

    if pd.isna(parsed):
        return pd.NaT

    return parsed.normalize()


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
                math.sqrt(a),
            )
        )
    )

    return 6371.0088 * c


def normalize_columns(df):
    mapping = {}

    for column in df.columns:
        key = (
            str(column)
            .strip()
            .lower()
            .replace(" ", "_")
        )

        mapping[key] = column

    return mapping


def get_column(
    df,
    candidates,
):
    mapping = normalize_columns(df)

    for candidate in candidates:
        key = (
            str(candidate)
            .strip()
            .lower()
            .replace(" ", "_")
        )

        if key in mapping:
            return mapping[key]

    return None


# ======================================================================
# STEP 39 LOAD
# ======================================================================

def load_step39():
    banner(
        "1. LOADING STEP 39"
    )

    if not STEP39_FILE.exists():

        raise FileNotFoundError(
            "Step 39 file not found:\n"
            f"{STEP39_FILE}"
        )

    df = pd.read_csv(
        STEP39_FILE,
        low_memory=False,
    )

    print(
        f"Rows       : {len(df)}"
    )

    print(
        f"Columns    : {len(df.columns)}"
    )

    if len(df) != EXPECTED_POSITIVE_TARGETS:

        raise ValueError(
            "Expected "
            f"{EXPECTED_POSITIVE_TARGETS} "
            "positive targets but found "
            f"{len(df)}."
        )

    label_col = get_column(
        df,
        [
            "sargassum_label",
            "label",
        ],
    )

    if label_col is None:
        raise ValueError(
            "sargassum_label column not found."
        )

    labels = pd.to_numeric(
        df[label_col],
        errors="coerce",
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

    if negative_count != 0:

        print(
            "[WARNING] Step 39 already contains "
            "some class-0 records."
        )

    return df


# ======================================================================
# GBIF QUERY
# ======================================================================

def build_gbif_params(
    scientific_name,
    offset,
):
    return {
        "scientificName": scientific_name,

        "decimalLatitude": (
            f"{MIN_LAT},{MAX_LAT}"
        ),

        "decimalLongitude": (
            f"{MIN_LON},{MAX_LON}"
        ),

        "hasCoordinate": "true",

        "limit": PAGE_SIZE,

        "offset": offset,

        "fields": ",".join(
            [
                "key",
                "datasetKey",
                "datasetName",
                "scientificName",
                "species",
                "genus",
                "family",
                "kingdom",
                "decimalLatitude",
                "decimalLongitude",
                "eventDate",
                "year",
                "basisOfRecord",
                "occurrenceStatus",
                "individualCount",
                "organismQuantity",
                "organismQuantityType",
                "eventID",
                "parentEventID",
                "eventType",
                "samplingProtocol",
                "samplingEffort",
                "sampleSizeValue",
                "sampleSizeUnit",
                "occurrenceRemarks",
                "eventRemarks",
                "recordedBy",
                "institutionCode",
                "collectionCode",
                "occurrenceID",
            ]
        ),
    }


def request_gbif(
    params,
):
    headers = {
        "User-Agent":
            "SARGAWATCH/1.0 "
            "independent-negative-diagnostic"
    }

    for attempt in range(
        1,
        MAX_REQUEST_RETRIES + 1,
    ):

        try:

            response = requests.get(
                GBIF_BASE_URL,
                params=params,
                headers=headers,
                timeout=REQUEST_TIMEOUT_SECONDS,
            )

            response.raise_for_status()

            return (
                response.json(),
                "SUCCESS",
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
    )


# ======================================================================
# FETCH GBIF RECORDS
# ======================================================================

def fetch_gbif_records():
    banner(
        "2. SEARCHING GBIF SURVEY / ABSENCE EVIDENCE"
    )

    all_rows = []
    query_rows = []

    for scientific_name in SEARCH_TAXA:

        print()
        print(
            f"[GBIF QUERY] {scientific_name}"
        )

        total = 0

        for page_number in range(
            MAX_PAGES_PER_QUERY
        ):

            offset = (
                page_number
                *
                PAGE_SIZE
            )

            params = build_gbif_params(
                scientific_name,
                offset,
            )

            payload, status = (
                request_gbif(
                    params
                )
            )

            query_rows.append(
                {
                    "scientific_name":
                        scientific_name,

                    "offset":
                        offset,

                    "status":
                        status,

                    "query_url":
                        GBIF_BASE_URL,

                    "timestamp_utc":
                        utc_now(),
                }
            )

            if status != "SUCCESS":
                break

            results = payload.get(
                "results",
                [],
            )

            count = len(results)

            print(
                f"  page={page_number + 1} "
                f"rows={count}"
            )

            if not results:
                break

            for row in results:

                row_copy = dict(
                    row
                )

                row_copy[
                    "_search_taxon"
                ] = scientific_name

                all_rows.append(
                    row_copy
                )

            total += count

            end_of_results = bool(
                payload.get(
                    "endOfRecords",
                    False,
                )
            )

            if end_of_results:
                break

            if count < PAGE_SIZE:
                break

            time.sleep(
                REQUEST_DELAY_SECONDS
            )

        print(
            f"  total retrieved: {total}"
        )

    return (
        all_rows,
        query_rows,
    )


# ======================================================================
# BUILD DATAFRAME
# ======================================================================

def prepare_dataframe(rows):
    if not rows:
        return pd.DataFrame()

    df = pd.DataFrame(
        rows
    )

    return df


# ======================================================================
# SURVEY CONTEXT
# ======================================================================

def survey_context_flags(row):
    event_id = normalize_text(
        row.get(
            "eventID",
            "",
        )
    )

    parent_event_id = normalize_text(
        row.get(
            "parentEventID",
            "",
        )
    )

    sampling_protocol = normalize_text(
        row.get(
            "samplingProtocol",
            "",
        )
    )

    sampling_effort = normalize_text(
        row.get(
            "samplingEffort",
            "",
        )
    )

    sample_size_value = safe_float(
        row.get(
            "sampleSizeValue",
            np.nan,
        )
    )

    event_type = normalize_text(
        row.get(
            "eventType",
            "",
        )
    )

    occurrence_remarks = normalize_text(
        row.get(
            "occurrenceRemarks",
            "",
        )
    )

    event_remarks = normalize_text(
        row.get(
            "eventRemarks",
            "",
        )
    )

    has_event_id = bool(
        event_id
        or
        parent_event_id
    )

    has_sampling_protocol = bool(
        sampling_protocol
    )

    has_sampling_effort = bool(
        sampling_effort
    )

    has_sample_size = bool(
        np.isfinite(
            sample_size_value
        )
        and
        sample_size_value > 0
    )

    has_event_context = bool(
        has_event_id
        or
        has_sampling_protocol
        or
        has_sampling_effort
        or
        has_sample_size
        or
        event_type == "sampling"
        or
        "sample" in event_type
        or
        "survey" in occurrence_remarks
        or
        "survey" in event_remarks
        or
        "sampling" in occurrence_remarks
        or
        "sampling" in event_remarks
    )

    return (
        has_event_id,
        has_sampling_protocol,
        has_sampling_effort,
        has_sample_size,
        has_event_context,
    )


# ======================================================================
# CLASSIFY RECORD
# ======================================================================

def classify_record(
    row,
):
    occurrence_status = normalize_text(
        row.get(
            "occurrenceStatus",
            "",
        )
    )

    individual_count = safe_float(
        row.get(
            "individualCount",
            np.nan,
        )
    )

    explicit_absence = (
        occurrence_status
        in
        ABSENT_VALUES
    )

    zero_count = (
        np.isfinite(
            individual_count
        )
        and
        individual_count == 0
    )

    (
        has_event_id,
        has_sampling_protocol,
        has_sampling_effort,
        has_sample_size,
        has_event_context,
    ) = survey_context_flags(
        row
    )

    # --------------------------------------------------------------
    # Classification hierarchy
    # --------------------------------------------------------------

    if explicit_absence:

        evidence_type = (
            "EXPLICIT_OCCURRENCE_STATUS_ABSENT"
        )

    elif zero_count:

        evidence_type = (
            "ZERO_INDIVIDUAL_COUNT"
        )

    else:

        evidence_type = (
            "NOT_ABSENCE"
        )

    # --------------------------------------------------------------
    # Verification flag
    # --------------------------------------------------------------

    if (
        explicit_absence
        and
        has_event_context
    ):

        verification_status = (
            "STRONG_ABSENCE_CANDIDATE"
        )

    elif (
        explicit_absence
    ):

        verification_status = (
            "ABSENT_BUT_MISSING_SURVEY_CONTEXT"
        )

    elif (
        zero_count
        and
        has_event_context
    ):

        verification_status = (
            "ZERO_COUNT_SURVEY_CANDIDATE"
        )

    elif zero_count:

        verification_status = (
            "ZERO_COUNT_WITHOUT_SURVEY_CONTEXT"
        )

    else:

        verification_status = (
            "NOT_NEGATIVE"
        )

    return (
        evidence_type,
        verification_status,
        has_event_id,
        has_sampling_protocol,
        has_sampling_effort,
        has_sample_size,
        has_event_context,
    )


# ======================================================================
# SPATIAL / TEMPORAL VALIDATION
# ======================================================================

def enrich_classification(df):
    if df.empty:
        return df

    latitude_col = get_column(
        df,
        [
            "decimalLatitude",
            "latitude",
            "lat",
        ],
    )

    longitude_col = get_column(
        df,
        [
            "decimalLongitude",
            "longitude",
            "lon",
        ],
    )

    if latitude_col is None:
        df["_latitude"] = np.nan
    else:
        df["_latitude"] = pd.to_numeric(
            df[
                latitude_col
            ],
            errors="coerce",
        )

    if longitude_col is None:
        df["_longitude"] = np.nan
    else:
        df["_longitude"] = pd.to_numeric(
            df[
                longitude_col
            ],
            errors="coerce",
        )

    date_col = get_column(
        df,
        [
            "eventDate",
        ],
    )

    if date_col is None:
        df["_event_date"] = pd.NaT
    else:
        df["_event_date"] = (
            df[
                date_col
            ].apply(
                parse_date
            )
        )

    classifications = []

    for _, row in df.iterrows():

        (
            evidence_type,
            verification_status,
            has_event_id,
            has_sampling_protocol,
            has_sampling_effort,
            has_sample_size,
            has_event_context,
        ) = classify_record(
            row
        )

        classifications.append(
            {
                "_evidence_type":
                    evidence_type,

                "_verification_status":
                    verification_status,

                "_has_event_id":
                    has_event_id,

                "_has_sampling_protocol":
                    has_sampling_protocol,

                "_has_sampling_effort":
                    has_sampling_effort,

                "_has_sample_size":
                    has_sample_size,

                "_has_event_context":
                    has_event_context,
            }
        )

    classification_df = pd.DataFrame(
        classifications,
        index=df.index,
    )

    df = pd.concat(
        [
            df,
            classification_df,
        ],
        axis=1,
    )

    return df


# ======================================================================
# LOAD LOCAL / TARGET POSITIVE GEOMETRY
# ======================================================================

def get_positive_coordinates(
    step39_df,
):
    lat_col = get_column(
        step39_df,
        [
            "latitude",
            "lat",
            "decimalLatitude",
        ],
    )

    lon_col = get_column(
        step39_df,
        [
            "longitude",
            "lon",
            "decimalLongitude",
        ],
    )

    if lat_col is None or lon_col is None:
        raise ValueError(
            "Step 39 coordinate columns missing."
        )

    coordinates = []

    for index, row in step39_df.iterrows():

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

        coordinates.append(
            {
                "target_row":
                    int(index) + 1,

                "latitude":
                    lat,

                "longitude":
                    lon,
            }
        )

    return coordinates


def minimum_distance_to_positive_targets(
    candidate_lat,
    candidate_lon,
    positive_coordinates,
):
    if (
        pd.isna(candidate_lat)
        or
        pd.isna(candidate_lon)
    ):
        return np.nan, None

    minimum_distance = np.inf
    nearest_target = None

    for target in positive_coordinates:

        distance = haversine_km(
            candidate_lat,
            candidate_lon,
            target["latitude"],
            target["longitude"],
        )

        if (
            pd.isna(distance)
        ):
            continue

        if (
            distance
            <
            minimum_distance
        ):

            minimum_distance = distance

            nearest_target = (
                target["target_row"]
            )

    if not np.isfinite(
        minimum_distance
    ):
        return np.nan, None

    return (
        float(
            minimum_distance
        ),
        nearest_target,
    )


# ======================================================================
# BUILD NEGATIVE CANDIDATES
# ======================================================================

def build_candidates(
    df,
    step39_df,
):
    banner(
        "3. CLASSIFYING GBIF ABSENCE / SURVEY CANDIDATES"
    )

    if df.empty:

        print(
            "[INFO] No GBIF rows retrieved."
        )

        return pd.DataFrame()

    positive_coordinates = (
        get_positive_coordinates(
            step39_df
        )
    )

    candidate_rows = []

    explicit_absence_count = 0
    zero_count_count = 0
    survey_context_count = 0

    for _, row in df.iterrows():

        evidence_type = row[
            "_evidence_type"
        ]

        verification_status = row[
            "_verification_status"
        ]

        if evidence_type == (
            "EXPLICIT_OCCURRENCE_STATUS_ABSENT"
        ):

            explicit_absence_count += 1

        elif evidence_type == (
            "ZERO_INDIVIDUAL_COUNT"
        ):

            zero_count_count += 1

        if bool(
            row[
                "_has_event_context"
            ]
        ):

            survey_context_count += 1

        if evidence_type == "NOT_ABSENCE":

            continue

        lat = safe_float(
            row["_latitude"]
        )

        lon = safe_float(
            row["_longitude"]
        )

        (
            nearest_distance,
            nearest_target,
        ) = (
            minimum_distance_to_positive_targets(
                lat,
                lon,
                positive_coordinates,
            )
        )

        # ----------------------------------------------------------
        # IMPORTANT:
        # This step does NOT create a negative label simply because
        # a candidate happens to be close/far from a positive.
        # ----------------------------------------------------------

        candidate = dict(
            row
        )

        candidate[
            "nearest_positive_target_row"
        ] = nearest_target

        candidate[
            "distance_to_nearest_positive_km"
        ] = nearest_distance

        candidate[
            "within_15km_of_positive"
        ] = (
            bool(
                np.isfinite(
                    nearest_distance
                )
                and
                nearest_distance
                <=
                MAX_DISTANCE_KM
            )
        )

        candidate_rows.append(
            candidate
        )

    candidates = pd.DataFrame(
        candidate_rows
    )

    print(
        f"GBIF total retrieved rows : {len(df)}"
    )

    print(
        f"Explicit absence rows     : "
        f"{explicit_absence_count}"
    )

    print(
        f"Zero-count rows           : "
        f"{zero_count_count}"
    )

    print(
        f"Rows with survey context  : "
        f"{survey_context_count}"
    )

    print(
        f"Absence/zero candidates   : "
        f"{len(candidates)}"
    )

    return candidates


# ======================================================================
# VERIFY CANDIDATES
# ======================================================================

def verify_candidates(
    candidates,
):
    banner(
        "4. SCIENTIFIC NEGATIVE-CANDIDATE VERIFICATION"
    )

    if candidates.empty:

        print(
            "[INFO] No absence candidates found."
        )

        return pd.DataFrame()

    verified_rows = []

    strong_absence = 0
    zero_count_survey = 0
    unsupported_zero_count = 0
    missing_context = 0

    for _, row in candidates.iterrows():

        evidence_type = row[
            "_evidence_type"
        ]

        has_event_context = bool(
            row[
                "_has_event_context"
            ]
        )

        if (
            evidence_type
            ==
            "EXPLICIT_OCCURRENCE_STATUS_ABSENT"
            and
            has_event_context
        ):

            verification = (
                "VERIFIED_ABSENCE_CANDIDATE"
            )

            strong_absence += 1

        elif (
            evidence_type
            ==
            "ZERO_INDIVIDUAL_COUNT"
            and
            has_event_context
        ):

            verification = (
                "ZERO_COUNT_SURVEY_CANDIDATE_REQUIRES_SOURCE_VERIFICATION"
            )

            zero_count_survey += 1

        elif (
            evidence_type
            ==
            "ZERO_INDIVIDUAL_COUNT"
        ):

            verification = (
                "REJECT_NO_SURVEY_CONTEXT"
            )

            unsupported_zero_count += 1

        else:

            verification = (
                "REJECT_MISSING_CONTEXT"
            )

            missing_context += 1

        verified = dict(
            row
        )

        verified[
            "negative_verification"
        ] = verification

        # ----------------------------------------------------------
        # A candidate is NEVER assigned sargassum_label=0 here.
        # ----------------------------------------------------------

        verified[
            "sargassum_label"
        ] = np.nan

        verified_rows.append(
            verified
        )

    verified_df = pd.DataFrame(
        verified_rows
    )

    print(
        "Strong explicit absence candidates : "
        f"{strong_absence}"
    )

    print(
        "Survey zero-count candidates        : "
        f"{zero_count_survey}"
    )

    print(
        "Rejected zero-count candidates      : "
        f"{unsupported_zero_count}"
    )

    print(
        "Missing-context candidates          : "
        f"{missing_context}"
    )

    return verified_df


# ======================================================================
# DIAGNOSTIC REPORT
# ======================================================================

def build_report(
    raw_df,
    candidates_df,
    verified_df,
):
    report = []

    if raw_df.empty:

        report.append(
            {
                "metric":
                    "gbif_rows_retrieved",
                "count":
                    0,
            }
        )

    else:

        report.extend(
            [
                {
                    "metric":
                        "gbif_rows_retrieved",
                    "count":
                        len(raw_df),
                },
                {
                    "metric":
                        "occurrence_status_absent",
                    "count":
                        int(
                            (
                                raw_df[
                                    "_evidence_type"
                                ]
                                ==
                                "EXPLICIT_OCCURRENCE_STATUS_ABSENT"
                            ).sum()
                        ),
                },
                {
                    "metric":
                        "zero_individual_count",
                    "count":
                        int(
                            (
                                raw_df[
                                    "_evidence_type"
                                ]
                                ==
                                "ZERO_INDIVIDUAL_COUNT"
                            ).sum()
                        ),
                },
                {
                    "metric":
                        "survey_event_context",
                    "count":
                        int(
                            raw_df[
                                "_has_event_context"
                            ].astype(bool).sum()
                        ),
                },
            ]
        )

    report.extend(
        [
            {
                "metric":
                    "absence_or_zero_candidates",
                "count":
                    len(candidates_df),
            },
            {
                "metric":
                    "verified_explicit_absence_candidates",
                "count":
                    int(
                        (
                            verified_df[
                                "negative_verification"
                            ]
                            ==
                            "VERIFIED_ABSENCE_CANDIDATE"
                        ).sum()
                    )
                    if not verified_df.empty
                    else 0,
            },
            {
                "metric":
                    "zero_count_survey_candidates",
                "count":
                    int(
                        (
                            verified_df[
                                "negative_verification"
                            ]
                            ==
                            "ZERO_COUNT_SURVEY_CANDIDATE_REQUIRES_SOURCE_VERIFICATION"
                        ).sum()
                    )
                    if not verified_df.empty
                    else 0,
            },
            {
                "metric":
                    "class_0_labels_created",
                "count":
                    0,
            },
        ]
    )

    return pd.DataFrame(
        report
    )


# ======================================================================
# SAVE STATUS
# ======================================================================

def save_status(
    raw_df,
    candidates_df,
    verified_df,
    query_rows,
):
    explicit_absence = 0
    zero_count = 0
    strong_candidates = 0
    zero_survey_candidates = 0

    if not raw_df.empty:

        explicit_absence = int(
            (
                raw_df[
                    "_evidence_type"
                ]
                ==
                "EXPLICIT_OCCURRENCE_STATUS_ABSENT"
            ).sum()
        )

        zero_count = int(
            (
                raw_df[
                    "_evidence_type"
                ]
                ==
                "ZERO_INDIVIDUAL_COUNT"
            ).sum()
        )

    if not verified_df.empty:

        strong_candidates = int(
            (
                verified_df[
                    "negative_verification"
                ]
                ==
                "VERIFIED_ABSENCE_CANDIDATE"
            ).sum()
        )

        zero_survey_candidates = int(
            (
                verified_df[
                    "negative_verification"
                ]
                ==
                "ZERO_COUNT_SURVEY_CANDIDATE_REQUIRES_SOURCE_VERIFICATION"
            ).sum()
        )

    status = {
        "step":
            "42.2",

        "step_name":
            "INDEPENDENT GBIF / SURVEY "
            "ABSENCE DIAGNOSTIC",

        "timestamp_utc":
            utc_now(),

        "gbif_rows_retrieved":
            int(
                len(raw_df)
            ),

        "explicit_absence_records":
            explicit_absence,

        "zero_individual_count_records":
            zero_count,

        "absence_or_zero_candidates":
            int(
                len(candidates_df)
            ),

        "strong_explicit_absence_candidates":
            strong_candidates,

        "zero_count_survey_candidates_requiring_verification":
            zero_survey_candidates,

        "class_0_labels_created":
            0,

        "max_distance_km":
            MAX_DISTANCE_KM,

        "scientific_safety":
            {
                "missing_data_used_as_negative":
                    False,

                "no_occurrence_used_as_negative":
                    False,

                "threshold_negative":
                    False,

                "random_negative":
                    False,

                "synthetic_negative":
                    False,

                "distance_expanded":
                    False,

                "existing_positive_labels_modified":
                    False,

                "step39_modified":
                    False,

                "step40_modified":
                    False,

                "ml_training":
                    False,
            },

        "query_count":
            len(query_rows),

        "outputs":
            {
                "diagnostic_report":
                    str(
                        OUTPUT_REPORT
                    ),

                "absence_candidates":
                    str(
                        OUTPUT_CANDIDATES
                    ),

                "query_log":
                    str(
                        OUTPUT_QUERY_LOG
                    ),

                "status":
                    str(
                        OUTPUT_STATUS
                    ),
            },
    }

    with open(
        OUTPUT_STATUS,
        "w",
        encoding="utf-8",
    ) as handle:

        json.dump(
            status,
            handle,
            indent=2,
            default=str,
        )


# ======================================================================
# MAIN
# ======================================================================

def main():

    banner(
        "SARGAWATCH STEP 42.2\n"
        "INDEPENDENT GBIF / SURVEY ABSENCE DIAGNOSTIC"
    )

    print(
        """
SCIENTIFIC SAFETY MODE

  Read-only diagnostic
  Explicit absence evidence preferred
  Zero-count evidence recorded separately
  No "no record" -> negative
  No missing data -> negative
  No synthetic negatives
  No random negatives
  No threshold negatives
  No model-generated negatives

SPATIAL RULE
  Project maximum distance:
      15.0 km

  Distance is diagnostic only.
  The limit is NOT increased.

ML TRAINING
  BLOCKED in this step
"""
    )

    # ==============================================================
    # 1. STEP 39
    # ==============================================================

    step39_df = load_step39()

    # ==============================================================
    # 2. GBIF API
    # ==============================================================

    (
        raw_rows,
        query_rows,
    ) = fetch_gbif_records()

    raw_df = prepare_dataframe(
        raw_rows
    )

    # ==============================================================
    # 3. CLASSIFICATION
    # ==============================================================

    raw_df = enrich_classification(
        raw_df
    )

    # ==============================================================
    # 4. CANDIDATES
    # ==============================================================

    candidates_df = build_candidates(
        raw_df,
        step39_df,
    )

    # ==============================================================
    # 5. VERIFICATION
    # ==============================================================

    verified_df = verify_candidates(
        candidates_df
    )

    # ==============================================================
    # 6. REPORT
    # ==============================================================

    report_df = build_report(
        raw_df,
        candidates_df,
        verified_df,
    )

    # ==============================================================
    # 7. SAVE REPORT
    # ==============================================================

    banner(
        "5. SAVING STEP 42.2 DIAGNOSTIC REPORT"
    )

    report_df.to_csv(
        OUTPUT_REPORT,
        index=False,
    )

    print(
        f"[SAVED] {OUTPUT_REPORT}"
    )

    # ==============================================================
    # 8. SAVE CANDIDATES
    # ==============================================================

    banner(
        "6. SAVING ABSENCE / SURVEY CANDIDATES"
    )

    if verified_df.empty:

        pd.DataFrame(
            {
                "message": [
                    "No GBIF absence candidates identified."
                ]
            }
        ).to_csv(
            OUTPUT_CANDIDATES,
            index=False,
        )

    else:

        verified_df.to_csv(
            OUTPUT_CANDIDATES,
            index=False,
        )

    print(
        f"[SAVED] {OUTPUT_CANDIDATES}"
    )

    # ==============================================================
    # 9. QUERY LOG
    # ==============================================================

    banner(
        "7. SAVING GBIF QUERY LOG"
    )

    pd.DataFrame(
        query_rows
    ).to_csv(
        OUTPUT_QUERY_LOG,
        index=False,
    )

    print(
        f"[SAVED] {OUTPUT_QUERY_LOG}"
    )

    # ==============================================================
    # 10. STATUS
    # ==============================================================

    banner(
        "8. SAVING STEP 42.2 STATUS"
    )

    save_status(
        raw_df,
        candidates_df,
        verified_df,
        query_rows,
    )

    print(
        f"[SAVED] {OUTPUT_STATUS}"
    )

    # ==============================================================
    # 11. FINAL COUNTS
    # ==============================================================

    explicit_absence = 0
    zero_count = 0
    strong_candidates = 0
    zero_survey_candidates = 0

    if not raw_df.empty:

        explicit_absence = int(
            (
                raw_df[
                    "_evidence_type"
                ]
                ==
                "EXPLICIT_OCCURRENCE_STATUS_ABSENT"
            ).sum()
        )

        zero_count = int(
            (
                raw_df[
                    "_evidence_type"
                ]
                ==
                "ZERO_INDIVIDUAL_COUNT"
            ).sum()
        )

    if not verified_df.empty:

        strong_candidates = int(
            (
                verified_df[
                    "negative_verification"
                ]
                ==
                "VERIFIED_ABSENCE_CANDIDATE"
            ).sum()
        )

        zero_survey_candidates = int(
            (
                verified_df[
                    "negative_verification"
                ]
                ==
                "ZERO_COUNT_SURVEY_CANDIDATE_REQUIRES_SOURCE_VERIFICATION"
            ).sum()
        )

    banner(
        "STEP 42.2 FINAL STATUS"
    )

    print(
        f"GBIF rows retrieved                 : "
        f"{len(raw_df)}"
    )

    print(
        f"Explicit occurrenceStatus=absent   : "
        f"{explicit_absence}"
    )

    print(
        f"individualCount=0 records          : "
        f"{zero_count}"
    )

    print(
        f"Absence/zero candidates             : "
        f"{len(candidates_df)}"
    )

    print(
        f"Strong explicit absence candidates  : "
        f"{strong_candidates}"
    )

    print(
        f"Zero-count survey candidates        : "
        f"{zero_survey_candidates}"
    )

    print()

    print(
        "Class-0 labels created              : 0"
    )

    print(
        "Missing data used as negative       : NO"
    )

    print(
        "No occurrence used as negative      : NO"
    )

    print(
        "Synthetic negatives                 : NO"
    )

    print(
        "Random negatives                    : NO"
    )

    print(
        "Threshold negatives                 : NO"
    )

    print(
        "15 km distance expanded             : NO"
    )

    print(
        "Step 39 modified                    : NO"
    )

    print(
        "Step 40 modified                    : NO"
    )

    print(
        "ML training                         : NO"
    )

    # ==============================================================
    # FINAL DECISION
    # ==============================================================

    if strong_candidates > 0:

        print()
        print(
            "RESULT: EXPLICIT ABSENCE "
            "CANDIDATES FOUND"
        )

        print(
            "Do NOT directly train yet."
        )

        print(
            "Verify the source survey context "
            "and environmental feature availability "
            "before constructing class-0 labels."
        )

    elif zero_survey_candidates > 0:

        print()
        print(
            "RESULT: ZERO-COUNT SURVEY "
            "CANDIDATES FOUND"
        )

        print(
            "These require source-level verification "
            "before becoming class-0 labels."
        )

    else:

        print()
        print(
            "RESULT: NO SCIENTIFICALLY "
            "VERIFIED NEGATIVE CANDIDATES FOUND"
        )

        print(
            "Do NOT create negatives from missing "
            "GBIF occurrences."
        )

    print()
    print(
        "=" * 70
    )

    print(
        "STEP 42.2 COMPLETE"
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
            "[STOPPED] Step 42.2 interrupted."
        )

        sys.exit(1)

    except Exception as exc:

        print()
        print(
            "[ERROR] Step 42.2 failed:"
        )

        print(
            str(exc)
        )

        sys.exit(1)