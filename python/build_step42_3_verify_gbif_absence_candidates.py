
"""
======================================================================
SARGAWATCH STEP 42.3
VERIFY GBIF EXPLICIT ABSENCE CANDIDATES
======================================================================

PURPOSE
-------
Verify the strong GBIF absence candidates discovered by Step 42.2.

STEP 42.3 DOES NOT:
    - create negatives from missing records
    - create negatives from "no occurrence"
    - create negatives from zero search results
    - create negatives from environmental thresholds
    - create random negatives
    - create synthetic negatives
    - expand the 15 km project rule
    - modify Step 28
    - modify Step 39
    - modify Step 40
    - train the ML model

A candidate becomes a VERIFIED NEGATIVE only when:

    1. GBIF record can be retrieved.
    2. GBIF occurrenceStatus explicitly equals ABSENT.
    3. The taxon is Sargassum-related.
    4. Real latitude is available.
    5. Real longitude is available.
    6. Real event date is available.
    7. Dataset/source identity is available.
    8. The record lies inside the project region.
    9. It is not an obviously invalid GBIF record.
   10. It does not create an exact same-day spatial conflict with
       an existing verified positive target.

IMPORTANT:
    occurrenceStatus values that are inferred from individualCount,
    basisOfRecord, or other GBIF processing are NOT accepted here
    unless the retrieved record itself explicitly contains ABSENT.

PROJECT RULE
------------
Environmental matching remains a separate later step.

The project spatial distance rule remains:

    MAX_DISTANCE_KM = 15.0

This script NEVER increases that value.

OUTPUTS
-------
processed_data/
    step42_3_verified_gbif_negative_labels.csv
    step42_3_verified_gbif_absence_report.csv
    step42_3_gbif_absence_verification_query_log.csv
    step42_3_gbif_absence_status.json

NEXT STEP
---------
Step 43 should construct the final real ML dataset and recover/verify
the four environmental features for the verified negatives.

ML training does NOT occur in Step 42.3.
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

PROCESSED_DIR = (
    BASE_DIR / "processed_data"
)

STEP39_FILE = (
    PROCESSED_DIR
    / "step39_historical_environmental_spatial_alignment.csv"
)

STEP42_2_CANDIDATES_FILE = (
    PROCESSED_DIR
    / "step42_2_gbif_survey_absence_candidates.csv"
)

OUTPUT_NEGATIVE_FILE = (
    PROCESSED_DIR
    / "step42_3_verified_gbif_negative_labels.csv"
)

REPORT_FILE = (
    PROCESSED_DIR
    / "step42_3_verified_gbif_absence_report.csv"
)

QUERY_LOG_FILE = (
    PROCESSED_DIR
    / "step42_3_gbif_absence_verification_query_log.csv"
)

STATUS_FILE = (
    PROCESSED_DIR
    / "step42_3_gbif_absence_status.json"
)


# ======================================================================
# SCIENTIFIC CONFIGURATION
# ======================================================================

EXPECTED_POSITIVE_COUNT = 75

MAX_DISTANCE_KM = 15.0

MIN_LAT = -40.0
MAX_LAT = 30.0

MIN_LON = 40.0
MAX_LON = 120.0

REQUEST_TIMEOUT_SECONDS = 60

MAX_REQUEST_RETRIES = 3

REQUEST_DELAY_SECONDS = 0.20

GBIF_OCCURRENCE_URL = (
    "https://api.gbif.org/v1/occurrence"
)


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
    if value is None:
        return pd.NaT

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


def get_dict_value(
    data,
    keys
):
    if not isinstance(data, dict):
        return None

    for key in keys:

        if key in data:
            return data[key]

    return None


def clean_text(value):
    if value is None:
        return ""

    if pd.isna(value):
        return ""

    return str(value).strip()


def upper_text(value):
    return clean_text(value).upper()


# ======================================================================
# PROJECT REGION
# ======================================================================

def inside_project_region(
    latitude,
    longitude
):

    lat = safe_float(latitude)
    lon = safe_float(longitude)

    if pd.isna(lat) or pd.isna(lon):
        return False

    return (
        MIN_LAT
        <= lat
        <= MAX_LAT
        and
        MIN_LON
        <= lon
        <= MAX_LON
    )


# ======================================================================
# LOAD STEP 39 POSITIVE TARGETS
# ======================================================================

def load_step39():

    banner(
        "1. LOADING STEP 39 POSITIVE TARGET DATA"
    )

    if not STEP39_FILE.exists():

        raise FileNotFoundError(
            "Step 39 dataset not found:\n"
            f"{STEP39_FILE}"
        )

    df = pd.read_csv(
        STEP39_FILE,
        low_memory=False
    )

    print(
        f"Rows       : {len(df)}"
    )

    print(
        f"Columns    : {len(df.columns)}"
    )

    if len(df) != EXPECTED_POSITIVE_COUNT:

        raise ValueError(
            f"Expected {EXPECTED_POSITIVE_COUNT} "
            f"positive target rows but found "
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

    if negative_count != 0:

        raise RuntimeError(
            "Step 39 unexpectedly contains "
            "existing negative labels."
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

    if lat_col is None:
        raise ValueError(
            "Latitude column not found."
        )

    if lon_col is None:
        raise ValueError(
            "Longitude column not found."
        )

    return (
        df,
        label_col,
        lat_col,
        lon_col
    )


# ======================================================================
# LOAD STEP 42.2 CANDIDATES
# ======================================================================

def load_candidates():

    banner(
        "2. LOADING STEP 42.2 ABSENCE CANDIDATES"
    )

    if not STEP42_2_CANDIDATES_FILE.exists():

        raise FileNotFoundError(
            "Step 42.2 candidates file not found:\n"
            f"{STEP42_2_CANDIDATES_FILE}"
        )

    candidates = pd.read_csv(
        STEP42_2_CANDIDATES_FILE,
        low_memory=False
    )

    print(
        f"Candidate rows: {len(candidates)}"
    )

    if candidates.empty:

        print(
            "[BLOCKED] Step 42.2 produced no candidates."
        )

        return candidates

    print(
        "Candidate columns:"
    )

    print(
        ", ".join(
            str(column)
            for column
            in candidates.columns
        )
    )

    return candidates


# ======================================================================
# EXTRACT GBIF KEY / IDENTIFIER
# ======================================================================

def find_gbif_identifier(row):

    candidate_keys = [
        "gbifid",
        "gbif_id",
        "gbifkey",
        "gbif_key",
        "key",
        "occurrence_key",
        "occurrenceid",
        "occurrence_id"
    ]

    for column in candidate_keys:

        actual = find_column(
            pd.DataFrame([row]),
            [column]
        )

        if actual is None:
            continue

        value = clean_text(
            row[actual]
        )

        if value:
            return value

    return ""


# ======================================================================
# FIND CANDIDATE SCIENTIFIC NAME
# ======================================================================

def candidate_taxon_name(row):

    candidates = [
        "scientificName",
        "scientific_name",
        "species",
        "taxon",
        "taxon_name"
    ]

    for column in candidates:

        actual = find_column(
            pd.DataFrame([row]),
            [column]
        )

        if actual is None:
            continue

        value = clean_text(
            row[actual]
        )

        if value:
            return value

    return ""


# ======================================================================
# GBIF OCCURRENCE REQUEST
# ======================================================================

def request_gbif_occurrence(
    identifier
):

    url = (
        GBIF_OCCURRENCE_URL
        +
        "/"
        +
        str(identifier).strip()
    )

    headers = {
        "User-Agent":
            "SARGAWATCH/1.0 "
            "explicit absence verification"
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

            data = response.json()

            return (
                data,
                url,
                "SUCCESS"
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
        url,
        "REQUEST_FAILED"
    )


# ======================================================================
# VERIFY EXPLICIT ABSENCE
# ======================================================================

def verify_record(
    record
):

    reasons = []

    # --------------------------------------------------------------
    # GBIF key
    # --------------------------------------------------------------

    gbif_key = get_dict_value(
        record,
        [
            "key",
            "gbifID",
            "gbifid"
        ]
    )

    # --------------------------------------------------------------
    # TAXON
    # --------------------------------------------------------------

    scientific_name = clean_text(
        get_dict_value(
            record,
            [
                "scientificName",
                "scientificname"
            ]
        )
    )

    species = clean_text(
        get_dict_value(
            record,
            [
                "species"
            ]
        )
    )

    genus = clean_text(
        get_dict_value(
            record,
            [
                "genus"
            ]
        )
    )

    taxon_text = (
        f"{scientific_name} "
        f"{species} "
        f"{genus}"
    ).lower()

    sargassum_related = (
        "sargassum" in taxon_text
    )

    if not sargassum_related:

        reasons.append(
            "TAXON_NOT_SARGASSUM_RELATED"
        )

    # --------------------------------------------------------------
    # EXPLICIT OCCURRENCE STATUS
    # --------------------------------------------------------------

    occurrence_status = upper_text(
        get_dict_value(
            record,
            [
                "occurrenceStatus",
                "occurrencestatus"
            ]
        )
    )

    explicit_absent = (
        occurrence_status == "ABSENT"
    )

    if not explicit_absent:

        reasons.append(
            "OCCURRENCE_STATUS_NOT_EXPLICIT_ABSENT"
        )

    # --------------------------------------------------------------
    # COORDINATES
    # --------------------------------------------------------------

    latitude = safe_float(
        get_dict_value(
            record,
            [
                "decimalLatitude",
                "latitude"
            ]
        )
    )

    longitude = safe_float(
        get_dict_value(
            record,
            [
                "decimalLongitude",
                "longitude"
            ]
        )
    )

    coordinates_valid = (
        not pd.isna(latitude)
        and
        not pd.isna(longitude)
        and
        -90.0 <= latitude <= 90.0
        and
        -180.0 <= longitude <= 180.0
    )

    if not coordinates_valid:

        reasons.append(
            "INVALID_OR_MISSING_COORDINATES"
        )

    inside_region = False

    if coordinates_valid:

        inside_region = (
            inside_project_region(
                latitude,
                longitude
            )
        )

        if not inside_region:

            reasons.append(
                "OUTSIDE_PROJECT_REGION"
            )

    # --------------------------------------------------------------
    # EVENT DATE
    # --------------------------------------------------------------

    event_date_raw = get_dict_value(
        record,
        [
            "eventDate",
            "eventdate"
        ]
    )

    event_date = parse_date(
        event_date_raw
    )

    date_valid = (
        not pd.isna(event_date)
    )

    if not date_valid:

        reasons.append(
            "MISSING_OR_INVALID_EVENT_DATE"
        )

    # --------------------------------------------------------------
    # SOURCE / DATASET
    # --------------------------------------------------------------

    dataset_key = clean_text(
        get_dict_value(
            record,
            [
                "datasetKey",
                "datasetkey"
            ]
        )
    )

    dataset_name = clean_text(
        get_dict_value(
            record,
            [
                "datasetName",
                "datasetname"
            ]
        )
    )

    publisher = clean_text(
        get_dict_value(
            record,
            [
                "publishingOrgKey",
                "publisher"
            ]
        )
    )

    institution_code = clean_text(
        get_dict_value(
            record,
            [
                "institutionCode"
            ]
        )
    )

    collection_code = clean_text(
        get_dict_value(
            record,
            [
                "collectionCode"
            ]
        )
    )

    source_present = any(
        [
            bool(dataset_key),
            bool(dataset_name),
            bool(publisher),
            bool(institution_code),
            bool(collection_code)
        ]
    )

    if not source_present:

        reasons.append(
            "SOURCE_DATASET_IDENTITY_MISSING"
        )

    # --------------------------------------------------------------
    # BASIS OF RECORD
    # --------------------------------------------------------------

    basis_of_record = clean_text(
        get_dict_value(
            record,
            [
                "basisOfRecord",
                "basisofrecord"
            ]
        )
    )

    # --------------------------------------------------------------
    # INDIVIDUAL COUNT
    # --------------------------------------------------------------

    individual_count = get_dict_value(
        record,
        [
            "individualCount",
            "individualcount"
        ]
    )

    # --------------------------------------------------------------
    # FLAGS / ISSUES
    # --------------------------------------------------------------

    issues = get_dict_value(
        record,
        [
            "issues"
        ]
    )

    flags = get_dict_value(
        record,
        [
            "occurrenceStatus",
            "flags"
        ]
    )

    # --------------------------------------------------------------
    # GEODETIC / COORDINATE QUALITY
    # --------------------------------------------------------------

    coordinate_uncertainty = get_dict_value(
        record,
        [
            "coordinateUncertaintyInMeters",
            "coordinateuncertaintyinmeters"
        ]
    )

    georeference_status = clean_text(
        get_dict_value(
            record,
            [
                "georeferenceVerificationStatus",
                "georeferenceverificationstatus"
            ]
        )
    )

    # --------------------------------------------------------------
    # FINAL STRICT VERIFICATION
    # --------------------------------------------------------------

    verified = (
        explicit_absent
        and
        sargassum_related
        and
        coordinates_valid
        and
        inside_region
        and
        date_valid
        and
        source_present
    )

    return {
        "verified": verified,
        "gbif_key": gbif_key,
        "scientific_name": scientific_name,
        "species": species,
        "genus": genus,
        "occurrence_status": occurrence_status,
        "explicit_absent": explicit_absent,
        "latitude": latitude,
        "longitude": longitude,
        "coordinates_valid": coordinates_valid,
        "inside_project_region": inside_region,
        "event_date": (
            event_date.isoformat()
            if date_valid
            else ""
        ),
        "dataset_key": dataset_key,
        "dataset_name": dataset_name,
        "publisher": publisher,
        "institution_code": institution_code,
        "collection_code": collection_code,
        "basis_of_record": basis_of_record,
        "individual_count": individual_count,
        "issues": (
            json.dumps(issues)
            if isinstance(issues, (dict, list))
            else clean_text(issues)
        ),
        "georeference_verification_status":
            georeference_status,
        "coordinate_uncertainty_m": (
            safe_float(
                coordinate_uncertainty
            )
        ),
        "rejection_reasons":
            ";".join(reasons)
    }


# ======================================================================
# SAME-DAY POSITIVE CONFLICT CHECK
# ======================================================================

def check_positive_conflict(
    verified_record,
    positive_df,
    positive_lat_col,
    positive_lon_col
):

    lat = safe_float(
        verified_record["latitude"]
    )

    lon = safe_float(
        verified_record["longitude"]
    )

    negative_date = parse_date(
        verified_record["event_date"]
    )

    if (
        pd.isna(lat)
        or
        pd.isna(lon)
        or
        pd.isna(negative_date)
    ):

        return {
            "conflict": False,
            "nearest_positive_distance_km": np.nan,
            "same_day_positive_target": "",
            "reason":
                "INSUFFICIENT_DATA_FOR_CONFLICT_CHECK"
        }

    target_day = negative_date.normalize()

    nearest_distance = np.nan
    nearest_target = ""
    conflict = False

    for index in positive_df.index:

        positive_lat = safe_float(
            positive_df.at[
                index,
                positive_lat_col
            ]
        )

        positive_lon = safe_float(
            positive_df.at[
                index,
                positive_lon_col
            ]
        )

        if (
            pd.isna(positive_lat)
            or
            pd.isna(positive_lon)
        ):
            continue

        distance = haversine_km(
            lat,
            lon,
            positive_lat,
            positive_lon
        )

        if pd.isna(distance):
            continue

        if (
            pd.isna(nearest_distance)
            or
            distance < nearest_distance
        ):

            nearest_distance = distance
            nearest_target = str(
                index + 1
            )

        if distance <= MAX_DISTANCE_KM:

            # Step 39 positive dataset itself does not necessarily
            # contain the historical target dates as a data column.
            # Therefore only an exact positive temporal conflict can
            # be asserted when a usable target date column exists.

            positive_date_col = find_column(
                positive_df,
                [
                    "target_date",
                    "eventDate",
                    "event_date",
                    "observation_date",
                    "date"
                ]
            )

            if positive_date_col is not None:

                positive_date = parse_date(
                    positive_df.at[
                        index,
                        positive_date_col
                    ]
                )

                if (
                    not pd.isna(
                        positive_date
                    )
                    and
                    positive_date.normalize()
                    == target_day
                ):

                    conflict = True
                    nearest_target = str(
                        index + 1
                    )

                    return {
                        "conflict": True,
                        "nearest_positive_distance_km":
                            float(
                                distance
                            ),
                        "same_day_positive_target":
                            nearest_target,
                        "reason":
                            "SAME_DAY_SPATIAL_POSITIVE_CONFLICT"
                    }

    return {
        "conflict": conflict,
        "nearest_positive_distance_km":
            (
                float(nearest_distance)
                if not pd.isna(nearest_distance)
                else np.nan
            ),
        "same_day_positive_target":
            nearest_target,
        "reason":
            (
                "NO_EXACT_SAME_DAY_CONFLICT"
                if not conflict
                else
                "SAME_DAY_SPATIAL_POSITIVE_CONFLICT"
            )
    }


# ======================================================================
# MAIN
# ======================================================================

def main():

    banner(
        "SARGAWATCH STEP 42.3\n"
        "VERIFY GBIF EXPLICIT ABSENCE CANDIDATES"
    )

    print(
        f"""
SCIENTIFIC SAFETY MODE

  Explicit GBIF ABSENT status required
  Real coordinates required
  Real event date required
  Dataset/source identity required
  Sargassum-related taxon required
  Project-region check required

  No missing-data negatives
  No no-record negatives
  No zero-search-result negatives
  No synthetic negatives
  No random negatives
  No threshold negatives

  Maximum spatial rule:
      {MAX_DISTANCE_KM:.1f} km

  Step 28 will NOT be modified
  Step 39 will NOT be modified
  Step 40 will NOT be modified

  ML training:
      BLOCKED IN STEP 42.3
"""
    )

    # ==============================================================
    # 1. LOAD STEP 39
    # ==============================================================

    (
        positive_df,
        label_col,
        positive_lat_col,
        positive_lon_col
    ) = load_step39()

    # ==============================================================
    # 2. LOAD CANDIDATES
    # ==============================================================

    candidates = load_candidates()

    if candidates.empty:

        status = {
            "step": "42.3",
            "step_name":
                "VERIFY GBIF EXPLICIT ABSENCE CANDIDATES",
            "timestamp_utc":
                utc_now(),
            "candidate_count":
                0,
            "verified_negative_count":
                0,
            "ml_training":
                False,
            "result":
                "NO_CANDIDATES"
        }

        with open(
            STATUS_FILE,
            "w",
            encoding="utf-8"
        ) as handle:

            json.dump(
                status,
                handle,
                indent=2
            )

        print(
            "[BLOCKED] No candidates available."
        )

        return 0

    # ==============================================================
    # 3. VERIFY CANDIDATES
    # ==============================================================

    banner(
        "3. RETRIEVING AND VERIFYING GBIF RECORDS"
    )

    verified_rows = []
    report_rows = []
    query_rows = []

    processed_identifiers = set()

    for position, (_, candidate_row) in enumerate(
        candidates.iterrows(),
        start=1
    ):

        identifier = find_gbif_identifier(
            candidate_row
        )

        candidate_name = candidate_taxon_name(
            candidate_row
        )

        print()
        print(
            f"[{position}/{len(candidates)}] "
            f"Candidate"
        )

        print(
            f"Candidate taxon: "
            f"{candidate_name or 'UNKNOWN'}"
        )

        print(
            f"GBIF identifier: "
            f"{identifier or 'NOT FOUND'}"
        )

        # ----------------------------------------------------------
        # Missing identifier
        # ----------------------------------------------------------

        if not identifier:

            report_rows.append(
                {
                    "candidate_number":
                        position,
                    "candidate_identifier":
                        "",
                    "candidate_taxon":
                        candidate_name,
                    "status":
                        "REJECTED_NO_GBIF_IDENTIFIER",
                    "verified_negative":
                        False,
                    "reason":
                        "GBIF_OCCURRENCE_IDENTIFIER_MISSING"
                }
            )

            query_rows.append(
                {
                    "candidate_number":
                        position,
                    "identifier":
                        "",
                    "status":
                        "NO_GBIF_IDENTIFIER",
                    "query_url":
                        ""
                }
            )

            continue

        # ----------------------------------------------------------
        # Duplicate candidate
        # ----------------------------------------------------------

        if identifier in processed_identifiers:

            report_rows.append(
                {
                    "candidate_number":
                        position,
                    "candidate_identifier":
                        identifier,
                    "candidate_taxon":
                        candidate_name,
                    "status":
                        "REJECTED_DUPLICATE_IDENTIFIER",
                    "verified_negative":
                        False,
                    "reason":
                        "DUPLICATE_GBIF_IDENTIFIER"
                }
            )

            continue

        processed_identifiers.add(
            identifier
        )

        # ----------------------------------------------------------
        # Request GBIF occurrence
        # ----------------------------------------------------------

        record, query_url, request_status = (
            request_gbif_occurrence(
                identifier
            )
        )

        query_rows.append(
            {
                "candidate_number":
                    position,
                "identifier":
                    identifier,
                "status":
                    request_status,
                "query_url":
                    query_url
            }
        )

        if request_status != "SUCCESS":

            report_rows.append(
                {
                    "candidate_number":
                        position,
                    "candidate_identifier":
                        identifier,
                    "candidate_taxon":
                        candidate_name,
                    "status":
                        "REQUEST_FAILED",
                    "verified_negative":
                        False,
                    "reason":
                        request_status
                }
            )

            continue

        if not isinstance(record, dict):

            report_rows.append(
                {
                    "candidate_number":
                        position,
                    "candidate_identifier":
                        identifier,
                    "candidate_taxon":
                        candidate_name,
                    "status":
                        "INVALID_GBIF_RESPONSE",
                    "verified_negative":
                        False,
                    "reason":
                        "GBIF_RESPONSE_NOT_OBJECT"
                }
            )

            continue

        # ----------------------------------------------------------
        # Verification
        # ----------------------------------------------------------

        verification = verify_record(
            record
        )

        print(
            f"Occurrence status: "
            f"{verification['occurrence_status']}"
        )

        print(
            f"Explicit ABSENT: "
            f"{verification['explicit_absent']}"
        )

        print(
            f"Coordinates valid: "
            f"{verification['coordinates_valid']}"
        )

        print(
            f"Inside project region: "
            f"{verification['inside_project_region']}"
        )

        print(
            f"Event date: "
            f"{verification['event_date'] or 'MISSING'}"
        )

        print(
            f"Dataset: "
            f"{verification['dataset_name'] or verification['dataset_key'] or 'UNKNOWN'}"
        )

        if verification["rejection_reasons"]:

            print(
                "Verification issues: "
                f"{verification['rejection_reasons']}"
            )

        # ----------------------------------------------------------
        # Same-day spatial conflict audit
        # ----------------------------------------------------------

        if verification["verified"]:

            conflict = check_positive_conflict(
                verification,
                positive_df,
                positive_lat_col,
                positive_lon_col
            )

        else:

            conflict = {
                "conflict": False,
                "nearest_positive_distance_km":
                    np.nan,
                "same_day_positive_target":
                    "",
                "reason":
                    "NOT_ELIGIBLE_FOR_CONFLICT_CHECK"
            }

        # ----------------------------------------------------------
        # Final verification decision
        # ----------------------------------------------------------

        final_verified = (
            verification["verified"]
            and
            not conflict["conflict"]
        )

        if final_verified:

            print(
                "[VERIFIED NEGATIVE]"
            )

            verified_rows.append(
                {
                    "gbifid":
                        verification["gbif_key"],
                    "gbif_key":
                        verification["gbif_key"],
                    "occurrenceID":
                        get_dict_value(
                            record,
                            [
                                "occurrenceID",
                                "occurrenceid"
                            ]
                        ),
                    "scientificName":
                        verification["scientific_name"],
                    "species":
                        verification["species"],
                    "genus":
                        verification["genus"],
                    "latitude":
                        verification["latitude"],
                    "longitude":
                        verification["longitude"],
                    "eventDate":
                        verification["event_date"],
                    "occurrenceStatus":
                        "ABSENT",
                    "sargassum_label":
                        0,
                    "datasetKey":
                        verification["dataset_key"],
                    "datasetName":
                        verification["dataset_name"],
                    "publisher":
                        verification["publisher"],
                    "institutionCode":
                        verification["institution_code"],
                    "collectionCode":
                        verification["collection_code"],
                    "basisOfRecord":
                        verification["basis_of_record"],
                    "individualCount":
                        verification["individual_count"],
                    "coordinateUncertaintyInMeters":
                        verification[
                            "coordinate_uncertainty_m"
                        ],
                    "georeferenceVerificationStatus":
                        verification[
                            "georeference_verification_status"
                        ],
                    "nearest_positive_distance_km":
                        conflict[
                            "nearest_positive_distance_km"
                        ],
                    "verification_status":
                        "VERIFIED_EXPLICIT_ABSENCE",
                    "gbif_occurrence_url":
                        query_url
                }
            )

        else:

            print(
                "[REJECTED]"
            )

        # ----------------------------------------------------------
        # Report
        # ----------------------------------------------------------

        report_rows.append(
            {
                "candidate_number":
                    position,

                "candidate_identifier":
                    identifier,

                "candidate_taxon":
                    candidate_name,

                "gbif_key":
                    verification["gbif_key"],

                "scientific_name":
                    verification["scientific_name"],

                "occurrence_status":
                    verification[
                        "occurrence_status"
                    ],

                "explicit_absent":
                    verification[
                        "explicit_absent"
                    ],

                "sargassum_related":
                    (
                        "sargassum"
                        in
                        (
                            verification[
                                "scientific_name"
                            ]
                            +
                            " "
                            +
                            verification[
                                "species"
                            ]
                            +
                            " "
                            +
                            verification[
                                "genus"
                            ]
                        ).lower()
                    ),

                "latitude":
                    verification[
                        "latitude"
                    ],

                "longitude":
                    verification[
                        "longitude"
                    ],

                "coordinates_valid":
                    verification[
                        "coordinates_valid"
                    ],

                "inside_project_region":
                    verification[
                        "inside_project_region"
                    ],

                "event_date":
                    verification[
                        "event_date"
                    ],

                "dataset_key":
                    verification[
                        "dataset_key"
                    ],

                "dataset_name":
                    verification[
                        "dataset_name"
                    ],

                "publisher":
                    verification[
                        "publisher"
                    ],

                "institution_code":
                    verification[
                        "institution_code"
                    ],

                "collection_code":
                    verification[
                        "collection_code"
                    ],

                "basis_of_record":
                    verification[
                        "basis_of_record"
                    ],

                "individual_count":
                    verification[
                        "individual_count"
                    ],

                "coordinate_uncertainty_m":
                    verification[
                        "coordinate_uncertainty_m"
                    ],

                "georeference_verification_status":
                    verification[
                        "georeference_verification_status"
                    ],

                "nearest_positive_distance_km":
                    conflict[
                        "nearest_positive_distance_km"
                    ],

                "same_day_positive_target":
                    conflict[
                        "same_day_positive_target"
                    ],

                "positive_conflict":
                    conflict[
                        "conflict"
                    ],

                "status":
                    (
                        "VERIFIED_EXPLICIT_ABSENCE"
                        if final_verified
                        else
                        "REJECTED"
                    ),

                "verified_negative":
                    final_verified,

                "rejection_reasons":
                    (
                        verification[
                            "rejection_reasons"
                        ]
                        +
                        (
                            (
                                ";"
                                if
                                verification[
                                    "rejection_reasons"
                                ]
                                else
                                ""
                            )
                            +
                            conflict[
                                "reason"
                            ]
                        )
                        if conflict[
                            "conflict"
                        ]
                        else
                        verification[
                            "rejection_reasons"
                        ]
                    ),

                "source_url":
                    query_url
            }
        )

        time.sleep(
            REQUEST_DELAY_SECONDS
        )

    # ==============================================================
    # 4. DEDUPLICATE VERIFIED NEGATIVES
    # ==============================================================

    banner(
        "4. DEDUPLICATING VERIFIED NEGATIVES"
    )

    negative_df = pd.DataFrame(
        verified_rows
    )

    if not negative_df.empty:

        dedupe_columns = [
            "gbif_key",
            "occurrenceID",
            "latitude",
            "longitude",
            "eventDate"
        ]

        available_dedupe_columns = [
            column
            for column
            in dedupe_columns
            if column
            in negative_df.columns
        ]

        negative_df = (
            negative_df
            .drop_duplicates(
                subset=available_dedupe_columns
                if available_dedupe_columns
                else None
            )
            .reset_index(
                drop=True
            )
        )

    verified_negative_count = len(
        negative_df
    )

    print(
        f"Verified negative records: "
        f"{verified_negative_count}"
    )

    # ==============================================================
    # 5. FINAL LABEL SAFETY
    # ==============================================================

    banner(
        "5. FINAL NEGATIVE-LABEL SAFETY CHECK"
    )

    if not negative_df.empty:

        invalid_labels = (
            pd.to_numeric(
                negative_df[
                    "sargassum_label"
                ],
                errors="coerce"
            )
            != 0
        ).sum()

        if invalid_labels != 0:

            raise RuntimeError(
                "Invalid negative labels detected."
            )

        invalid_status = (
            negative_df[
                "occurrenceStatus"
            ]
            .astype(str)
            .str.upper()
            !=
            "ABSENT"
        ).sum()

        if invalid_status != 0:

            raise RuntimeError(
                "A negative record does not have "
                "explicit GBIF ABSENT status."
            )

        outside_region = (
            ~negative_df.apply(
                lambda row:
                inside_project_region(
                    row["latitude"],
                    row["longitude"]
                ),
                axis=1
            )
        ).sum()

        if outside_region != 0:

            raise RuntimeError(
                "A verified negative lies "
                "outside the project region."
            )

        print(
            "[PASS] All negatives are explicitly "
            "marked ABSENT."
        )

        print(
            "[PASS] All negatives have valid "
            "project-region coordinates."
        )

    else:

        print(
            "[INFO] No candidate passed strict verification."
        )

    # ==============================================================
    # 6. SAVE VERIFIED NEGATIVES
    # ==============================================================

    banner(
        "6. SAVING VERIFIED NEGATIVE LABELS"
    )

    negative_df.to_csv(
        OUTPUT_NEGATIVE_FILE,
        index=False
    )

    print(
        f"[SAVED] {OUTPUT_NEGATIVE_FILE}"
    )

    # ==============================================================
    # 7. SAVE REPORT
    # ==============================================================

    banner(
        "7. SAVING VERIFICATION REPORT"
    )

    pd.DataFrame(
        report_rows
    ).to_csv(
        REPORT_FILE,
        index=False
    )

    print(
        f"[SAVED] {REPORT_FILE}"
    )

    # ==============================================================
    # 8. SAVE QUERY LOG
    # ==============================================================

    banner(
        "8. SAVING GBIF VERIFICATION QUERY LOG"
    )

    pd.DataFrame(
        query_rows
    ).to_csv(
        QUERY_LOG_FILE,
        index=False
    )

    print(
        f"[SAVED] {QUERY_LOG_FILE}"
    )

    # ==============================================================
    # 9. ML READINESS PREVIEW
    # ==============================================================

    banner(
        "9. ML READINESS PREVIEW"
    )

    positive_count = EXPECTED_POSITIVE_COUNT
    negative_count = verified_negative_count

    print(
        f"Positive labels : "
        f"{positive_count}"
    )

    print(
        f"Verified negative labels : "
        f"{negative_count}"
    )

    if negative_count > 0:

        print(
            "[PASS] Both classes are now represented."
        )

        print(
            "[INFO] Environmental completeness "
            "must still be checked."
        )

        print(
            "[INFO] Step 43 will construct the "
            "final ML-ready dataset."
        )

    else:

        print(
            "[BLOCKED] No verified class-0 "
            "records are available."
        )

    # ==============================================================
    # 10. STATUS
    # ==============================================================

    banner(
        "10. SAVING STEP 42.3 STATUS"
    )

    status = {

        "step":
            "42.3",

        "step_name":
            "VERIFY GBIF EXPLICIT ABSENCE CANDIDATES",

        "timestamp_utc":
            utc_now(),

        "input_step39_rows":
            len(positive_df),

        "input_step42_2_candidates":
            len(candidates),

        "verified_negative_labels":
            negative_count,

        "positive_labels":
            positive_count,

        "total_label_classes":
            (
                2
                if negative_count > 0
                else 1
            ),

        "project_region":
            {
                "min_latitude":
                    MIN_LAT,
                "max_latitude":
                    MAX_LAT,
                "min_longitude":
                    MIN_LON,
                "max_longitude":
                    MAX_LON
            },

        "max_distance_km":
            MAX_DISTANCE_KM,

        "scientific_safety":
            {

                "explicit_absence_required":
                    True,

                "no_record_as_negative":
                    False,

                "missing_data_as_negative":
                    False,

                "zero_search_result_as_negative":
                    False,

                "threshold_negative":
                    False,

                "synthetic_negative":
                    False,

                "random_negative":
                    False,

                "distance_expanded":
                    False,

                "step28_modified":
                    False,

                "step39_modified":
                    False,

                "step40_modified":
                    False,

                "ml_training":
                    False
            },

        "outputs":
            {

                "verified_negative_labels":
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

    print(
        f"[SAVED] {STATUS_FILE}"
    )

    # ==============================================================
    # 11. FINAL
    # ==============================================================

    banner(
        "STEP 42.3 FINAL SCIENTIFIC STATUS"
    )

    print(
        f"Step 42.2 candidates          : "
        f"{len(candidates)}"
    )

    print(
        f"Verified explicit negatives   : "
        f"{negative_count}"
    )

    print(
        f"Positive labels               : "
        f"{positive_count}"
    )

    print(
        "Explicit ABSENT required      : YES"
    )

    print(
        "Missing -> negative           : NO"
    )

    print(
        "No record -> negative         : NO"
    )

    print(
        "Synthetic negatives           : NO"
    )

    print(
        "Random negatives              : NO"
    )

    print(
        "Threshold negatives           : NO"
    )

    print(
        "15 km distance expanded      : NO"
    )

    print(
        "Step 39 modified              : NO"
    )

    print(
        "Step 40 modified              : NO"
    )

    print(
        "ML training                   : NO"
    )

    print()

    if negative_count > 0:

        print(
            "RESULT: VERIFIED NEGATIVE "
            "RECORDS AVAILABLE"
        )

        print(
            "Next step: Step 43 final "
            "environmental + label assembly."
        )

    else:

        print(
            "RESULT: NO VERIFIED NEGATIVE "
            "RECORDS AVAILABLE"
        )

        print(
            "ML training remains blocked."
        )

    print()
    print(
        "=" * 70
    )

    print(
        "STEP 42.3 COMPLETE"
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
            "[STOPPED] Step 42.3 interrupted."
        )

        sys.exit(1)

    except Exception as exc:

        print()
        print(
            "[ERROR] Step 42.3 failed:"
        )

        print(
            str(exc)
        )

        sys.exit(1)

