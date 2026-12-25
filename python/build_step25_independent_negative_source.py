"""
======================================================================
SARGAWATCH STEP 25
INDEPENDENT VERIFIED NEGATIVE SOURCE
======================================================================

PURPOSE
-------
Investigate whether independent GBIF records provide scientifically
defensible NEGATIVE evidence for the verified Sargassum targets.

SCIENTIFIC SAFETY
-----------------
A target receives a Step 25 negative label (0) ONLY when:

    1. GBIF explicitly reports occurrenceStatus = ABSENT.
    2. The GBIF record has valid coordinates.
    3. The record comes from a Sargassum taxon search.
    4. The record is NOT inferred absence.
    5. The GBIF evidence is within MAX_MATCH_DISTANCE_KM.
    6. The record passes final defensive validation.
    7. The evidence record is assigned to only ONE target.

IMPORTANT
---------
NO RECORD != ABSENCE

individualCount = 0 alone != ABSENCE

Different species != ABSENCE

Environmental conditions != ABSENCE

Missing environmental values != ABSENCE

Random labels != ABSENCE

Synthetic labels != ABSENCE

Step 21 is NEVER modified.

Step 23 is NEVER modified.

Step 25 does NOT artificially balance the ML classes.

If no scientifically defensible independent negative evidence exists,
ZERO negative labels are created.

OUTPUT
------
processed_data/
    step25_independent_negative/
        step25_gbif_raw_records.csv
        step25_gbif_negative_records.csv
        step25_candidate_records.csv
        step25_verified_negative_labels.csv
        step25_independent_negative_status.json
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


# ----------------------------------------------------------------------
# STEP 21
# ----------------------------------------------------------------------

STEP21_FILE = (
    BASE_DIR
    / "processed_data"
    / "step21_ml_ready_dataset.csv"
)


# ----------------------------------------------------------------------
# STEP 23
# ----------------------------------------------------------------------

STEP23_FILE = (
    BASE_DIR
    / "processed_data"
    / "step23_verified_sargassum"
    / "step23_verified_sargassum_labels.csv"
)


# ----------------------------------------------------------------------
# OUTPUT
# ----------------------------------------------------------------------

OUTPUT_DIR = (
    BASE_DIR
    / "processed_data"
    / "step25_independent_negative"
)


RAW_GBIF_FILE = (
    OUTPUT_DIR
    / "step25_gbif_raw_records.csv"
)


GBIF_NEGATIVE_FILE = (
    OUTPUT_DIR
    / "step25_gbif_negative_records.csv"
)


CANDIDATE_FILE = (
    OUTPUT_DIR
    / "step25_candidate_records.csv"
)


VERIFIED_NEGATIVE_FILE = (
    OUTPUT_DIR
    / "step25_verified_negative_labels.csv"
)


STATUS_FILE = (
    OUTPUT_DIR
    / "step25_independent_negative_status.json"
)


# ----------------------------------------------------------------------
# GBIF API
# ----------------------------------------------------------------------

GBIF_URL = (
    "https://api.gbif.org/v1/occurrence/search"
)


# ======================================================================
# SEARCH TERMS
# ======================================================================

SEARCH_TERMS = [
    "Sargassum",
    "Sargassum natans",
    "Sargassum fluitans",
]


# ======================================================================
# SEARCH SETTINGS
# ======================================================================

MAX_MATCH_DISTANCE_KM = 25.0

SEARCH_BUFFER_DEGREES = 2.0

PAGE_SIZE = 300

MAX_PAGES_PER_TERM = 100

REQUEST_TIMEOUT = 90

REQUEST_RETRIES = 3

REQUEST_DELAY_SECONDS = 0.5

RETRY_DELAY_SECONDS = 3


# ======================================================================
# SCIENTIFIC SAFETY
# ======================================================================

# Never accept GBIF inferred absence.
ALLOW_GBIF_INFERRED_ABSENCE = False


# ======================================================================
# PRINT HELPERS
# ======================================================================

def print_line():
    print("=" * 72)


def print_section(title):
    print()
    print_line()
    print(title)
    print_line()


# ======================================================================
# SAFE FLOAT
# ======================================================================

def safe_float(value):
    """
    Safely convert a value to float.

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


# ======================================================================
# SAFE BOOLEAN
# ======================================================================

def safe_bool(value):
    """
    Safely convert common CSV/API boolean representations.

    IMPORTANT:
    This prevents bool(np.nan) from becoming True.
    """

    if value is None:
        return False

    if isinstance(value, bool):
        return value

    if isinstance(value, (np.bool_,)):
        return bool(value)

    try:

        if pd.isna(value):
            return False

    except Exception:
        pass

    if isinstance(value, (int, float, np.integer, np.floating)):

        if value == 1:
            return True

        if value == 0:
            return False

    text = str(value).strip().lower()

    return text in {
        "true",
        "1",
        "yes",
        "y",
    }


# ======================================================================
# HAVERSINE DISTANCE
# ======================================================================

def haversine_km(
    lat1,
    lon1,
    lat2,
    lon2,
):
    """
    Great-circle distance between two geographic coordinates.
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
        * 2.0
        * math.asin(math.sqrt(a))
    )


# ======================================================================
# FIND COLUMN
# ======================================================================

def first_existing_column(
    df,
    candidates,
):
    """
    Return the first matching dataframe column.
    Matching is case-insensitive.
    """

    lower_map = {
        str(column).strip().lower(): column
        for column in df.columns
    }

    for candidate in candidates:

        key = (
            str(candidate)
            .strip()
            .lower()
        )

        if key in lower_map:
            return lower_map[key]

    return None


# ======================================================================
# NORMALIZE TEXT
# ======================================================================

def normalize_text(value):

    if value is None:
        return ""

    try:

        if pd.isna(value):
            return ""

    except Exception:
        pass

    return (
        str(value)
        .strip()
        .lower()
    )


# ======================================================================
# ISSUE TEXT
# ======================================================================

def issue_text(value):

    if value is None:
        return ""

    try:

        if pd.isna(value):
            return ""

    except Exception:
        pass

    if isinstance(value, list):

        return " ".join(
            str(item)
            for item in value
        ).lower()

    return str(value).lower()


# ======================================================================
# GBIF REQUEST
# ======================================================================

def request_gbif(
    params,
    retries=REQUEST_RETRIES,
):
    """
    Query GBIF with retry handling.
    """

    for attempt in range(
        1,
        retries + 1,
    ):

        try:

            response = requests.get(
                GBIF_URL,
                params=params,
                timeout=REQUEST_TIMEOUT,
                headers={
                    "User-Agent":
                        "SARGAWATCH/1.0 "
                        "(scientific research)"
                },
            )

            response.raise_for_status()

            data = response.json()

            if not isinstance(
                data,
                dict,
            ):
                raise ValueError(
                    "GBIF response is not a JSON object."
                )

            return data

        except Exception as exc:

            print(
                "GBIF request failed "
                f"(attempt {attempt}/{retries}): "
                f"{exc}"
            )

            if attempt < retries:

                time.sleep(
                    RETRY_DELAY_SECONDS
                    * attempt
                )

    return None


# ======================================================================
# LOAD STEP 21
# ======================================================================

def load_step21():

    print_section(
        "1. CHECKING STEP 21 DATASET"
    )

    if not STEP21_FILE.exists():

        raise FileNotFoundError(
            "Step 21 dataset not found:\n"
            f"{STEP21_FILE}"
        )

    df = pd.read_csv(
        STEP21_FILE
    )

    print(
        f"Step 21 rows loaded: {len(df)}"
    )

    print(
        f"Step 21 columns: {len(df.columns)}"
    )

    required_columns = [
        "target_id",
        "latitude",
        "longitude",
    ]

    missing = [
        column
        for column in required_columns
        if column not in df.columns
    ]

    if missing:

        raise ValueError(
            "Step 21 is missing required "
            f"columns: {missing}"
        )

    # --------------------------------------------------------------
    # TARGET COORDINATES
    # --------------------------------------------------------------

    df["target_latitude"] = pd.to_numeric(
        df["latitude"],
        errors="coerce",
    )

    df["target_longitude"] = pd.to_numeric(
        df["longitude"],
        errors="coerce",
    )

    valid = (
        df["target_latitude"].between(
            -90,
            90,
        )
        &
        df["target_longitude"].between(
            -180,
            180,
        )
    )

    invalid_count = int(
        (~valid).sum()
    )

    print(
        f"Invalid target coordinates: "
        f"{invalid_count}"
    )

    df = df.loc[
        valid
    ].copy()

    if df.empty:

        raise ValueError(
            "Step 21 contains no valid "
            "target coordinates."
        )

    df.reset_index(
        drop=True,
        inplace=True,
    )

    print(
        f"Valid target locations: "
        f"{len(df)}"
    )

    return df


# ======================================================================
# LOAD STEP 23
# ======================================================================

def load_step23():

    print_section(
        "2. CHECKING STEP 23 VERIFIED LABELS"
    )

    if not STEP23_FILE.exists():

        raise FileNotFoundError(
            "Step 23 file not found:\n"
            f"{STEP23_FILE}"
        )

    df = pd.read_csv(
        STEP23_FILE
    )

    print(
        f"Step 23 rows: {len(df)}"
    )

    required_columns = [
        "target_id",
        "sargassum_label",
        "label_status",
        "label_source",
    ]

    missing = [
        column
        for column in required_columns
        if column not in df.columns
    ]

    if missing:

        raise ValueError(
            "Step 23 is missing required "
            f"columns: {missing}"
        )

    labels = pd.to_numeric(
        df["sargassum_label"],
        errors="coerce",
    )

    positive_count = int(
        (labels == 1).sum()
    )

    negative_count = int(
        (labels == 0).sum()
    )

    missing_count = int(
        labels.isna().sum()
    )

    print(
        f"Step 23 positive labels: "
        f"{positive_count}"
    )

    print(
        f"Step 23 negative labels: "
        f"{negative_count}"
    )

    print(
        f"Step 23 unlabeled rows: "
        f"{missing_count}"
    )

    return df


# ======================================================================
# BUILD SEARCH REGION
# ======================================================================

def build_region(targets):

    print_section(
        "3. BUILDING GBIF SEARCH REGION"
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

    gbif_min_lat = max(
        -90,
        min_lat - SEARCH_BUFFER_DEGREES,
    )

    gbif_max_lat = min(
        90,
        max_lat + SEARCH_BUFFER_DEGREES,
    )

    gbif_min_lon = max(
        -180,
        min_lon - SEARCH_BUFFER_DEGREES,
    )

    gbif_max_lon = min(
        180,
        max_lon + SEARCH_BUFFER_DEGREES,
    )

    geometry = (
        "POLYGON(("
        f"{gbif_min_lon} {gbif_min_lat},"
        f"{gbif_max_lon} {gbif_min_lat},"
        f"{gbif_max_lon} {gbif_max_lat},"
        f"{gbif_min_lon} {gbif_max_lat},"
        f"{gbif_min_lon} {gbif_min_lat}"
        "))"
    )

    print(
        f"Target latitude: "
        f"{min_lat:.6f} to {max_lat:.6f}"
    )

    print(
        f"Target longitude: "
        f"{min_lon:.6f} to {max_lon:.6f}"
    )

    print(
        f"GBIF latitude: "
        f"{gbif_min_lat:.6f} to "
        f"{gbif_max_lat:.6f}"
    )

    print(
        f"GBIF longitude: "
        f"{gbif_min_lon:.6f} to "
        f"{gbif_max_lon:.6f}"
    )

    print()

    print(
        "GBIF geometry:"
    )

    print(
        geometry
    )

    return geometry


# ======================================================================
# BUILD SOURCE ID
# ======================================================================

def build_source_id(
    record,
    search_term,
):
    """
    Create a stable identifier for a GBIF record.
    """

    gbif_key = record.get(
        "key"
    )

    if gbif_key is not None:

        return (
            f"gbif_key:{gbif_key}"
        )

    occurrence_id = record.get(
        "occurrenceID"
    )

    if occurrence_id:

        return (
            f"occurrenceID:{occurrence_id}"
        )

    return (
        f"{search_term}|"
        f"{record.get('decimalLatitude')}|"
        f"{record.get('decimalLongitude')}|"
        f"{record.get('eventDate')}|"
        f"{record.get('datasetKey')}|"
        f"{record.get('catalogNumber')}"
    )


# ======================================================================
# SEARCH GBIF FOR ABSENCE
# ======================================================================

def search_gbif_absence(
    term,
    geometry,
):

    print_section(
        f"4. GBIF EXPLICIT ABSENCE SEARCH: {term}"
    )

    print(
        "Search mode: EXPLICIT ABSENCE ONLY"
    )

    print(
        "GBIF query parameter:"
    )

    print(
        "occurrenceStatus=ABSENT"
    )

    print(
        "No-records will NOT be interpreted as absence."
    )

    records = []

    seen_ids = set()

    offset = 0

    for page_number in range(
        1,
        MAX_PAGES_PER_TERM + 1,
    ):

        params = {
            "scientificName": term,
            "occurrenceStatus": "ABSENT",
            "geometry": geometry,
            "limit": PAGE_SIZE,
            "offset": offset,
        }

        data = request_gbif(
            params
        )

        if data is None:

            print(
                "No usable GBIF response."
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
            "count"
        )

        new_count = 0

        for record in page:

            if not isinstance(
                record,
                dict,
            ):
                continue

            source_id = build_source_id(
                record,
                term,
            )

            if source_id in seen_ids:
                continue

            seen_ids.add(
                source_id
            )

            record[
                "_gbif_search_term"
            ] = term

            record[
                "_gbif_source_id"
            ] = source_id

            record[
                "_gbif_search_mode"
            ] = (
                "occurrenceStatus=ABSENT"
            )

            records.append(
                record
            )

            new_count += 1

        print(
            f"page={page_number} | "
            f"records={len(page)} | "
            f"new={new_count} | "
            f"unique={len(records)}"
            +
            (
                f" | reported_total={total}"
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
                    break

            except Exception:
                pass

        if len(page) < PAGE_SIZE:
            break

        if new_count == 0:

            print(
                "Stopping because the page "
                "contained no new records."
            )

            break

        offset += PAGE_SIZE

        time.sleep(
            REQUEST_DELAY_SECONDS
        )

    print()

    print(
        f"Unique records for '{term}': "
        f"{len(records)}"
    )

    return records


# ======================================================================
# SAVE RAW RECORDS
# ======================================================================

def save_raw_records(
    records,
):

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    df = pd.DataFrame(
        records
    )

    df.to_csv(
        RAW_GBIF_FILE,
        index=False,
    )

    print()

    print(
        "Raw GBIF records saved:"
    )

    print(
        RAW_GBIF_FILE
    )

    return df


# ======================================================================
# VALIDATE GBIF ABSENCE RECORDS
# ======================================================================

def validate_gbif_records(
    records,
):

    print_section(
        "5. STRICT GBIF NEGATIVE-EVIDENCE VALIDATION"
    )

    if not records:

        print(
            "No GBIF records returned."
        )

        print(
            "Zero records are NOT interpreted as absence."
        )

        return pd.DataFrame()

    df = pd.DataFrame(
        records
    )

    print(
        f"Records entering validation: "
        f"{len(df)}"
    )

    # --------------------------------------------------------------
    # COORDINATES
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

    if (
        lat_col is None
        or lon_col is None
    ):

        print(
            "Required GBIF coordinate "
            "fields are missing."
        )

        return pd.DataFrame()

    df["latitude"] = pd.to_numeric(
        df[lat_col],
        errors="coerce",
    )

    df["longitude"] = pd.to_numeric(
        df[lon_col],
        errors="coerce",
    )

    valid_coordinates = (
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

    invalid_coordinates = int(
        (~valid_coordinates).sum()
    )

    print(
        f"Invalid/missing coordinates: "
        f"{invalid_coordinates}"
    )

    df = df.loc[
        valid_coordinates
    ].copy()

    if df.empty:

        print(
            "No records remain after "
            "coordinate validation."
        )

        return pd.DataFrame()

    # --------------------------------------------------------------
    # OCCURRENCE STATUS
    # --------------------------------------------------------------

    status_col = first_existing_column(
        df,
        [
            "occurrenceStatus",
            "occurrence_status",
        ],
    )

    if status_col is None:

        print(
            "GBIF occurrenceStatus field "
            "not found."
        )

        return pd.DataFrame()

    df[
        "gbif_occurrence_status_raw"
    ] = df[status_col]

    df[
        "gbif_status_normalized"
    ] = (
        df[
            "gbif_occurrence_status_raw"
        ]
        .apply(normalize_text)
    )

    explicit_absent = (
        df[
            "gbif_status_normalized"
        ]
        == "absent"
    )

    print(
        f"Explicit ABSENT records: "
        f"{int(explicit_absent.sum())}"
    )

    # --------------------------------------------------------------
    # SEARCH MODE VALIDATION
    # --------------------------------------------------------------

    if "_gbif_search_mode" in df.columns:

        correct_search_mode = (
            df[
                "_gbif_search_mode"
            ]
            .astype(str)
            .eq(
                "occurrenceStatus=ABSENT"
            )
        )

    else:

        correct_search_mode = pd.Series(
            False,
            index=df.index,
        )

    print(
        "Records queried using explicit "
        "ABSENT mode: "
        f"{int(correct_search_mode.sum())}"
    )

    # --------------------------------------------------------------
    # TAXON SEARCH VALIDATION
    # --------------------------------------------------------------

    if "_gbif_search_term" in df.columns:

        taxon_search_valid = (
            df[
                "_gbif_search_term"
            ]
            .astype(str)
            .str.strip()
            .str.lower()
            .isin(
                {
                    "sargassum",
                    "sargassum natans",
                    "sargassum fluitans",
                }
            )
        )

    else:

        taxon_search_valid = pd.Series(
            False,
            index=df.index,
        )

    print(
        "Records associated with Sargassum "
        "search terms: "
        f"{int(taxon_search_valid.sum())}"
    )

    # --------------------------------------------------------------
    # ISSUES
    # --------------------------------------------------------------

    issues_col = first_existing_column(
        df,
        [
            "issues",
            "issue",
        ],
    )

    if issues_col is not None:

        df[
            "gbif_issues_raw"
        ] = df[issues_col]

    else:

        df[
            "gbif_issues_raw"
        ] = ""

    df[
        "_issue_text"
    ] = (
        df[
            "gbif_issues_raw"
        ]
        .apply(issue_text)
    )

    # --------------------------------------------------------------
    # INDIVIDUAL COUNT
    # --------------------------------------------------------------

    count_col = first_existing_column(
        df,
        [
            "individualCount",
            "individualcount",
        ],
    )

    if count_col is not None:

        df[
            "gbif_individual_count"
        ] = pd.to_numeric(
            df[count_col],
            errors="coerce",
        )

    else:

        df[
            "gbif_individual_count"
        ] = np.nan

    # --------------------------------------------------------------
    # INFERRED ABSENCE DETECTION
    # --------------------------------------------------------------

    inferred_issue = (
        df["_issue_text"]
        .str.contains(
            "occurrence_status_inferred",
            case=False,
            na=False,
        )
        |
        df["_issue_text"]
        .str.contains(
            "occurrence status inferred",
            case=False,
            na=False,
        )
        |
        df["_issue_text"]
        .str.contains(
            "occurrence_status_inferred_from_individual_count",
            case=False,
            na=False,
        )
        |
        df["_issue_text"]
        .str.contains(
            "occurrence_status_inferred_from_basis_of_record",
            case=False,
            na=False,
        )
    )

    # --------------------------------------------------------------
    # individualCount=0 DIAGNOSTIC ONLY
    # --------------------------------------------------------------

    df[
        "gbif_individual_count_zero"
    ] = (
        df[
            "gbif_individual_count"
        ]
        == 0
    )

    df[
        "gbif_absence_inferred"
    ] = inferred_issue

    # --------------------------------------------------------------
    # STRICT VERIFICATION
    # --------------------------------------------------------------

    if ALLOW_GBIF_INFERRED_ABSENCE:

        verified = (
            explicit_absent
            &
            correct_search_mode
            &
            taxon_search_valid
        )

    else:

        verified = (
            explicit_absent
            &
            correct_search_mode
            &
            taxon_search_valid
            &
            ~df[
                "gbif_absence_inferred"
            ]
        )

    df[
        "verified_negative"
    ] = verified

    # --------------------------------------------------------------
    # DIAGNOSTICS
    # --------------------------------------------------------------

    print(
        f"Inferred-absence records: "
        f"{int(df['gbif_absence_inferred'].sum())}"
    )

    print(
        f"individualCount=0 records: "
        f"{int(df['gbif_individual_count_zero'].sum())}"
    )

    print(
        f"Strict verified negatives: "
        f"{int(df['verified_negative'].sum())}"
    )

    # --------------------------------------------------------------
    # RETURN ONLY VERIFIED RECORDS
    # --------------------------------------------------------------

    verified_df = df.loc[
        df["verified_negative"]
    ].copy()

    verified_df.drop(
        columns=[
            "_issue_text",
        ],
        errors="ignore",
        inplace=True,
    )

    return verified_df


# ======================================================================
# DEDUPLICATE VERIFIED RECORDS
# ======================================================================

def deduplicate_records(
    df,
):

    print_section(
        "6. DEDUPLICATING VERIFIED GBIF RECORDS"
    )

    if df.empty:

        print(
            "No verified records."
        )

        return df

    before = len(df)

    if "_gbif_source_id" in df.columns:

        df = df.drop_duplicates(
            subset=[
                "_gbif_source_id"
            ],
            keep="first",
        )

    else:

        subset = [
            column
            for column in [
                "latitude",
                "longitude",
                "scientificName",
                "eventDate",
            ]
            if column in df.columns
        ]

        if subset:

            df = df.drop_duplicates(
                subset=subset,
                keep="first",
            )

        else:

            df = df.drop_duplicates(
                keep="first"
            )

    print(
        f"Duplicates removed: "
        f"{before - len(df)}"
    )

    print(
        f"Unique verified records: "
        f"{len(df)}"
    )

    return df.reset_index(
        drop=True
    )


# ======================================================================
# SAVE VERIFIED GBIF RECORDS
# ======================================================================

def save_verified_gbif_records(
    df,
):

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    df.to_csv(
        GBIF_NEGATIVE_FILE,
        index=False,
    )

    print()

    print(
        "Verified GBIF evidence saved:"
    )

    print(
        GBIF_NEGATIVE_FILE
    )


# ======================================================================
# MATCH VERIFIED NEGATIVES TO TARGETS
# ======================================================================

def match_targets(
    targets,
    gbif_negatives,
):

    print_section(
        "7. ASSOCIATING VERIFIED GBIF EVIDENCE WITH TARGETS"
    )

    output = targets.copy()

    # --------------------------------------------------------------
    # STEP 25 FIELDS
    # --------------------------------------------------------------

    output[
        "step25_negative_label"
    ] = np.nan

    output[
        "step25_label_status"
    ] = ""

    output[
        "step25_label_source"
    ] = ""

    output[
        "step25_gbif_source_id"
    ] = ""

    output[
        "step25_evidence_distance_km"
    ] = np.nan

    output[
        "step25_scientific_name"
    ] = ""

    output[
        "step25_evidence_status"
    ] = ""

    output[
        "step25_evidence_occurrence_status"
    ] = ""

    if gbif_negatives.empty:

        print(
            "No verified GBIF negative "
            "evidence available."
        )

        output[
            "step25_label_status"
        ] = (
            "NO_INDEPENDENT_NEGATIVE_EVIDENCE"
        )

        return output

    # --------------------------------------------------------------
    # GLOBAL EVIDENCE ASSIGNMENT
    # --------------------------------------------------------------
    #
    # IMPORTANT:
    # One GBIF source record must not be assigned
    # to multiple targets.
    #
    # We therefore build all target/evidence pairs,
    # sort by distance, then assign each source only once.
    # --------------------------------------------------------------

    candidate_pairs = []

    for target_index, target in output.iterrows():

        target_id = str(
            target.get(
                "target_id",
                "",
            )
        ).strip()

        target_lat = safe_float(
            target.get(
                "target_latitude"
            )
        )

        target_lon = safe_float(
            target.get(
                "target_longitude"
            )
        )

        if (
            pd.isna(target_lat)
            or pd.isna(target_lon)
        ):
            continue

        for record_index, record in gbif_negatives.iterrows():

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
                or pd.isna(record_lon)
            ):
                continue

            distance = haversine_km(
                target_lat,
                target_lon,
                record_lat,
                record_lon,
            )

            if distance > MAX_MATCH_DISTANCE_KM:
                continue

            source_id = str(
                record.get(
                    "_gbif_source_id",
                    "",
                )
            ).strip()

            if not source_id:
                continue

            candidate_pairs.append(
                {
                    "target_index":
                        target_index,

                    "target_id":
                        target_id,

                    "record_index":
                        record_index,

                    "source_id":
                        source_id,

                    "distance_km":
                        distance,
                }
            )

    if not candidate_pairs:

        print(
            "No GBIF verified-negative "
            "records fall within "
            f"{MAX_MATCH_DISTANCE_KM} km "
            "of any target."
        )

        return output

    candidate_pairs_df = pd.DataFrame(
        candidate_pairs
    )

    # --------------------------------------------------------------
    # CLOSEST EVIDENCE FIRST
    # --------------------------------------------------------------

    candidate_pairs_df = (
        candidate_pairs_df
        .sort_values(
            by=[
                "distance_km",
                "target_id",
                "source_id",
            ],
            ascending=[
                True,
                True,
                True,
            ],
        )
        .reset_index(
            drop=True
        )
    )

    used_targets = set()

    used_sources = set()

    matched = 0

    for _, pair in candidate_pairs_df.iterrows():

        target_index = pair[
            "target_index"
        ]

        source_id = str(
            pair[
                "source_id"
            ]
        ).strip()

        if target_index in used_targets:
            continue

        if source_id in used_sources:
            continue

        record = gbif_negatives.loc[
            pair["record_index"]
        ]

        # ----------------------------------------------------------
        # DEFENSIVE VALIDATION
        # ----------------------------------------------------------

        status = normalize_text(
            record.get(
                "gbif_occurrence_status_raw",
                "",
            )
        )

        verified = safe_bool(
            record.get(
                "verified_negative",
                False,
            )
        )

        inferred = safe_bool(
            record.get(
                "gbif_absence_inferred",
                False,
            )
        )

        search_mode = str(
            record.get(
                "_gbif_search_mode",
                "",
            )
        ).strip()

        search_term = normalize_text(
            record.get(
                "_gbif_search_term",
                "",
            )
        )

        if status != "absent":
            continue

        if not verified:
            continue

        if inferred:
            continue

        if (
            search_mode
            != "occurrenceStatus=ABSENT"
        ):
            continue

        if search_term not in {
            "sargassum",
            "sargassum natans",
            "sargassum fluitans",
        }:
            continue

        if (
            float(pair["distance_km"])
            > MAX_MATCH_DISTANCE_KM
        ):
            continue

        # ----------------------------------------------------------
        # ASSIGN EVIDENCE
        # ----------------------------------------------------------

        output.at[
            target_index,
            "step25_negative_label",
        ] = 0

        output.at[
            target_index,
            "step25_label_status",
        ] = "VERIFIED_NEGATIVE"

        output.at[
            target_index,
            "step25_label_source",
        ] = "GBIF"

        output.at[
            target_index,
            "step25_gbif_source_id",
        ] = source_id

        output.at[
            target_index,
            "step25_evidence_distance_km",
        ] = float(
            pair["distance_km"]
        )

        output.at[
            target_index,
            "step25_scientific_name",
        ] = str(
            record.get(
                "scientificName",
                "",
            )
        )

        output.at[
            target_index,
            "step25_evidence_status",
        ] = "absence"

        output.at[
            target_index,
            "step25_evidence_occurrence_status",
        ] = "ABSENT"

        used_targets.add(
            target_index
        )

        used_sources.add(
            source_id
        )

        matched += 1

    print()

    print(
        f"Potential target/evidence pairs: "
        f"{len(candidate_pairs_df)}"
    )

    print(
        f"Targets matched with verified "
        f"GBIF absence: {matched}"
    )

    print(
        f"Unique GBIF sources assigned: "
        f"{len(used_sources)}"
    )

    if matched > 0:

        print(
            "PASS: no single GBIF source "
            "record was assigned to multiple targets."
        )

    return output


# ======================================================================
# SAVE CANDIDATE ASSOCIATIONS
# ======================================================================

def save_candidate_records(
    targets,
    gbif_records,
):

    print_section(
        "8. SAVING GBIF TARGET ASSOCIATION CANDIDATES"
    )

    rows = []

    if not gbif_records.empty:

        for _, target in targets.iterrows():

            target_lat = safe_float(
                target.get(
                    "target_latitude"
                )
            )

            target_lon = safe_float(
                target.get(
                    "target_longitude"
                )
            )

            if (
                pd.isna(target_lat)
                or pd.isna(target_lon)
            ):
                continue

            for _, record in gbif_records.iterrows():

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
                    or pd.isna(record_lon)
                ):
                    continue

                distance = haversine_km(
                    target_lat,
                    target_lon,
                    record_lat,
                    record_lon,
                )

                if distance > MAX_MATCH_DISTANCE_KM:
                    continue

                rows.append(
                    {
                        "target_id":
                            target.get(
                                "target_id",
                                "",
                            ),

                        "target_latitude":
                            target_lat,

                        "target_longitude":
                            target_lon,

                        "gbif_source_id":
                            record.get(
                                "_gbif_source_id",
                                "",
                            ),

                        "scientific_name":
                            record.get(
                                "scientificName",
                                "",
                            ),

                        "gbif_search_term":
                            record.get(
                                "_gbif_search_term",
                                "",
                            ),

                        "gbif_occurrence_status":
                            record.get(
                                "gbif_occurrence_status_raw",
                                "",
                            ),

                        "gbif_absence_inferred":
                            record.get(
                                "gbif_absence_inferred",
                                False,
                            ),

                        "gbif_individual_count":
                            record.get(
                                "gbif_individual_count",
                                np.nan,
                            ),

                        "distance_km":
                            distance,

                        "candidate_type":
                            "VERIFIED_GBIF_ABSENCE",

                        "source":
                            "GBIF",
                    }
                )

    candidate_df = pd.DataFrame(
        rows
    )

    if candidate_df.empty:

        candidate_df = pd.DataFrame(
            columns=[
                "target_id",
                "target_latitude",
                "target_longitude",
                "gbif_source_id",
                "scientific_name",
                "gbif_search_term",
                "gbif_occurrence_status",
                "gbif_absence_inferred",
                "gbif_individual_count",
                "distance_km",
                "candidate_type",
                "source",
            ]
        )

    candidate_df.to_csv(
        CANDIDATE_FILE,
        index=False,
    )

    print(
        f"Candidate association rows: "
        f"{len(candidate_df)}"
    )

    print(
        CANDIDATE_FILE
    )

    return candidate_df


# ======================================================================
# FINAL SAFETY VALIDATION
# ======================================================================

def validate_safety(
    labels,
):

    print_section(
        "9. FINAL NEGATIVE LABEL SAFETY VALIDATION"
    )

    negatives = labels.loc[
        labels[
            "step25_negative_label"
        ]
        == 0
    ].copy()

    if negatives.empty:

        print(
            "Negative labels created: 0"
        )

        print(
            "SAFETY VALIDATION: PASS"
        )

        return True

    invalid_source = (
        negatives[
            "step25_label_source"
        ]
        .astype(str)
        .str.strip()
        .ne("GBIF")
        .sum()
    )

    invalid_status = (
        negatives[
            "step25_evidence_status"
        ]
        .astype(str)
        .str.strip()
        .ne("absence")
        .sum()
    )

    invalid_occurrence = (
        negatives[
            "step25_evidence_occurrence_status"
        ]
        .astype(str)
        .str.strip()
        .str.upper()
        .ne("ABSENT")
        .sum()
    )

    invalid_distance = (
        negatives[
            "step25_evidence_distance_km"
        ]
        .isna()
        .sum()
    )

    over_distance = (
        negatives[
            "step25_evidence_distance_km"
        ]
        > MAX_MATCH_DISTANCE_KM
    ).sum()

    missing_source = (
        negatives[
            "step25_gbif_source_id"
        ]
        .astype(str)
        .str.strip()
        .eq("")
        .sum()
    )

    print(
        f"Negative labels: {len(negatives)}"
    )

    print(
        f"Invalid source: {invalid_source}"
    )

    print(
        f"Invalid evidence status: "
        f"{invalid_status}"
    )

    print(
        f"Invalid occurrenceStatus: "
        f"{invalid_occurrence}"
    )

    print(
        f"Missing distance: "
        f"{invalid_distance}"
    )

    print(
        f"Over {MAX_MATCH_DISTANCE_KM} km: "
        f"{over_distance}"
    )

    print(
        f"Missing source ID: "
        f"{missing_source}"
    )

    # --------------------------------------------------------------
    # SOURCE UNIQUENESS
    # --------------------------------------------------------------

    duplicate_sources = (
        negatives[
            "step25_gbif_source_id"
        ]
        .astype(str)
        .duplicated()
        .sum()
    )

    print(
        f"GBIF source reused across targets: "
        f"{duplicate_sources}"
    )

    passed = (
        invalid_source == 0
        and
        invalid_status == 0
        and
        invalid_occurrence == 0
        and
        invalid_distance == 0
        and
        over_distance == 0
        and
        missing_source == 0
        and
        duplicate_sources == 0
    )

    if passed:

        print()

        print(
            "PASS: every Step 25 negative "
            "has valid verified GBIF "
            "absence evidence."
        )

        return True

    print()

    print(
        "FAIL: Step 25 safety validation failed."
    )

    return False


# ======================================================================
# BUILD FINAL NEGATIVE FILE
# ======================================================================

def build_negative_file(
    labels,
):

    print_section(
        "10. BUILDING VERIFIED NEGATIVE LABEL FILE"
    )

    negatives = labels.loc[
        labels[
            "step25_negative_label"
        ]
        == 0
    ].copy()

    negatives.to_csv(
        VERIFIED_NEGATIVE_FILE,
        index=False,
    )

    print(
        f"Verified negative targets: "
        f"{len(negatives)}"
    )

    print(
        VERIFIED_NEGATIVE_FILE
    )

    return negatives


# ======================================================================
# BUILD ML DIAGNOSTIC
# ======================================================================

def build_ml_diagnostic(
    targets,
    step23,
    step25_labels,
):

    print_section(
        "11. ML LABEL AVAILABILITY DIAGNOSTIC"
    )

    step23_map = {}

    for _, row in step23.iterrows():

        target_id = str(
            row.get(
                "target_id",
                "",
            )
        ).strip()

        label = safe_float(
            row.get(
                "sargassum_label"
            )
        )

        if target_id:

            step23_map[
                target_id
            ] = label

    positive_count = 0

    step23_negative_count = 0

    step25_negative_count = 0

    unlabeled_count = 0

    overlap_count = 0

    conflict_count = 0

    for _, row in step25_labels.iterrows():

        target_id = str(
            row.get(
                "target_id",
                "",
            )
        ).strip()

        step23_label = step23_map.get(
            target_id,
            np.nan,
        )

        step25_label = safe_float(
            row.get(
                "step25_negative_label"
            )
        )

        if step23_label == 1:

            positive_count += 1

        elif step23_label == 0:

            step23_negative_count += 1

        if step25_label == 0:

            step25_negative_count += 1

        if (
            step23_label == 0
            and
            step25_label == 0
        ):

            overlap_count += 1

        if (
            step23_label == 1
            and
            step25_label == 0
        ):

            conflict_count += 1

        if (
            pd.isna(step23_label)
            and
            pd.isna(step25_label)
        ):

            unlabeled_count += 1

    print(
        f"Step 23 positives: "
        f"{positive_count}"
    )

    print(
        f"Step 23 negatives: "
        f"{step23_negative_count}"
    )

    print(
        f"Step 25 independent negatives: "
        f"{step25_negative_count}"
    )

    print(
        f"Targets with no label from "
        f"Step 23/25: {unlabeled_count}"
    )

    print(
        f"Negative overlap: "
        f"{overlap_count}"
    )

    print(
        f"Positive/negative conflict: "
        f"{conflict_count}"
    )

    if conflict_count > 0:

        print()

        print(
            "WARNING: conflicting evidence "
            "requires manual scientific review."
        )

    print()

    print(
        "IMPORTANT:"
    )

    print(
        "Step 25 does NOT artificially "
        "balance ML classes."
    )

    print(
        "Step 25 does NOT convert "
        "unlabeled targets to 0."
    )

    return {
        "step23_positive_targets":
            int(positive_count),

        "step23_negative_targets":
            int(step23_negative_count),

        "step25_independent_negative_targets":
            int(step25_negative_count),

        "unlabeled_targets":
            int(unlabeled_count),

        "negative_overlap":
            int(overlap_count),

        "positive_negative_conflicts":
            int(conflict_count),
    }


# ======================================================================
# SAVE STATUS
# ======================================================================

def save_status(
    targets,
    step23,
    raw_count,
    verified_count,
    negative_targets,
    ml_diagnostic,
):

    print_section(
        "12. SAVING STEP 25 STATUS"
    )

    step23_labels = pd.to_numeric(
        step23[
            "sargassum_label"
        ],
        errors="coerce",
    )

    status = {

        "step":
            25,

        "step_name":
            "independent_verified_negative_source",

        "primary_source":
            "GBIF",

        "gbif_api":
            GBIF_URL,

        "target_rows":
            int(len(targets)),

        "step23_positive_labels":
            int(
                (step23_labels == 1).sum()
            ),

        "step23_negative_labels":
            int(
                (step23_labels == 0).sum()
            ),

        "gbif_raw_records":
            int(raw_count),

        "gbif_verified_negative_records":
            int(verified_count),

        "verified_negative_targets":
            int(len(negative_targets)),

        "maximum_match_distance_km":
            float(
                MAX_MATCH_DISTANCE_KM
            ),

        "gbif_query_requires_absent_status":
            True,

        "gbif_inferred_absence_allowed":
            bool(
                ALLOW_GBIF_INFERRED_ABSENCE
            ),

        "no_record_interpreted_as_absence":
            False,

        "different_species_interpreted_as_absence":
            False,

        "individual_count_zero_alone_interpreted_as_absence":
            False,

        "environmental_features_used_for_labels":
            False,

        "random_labels_created":
            False,

        "synthetic_labels_created":
            False,

        "threshold_labels_created":
            False,

        "missing_values_converted_to_negative":
            False,

        "one_gbif_source_assigned_to_multiple_targets":
            False,

        "step21_modified":
            False,

        "step23_modified":
            False,

        "step24_required":
            False,

        "negative_labels_require_verified_gbif_source":
            True,

        "negative_labels_require_geographic_match":
            True,

        "evidence_radius_is_not_a_survey_area_claim":
            True,

        "ml_diagnostic":
            ml_diagnostic,

        "result":
            (
                "STEP25_INDEPENDENT_NEGATIVES_FOUND"
                if len(negative_targets) > 0
                else
                "STEP25_NO_INDEPENDENT_NEGATIVE_EVIDENCE"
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
        "SARGAWATCH STEP 25"
    )

    print(
        "INDEPENDENT VERIFIED "
        "NEGATIVE SOURCE"
    )

    print(
        "SOURCE: GBIF"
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
        "  No artificial negative labels"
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
        "  No individualCount=0 = absence"
    )

    print(
        "  Explicit GBIF ABSENT required"
    )

    print(
        "  Geographic match required"
    )

    print(
        f"  Maximum distance: "
        f"{MAX_MATCH_DISTANCE_KM} km"
    )

    print(
        "  One GBIF source cannot be "
        "assigned to multiple targets"
    )

    # ==================================================================
    # LOAD STEP 21
    # ==================================================================

    targets = load_step21()

    # ==================================================================
    # LOAD STEP 23
    # ==================================================================

    step23 = load_step23()

    # ==================================================================
    # BUILD SEARCH REGION
    # ==================================================================

    geometry = build_region(
        targets
    )

    # ==================================================================
    # QUERY GBIF
    # ==================================================================

    print_section(
        "4. QUERYING GBIF FOR EXPLICIT NEGATIVE EVIDENCE"
    )

    all_records = []

    for term in SEARCH_TERMS:

        records = search_gbif_absence(
            term=term,
            geometry=geometry,
        )

        all_records.extend(
            records
        )

    print()

    print(
        f"Total raw GBIF records: "
        f"{len(all_records)}"
    )

    # ==================================================================
    # SAVE RAW
    # ==================================================================

    save_raw_records(
        all_records
    )

    # ==================================================================
    # VALIDATE
    # ==================================================================

    verified = validate_gbif_records(
        all_records
    )

    # ==================================================================
    # DEDUPLICATE
    # ==================================================================

    verified = deduplicate_records(
        verified
    )

    print()

    print(
        f"Final strict GBIF records: "
        f"{len(verified)}"
    )

    # ==================================================================
    # SAVE VERIFIED EVIDENCE
    # ==================================================================

    save_verified_gbif_records(
        verified
    )

    # ==================================================================
    # MATCH TARGETS
    # ==================================================================

    step25_labels = match_targets(
        targets=targets,
        gbif_negatives=verified,
    )

    # ==================================================================
    # SAFETY VALIDATION
    # ==================================================================

    safety_ok = validate_safety(
        step25_labels
    )

    if not safety_ok:

        raise RuntimeError(
            "STEP 25 SAFETY VALIDATION FAILED. "
            "No final result should be used."
        )

    # ==================================================================
    # SAVE CANDIDATES
    # ==================================================================

    save_candidate_records(
        targets=targets,
        gbif_records=verified,
    )

    # ==================================================================
    # BUILD NEGATIVE FILE
    # ==================================================================

    negative_targets = build_negative_file(
        step25_labels
    )

    # ==================================================================
    # ML DIAGNOSTIC
    # ==================================================================

    ml_diagnostic = build_ml_diagnostic(
        targets=targets,
        step23=step23,
        step25_labels=step25_labels,
    )

    # ==================================================================
    # SAVE STATUS
    # ==================================================================

    status = save_status(
        targets=targets,
        step23=step23,
        raw_count=len(all_records),
        verified_count=len(verified),
        negative_targets=negative_targets,
        ml_diagnostic=ml_diagnostic,
    )

    # ==================================================================
    # FINAL SUMMARY
    # ==================================================================

    print()

    print_line()

    print(
        "SARGAWATCH STEP 25 COMPLETE"
    )

    print_line()

    print(
        f"Target locations: "
        f"{len(targets)}"
    )

    print(
        f"Step 23 positives: "
        f"{ml_diagnostic['step23_positive_targets']}"
    )

    print(
        f"Step 23 negatives: "
        f"{ml_diagnostic['step23_negative_targets']}"
    )

    print(
        f"Raw GBIF records: "
        f"{len(all_records)}"
    )

    print(
        f"Strict verified GBIF records: "
        f"{len(verified)}"
    )

    print(
        f"Step 25 verified negative targets: "
        f"{len(negative_targets)}"
    )

    print(
        f"Unlabeled targets: "
        f"{ml_diagnostic['unlabeled_targets']}"
    )

    print()

    print(
        "NO RECORD = ABSENCE: NO"
    )

    print(
        "DIFFERENT SPECIES = ABSENCE: NO"
    )

    print(
        "individualCount=0 alone = ABSENCE: NO"
    )

    print(
        "ENVIRONMENTAL FEATURES USED FOR LABELS: NO"
    )

    print(
        "RANDOM LABELS CREATED: NO"
    )

    print(
        "SYNTHETIC LABELS CREATED: NO"
    )

    print(
        "THRESHOLD LABELS CREATED: NO"
    )

    print(
        "MISSING VALUES -> NEGATIVE: NO"
    )

    print(
        "STEP 21 MODIFIED: NO"
    )

    print(
        "STEP 23 MODIFIED: NO"
    )

    print(
        "STRICT GBIF ABSENCE VERIFICATION: YES"
    )

    print(
        "ONE GBIF SOURCE -> MULTIPLE TARGETS: NO"
    )

    print(
        "MAXIMUM ASSOCIATION DISTANCE: "
        f"{MAX_MATCH_DISTANCE_KM} km"
    )

    print_line()

    if len(negative_targets) > 0:

        print(
            "SARGAWATCH_RESULT="
            "STEP25_INDEPENDENT_NEGATIVES_FOUND"
        )

        print()

        print(
            "Independent verified GBIF "
            "negative evidence exists."
        )

        print(
            "These records can be considered "
            "for later scientific ML label integration."
        )

        print(
            "Step 23 was NOT modified."
        )

    else:

        print(
            "SARGAWATCH_RESULT="
            "STEP25_NO_INDEPENDENT_NEGATIVE_EVIDENCE"
        )

        print()

        print(
            "No strict independent GBIF "
            "negative evidence was matched "
            "to the targets."
        )

        print(
            "NO artificial negative labels "
            "were created."
        )

        print(
            "This does NOT prove Sargassum "
            "was absent."
        )

        print()

        print(
            "ML STATUS:"
        )

        print(
            "Step 23 currently contains "
            "verified positive labels only."
        )

        print(
            "Step 25 did not find sufficient "
            "independent verified class-0 evidence."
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

    print()

    print(
        "OUTPUT FILES:"
    )

    print(
        f"Raw GBIF records:"
    )

    print(
        RAW_GBIF_FILE
    )

    print()

    print(
        "Verified GBIF evidence:"
    )

    print(
        GBIF_NEGATIVE_FILE
    )

    print()

    print(
        "Candidate associations:"
    )

    print(
        CANDIDATE_FILE
    )

    print()

    print(
        "Verified negative labels:"
    )

    print(
        VERIFIED_NEGATIVE_FILE
    )

    print()

    print(
        "Status:"
    )

    print(
        STATUS_FILE
    )

    print_line()


# ======================================================================
# ENTRY POINT
# ======================================================================

if __name__ == "__main__":
    main()