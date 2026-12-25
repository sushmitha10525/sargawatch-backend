"""
======================================================================
SARGAWATCH STEP 58
ACQUIRE NEW REAL NEGATIVE CANDIDATES
======================================================================

PURPOSE
-------
Acquire NEW, REAL, INDEPENDENT negative observations for Sargassum
without reusing the two old verified negatives.

STEP 57 CONCLUSION
------------------
The two existing verified negatives:

    Negative 1:
        latitude  = 1.577
        longitude = 98.7581
        date       = 2015-02-01

    Negative 2:
        latitude  = 1.5745
        longitude = 98.7585
        date       = 2015-02-01

could not obtain all four environmental features from the available
raw NetCDF sources.

Therefore:

    DO NOT REPAIR THE OLD NEGATIVES.

Instead, Step 58 searches for NEW real negative/absence candidates.

SCIENTIFIC SAFETY MODE
----------------------
1. REAL DATA ONLY
2. INDEPENDENT NEGATIVE EVIDENCE ONLY
3. NO RANDOM NEGATIVE CREATION
4. NO SYNTHETIC LABELS
5. NO ENVIRONMENTAL IMPUTATION
6. NO INTERPOLATION
7. NO SPATIAL AVERAGING
8. NO TEMPORAL INTERPOLATION
9. NO ENVIRONMENTAL VALUES CREATED HERE
10. OLD NEGATIVES ARE EXCLUDED
11. STEP 59 performs environmental validation
12. EXISTING VERIFIED LABELS ARE NEVER MODIFIED

IMPORTANT
---------
Step 58 is ONLY candidate acquisition.

It does NOT decide whether a candidate is suitable for ML.

Step 59 will require:

    SST
    Chlorophyll
    Turbidity / Kd_490
    Current speed

to all have:

    REAL
    EXACT-DATE
    VALID

values.

OUTPUT
------
processed_data/step58_real_negative_candidates.csv
======================================================================
"""

from __future__ import annotations

import os
import sys
import hashlib
from pathlib import Path
from typing import Optional

import pandas as pd


# ======================================================================
# PATHS
# ======================================================================

BASE_DIR = Path(__file__).resolve().parent

PROCESSED_DIR = BASE_DIR / "processed_data"

OUTPUT_FILE = (
    PROCESSED_DIR /
    "step58_real_negative_candidates.csv"
)

# ----------------------------------------------------------------------
# Possible existing independent negative sources.
#
# Step 58 DOES NOT invent records.
# It searches existing real datasets already present in the project.
# ----------------------------------------------------------------------

SOURCE_FILES = [
    PROCESSED_DIR / "step26_independent_negative_candidates.csv",
    PROCESSED_DIR / "step25_gbif_negative_records.csv",
    PROCESSED_DIR / "step25_independent_negative_records.csv",
    PROCESSED_DIR / "step25_gbif_absent_records.csv",
    PROCESSED_DIR / "step42_3_verified_gbif_negative_labels.csv",
]


# ======================================================================
# OLD NEGATIVES
# ======================================================================

OLD_NEGATIVES = [
    {
        "latitude": 1.577,
        "longitude": 98.7581,
        "date": "2015-02-01",
    },
    {
        "latitude": 1.5745,
        "longitude": 98.7585,
        "date": "2015-02-01",
    },
]


# ======================================================================
# OUTPUT COLUMNS
# ======================================================================

OUTPUT_COLUMNS = [
    "candidate_id",
    "latitude",
    "longitude",
    "date",
    "label",
    "negative_evidence",
    "evidence_source",
    "source_record_id",
    "basis",
]


# ======================================================================
# UTILITY FUNCTIONS
# ======================================================================

def normalize_column_name(value: str) -> str:
    """
    Normalize a column name for flexible matching.
    """
    value = str(value).strip().lower()

    replacements = {
        " ": "_",
        "-": "_",
        ".": "_",
        "/": "_",
        "(": "",
        ")": "",
    }

    for old, new in replacements.items():
        value = value.replace(old, new)

    return value


def normalized_columns(df: pd.DataFrame) -> dict:
    """
    Return:

        normalized name -> original column name
    """
    result = {}

    for column in df.columns:
        result[normalize_column_name(column)] = column

    return result


def find_column(
    df: pd.DataFrame,
    candidates: list[str],
) -> Optional[str]:
    """
    Find the first matching column.
    """

    mapping = normalized_columns(df)

    # Exact normalized match
    for candidate in candidates:
        key = normalize_column_name(candidate)

        if key in mapping:
            return mapping[key]

    # Partial match
    for candidate in candidates:
        key = normalize_column_name(candidate)

        for normalized, original in mapping.items():
            if key in normalized:
                return original

    return None


def clean_coordinate(value) -> Optional[float]:
    """
    Convert coordinate to finite float.
    """

    try:
        value = float(value)
    except Exception:
        return None

    if pd.isna(value):
        return None

    if value < -180 or value > 180:
        return None

    return value


def clean_latitude(value) -> Optional[float]:
    value = clean_coordinate(value)

    if value is None:
        return None

    if value < -90 or value > 90:
        return None

    return value


def clean_longitude(value) -> Optional[float]:
    value = clean_coordinate(value)

    if value is None:
        return None

    if value < -180 or value > 180:
        return None

    return value


def normalize_date(value) -> Optional[str]:
    """
    Convert a date-like value to YYYY-MM-DD.
    """

    if value is None:
        return None

    try:
        parsed = pd.to_datetime(value, errors="coerce")

        if pd.isna(parsed):
            return None

        return parsed.strftime("%Y-%m-%d")

    except Exception:
        return None


def is_old_negative(
    latitude: float,
    longitude: float,
    date: str,
) -> bool:
    """
    Strictly exclude the two old negatives.

    Exact coordinate/date match is used.
    """

    for old in OLD_NEGATIVES:

        if (
            abs(latitude - old["latitude"]) < 1e-9
            and
            abs(longitude - old["longitude"]) < 1e-9
            and
            date == old["date"]
        ):
            return True

    return False


def create_candidate_id(
    latitude: float,
    longitude: float,
    date: str,
    source: str,
    source_record_id: str,
) -> str:
    """
    Stable candidate identifier.
    """

    raw = (
        f"{latitude:.8f}|"
        f"{longitude:.8f}|"
        f"{date}|"
        f"{source}|"
        f"{source_record_id}"
    )

    digest = hashlib.sha256(
        raw.encode("utf-8")
    ).hexdigest()[:16]

    return f"NEG58_{digest}"


# ======================================================================
# READ SOURCE FILE
# ======================================================================

def read_csv_safely(path: Path) -> Optional[pd.DataFrame]:

    if not path.exists():
        return None

    try:

        df = pd.read_csv(
            path,
            low_memory=False,
        )

        return df

    except Exception as exc:

        print()
        print(
            f"WARNING: Could not read source:"
        )
        print(f"  {path}")
        print(f"  {exc}")

        return None


# ======================================================================
# EXTRACT NEGATIVE RECORDS
# ======================================================================

def extract_negative_records(
    df: pd.DataFrame,
    source_path: Path,
) -> list[dict]:

    records = []

    # ------------------------------------------------------------------
    # Locate coordinates
    # ------------------------------------------------------------------

    lat_col = find_column(
        df,
        [
            "latitude",
            "lat",
            "decimalLatitude",
        ],
    )

    lon_col = find_column(
        df,
        [
            "longitude",
            "lon",
            "lng",
            "decimalLongitude",
        ],
    )

    # ------------------------------------------------------------------
    # Locate date
    # ------------------------------------------------------------------

    date_col = find_column(
        df,
        [
            "date",
            "eventDate",
            "event_date",
            "observation_date",
            "occurrence_date",
            "sampling_date",
        ],
    )

    # ------------------------------------------------------------------
    # Locate evidence/status
    # ------------------------------------------------------------------

    status_col = find_column(
        df,
        [
            "occurrenceStatus",
            "occurrence_status",
            "status",
            "presence",
            "presence_absence",
            "presenceabsence",
            "label",
            "class",
        ],
    )

    # ------------------------------------------------------------------
    # Locate record identifier
    # ------------------------------------------------------------------

    record_id_col = find_column(
        df,
        [
            "gbifID",
            "gbif_id",
            "record_id",
            "id",
            "occurrenceID",
            "occurrence_id",
            "catalogNumber",
            "catalog_number",
        ],
    )

    # ------------------------------------------------------------------
    # Basic requirement
    # ------------------------------------------------------------------

    if lat_col is None or lon_col is None:

        print()
        print("  SKIPPED SOURCE")
        print(f"  {source_path}")
        print("  Reason: latitude/longitude columns not found.")

        return records

    if date_col is None:

        print()
        print("  SKIPPED SOURCE")
        print(f"  {source_path}")
        print("  Reason: date column not found.")

        return records

    print()
    print("  Source:")
    print(f"    {source_path}")

    print()
    print("  Detected columns:")

    print(f"    latitude : {lat_col}")
    print(f"    longitude: {lon_col}")
    print(f"    date     : {date_col}")

    print(
        f"    status   : "
        f"{status_col if status_col else 'NOT FOUND'}"
    )

    print(
        f"    record id: "
        f"{record_id_col if record_id_col else 'NOT FOUND'}"
    )

    # ------------------------------------------------------------------
    # Iterate records
    # ------------------------------------------------------------------

    for index, row in df.iterrows():

        latitude = clean_latitude(
            row.get(lat_col)
        )

        longitude = clean_longitude(
            row.get(lon_col)
        )

        date = normalize_date(
            row.get(date_col)
        )

        if latitude is None:
            continue

        if longitude is None:
            continue

        if date is None:
            continue

        # --------------------------------------------------------------
        # Require explicit negative evidence
        # --------------------------------------------------------------

        status_value = None

        if status_col is not None:

            raw_status = row.get(status_col)

            if not pd.isna(raw_status):

                status_value = str(
                    raw_status
                ).strip().lower()

        # --------------------------------------------------------------
        # Accepted explicit negative values
        # --------------------------------------------------------------

        negative_statuses = {
            "absent",
            "absence",
            "false",
            "0",
            "negative",
            "not detected",
            "not_detected",
            "not detected",
            "none",
            "no",
            "not observed",
            "not_observed",
        }

        # --------------------------------------------------------------
        # If no status column, do NOT assume negative.
        # --------------------------------------------------------------

        if status_col is None:

            continue

        if status_value not in negative_statuses:

            continue

        # --------------------------------------------------------------
        # Exclude the old two negatives
        # --------------------------------------------------------------

        if is_old_negative(
            latitude,
            longitude,
            date,
        ):

            continue

        # --------------------------------------------------------------
        # Evidence
        # --------------------------------------------------------------

        evidence = (
            f"Explicit negative/absence evidence: "
            f"{status_value}"
        )

        if record_id_col is not None:

            raw_record_id = row.get(
                record_id_col
            )

            if pd.isna(raw_record_id):
                source_record_id = str(index)

            else:
                source_record_id = str(
                    raw_record_id
                )

        else:

            source_record_id = str(index)

        candidate_id = create_candidate_id(
            latitude=latitude,
            longitude=longitude,
            date=date,
            source=str(source_path),
            source_record_id=source_record_id,
        )

        records.append(
            {
                "candidate_id": candidate_id,
                "latitude": latitude,
                "longitude": longitude,
                "date": date,
                "label": 0,
                "negative_evidence": evidence,
                "evidence_source": str(
                    source_path
                ),
                "source_record_id": source_record_id,
                "basis": (
                    "REAL_EXPLICIT_ABSENCE"
                ),
            }
        )

    return records


# ======================================================================
# REMOVE DUPLICATES
# ======================================================================

def deduplicate_records(
    records: list[dict],
) -> list[dict]:

    if not records:
        return []

    df = pd.DataFrame(records)

    # --------------------------------------------------------------
    # Exact scientific observation duplicate:
    #
    # same location + same date
    # --------------------------------------------------------------

    df = df.drop_duplicates(
        subset=[
            "latitude",
            "longitude",
            "date",
        ],
        keep="first",
    )

    return df.to_dict(
        orient="records"
    )


# ======================================================================
# WRITE OUTPUT
# ======================================================================

def write_output(
    records: list[dict],
) -> None:

    PROCESSED_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    if records:

        df = pd.DataFrame(
            records,
            columns=OUTPUT_COLUMNS,
        )

    else:

        df = pd.DataFrame(
            columns=OUTPUT_COLUMNS
        )

    df.to_csv(
        OUTPUT_FILE,
        index=False,
    )


# ======================================================================
# MAIN
# ======================================================================

def main():

    print()
    print("=" * 78)
    print("SARGAWATCH STEP 58")
    print("ACQUIRE NEW REAL NEGATIVE CANDIDATES")
    print("=" * 78)

    print()
    print("SCIENTIFIC SAFETY MODE")
    print()
    print("  REAL DATA ONLY")
    print("  INDEPENDENT NEGATIVE EVIDENCE ONLY")
    print("  NO RANDOM NEGATIVE CREATION")
    print("  NO SYNTHETIC VALUES")
    print("  NO IMPUTATION")
    print("  NO INTERPOLATION")
    print("  NO SPATIAL AVERAGING")
    print("  NO TEMPORAL INTERPOLATION")
    print("  NO ENVIRONMENTAL VALUES CREATED")
    print("  OLD NEGATIVES EXCLUDED")
    print("  EXISTING VERIFIED LABELS PRESERVED")
    print()

    print("=" * 78)
    print("1. OUTPUT")
    print("=" * 78)

    print()
    print(OUTPUT_FILE)

    print()
    print("=" * 78)
    print("2. EXISTING OLD NEGATIVES")
    print("=" * 78)

    print()

    for i, item in enumerate(
        OLD_NEGATIVES,
        start=1,
    ):

        print(
            f"  OLD NEGATIVE {i}: "
            f"{item['latitude']}, "
            f"{item['longitude']}, "
            f"{item['date']}"
        )

    print()
    print(
        "These records will NOT be reused."
    )

    print()
    print("=" * 78)
    print("3. SEARCHING REAL NEGATIVE SOURCES")
    print("=" * 78)

    all_records = []

    found_source = False

    for source_path in SOURCE_FILES:

        if not source_path.exists():

            continue

        found_source = True

        print()
        print("-" * 78)

        df = read_csv_safely(
            source_path
        )

        if df is None:
            continue

        print(
            f"  Rows loaded: {len(df):,}"
        )

        records = extract_negative_records(
            df,
            source_path,
        )

        print(
            f"  Explicit negative candidates: "
            f"{len(records):,}"
        )

        all_records.extend(records)

    # ==================================================================
    # NO SOURCE
    # ==================================================================

    if not found_source:

        print()
        print("=" * 78)
        print("NO EXISTING NEGATIVE SOURCE FOUND")
        print("=" * 78)

        print()
        print(
            "Step 58 cannot create negative labels "
            "without real negative evidence."
        )

        print()
        print(
            "No random ocean locations will be generated."
        )

        print()
        print(
            "No synthetic absence records will be generated."
        )

        print()
        print(
            "The output CSV will still be created "
            "with the required schema."
        )

        write_output([])

        print()
        print(
            "Empty candidate file written:"
        )
        print(
            f"  {OUTPUT_FILE}"
        )

        print()
        print(
            "You need to provide an independent "
            "real absence/negative source."
        )

        return

    # ==================================================================
    # DEDUPLICATION
    # ==================================================================

    print()
    print("=" * 78)
    print("4. DEDUPLICATING REAL NEGATIVE CANDIDATES")
    print("=" * 78)

    before = len(all_records)

    all_records = deduplicate_records(
        all_records
    )

    after = len(all_records)

    print()
    print(
        f"  Before deduplication: {before:,}"
    )

    print(
        f"  After deduplication : {after:,}"
    )

    # ==================================================================
    # FINAL SAFETY CHECK
    # ==================================================================

    print()
    print("=" * 78)
    print("5. FINAL SAFETY CHECK")
    print("=" * 78)

    safe_records = []

    for record in all_records:

        latitude = record["latitude"]
        longitude = record["longitude"]
        date = record["date"]

        # --------------------------------------------------------------
        # Coordinate validation
        # --------------------------------------------------------------

        if not (
            -90 <= latitude <= 90
        ):
            continue

        if not (
            -180 <= longitude <= 180
        ):
            continue

        # --------------------------------------------------------------
        # Date validation
        # --------------------------------------------------------------

        if not date:
            continue

        # --------------------------------------------------------------
        # Must be class 0
        # --------------------------------------------------------------

        if record["label"] != 0:
            continue

        # --------------------------------------------------------------
        # Must explicitly say absence/negative
        # --------------------------------------------------------------

        if record["basis"] != (
            "REAL_EXPLICIT_ABSENCE"
        ):
            continue

        # --------------------------------------------------------------
        # Old negative protection
        # --------------------------------------------------------------

        if is_old_negative(
            latitude,
            longitude,
            date,
        ):
            continue

        safe_records.append(
            record
        )

    print()
    print(
        f"  Safe candidates: "
        f"{len(safe_records):,}"
    )

    # ==================================================================
    # WRITE
    # ==================================================================

    print()
    print("=" * 78)
    print("6. WRITING STEP 58 OUTPUT")
    print("=" * 78)

    write_output(
        safe_records
    )

    print()
    print(
        "Candidate file written:"
    )

    print(
        f"  {OUTPUT_FILE}"
    )

    # ==================================================================
    # SUMMARY
    # ==================================================================

    print()
    print("=" * 78)
    print("7. FINAL SUMMARY")
    print("=" * 78)

    print()

    print(
        f"NEW REAL NEGATIVE CANDIDATES: "
        f"{len(safe_records):,}"
    )

    print()

    if safe_records:

        print(
            "The candidates contain REAL "
            "negative/absence evidence."
        )

        print()
        print(
            "Environmental values have NOT been "
            "created or modified."
        )

        print()
        print(
            "Next step:"
        )

        print(
            "  python "
            ".\\build_step59_validate_new_negative_environmental_features.py"
        )

    else:

        print(
            "NO SAFE NEW NEGATIVE CANDIDATES FOUND."
        )

        print()
        print(
            "Step 59 cannot validate candidates "
            "until real negative evidence is available."
        )

    print()
    print("=" * 78)
    print("STEP 58 COMPLETE")
    print("=" * 78)

    print()


# ======================================================================
# ENTRY POINT
# ======================================================================

if __name__ == "__main__":
    main()