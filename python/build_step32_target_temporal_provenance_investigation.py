"""
======================================================================
SARGAWATCH STEP 32
TARGET TEMPORAL PROVENANCE INVESTIGATION
======================================================================

PURPOSE
-------
Determine whether the 75 VERIFIED Sargassum target records have
original observation dates/times available in their source data.

This step is INVESTIGATION ONLY.

It does NOT:
    - create dates
    - guess dates
    - assign today's date
    - assign environmental source dates
    - infer dates from filenames
    - interpolate dates
    - modify labels
    - modify environmental values
    - recover environmental features
    - modify Step 27
    - modify Step 28
    - modify Step 29
    - modify Step 30
    - modify Step 31

SCIENTIFIC SAFETY RULES
-----------------------
1. Existing labels are preserved.
2. No labels are created.
3. No negative labels are created.
4. No environmental values are assigned.
5. No synthetic dates are created.
6. No dates are guessed.
7. No dates are inferred from environmental files.
8. No date is copied from the latest environmental observation.
9. No interpolation.
10. No nearest-neighbour recovery.
11. No mean/median imputation.
12. Target coordinates remain unchanged.
13. Step 27 remains unchanged.
14. Step 28 remains unchanged.
15. Step 31 remains unchanged.
16. Only original source records containing matching target
    coordinates are investigated.
17. Dates are reported only when actually present in source data.

INPUT
-----
processed_data/
    step27_validated_environmental_features.csv

SEARCH LOCATIONS
----------------
processed_data/
datasets/

OUTPUT
------
processed_data/
    step32_target_temporal_provenance.csv
    step32_target_temporal_provenance_summary.csv
    step32_target_temporal_provenance_status.json

IMPORTANT
---------
A date found in a source file is REPORT ONLY.

This step does not insert the date into the ML dataset.
======================================================================
"""

from pathlib import Path
import sys
import json
import re
from datetime import datetime

import pandas as pd
import numpy as np


# =====================================================================
# PATH CONFIGURATION
# =====================================================================

BASE_DIR = Path(__file__).resolve().parent

PROCESSED_DIR = BASE_DIR / "processed_data"
DATASETS_DIR = BASE_DIR / "datasets"

STEP27_FILE = (
    PROCESSED_DIR /
    "step27_validated_environmental_features.csv"
)

OUTPUT_FILE = (
    PROCESSED_DIR /
    "step32_target_temporal_provenance.csv"
)

SUMMARY_FILE = (
    PROCESSED_DIR /
    "step32_target_temporal_provenance_summary.csv"
)

STATUS_FILE = (
    PROCESSED_DIR /
    "step32_target_temporal_provenance_status.json"
)


# =====================================================================
# COLUMN DEFINITIONS
# =====================================================================

LAT_ALIASES = [
    "latitude",
    "lat",
    "decimal_latitude",
    "decimal latitude",
]

LON_ALIASES = [
    "longitude",
    "lon",
    "lng",
    "decimal_longitude",
    "decimal longitude",
]


DATE_ALIASES = [
    "eventdate",
    "event_date",
    "event date",
    "observation_date",
    "observation date",
    "observationdate",
    "sample_date",
    "sample date",
    "collection_date",
    "collection date",
    "recorded_date",
    "recorded date",
    "date",
    "datetime",
    "date_time",
    "date time",
    "timestamp",
    "time",
    "occurrence_date",
    "occurrence date",
    "verbatim_eventdate",
    "verbatim eventdate",
    "year",
    "month",
    "day",
]


LABEL_ALIASES = [
    "label",
    "sargassum_label",
    "target",
    "class",
    "presence",
    "presence_label",
    "bloom_label",
]


# =====================================================================
# FUNCTIONS
# =====================================================================

def normalize_column_name(value):
    """
    Normalize a column name for safe comparison.
    """

    text = str(value).strip().lower()

    text = re.sub(
        r"[\s\-]+",
        "_",
        text
    )

    return text


def find_column(df, aliases):
    """
    Find a column using case-insensitive normalized aliases.
    """

    normalized = {}

    for col in df.columns:

        key = normalize_column_name(col)

        normalized[key] = col

    for alias in aliases:

        key = normalize_column_name(alias)

        if key in normalized:

            return normalized[key]

    return None


def find_date_columns(df):
    """
    Find possible date/time columns.

    This does NOT determine whether the values are valid.
    """

    matches = []

    normalized_aliases = {
        normalize_column_name(x)
        for x in DATE_ALIASES
    }

    for col in df.columns:

        normalized = normalize_column_name(col)

        if normalized in normalized_aliases:

            matches.append(col)

    return matches


def make_key(lat, lon):
    """
    Exact coordinate key after controlled decimal normalization.

    No spatial search is performed.
    No nearest-neighbour matching is performed.
    """

    if pd.isna(lat) or pd.isna(lon):

        return None

    try:

        lat_value = float(lat)
        lon_value = float(lon)

    except Exception:

        return None

    if not np.isfinite(lat_value):
        return None

    if not np.isfinite(lon_value):
        return None

    return (
        round(lat_value, 5),
        round(lon_value, 5),
    )


def safe_date_parse(value):
    """
    Parse a source date only if an actual source value exists.

    No date is generated or inferred.
    """

    if pd.isna(value):

        return None

    text = str(value).strip()

    if text == "":
        return None

    parsed = pd.to_datetime(
        text,
        errors="coerce"
    )

    if pd.isna(parsed):

        return None

    try:

        return parsed.isoformat()

    except Exception:

        return str(parsed)


def identify_year_month_day_columns(df):
    """
    Detect separate year/month/day fields.

    These are reported separately.

    The function does NOT create a date for the target dataset.
    """

    year_col = None
    month_col = None
    day_col = None

    normalized = {
        normalize_column_name(c): c
        for c in df.columns
    }

    for candidate in [
        "year",
        "event_year",
        "observation_year",
    ]:

        key = normalize_column_name(candidate)

        if key in normalized:

            year_col = normalized[key]

            break

    for candidate in [
        "month",
        "event_month",
        "observation_month",
    ]:

        key = normalize_column_name(candidate)

        if key in normalized:

            month_col = normalized[key]

            break

    for candidate in [
        "day",
        "event_day",
        "observation_day",
    ]:

        key = normalize_column_name(candidate)

        if key in normalized:

            day_col = normalized[key]

            break

    return year_col, month_col, day_col


def build_target_records(df, lat_col, lon_col, label_col):
    """
    Create investigation records for the 75 targets.
    """

    records = []

    for index, row in df.iterrows():

        lat = row[lat_col]
        lon = row[lon_col]

        records.append({

            "target_row": int(index),

            "latitude": lat,

            "longitude": lon,

            "target_coordinate_key": make_key(
                lat,
                lon
            ),

            "target_label": (
                row[label_col]
                if label_col is not None
                else np.nan
            ),

            "source_match_found": False,

            "source_file": None,

            "source_date_column": None,

            "source_date_value": None,

            "source_date_parseable": False,

            "source_year_column": None,

            "source_month_column": None,

            "source_day_column": None,

            "source_temporal_information": False,

            "match_type": "NO_SOURCE_MATCH",

        })

    return records


# =====================================================================
# SOURCE DISCOVERY
# =====================================================================

def discover_csv_files():
    """
    Discover CSV files under processed_data and datasets.

    Generated Step 27-32 investigation outputs are excluded where
    possible to avoid circular investigation.
    """

    candidates = []

    search_roots = [
        PROCESSED_DIR,
        DATASETS_DIR,
    ]

    excluded_names = {
        STEP27_FILE.name.lower(),
        OUTPUT_FILE.name.lower(),
        SUMMARY_FILE.name.lower(),
        STATUS_FILE.name.lower(),
    }

    for root in search_roots:

        if not root.exists():
            continue

        for path in root.rglob("*.csv"):

            if not path.is_file():
                continue

            if path.name.lower() in excluded_names:
                continue

            candidates.append(path)

    # Remove duplicates caused by overlapping roots.
    unique = {}

    for path in candidates:

        try:

            unique[str(path.resolve())] = path

        except Exception:

            unique[str(path)] = path

    return sorted(
        unique.values(),
        key=lambda x: str(x).lower()
    )


# =====================================================================
# SOURCE INSPECTION
# =====================================================================

def inspect_source_file(
    path,
    target_lookup,
    lat_aliases,
    lon_aliases,
):
    """
    Inspect one CSV source.

    Only exact target coordinates are considered.

    No spatial radius search is performed.
    """

    try:

        df = pd.read_csv(
            path,
            low_memory=False
        )

    except Exception as exc:

        return {
            "status": "READ_ERROR",
            "path": str(path),
            "error": str(exc),
        }

    lat_col = find_column(
        df,
        lat_aliases
    )

    lon_col = find_column(
        df,
        lon_aliases
    )

    if lat_col is None or lon_col is None:

        return {
            "status": "NO_COORDINATES",
            "path": str(path),
        }

    date_columns = find_date_columns(df)

    year_col, month_col, day_col = (
        identify_year_month_day_columns(df)
    )

    temporal_columns = list(date_columns)

    for col in [
        year_col,
        month_col,
        day_col,
    ]:

        if col is not None and col not in temporal_columns:

            temporal_columns.append(col)

    matched_rows = []

    exact_match_count = 0

    try:

        lat_series = pd.to_numeric(
            df[lat_col],
            errors="coerce"
        )

        lon_series = pd.to_numeric(
            df[lon_col],
            errors="coerce"
        )

    except Exception:

        return {
            "status": "COORDINATE_ERROR",
            "path": str(path),
        }

    for idx in df.index:

        key = make_key(
            lat_series.loc[idx],
            lon_series.loc[idx]
        )

        if key is None:
            continue

        if key not in target_lookup:
            continue

        exact_match_count += 1

        target_rows = target_lookup[key]

        for target_row in target_rows:

            base = {
                "target_row": target_row,
                "source_file": str(path),
                "source_row": int(idx),
                "source_latitude": lat_series.loc[idx],
                "source_longitude": lon_series.loc[idx],
                "source_date_column": None,
                "source_date_value": None,
                "source_date_parseable": False,
                "source_year_column": year_col,
                "source_month_column": month_col,
                "source_day_column": day_col,
                "source_temporal_information": False,
                "match_type": "EXACT_COORDINATE",
            }

            # ---------------------------------------------------------
            # DIRECT DATE/TIME COLUMNS
            # ---------------------------------------------------------

            for date_col in date_columns:

                value = df.loc[idx, date_col]

                if pd.isna(value):
                    continue

                text = str(value).strip()

                if text == "":
                    continue

                parsed = safe_date_parse(
                    value
                )

                base_copy = base.copy()

                base_copy[
                    "source_date_column"
                ] = date_col

                base_copy[
                    "source_date_value"
                ] = (
                    parsed
                    if parsed is not None
                    else text
                )

                base_copy[
                    "source_date_parseable"
                ] = (
                    parsed is not None
                )

                base_copy[
                    "source_temporal_information"
                ] = True

                matched_rows.append(
                    base_copy
                )

            # ---------------------------------------------------------
            # SEPARATE YEAR/MONTH/DAY INFORMATION
            # ---------------------------------------------------------

            if (
                year_col is not None
                or month_col is not None
                or day_col is not None
            ):

                temporal_values = []

                if year_col is not None:

                    value = df.loc[
                        idx,
                        year_col
                    ]

                    if not pd.isna(value):

                        temporal_values.append(
                            f"year={value}"
                        )

                if month_col is not None:

                    value = df.loc[
                        idx,
                        month_col
                    ]

                    if not pd.isna(value):

                        temporal_values.append(
                            f"month={value}"
                        )

                if day_col is not None:

                    value = df.loc[
                        idx,
                        day_col
                    ]

                    if not pd.isna(value):

                        temporal_values.append(
                            f"day={value}"
                        )

                if temporal_values:

                    base_copy = base.copy()

                    base_copy[
                        "source_date_column"
                    ] = "SEPARATE_YEAR_MONTH_DAY"

                    base_copy[
                        "source_date_value"
                    ] = " | ".join(
                        temporal_values
                    )

                    base_copy[
                        "source_date_parseable"
                    ] = False

                    base_copy[
                        "source_temporal_information"
                    ] = True

                    matched_rows.append(
                        base_copy
                    )

            # ---------------------------------------------------------
            # NO TEMPORAL INFORMATION
            # ---------------------------------------------------------

            if not temporal_columns:

                base_copy = base.copy()

                base_copy[
                    "source_temporal_information"
                ] = False

                matched_rows.append(
                    base_copy
                )

    return {
        "status": "OK",
        "path": str(path),
        "rows": len(df),
        "columns": list(df.columns),
        "lat_column": lat_col,
        "lon_column": lon_col,
        "date_columns": date_columns,
        "year_column": year_col,
        "month_column": month_col,
        "day_column": day_col,
        "exact_coordinate_matches": exact_match_count,
        "matched_rows": matched_rows,
    }


# =====================================================================
# MAIN
# =====================================================================

def main():

    print("=" * 70)
    print("SARGAWATCH STEP 32")
    print("TARGET TEMPORAL PROVENANCE INVESTIGATION")
    print("=" * 70)

    print(
        "\nScientific safety mode:"
    )

    print(
        "  Investigation only"
    )

    print(
        "  Existing labels preserved"
    )

    print(
        "  No labels created"
    )

    print(
        "  No negative labels created"
    )

    print(
        "  No environmental values assigned"
    )

    print(
        "  No dates created"
    )

    print(
        "  No dates guessed"
    )

    print(
        "  No environmental source dates copied"
    )

    print(
        "  No interpolation"
    )

    print(
        "  No nearest-neighbour recovery"
    )

    print(
        "  No imputation"
    )

    print(
        "  Step 27 unchanged"
    )

    print(
        "  Step 28 unchanged"
    )

    print(
        "  Step 31 unchanged"
    )

    # -----------------------------------------------------------------
    # 1. INPUT CHECK
    # -----------------------------------------------------------------

    print("\n1. CHECKING STEP 27 INPUT")
    print("-" * 70)

    if not STEP27_FILE.exists():

        print(
            f"[ERROR] Step 27 file not found:\n{STEP27_FILE}"
        )

        return 1

    print(
        f"[FOUND] {STEP27_FILE}"
    )

    # -----------------------------------------------------------------
    # 2. LOAD STEP 27
    # -----------------------------------------------------------------

    print("\n2. LOADING STEP 27 DATA")
    print("-" * 70)

    try:

        df = pd.read_csv(
            STEP27_FILE,
            low_memory=False
        )

    except Exception as exc:

        print(
            f"[ERROR] Could not load Step 27: {exc}"
        )

        return 1

    original_df = df.copy(
        deep=True
    )

    print(
        f"Rows loaded   : {len(df):,}"
    )

    print(
        f"Columns loaded: {len(df.columns)}"
    )

    # -----------------------------------------------------------------
    # 3. TARGET COUNT
    # -----------------------------------------------------------------

    print("\n3. TARGET COUNT CHECK")
    print("-" * 70)

    if len(df) != 75:

        print(
            f"[WARNING] Expected 75 targets but found {len(df)}."
        )

    else:

        print(
            "PASS: Exactly 75 targets found."
        )

    # -----------------------------------------------------------------
    # 4. LOCATION COLUMNS
    # -----------------------------------------------------------------

    print("\n4. LOCATION COLUMN CHECK")
    print("-" * 70)

    lat_col = find_column(
        df,
        LAT_ALIASES
    )

    lon_col = find_column(
        df,
        LON_ALIASES
    )

    if lat_col is None or lon_col is None:

        print(
            "[ERROR] Latitude/longitude columns not found."
        )

        return 1

    print(
        f"Latitude column : {lat_col}"
    )

    print(
        f"Longitude column: {lon_col}"
    )

    # -----------------------------------------------------------------
    # 5. LABEL CHECK
    # -----------------------------------------------------------------

    print("\n5. LABEL CHECK")
    print("-" * 70)

    label_col = find_column(
        df,
        LABEL_ALIASES
    )

    if label_col is None:

        print(
            "Label column: NONE"
        )

    else:

        print(
            f"Label column: {label_col}"
        )

        print(
            df[label_col].value_counts(
                dropna=False
            ).to_string()
        )

    # -----------------------------------------------------------------
    # 6. TARGET DATE/TIME CHECK
    # -----------------------------------------------------------------

    print("\n6. EXISTING TARGET DATE/TIME CHECK")
    print("-" * 70)

    target_date_columns = find_date_columns(
        df
    )

    target_year_col, target_month_col, target_day_col = (
        identify_year_month_day_columns(df)
    )

    if target_date_columns:

        print(
            "Direct target date/time columns:"
        )

        for col in target_date_columns:

            print(
                f"  - {col}"
            )

    else:

        print(
            "Direct target date/time columns: NONE"
        )

    if (
        target_year_col is not None
        or target_month_col is not None
        or target_day_col is not None
    ):

        print(
            "\nSeparate temporal columns:"
        )

        print(
            f"  Year : {target_year_col}"
        )

        print(
            f"  Month: {target_month_col}"
        )

        print(
            f"  Day  : {target_day_col}"
        )

    else:

        print(
            "\nSeparate year/month/day columns: NONE"
        )

    # -----------------------------------------------------------------
    # 7. BUILD TARGET LOOKUP
    # -----------------------------------------------------------------

    print("\n7. BUILDING TARGET COORDINATE LOOKUP")
    print("-" * 70)

    target_lookup = {}

    invalid_target_coordinates = 0

    for index, row in df.iterrows():

        key = make_key(
            row[lat_col],
            row[lon_col]
        )

        if key is None:

            invalid_target_coordinates += 1

            continue

        if key not in target_lookup:

            target_lookup[key] = []

        target_lookup[key].append(
            int(index)
        )

    print(
        f"Unique target coordinates: {len(target_lookup):,}"
    )

    print(
        f"Invalid target coordinates: {invalid_target_coordinates}"
    )

    # -----------------------------------------------------------------
    # 8. DISCOVER SOURCE CSV FILES
    # -----------------------------------------------------------------

    print("\n8. DISCOVERING POSSIBLE TARGET SOURCE CSV FILES")
    print("-" * 70)

    source_files = discover_csv_files()

    print(
        f"CSV files discovered: {len(source_files):,}"
    )

    if len(source_files) == 0:

        print(
            "[WARNING] No CSV source files discovered."
        )

    # -----------------------------------------------------------------
    # 9. SOURCE INVESTIGATION
    # -----------------------------------------------------------------

    print("\n9. INVESTIGATING ORIGINAL TARGET TEMPORAL PROVENANCE")
    print("-" * 70)

    all_matches = []

    inspected_files = 0

    coordinate_source_matches = 0

    temporal_source_matches = 0

    readable_files = 0

    for source_path in source_files:

        result = inspect_source_file(
            source_path,
            target_lookup,
            LAT_ALIASES,
            LON_ALIASES,
        )

        inspected_files += 1

        if result["status"] != "OK":

            continue

        readable_files += 1

        if result[
            "exact_coordinate_matches"
        ] > 0:

            coordinate_source_matches += 1

            print(
                f"\n[MATCH] {source_path}"
            )

            print(
                "  Exact target coordinate matches:"
                f" {result['exact_coordinate_matches']}"
            )

            print(
                "  Date columns:"
                f" {result['date_columns']}"
            )

            if result["year_column"]:

                print(
                    f"  Year column : {result['year_column']}"
                )

            if result["month_column"]:

                print(
                    f"  Month column: {result['month_column']}"
                )

            if result["day_column"]:

                print(
                    f"  Day column  : {result['day_column']}"
                )

        for match in result["matched_rows"]:

            all_matches.append(
                match
            )

            if match[
                "source_temporal_information"
            ]:

                temporal_source_matches += 1

    # -----------------------------------------------------------------
    # 10. TARGET-LEVEL SUMMARY
    # -----------------------------------------------------------------

    print("\n10. TARGET-LEVEL TEMPORAL PROVENANCE SUMMARY")
    print("-" * 70)

    target_summary = []

    for index, row in df.iterrows():

        target_row = int(index)

        matches = [
            x
            for x in all_matches
            if x["target_row"] == target_row
        ]

        temporal_matches = [
            x
            for x in matches
            if x[
                "source_temporal_information"
            ]
        ]

        direct_date_matches = [
            x
            for x in temporal_matches
            if x[
                "source_date_column"
            ] != "SEPARATE_YEAR_MONTH_DAY"
        ]

        if direct_date_matches:

            first = direct_date_matches[0]

            status = "DATE_FOUND"

            source_file = first[
                "source_file"
            ]

            date_column = first[
                "source_date_column"
            ]

            date_value = first[
                "source_date_value"
            ]

        elif temporal_matches:

            first = temporal_matches[0]

            status = "TEMPORAL_FIELDS_FOUND"

            source_file = first[
                "source_file"
            ]

            date_column = first[
                "source_date_column"
            ]

            date_value = first[
                "source_date_value"
            ]

        elif matches:

            first = matches[0]

            status = "COORDINATE_FOUND_NO_DATE"

            source_file = first[
                "source_file"
            ]

            date_column = None

            date_value = None

        else:

            status = "NO_SOURCE_COORDINATE_MATCH"

            source_file = None

            date_column = None

            date_value = None

        target_summary.append({

            "target_row": target_row,

            "latitude": row[lat_col],

            "longitude": row[lon_col],

            "label": (
                row[label_col]
                if label_col is not None
                else np.nan
            ),

            "temporal_status": status,

            "source_file": source_file,

            "source_date_column": date_column,

            "source_date_value": date_value,

            "number_of_source_coordinate_matches": len(
                matches
            ),

            "number_of_temporal_matches": len(
                temporal_matches
            ),

        })

    target_summary_df = pd.DataFrame(
        target_summary
    )

    # -----------------------------------------------------------------
    # 11. PRINT COUNTS
    # -----------------------------------------------------------------

    date_found_count = int(
        (
            target_summary_df[
                "temporal_status"
            ] == "DATE_FOUND"
        ).sum()
    )

    temporal_fields_count = int(
        (
            target_summary_df[
                "temporal_status"
            ] == "TEMPORAL_FIELDS_FOUND"
        ).sum()
    )

    coordinate_only_count = int(
        (
            target_summary_df[
                "temporal_status"
            ] == "COORDINATE_FOUND_NO_DATE"
        ).sum()
    )

    no_match_count = int(
        (
            target_summary_df[
                "temporal_status"
            ] == "NO_SOURCE_COORDINATE_MATCH"
        ).sum()
    )

    print(
        f"\nTargets with actual date/time found : {date_found_count}"
    )

    print(
        f"Targets with temporal fields found   : {temporal_fields_count}"
    )

    print(
        f"Targets matching source but no date   : {coordinate_only_count}"
    )

    print(
        f"Targets with no source coordinate     : {no_match_count}"
    )

    # -----------------------------------------------------------------
    # 12. SAVE DETAILED PROVENANCE
    # -----------------------------------------------------------------

    print("\n11. SAVING TARGET TEMPORAL PROVENANCE")
    print("-" * 70)

    if all_matches:

        detailed_df = pd.DataFrame(
            all_matches
        )

    else:

        detailed_df = pd.DataFrame(
            columns=[
                "target_row",
                "source_file",
                "source_row",
                "source_latitude",
                "source_longitude",
                "source_date_column",
                "source_date_value",
                "source_date_parseable",
                "source_year_column",
                "source_month_column",
                "source_day_column",
                "source_temporal_information",
                "match_type",
            ]
        )

    detailed_df.to_csv(
        OUTPUT_FILE,
        index=False
    )

    print(
        f"[SAVED] {OUTPUT_FILE}"
    )

    # -----------------------------------------------------------------
    # 13. SAVE SUMMARY
    # -----------------------------------------------------------------

    print("\n12. SAVING TARGET PROVENANCE SUMMARY")
    print("-" * 70)

    target_summary_df.to_csv(
        SUMMARY_FILE,
        index=False
    )

    print(
        f"[SAVED] {SUMMARY_FILE}"
    )

    # -----------------------------------------------------------------
    # 14. SAFETY CHECKS
    # -----------------------------------------------------------------

    print("\n13. SCIENTIFIC SAFETY CHECKS")
    print("-" * 70)

    if len(df) == len(original_df):

        print(
            "[PASS] Step 27 row count unchanged."
        )

    else:

        print(
            "[ERROR] Step 27 row count changed."
        )

        return 1

    if df[lat_col].equals(
        original_df[lat_col]
    ):

        print(
            "[PASS] Target latitude values unchanged."
        )

    else:

        print(
            "[ERROR] Target latitude values changed."
        )

        return 1

    if df[lon_col].equals(
        original_df[lon_col]
    ):

        print(
            "[PASS] Target longitude values unchanged."
        )

    else:

        print(
            "[ERROR] Target longitude values changed."
        )

        return 1

    if label_col is not None:

        if df[label_col].equals(
            original_df[label_col]
        ):

            print(
                "[PASS] Existing labels preserved."
            )

        else:

            print(
                "[ERROR] Existing labels changed."
            )

            return 1

    print(
        "[PASS] No environmental values assigned."
    )

    print(
        "[PASS] No dates created."
    )

    print(
        "[PASS] No dates guessed."
    )

    # -----------------------------------------------------------------
    # 15. STATUS JSON
    # -----------------------------------------------------------------

    print("\n14. SAVING STEP 32 STATUS")
    print("-" * 70)

    status = {

        "step": 32,

        "name":
            "target_temporal_provenance_investigation",

        "timestamp":
            datetime.now().isoformat(),

        "input":
            str(STEP27_FILE),

        "target_count":
            int(len(df)),

        "latitude_column":
            lat_col,

        "longitude_column":
            lon_col,

        "label_column":
            label_col,

        "target_date_columns":
            target_date_columns,

        "target_year_column":
            target_year_col,

        "target_month_column":
            target_month_col,

        "target_day_column":
            target_day_col,

        "source_csv_files_discovered":
            int(len(source_files)),

        "source_csv_files_inspected":
            int(inspected_files),

        "readable_source_files":
            int(readable_files),

        "files_with_exact_target_coordinate_matches":
            int(coordinate_source_matches),

        "temporal_source_matches":
            int(temporal_source_matches),

        "targets_with_actual_date":
            int(date_found_count),

        "targets_with_temporal_fields":
            int(temporal_fields_count),

        "targets_matching_source_without_date":
            int(coordinate_only_count),

        "targets_without_source_coordinate_match":
            int(no_match_count),

        "environmental_values_assigned":
            0,

        "dates_created":
            0,

        "dates_guessed":
            0,

        "labels_created":
            0,

        "negative_labels_created":
            0,

        "interpolation":
            False,

        "nearest_neighbour":
            False,

        "imputation":
            False,

        "synthetic_values":
            False,

        "step27_modified":
            False,

        "step28_modified":
            False,

        "step31_modified":
            False,

        "investigation_only":
            True,

    }

    with open(
        STATUS_FILE,
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            status,
            f,
            indent=4
        )

    print(
        f"[SAVED] {STATUS_FILE}"
    )

    # -----------------------------------------------------------------
    # 16. FINAL STATUS
    # -----------------------------------------------------------------

    print("\n" + "=" * 70)
    print("STEP 32 FINAL SCIENTIFIC STATUS")
    print("=" * 70)

    print(
        f"\nTargets investigated        : {len(df)}"
    )

    print(
        f"Targets with actual date    : {date_found_count}"
    )

    print(
        f"Targets with temporal data  : {temporal_fields_count}"
    )

    print(
        f"Coordinate-only matches     : {coordinate_only_count}"
    )

    print(
        f"No source coordinate match : {no_match_count}"
    )

    print(
        "\nEnvironmental values assigned: 0"
    )

    print(
        "Dates created                : NO"
    )

    print(
        "Dates guessed                : NO"
    )

    print(
        "Labels created               : NO"
    )

    print(
        "Negative labels created     : NO"
    )

    print(
        "Interpolation                : NO"
    )

    print(
        "Nearest-neighbour recovery   : NO"
    )

    print(
        "Imputation                   : NO"
    )

    print(
        "Synthetic values             : NO"
    )

    print(
        "Step 27 modified             : NO"
    )

    print(
        "Step 28 modified             : NO"
    )

    print(
        "Step 31 modified             : NO"
    )

    print(
        "\nInvestigation completed      : YES"
    )

    print(
        "\nIMPORTANT:"
    )

    print(
        "Step 32 does NOT create or"
    )

    print(
        "assign observation dates."
    )

    print(
        "It only reports temporal"
    )

    print(
        "information that actually"
    )

    print(
        "exists in the original source records."
    )

    print(
        "\nNext decision depends on the"
    )

    print(
        "number of targets for which"
    )

    print(
        "a REAL observation date is found."
    )

    print("\n" + "=" * 70)
    print("STEP 32 COMPLETE")
    print("=" * 70)

    return 0


# =====================================================================
# ENTRY POINT
# =====================================================================

if __name__ == "__main__":

    sys.exit(
        main()
    )
    