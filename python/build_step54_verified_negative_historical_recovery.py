"""
======================================================================
SARGAWATCH STEP 54
VERIFIED NEGATIVE HISTORICAL ENVIRONMENTAL RECOVERY
======================================================================

PURPOSE
-------
Attempt recovery of REAL historical environmental observations for
the already verified negative records.

INPUT
-----
Step 53:

    processed_data/step53_verified_negative_environmental_recovery.csv

CURRENT VERIFIED DATASET
------------------------
Expected:

    16 verified records
    14 verified positives
    2 verified negatives

NEGATIVE RECORDS
----------------
Both verified negatives are dated:

    2015-02-01

SCIENTIFIC SAFETY RULES
-----------------------
1. Verified labels only.
2. Existing labels are preserved.
3. No label creation.
4. No label modification.
5. Real local environmental observations only.
6. No synthetic values.
7. No imputation.
8. No interpolation.
9. No extrapolation.
10. No nearest-date matching.
11. No internet.
12. Exact historical observation date required.
13. Spatial matching must be exact coordinate match OR an
    explicitly documented local historical observation at the
    same target coordinate.
14. No temporal substitution.
15. No environmental value is invented.
16. Training is NOT performed in Step 54.

IMPORTANT
---------
This script is intentionally conservative.

If historical SST, current_speed, or Kd_490 cannot be found for
the exact verified negative observation date and target location,
the feature remains missing.

ML becomes ready only if BOTH verified negatives contain:

    chlorophyll
    sst
    current_speed
    Kd_490

No fake unblocking is performed.
======================================================================
"""

from __future__ import annotations

import os
import sys
import time
import math
from pathlib import Path
from typing import Optional, Tuple, Dict, List

import numpy as np
import pandas as pd


# =====================================================================
# CONFIGURATION
# =====================================================================

BASE_DIR = Path(__file__).resolve().parent
PROCESSED_DIR = BASE_DIR / "processed_data"

INPUT_FILE = (
    PROCESSED_DIR /
    "step53_verified_negative_environmental_recovery.csv"
)

OUTPUT_FILE = (
    PROCESSED_DIR /
    "step54_verified_negative_historical_recovery.csv"
)

AUDIT_FILE = (
    PROCESSED_DIR /
    "step54_negative_historical_recovery_audit.csv"
)

MATCH_FILE = (
    PROCESSED_DIR /
    "step54_negative_historical_recovery_matches.csv"
)

UNRESOLVED_FILE = (
    PROCESSED_DIR /
    "step54_negative_historical_recovery_unresolved.csv"
)

SUMMARY_FILE = (
    PROCESSED_DIR /
    "step54_negative_historical_recovery_summary.csv"
)


FEATURES = [
    "chlorophyll",
    "sst",
    "current_speed",
    "Kd_490",
]

LABEL_COLUMN_CANDIDATES = [
    "sargassum_label",
    "label",
    "class",
    "target",
]

LAT_COLUMN_CANDIDATES = [
    "latitude",
    "target_latitude",
    "lat",
]

LON_COLUMN_CANDIDATES = [
    "longitude",
    "target_longitude",
    "lon",
]

DATE_COLUMN_CANDIDATES = [
    "observation_date",
    "eventDate",
    "event_date",
    "date",
    "datetime",
    "time",
]

# Strict coordinate tolerance.
# This is NOT distance expansion.
# It is only used to handle harmless CSV floating-point formatting.
COORD_TOLERANCE = 1e-6

# Files that are known pipeline outputs and may contain environmental
# observations.
ENVIRONMENTAL_FILE_HINTS = [
    "chlorophyll",
    "sst",
    "current",
    "currents",
    "turbidity",
    "kd_490",
    "kd490",
    "environmental",
    "historical",
    "recovery",
    "dataset",
    "grid",
]


# =====================================================================
# UTILITY FUNCTIONS
# =====================================================================

def banner(title: str) -> None:
    print()
    print("=" * 70)
    print(title)
    print("=" * 70)


def safe_float(value) -> Optional[float]:
    """
    Convert a value to finite float.

    Returns None for:
        NaN
        inf
        invalid strings
        empty values
    """
    try:
        if pd.isna(value):
            return None

        x = float(value)

        if not math.isfinite(x):
            return None

        return x

    except Exception:
        return None


def normalize_date(value) -> Optional[str]:
    """
    Convert a date-like value to YYYY-MM-DD.

    No date is invented.

    If parsing fails, returns None.
    """
    if value is None:
        return None

    if pd.isna(value):
        return None

    text = str(value).strip()

    if not text:
        return None

    try:
        dt = pd.to_datetime(text, errors="coerce", utc=True)

        if pd.isna(dt):
            return None

        return dt.strftime("%Y-%m-%d")

    except Exception:
        return None


def find_column(
    df: pd.DataFrame,
    candidates: List[str],
) -> Optional[str]:
    """
    Find the first matching column, case-insensitively.
    """
    lookup = {
        str(c).strip().lower(): c
        for c in df.columns
    }

    for candidate in candidates:
        key = candidate.strip().lower()

        if key in lookup:
            return lookup[key]

    return None


def is_environmental_candidate(path: Path) -> bool:
    """
    Determine whether a local CSV filename looks like an environmental
    source.

    This is only a discovery filter.
    Scientific validation happens later.
    """
    name = path.name.lower()

    return any(
        hint in name
        for hint in ENVIRONMENTAL_FILE_HINTS
    )


def get_feature_column(
    df: pd.DataFrame,
    feature: str,
) -> Optional[str]:
    """
    Resolve feature column names.

    Handles common naming variations.
    """
    candidates = {
        "chlorophyll": [
            "chlorophyll",
            "chlorophyll_a",
            "chlor_a",
            "chl",
        ],
        "sst": [
            "sst",
            "sea_surface_temperature",
            "sea_surface_temp",
            "temperature",
        ],
        "current_speed": [
            "current_speed",
            "current_speed_ms",
            "current_velocity",
            "currentspeed",
        ],
        "Kd_490": [
            "Kd_490",
            "kd_490",
            "kd490",
            "turbidity",
            "kd",
        ],
    }

    return find_column(
        df,
        candidates.get(feature, [feature]),
    )


def ensure_output_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Ensure Step 54 audit/recovery columns exist.

    All newly created columns are explicitly object/string-compatible
    where appropriate, avoiding pandas dtype upcasting errors.
    """
    output = df.copy()

    columns_and_defaults = {
        "step54_chlorophyll_recovered": False,
        "step54_sst_recovered": False,
        "step54_current_recovered": False,
        "step54_kd490_recovered": False,

        "step54_chlorophyll_source": "",
        "step54_sst_source": "",
        "step54_current_source": "",
        "step54_kd490_source": "",

        "step54_chlorophyll_match_type": "",
        "step54_sst_match_type": "",
        "step54_current_match_type": "",
        "step54_kd490_match_type": "",

        "step54_chlorophyll_match_date": "",
        "step54_sst_match_date": "",
        "step54_current_match_date": "",
        "step54_kd490_match_date": "",

        "step54_chlorophyll_match_latitude": np.nan,
        "step54_chlorophyll_match_longitude": np.nan,
        "step54_sst_match_latitude": np.nan,
        "step54_sst_match_longitude": np.nan,
        "step54_current_match_latitude": np.nan,
        "step54_current_match_longitude": np.nan,
        "step54_kd490_match_latitude": np.nan,
        "step54_kd490_match_longitude": np.nan,

        "step54_recovery_complete": False,
        "step54_recovery_status": "",
        "step54_unresolved_features": "",
    }

    for column, default in columns_and_defaults.items():

        if column not in output.columns:
            output[column] = default

        # Force boolean columns explicitly to nullable boolean/object-safe.
        if column.endswith("_recovered") or column == "step54_recovery_complete":
            output[column] = output[column].astype("boolean")

        elif column.endswith("_source"):
            output[column] = output[column].astype("object")

        elif column.endswith("_match_type"):
            output[column] = output[column].astype("object")

        elif column.endswith("_match_date"):
            output[column] = output[column].astype("object")

        elif column.endswith("_status"):
            output[column] = output[column].astype("object")

        elif column == "step54_unresolved_features":
            output[column] = output[column].astype("object")

    return output


def write_bool(
    df: pd.DataFrame,
    index,
    column: str,
    value: bool,
) -> None:
    """
    Safe boolean writer.

    Prevents the pandas:

        Invalid value 'True' for dtype 'float64'

    error seen in the previous Step 54 version.
    """
    if column not in df.columns:
        df[column] = pd.Series(
            pd.array([pd.NA] * len(df), dtype="boolean"),
            index=df.index,
        )

    if str(df[column].dtype) != "boolean":
        df[column] = df[column].astype("boolean")

    df.at[index, column] = bool(value)


def write_object(
    df: pd.DataFrame,
    index,
    column: str,
    value,
) -> None:
    """
    Safe object/string writer.
    """
    if column not in df.columns:
        df[column] = pd.Series(
            [""] * len(df),
            index=df.index,
            dtype="object",
        )
    else:
        df[column] = df[column].astype("object")

    df.at[index, column] = value


def write_float(
    df: pd.DataFrame,
    index,
    column: str,
    value,
) -> None:
    """
    Safe numeric writer.
    """
    if column not in df.columns:
        df[column] = np.nan

    df[column] = pd.to_numeric(
        df[column],
        errors="coerce",
    )

    df.at[index, column] = value


def validate_binary_label(value) -> Optional[int]:
    """
    Validate existing label.

    Returns:
        0
        1
        None
    """
    x = safe_float(value)

    if x is None:
        return None

    if x in (0.0, 1.0):
        return int(x)

    return None


# =====================================================================
# LOCAL SOURCE DISCOVERY
# =====================================================================

def discover_local_csv_files() -> List[Path]:
    """
    Discover local CSV files inside processed_data and datasets.

    No internet is used.
    """
    roots = [
        PROCESSED_DIR,
        BASE_DIR / "datasets",
        BASE_DIR / "outputs",
    ]

    found = []

    for root in roots:

        if not root.exists():
            continue

        try:
            for path in root.rglob("*.csv"):

                if not path.is_file():
                    continue

                if path.resolve() == INPUT_FILE.resolve():
                    continue

                if path.resolve() == OUTPUT_FILE.resolve():
                    continue

                if is_environmental_candidate(path):
                    found.append(path)

        except Exception as exc:
            print(
                f"WARNING: Could not scan {root}: {exc}"
            )

    # Remove duplicates while preserving order.
    unique = []

    seen = set()

    for path in found:

        key = str(path.resolve()).lower()

        if key not in seen:
            seen.add(key)
            unique.append(path)

    return sorted(
        unique,
        key=lambda p: str(p).lower(),
    )


# =====================================================================
# SOURCE PREPARATION
# =====================================================================

def prepare_source(
    path: Path,
) -> Optional[Dict]:
    """
    Load and validate a local environmental CSV.

    Returns a prepared source dictionary or None.
    """
    try:
        df = pd.read_csv(
            path,
            low_memory=False,
        )

    except Exception as exc:
        print(
            f"  WARNING: Could not read {path}: {exc}"
        )
        return None

    if df.empty:
        return None

    lat_col = find_column(
        df,
        LAT_COLUMN_CANDIDATES,
    )

    lon_col = find_column(
        df,
        LON_COLUMN_CANDIDATES,
    )

    date_col = find_column(
        df,
        DATE_COLUMN_CANDIDATES,
    )

    feature_columns = {}

    for feature in FEATURES:
        col = get_feature_column(
            df,
            feature,
        )

        if col is not None:
            feature_columns[feature] = col

    if lat_col is None or lon_col is None:
        return None

    if not feature_columns:
        return None

    # Copy only required information into a prepared dataframe.
    prepared = pd.DataFrame(index=df.index)

    prepared["_latitude"] = pd.to_numeric(
        df[lat_col],
        errors="coerce",
    )

    prepared["_longitude"] = pd.to_numeric(
        df[lon_col],
        errors="coerce",
    )

    if date_col is not None:
        prepared["_date"] = df[date_col].map(
            normalize_date
        )
    else:
        prepared["_date"] = None

    for feature, column in feature_columns.items():

        prepared[feature] = pd.to_numeric(
            df[column],
            errors="coerce",
        )

    # Remove rows without valid coordinates.
    prepared = prepared[
        prepared["_latitude"].notna()
        &
        prepared["_longitude"].notna()
    ].copy()

    if prepared.empty:
        return None

    return {
        "path": path,
        "data": prepared,
        "lat_col": lat_col,
        "lon_col": lon_col,
        "date_col": date_col,
        "feature_columns": feature_columns,
    }


def prepare_all_sources(
    paths: List[Path],
) -> List[Dict]:
    """
    Prepare all usable local sources.
    """
    prepared = []

    for number, path in enumerate(paths, start=1):

        source = prepare_source(path)

        if source is None:
            continue

        prepared.append(source)

        feature_names = list(
            source["feature_columns"].keys()
        )

        print(
            f"[SOURCE {len(prepared)}] {path}"
        )
        print(
            f"          rows={len(source['data']):,} "
            f"features={feature_names}"
        )

        if source["date_col"] is None:
            print(
                "          date column: NONE"
            )
        else:
            print(
                f"          date column: "
                f"{source['date_col']}"
            )

    return prepared


# =====================================================================
# STRICT HISTORICAL MATCHING
# =====================================================================

def exact_coordinate_mask(
    df: pd.DataFrame,
    latitude: float,
    longitude: float,
) -> pd.Series:
    """
    Exact target-coordinate comparison with only a tiny floating-point
    representation tolerance.

    This is NOT nearest-coordinate matching.
    """
    return (
        np.isclose(
            df["_latitude"].to_numpy(dtype=float),
            latitude,
            atol=COORD_TOLERANCE,
            rtol=0.0,
        )
        &
        np.isclose(
            df["_longitude"].to_numpy(dtype=float),
            longitude,
            atol=COORD_TOLERANCE,
            rtol=0.0,
        )
    )


def find_exact_historical_value(
    sources: List[Dict],
    feature: str,
    latitude: float,
    longitude: float,
    target_date: str,
) -> Optional[Dict]:
    """
    Find a real observation for:

        exact target date
        exact target coordinate

    No date window.
    No nearest date.
    No spatial distance search.
    """
    candidates = []

    for source in sources:

        if feature not in source["feature_columns"]:
            continue

        df = source["data"]

        # Date is mandatory for Step 54 historical recovery.
        if source["date_col"] is None:
            continue

        date_mask = (
            df["_date"].astype("object")
            == target_date
        )

        if not date_mask.any():
            continue

        coord_mask = exact_coordinate_mask(
            df,
            latitude,
            longitude,
        )

        mask = (
            date_mask
            &
            coord_mask
        )

        if not mask.any():
            continue

        subset = df.loc[mask].copy()

        if subset.empty:
            continue

        values = pd.to_numeric(
            subset[feature],
            errors="coerce",
        )

        valid = values.notna() & np.isfinite(values)

        if not valid.any():
            continue

        for idx in subset.index[valid]:

            value = safe_float(
                subset.loc[idx, feature]
            )

            if value is None:
                continue

            candidates.append(
                {
                    "value": value,
                    "source": str(source["path"]),
                    "match_type": (
                        "EXACT_DATE_EXACT_COORDINATE"
                    ),
                    "date": target_date,
                    "latitude": safe_float(
                        subset.loc[idx, "_latitude"]
                    ),
                    "longitude": safe_float(
                        subset.loc[idx, "_longitude"]
                    ),
                }
            )

    if not candidates:
        return None

    # Deterministic selection among exact duplicates.
    # No nearest matching is performed.
    candidates.sort(
        key=lambda x: (
            x["source"],
            x["value"],
        )
    )

    return candidates[0]


# =====================================================================
# MAIN
# =====================================================================

def main() -> None:

    start_time = time.time()

    banner(
        "SARGAWATCH STEP 54\n"
        "VERIFIED NEGATIVE HISTORICAL ENVIRONMENTAL RECOVERY"
    )

    print()
    print("SCIENTIFIC SAFETY MODE")
    print("  Verified labels only")
    print("  Existing labels preserved")
    print("  Real local historical observations only")
    print("  Exact observation date required")
    print("  Exact target coordinate required")
    print("  No synthetic data")
    print("  No imputation")
    print("  No interpolation")
    print("  No extrapolation")
    print("  No nearest-date matching")
    print("  No nearest-coordinate matching")
    print("  No internet")
    print("  No label creation")
    print("  No label modification")
    print("  No ML training")

    # -----------------------------------------------------------------
    # 1. CHECK INPUT
    # -----------------------------------------------------------------

    banner("1. LOADING STEP 53 DATASET")

    print("Input file:")
    print(f"  {INPUT_FILE}")

    if not INPUT_FILE.exists():
        print()
        print("ERROR: Step 53 input file does not exist.")
        print()
        print(
            "Run first:"
        )
        print(
            "  python .\\build_step53_verified_negative_environmental_recovery.py"
        )
        sys.exit(1)

    try:
        df = pd.read_csv(
            INPUT_FILE,
            low_memory=False,
        )
    except Exception as exc:
        print(
            f"ERROR: Could not load Step 53 dataset: {exc}"
        )
        sys.exit(1)

    original = df.copy()

    print(
        f"Rows loaded: {len(df)}"
    )
    print(
        f"Columns loaded: {len(df.columns)}"
    )

    # -----------------------------------------------------------------
    # 2. VALIDATE LABELS
    # -----------------------------------------------------------------

    banner("2. VALIDATING VERIFIED LABELS")

    label_col = find_column(
        df,
        LABEL_COLUMN_CANDIDATES,
    )

    if label_col is None:
        print(
            "ERROR: Could not identify verified label column."
        )
        sys.exit(1)

    labels = df[label_col].map(
        validate_binary_label
    )

    invalid_count = int(labels.isna().sum())
    positive_count = int((labels == 1).sum())
    negative_count = int((labels == 0).sum())

    print(
        f"Label column: {label_col}"
    )
    print(
        f"Invalid/non-binary labels: {invalid_count}"
    )
    print(
        f"Verified positive labels: {positive_count}"
    )
    print(
        f"Verified negative labels: {negative_count}"
    )

    if invalid_count > 0:
        print(
            "ERROR: Invalid verified labels detected."
        )
        print(
            "Step 54 will not modify them."
        )
        sys.exit(1)

    if negative_count == 0:
        print()
        print(
            "ERROR: No verified negative records found."
        )
        sys.exit(1)

    # -----------------------------------------------------------------
    # 3. RESOLVE COORDINATE AND DATE COLUMNS
    # -----------------------------------------------------------------

    banner("3. RESOLVING NEGATIVE OBSERVATION PROVENANCE")

    lat_col = find_column(
        df,
        LAT_COLUMN_CANDIDATES,
    )

    lon_col = find_column(
        df,
        LON_COLUMN_CANDIDATES,
    )

    date_col = find_column(
        df,
        DATE_COLUMN_CANDIDATES,
    )

    print(
        f"Latitude column:  {lat_col}"
    )
    print(
        f"Longitude column: {lon_col}"
    )
    print(
        f"Date column:      {date_col}"
    )

    if lat_col is None or lon_col is None:
        print(
            "ERROR: Could not identify target coordinates."
        )
        sys.exit(1)

    if date_col is None:
        print(
            "ERROR: No observation date column found."
        )
        sys.exit(1)

    # -----------------------------------------------------------------
    # 4. DISCOVER LOCAL HISTORICAL SOURCES
    # -----------------------------------------------------------------

    banner("4. DISCOVERING LOCAL HISTORICAL ENVIRONMENTAL SOURCES")

    paths = discover_local_csv_files()

    print(
        f"Local environmental candidate files: {len(paths)}"
    )

    if not paths:
        print(
            "WARNING: No local environmental CSV sources found."
        )

    sources = prepare_all_sources(paths)

    print()
    print(
        f"Usable local historical sources: {len(sources)}"
    )

    # -----------------------------------------------------------------
    # 5. PREPARE OUTPUT
    # -----------------------------------------------------------------

    banner("5. PREPARING STEP 54 OUTPUT")

    output = ensure_output_columns(
        df.copy()
    )

    # -----------------------------------------------------------------
    # 6. FIND VERIFIED NEGATIVES
    # -----------------------------------------------------------------

    negative_indices = list(
        df.index[labels == 0]
    )

    print(
        f"Verified negative records: "
        f"{len(negative_indices)}"
    )

    audit_rows = []
    match_rows = []
    unresolved_rows = []

    # -----------------------------------------------------------------
    # 7. HISTORICAL RECOVERY
    # -----------------------------------------------------------------

    banner(
        "6. RECOVERING VERIFIED NEGATIVE HISTORICAL FEATURES"
    )

    for idx in negative_indices:

        target_lat = safe_float(
            df.at[idx, lat_col]
        )

        target_lon = safe_float(
            df.at[idx, lon_col]
        )

        target_date = normalize_date(
            df.at[idx, date_col]
        )

        target_id = (
            df.at[idx, "target_id"]
            if "target_id" in df.columns
            else None
        )

        print()
        print(
            f"NEGATIVE RECORD index={idx}"
        )
        print(
            f"  target_id = {target_id}"
        )
        print(
            f"  location  = "
            f"{target_lat}, {target_lon}"
        )
        print(
            f"  date      = {target_date}"
        )

        if (
            target_lat is None
            or target_lon is None
            or target_date is None
        ):
            unresolved = []

            for feature in FEATURES:

                current_value = safe_float(
                    df.at[idx, feature]
                ) if feature in df.columns else None

                if current_value is None:
                    unresolved.append(feature)

            unresolved_text = ",".join(
                unresolved
            )

            write_object(
                output,
                idx,
                "step54_unresolved_features",
                unresolved_text,
            )

            write_object(
                output,
                idx,
                "step54_recovery_status",
                "UNRESOLVED_TARGET_PROVENANCE",
            )

            write_bool(
                output,
                idx,
                "step54_recovery_complete",
                False,
            )

            unresolved_rows.append(
                {
                    "row_index": idx,
                    "target_id": target_id,
                    "latitude": target_lat,
                    "longitude": target_lon,
                    "observation_date": target_date,
                    "feature": "TARGET_PROVENANCE",
                    "status": (
                        "UNRESOLVED_TARGET_PROVENANCE"
                    ),
                    "reason": (
                        "Missing valid coordinate or date"
                    ),
                }
            )

            continue

        row_audit = {
            "row_index": idx,
            "target_id": target_id,
            "latitude": target_lat,
            "longitude": target_lon,
            "observation_date": target_date,
            "label": 0,
        }

        recovered_features = []
        unresolved_features = []

        # -------------------------------------------------------------
        # FEATURE LOOP
        # -------------------------------------------------------------

        for feature in FEATURES:

            current_value = (
                safe_float(df.at[idx, feature])
                if feature in df.columns
                else None
            )

            # Existing real value is preserved.
            if current_value is not None:

                recovered_features.append(
                    feature
                )

                write_bool(
                    output,
                    idx,
                    f"step54_{feature.lower().replace('_', '')}_recovered",
                    False,
                )

                row_audit[
                    f"{feature}_status"
                ] = "EXISTING_VALUE_PRESERVED"

                continue

            result = find_exact_historical_value(
                sources=sources,
                feature=feature,
                latitude=target_lat,
                longitude=target_lon,
                target_date=target_date,
            )

            if result is None:

                unresolved_features.append(
                    feature
                )

                row_audit[
                    f"{feature}_status"
                ] = "NOT_FOUND_EXACT_DATE_EXACT_COORDINATE"

                unresolved_rows.append(
                    {
                        "row_index": idx,
                        "target_id": target_id,
                        "latitude": target_lat,
                        "longitude": target_lon,
                        "observation_date": target_date,
                        "feature": feature,
                        "status": (
                            "NOT_FOUND_EXACT_DATE_EXACT_COORDINATE"
                        ),
                        "reason": (
                            "No real local observation "
                            "at exact target date and "
                            "exact target coordinate"
                        ),
                    }
                )

                print(
                    f"  {feature:<16}: NOT FOUND"
                )

                continue

            value = result["value"]

            # ---------------------------------------------------------
            # SAFE REAL VALUE RECOVERY
            # ---------------------------------------------------------

            # Only write the recovered real environmental value.
            output.at[idx, feature] = value

            recovered_features.append(
                feature
            )

            safe_feature_name = (
                feature
                .lower()
                .replace("_", "")
            )

            write_bool(
                output,
                idx,
                f"step54_{safe_feature_name}_recovered",
                True,
            )

            write_object(
                output,
                idx,
                f"step54_{safe_feature_name}_source",
                result["source"],
            )

            write_object(
                output,
                idx,
                f"step54_{safe_feature_name}_match_type",
                result["match_type"],
            )

            write_object(
                output,
                idx,
                f"step54_{safe_feature_name}_match_date",
                result["date"],
            )

            write_float(
                output,
                idx,
                f"step54_{safe_feature_name}_match_latitude",
                result["latitude"],
            )

            write_float(
                output,
                idx,
                f"step54_{safe_feature_name}_match_longitude",
                result["longitude"],
            )

            match_rows.append(
                {
                    "row_index": idx,
                    "target_id": target_id,
                    "latitude": target_lat,
                    "longitude": target_lon,
                    "observation_date": target_date,
                    "feature": feature,
                    "value": value,
                    "source": result["source"],
                    "match_type": result["match_type"],
                    "match_date": result["date"],
                    "match_latitude": result["latitude"],
                    "match_longitude": result["longitude"],
                }
            )

            row_audit[
                f"{feature}_status"
            ] = "RECOVERED_EXACT_DATE_EXACT_COORDINATE"

            print(
                f"  {feature:<16}: "
                f"{value} "
                f"(EXACT DATE + EXACT COORDINATE)"
            )

        # -------------------------------------------------------------
        # COMPLETE NEGATIVE CHECK
        # -------------------------------------------------------------

        missing_after = []

        for feature in FEATURES:

            value = safe_float(
                output.at[idx, feature]
            )

            if value is None:
                missing_after.append(
                    feature
                )

        complete = (
            len(missing_after) == 0
        )

        write_bool(
            output,
            idx,
            "step54_recovery_complete",
            complete,
        )

        if complete:

            write_object(
                output,
                idx,
                "step54_recovery_status",
                "COMPLETE_REAL_FEATURES",
            )

        else:

            write_object(
                output,
                idx,
                "step54_recovery_status",
                "INCOMPLETE_REAL_FEATURES",
            )

        write_object(
            output,
            idx,
            "step54_unresolved_features",
            ",".join(missing_after),
        )

        row_audit[
            "complete"
        ] = bool(complete)

        row_audit[
            "unresolved_features"
        ] = ",".join(missing_after)

        row_audit[
            "recovered_feature_count"
        ] = len(
            FEATURES
        ) - len(missing_after)

        audit_rows.append(
            row_audit
        )

        print()
        print(
            "  FINAL NEGATIVE STATUS:"
        )
        print(
            f"    Complete: "
            f"{'YES' if complete else 'NO'}"
        )
        print(
            f"    Missing: "
            f"{','.join(missing_after) if missing_after else 'NONE'}"
        )

    # -----------------------------------------------------------------
    # 8. VALIDATION
    # -----------------------------------------------------------------

    banner("7. SCIENTIFIC VALIDATION")

    original_rows = len(
        original
    )

    output_rows = len(
        output
    )

    labels_before = (
        original[label_col]
        .astype(str)
        .tolist()
    )

    labels_after = (
        output[label_col]
        .astype(str)
        .tolist()
    )

    labels_preserved = (
        labels_before == labels_after
    )

    complete_positive = 0
    complete_negative = 0

    for idx in output.index:

        row_label = validate_binary_label(
            output.at[idx, label_col]
        )

        complete = True

        for feature in FEATURES:

            if (
                feature not in output.columns
                or safe_float(
                    output.at[idx, feature]
                ) is None
            ):
                complete = False
                break

        if complete and row_label == 1:
            complete_positive += 1

        if complete and row_label == 0:
            complete_negative += 1

    print(
        f"Original rows: {original_rows}"
    )
    print(
        f"Output rows:   {output_rows}"
    )
    print(
        "All rows preserved: "
        f"{'YES' if original_rows == output_rows else 'NO'}"
    )
    print(
        "Labels preserved: "
        f"{'YES' if labels_preserved else 'NO'}"
    )
    print(
        f"Complete positive rows: {complete_positive}"
    )
    print(
        f"Complete negative rows: {complete_negative}"
    )

    if original_rows != output_rows:
        print(
            "ERROR: Row count changed."
        )
        sys.exit(1)

    if not labels_preserved:
        print(
            "ERROR: Label values changed."
        )
        sys.exit(1)

    # -----------------------------------------------------------------
    # 9. FINAL NEGATIVE FEATURE COUNTS
    # -----------------------------------------------------------------

    negative_complete_count = 0

    for idx in output.index:

        row_label = validate_binary_label(
            output.at[idx, label_col]
        )

        if row_label != 0:
            continue

        complete = True

        for feature in FEATURES:

            value = safe_float(
                output.at[idx, feature]
            )

            if value is None:
                complete = False
                break

        if complete:
            negative_complete_count += 1

    # -----------------------------------------------------------------
    # 10. WRITE OUTPUT
    # -----------------------------------------------------------------

    banner("8. WRITING STEP 54 OUTPUTS")

    # Save using object-safe CSV representation.
    output.to_csv(
        OUTPUT_FILE,
        index=False,
    )

    audit_df = pd.DataFrame(
        audit_rows
    )

    if audit_df.empty:
        audit_df = pd.DataFrame(
            columns=[
                "row_index",
                "target_id",
                "latitude",
                "longitude",
                "observation_date",
                "label",
                "complete",
                "unresolved_features",
                "recovered_feature_count",
            ]
        )

    audit_df.to_csv(
        AUDIT_FILE,
        index=False,
    )

    matches_df = pd.DataFrame(
        match_rows
    )

    if matches_df.empty:
        matches_df = pd.DataFrame(
            columns=[
                "row_index",
                "target_id",
                "latitude",
                "longitude",
                "observation_date",
                "feature",
                "value",
                "source",
                "match_type",
                "match_date",
                "match_latitude",
                "match_longitude",
            ]
        )

    matches_df.to_csv(
        MATCH_FILE,
        index=False,
    )

    unresolved_df = pd.DataFrame(
        unresolved_rows
    )

    if unresolved_df.empty:
        unresolved_df = pd.DataFrame(
            columns=[
                "row_index",
                "target_id",
                "latitude",
                "longitude",
                "observation_date",
                "feature",
                "status",
                "reason",
            ]
        )

    unresolved_df.to_csv(
        UNRESOLVED_FILE,
        index=False,
    )

    # -----------------------------------------------------------------
    # 11. SUMMARY
    # -----------------------------------------------------------------

    total_records = len(
        output
    )

    positive_records = int(
        (labels == 1).sum()
    )

    negative_records = int(
        (labels == 0).sum()
    )

    total_feature_cells = (
        negative_records * len(FEATURES)
    )

    recovered_feature_cells = 0

    for idx in negative_indices:

        for feature in FEATURES:

            if safe_float(
                df.at[idx, feature]
            ) is not None:
                continue

            before = safe_float(
                df.at[idx, feature]
            )

            after = safe_float(
                output.at[idx, feature]
            )

            if before is None and after is not None:
                recovered_feature_cells += 1

    summary_rows = [
        {
            "metric": "total_verified_records",
            "value": total_records,
        },
        {
            "metric": "verified_positive_records",
            "value": positive_records,
        },
        {
            "metric": "verified_negative_records",
            "value": negative_records,
        },
        {
            "metric": "complete_positive_records",
            "value": complete_positive,
        },
        {
            "metric": "complete_negative_records",
            "value": complete_negative,
        },
        {
            "metric": "negative_feature_cells",
            "value": total_feature_cells,
        },
        {
            "metric": "new_real_feature_values_recovered",
            "value": recovered_feature_cells,
        },
        {
            "metric": "negative_records_ready_for_ml",
            "value": negative_complete_count,
        },
        {
            "metric": "ml_minimum_negative_requirement",
            "value": 2,
        },
        {
            "metric": "ml_ready",
            "value": (
                "YES"
                if (
                    complete_positive >= 2
                    and negative_complete_count >= 2
                )
                else "NO"
            ),
        },
        {
            "metric": "labels_created",
            "value": 0,
        },
        {
            "metric": "labels_modified",
            "value": 0,
        },
        {
            "metric": "synthetic_values",
            "value": 0,
        },
        {
            "metric": "imputation",
            "value": 0,
        },
        {
            "metric": "interpolation",
            "value": 0,
        },
        {
            "metric": "extrapolation",
            "value": 0,
        },
        {
            "metric": "nearest_date_matching",
            "value": 0,
        },
        {
            "metric": "nearest_coordinate_matching",
            "value": 0,
        },
        {
            "metric": "internet_access",
            "value": 0,
        },
        {
            "metric": "ml_training",
            "value": 0,
        },
    ]

    summary_df = pd.DataFrame(
        summary_rows
    )

    summary_df.to_csv(
        SUMMARY_FILE,
        index=False,
    )

    # -----------------------------------------------------------------
    # 12. FINAL REPORT
    # -----------------------------------------------------------------

    banner("STEP 54 COMPLETE")

    print()
    print("VERIFIED DATASET")
    print("-" * 70)
    print(
        f"Total verified records:       "
        f"{total_records}"
    )
    print(
        f"Verified positive records:    "
        f"{positive_records}"
    )
    print(
        f"Verified negative records:    "
        f"{negative_records}"
    )

    print()
    print("NEGATIVE HISTORICAL RECOVERY")
    print("-" * 70)
    print(
        f"Complete positive records:    "
        f"{complete_positive}"
    )
    print(
        f"Complete negative records:    "
        f"{complete_negative}"
    )
    print(
        f"New real feature values:      "
        f"{recovered_feature_cells}"
    )
    print(
        f"Negative records ML-ready:    "
        f"{negative_complete_count}/{negative_records}"
    )

    print()
    print("SCIENTIFIC SAFETY")
    print("-" * 70)
    print(
        "Rows preserved:               YES"
    )
    print(
        "Labels modified:              NO"
    )
    print(
        "Labels created:               NO"
    )
    print(
        "Synthetic values:             NO"
    )
    print(
        "Imputation:                   NO"
    )
    print(
        "Interpolation:               NO"
    )
    print(
        "Extrapolation:                NO"
    )
    print(
        "Nearest-date matching:        NO"
    )
    print(
        "Nearest-coordinate matching:  NO"
    )
    print(
        "Internet access:              NO"
    )
    print(
        "ML training:                  NO"
    )

    print()
    print("ML READINESS IMPACT")
    print("-" * 70)

    if negative_complete_count >= 2:

        print(
            "[PASS] At least two complete verified "
            "negative records are available."
        )
        print(
            "[PASS] Both classes have complete real "
            "environmental features."
        )
        print()
        print(
            "ML MAY PROCEED TO THE NEXT TRAINING STEP."
        )

    else:

        print(
            "[STILL BLOCKED]"
        )
        print(
            f"Complete verified negative records: "
            f"{negative_complete_count}"
        )
        print(
            "Required complete verified negatives: 2"
        )
        print()
        print(
            "The scientific ML gate remains blocked."
        )
        print(
            "No fake unblocking was performed."
        )

    print()
    print("OUTPUT FILES")
    print("-" * 70)
    print(
        "Recovery output:"
    )
    print(
        f"  {OUTPUT_FILE}"
    )
    print()
    print(
        "Audit:"
    )
    print(
        f"  {AUDIT_FILE}"
    )
    print()
    print(
        "Matches:"
    )
    print(
        f"  {MATCH_FILE}"
    )
    print()
    print(
        "Unresolved:"
    )
    print(
        f"  {UNRESOLVED_FILE}"
    )
    print()
    print(
        "Summary:"
    )
    print(
        f"  {SUMMARY_FILE}"
    )

    elapsed = time.time() - start_time

    print()
    print(
        f"Elapsed time: {elapsed:.3f} seconds"
    )


# =====================================================================
# ENTRY POINT
# =====================================================================

if __name__ == "__main__":
    main()
