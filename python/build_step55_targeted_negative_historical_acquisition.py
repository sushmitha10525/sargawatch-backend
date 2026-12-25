"""
======================================================================
SARGAWATCH STEP 55
TARGETED NEGATIVE HISTORICAL ENVIRONMENTAL ACQUISITION
======================================================================

PURPOSE
-------
Recover the missing REAL historical environmental features for the
two already-verified GBIF negative observations.

CURRENT VERIFIED NEGATIVES
--------------------------
Negative 1:
    Latitude  : 1.5770
    Longitude : 98.7581
    Date      : 2015-02-01

Negative 2:
    Latitude  : 1.5745
    Longitude : 98.7585
    Date      : 2015-02-01

MISSING FEATURES
----------------
    SST
    Current speed
    Kd_490

SCIENTIFIC SAFETY MODE
----------------------
1. Existing verified labels only.
2. No labels are created.
3. No labels are modified.
4. Only real environmental observations are accepted.
5. Exact historical observation date required.
6. Exact coordinate/grid-cell matching preferred.
7. No nearest-date matching.
8. No interpolation.
9. No extrapolation.
10. No imputation.
11. No synthetic values.
12. No temporal averaging.
13. No spatial averaging.
14. No distance expansion.
15. No internet access.
16. Positive records are preserved unchanged.
17. ML training is NOT performed here.

IMPORTANT
---------
This script does NOT "force" ML readiness.

If both verified negatives obtain all missing real features:

    14 complete positives
    2 complete negatives

then Step 56 may evaluate binary ML readiness.

If one or both negatives remain incomplete,
binary ML remains scientifically blocked.

======================================================================
"""

from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Optional, Tuple, List, Dict

import numpy as np
import pandas as pd


# =====================================================================
# CONFIGURATION
# =====================================================================

BASE_DIR = Path(__file__).resolve().parent
PROCESSED_DIR = BASE_DIR / "processed_data"

INPUT_FILE = (
    PROCESSED_DIR
    / "step54_verified_negative_historical_recovery.csv"
)

OUTPUT_FILE = (
    PROCESSED_DIR
    / "step55_targeted_negative_historical_acquisition.csv"
)

AUDIT_FILE = (
    PROCESSED_DIR
    / "step55_targeted_negative_acquisition_audit.csv"
)

MATCHES_FILE = (
    PROCESSED_DIR
    / "step55_targeted_negative_acquisition_matches.csv"
)

UNRESOLVED_FILE = (
    PROCESSED_DIR
    / "step55_targeted_negative_acquisition_unresolved.csv"
)

SUMMARY_FILE = (
    PROCESSED_DIR
    / "step55_targeted_negative_acquisition_summary.csv"
)


FEATURES = [
    "chlorophyll",
    "sst",
    "current_speed",
    "Kd_490",
]


TARGET_FEATURES = [
    "sst",
    "current_speed",
    "Kd_490",
]


# ---------------------------------------------------------------------
# Strict local source roots
# ---------------------------------------------------------------------

LOCAL_SOURCE_ROOTS = [
    PROCESSED_DIR,
    BASE_DIR / "datasets",
    BASE_DIR / "outputs",
]


# ---------------------------------------------------------------------
# Explicitly excluded directories/files
# ---------------------------------------------------------------------

EXCLUDED_DIR_NAMES = {
    ".git",
    "__pycache__",
    "node_modules",
}


EXCLUDED_FILE_PATTERNS = [
    "step55_",
    "step54_",
]


# ---------------------------------------------------------------------
# Date / coordinate tolerances
#
# IMPORTANT:
# Coordinate tolerance here is ONLY for identifying the same
# environmental grid cell/observation location on the EXACT target day.
#
# It is NOT a nearest-coordinate search radius.
# ---------------------------------------------------------------------

COORD_DECIMAL_TOLERANCE = 1e-4


# =====================================================================
# UTILITY FUNCTIONS
# =====================================================================

def print_header(title: str) -> None:
    print()
    print("=" * 70)
    print(title)
    print("=" * 70)


def safe_float(value) -> Optional[float]:
    try:
        if pd.isna(value):
            return None

        x = float(value)

        if not np.isfinite(x):
            return None

        return x

    except Exception:
        return None


def normalize_column_name(name: str) -> str:
    return (
        str(name)
        .strip()
        .lower()
        .replace(" ", "_")
        .replace("-", "_")
        .replace("/", "_")
    )


def find_column(
    df: pd.DataFrame,
    candidates: List[str],
) -> Optional[str]:

    normalized = {
        normalize_column_name(c): c
        for c in df.columns
    }

    for candidate in candidates:
        key = normalize_column_name(candidate)

        if key in normalized:
            return normalized[key]

    return None


def detect_lat_column(df: pd.DataFrame) -> Optional[str]:
    return find_column(
        df,
        [
            "latitude",
            "lat",
            "target_latitude",
            "y",
        ],
    )


def detect_lon_column(df: pd.DataFrame) -> Optional[str]:
    return find_column(
        df,
        [
            "longitude",
            "lon",
            "long",
            "target_longitude",
            "x",
        ],
    )


def detect_date_column(df: pd.DataFrame) -> Optional[str]:
    return find_column(
        df,
        [
            "eventDate",
            "event_date",
            "observation_date",
            "date",
            "datetime",
            "time",
            "timestamp",
            "observation_time",
        ],
    )


def detect_feature_columns(df: pd.DataFrame) -> Dict[str, Optional[str]]:

    return {
        "sst": find_column(
            df,
            [
                "sst",
                "sea_surface_temperature",
                "sea_surface_temp",
                "temperature",
                "analysed_sst",
                "analysis_sst",
            ],
        ),

        "current_speed": find_column(
            df,
            [
                "current_speed",
                "currentspeed",
                "current_velocity",
                "velocity",
                "speed",
            ],
        ),

        "Kd_490": find_column(
            df,
            [
                "Kd_490",
                "kd490",
                "kd_490",
                "kd490_1",
                "turbidity",
            ],
        ),
    }


def parse_target_date(value) -> Optional[pd.Timestamp]:

    if value is None:
        return None

    if pd.isna(value):
        return None

    try:
        dt = pd.to_datetime(value, errors="coerce", utc=True)

        if pd.isna(dt):
            return None

        return dt.normalize()

    except Exception:
        return None


def parse_date_series(
    series: pd.Series,
) -> pd.Series:

    return pd.to_datetime(
        series,
        errors="coerce",
        utc=True,
    ).dt.normalize()


def same_date(
    series: pd.Series,
    target_date: pd.Timestamp,
) -> pd.Series:

    parsed = parse_date_series(series)

    return parsed == target_date


def coordinates_match(
    lat_series: pd.Series,
    lon_series: pd.Series,
    target_lat: float,
    target_lon: float,
) -> pd.Series:

    lat = pd.to_numeric(
        lat_series,
        errors="coerce",
    )

    lon = pd.to_numeric(
        lon_series,
        errors="coerce",
    )

    return (
        np.isfinite(lat)
        & np.isfinite(lon)
        & (np.abs(lat - target_lat) <= COORD_DECIMAL_TOLERANCE)
        & (np.abs(lon - target_lon) <= COORD_DECIMAL_TOLERANCE)
    )


def value_is_real(value) -> bool:

    x = safe_float(value)

    return x is not None


def is_excluded_file(path: Path) -> bool:

    name = path.name.lower()

    for pattern in EXCLUDED_FILE_PATTERNS:

        if pattern.lower() in name:
            return True

    return False


# =====================================================================
# SOURCE DISCOVERY
# =====================================================================

def discover_csv_files() -> List[Path]:

    files = set()

    for root in LOCAL_SOURCE_ROOTS:

        if not root.exists():
            continue

        for path in root.rglob("*.csv"):

            if not path.is_file():
                continue

            if any(
                part in EXCLUDED_DIR_NAMES
                for part in path.parts
            ):
                continue

            if is_excluded_file(path):
                continue

            files.add(path.resolve())

    return sorted(files)


# =====================================================================
# SOURCE INSPECTION
# =====================================================================

def inspect_source(
    path: Path,
) -> Optional[Dict]:

    try:

        df = pd.read_csv(
            path,
            low_memory=False,
        )

    except Exception:
        return None

    if df.empty:
        return None

    lat_col = detect_lat_column(df)
    lon_col = detect_lon_column(df)
    date_col = detect_date_column(df)

    feature_cols = detect_feature_columns(df)

    usable_features = [
        feature
        for feature, column in feature_cols.items()
        if column is not None
    ]

    if not usable_features:
        return None

    return {
        "path": path,
        "rows": len(df),
        "df": df,
        "lat_col": lat_col,
        "lon_col": lon_col,
        "date_col": date_col,
        "feature_cols": feature_cols,
        "usable_features": usable_features,
    }


# =====================================================================
# EXACT HISTORICAL MATCH
# =====================================================================

def find_exact_historical_value(
    source: Dict,
    target_lat: float,
    target_lon: float,
    target_date: pd.Timestamp,
    feature: str,
) -> Tuple[Optional[float], Optional[Dict], str]:

    df = source["df"]

    lat_col = source["lat_col"]
    lon_col = source["lon_col"]
    date_col = source["date_col"]
    feature_col = source["feature_cols"].get(feature)

    if (
        lat_col is None
        or lon_col is None
        or date_col is None
        or feature_col is None
    ):
        return None, None, "SOURCE_MISSING_REQUIRED_COLUMNS"

    # ---------------------------------------------------------------
    # Exact date only
    # ---------------------------------------------------------------

    try:

        date_mask = same_date(
            df[date_col],
            target_date,
        )

    except Exception:
        return None, None, "DATE_PARSE_FAILED"

    if not bool(date_mask.any()):

        return None, None, "NO_EXACT_DATE"

    date_df = df.loc[date_mask].copy()

    # ---------------------------------------------------------------
    # Exact target coordinate/grid-cell match
    # ---------------------------------------------------------------

    try:

        coord_mask = coordinates_match(
            date_df[lat_col],
            date_df[lon_col],
            target_lat,
            target_lon,
        )

    except Exception:

        return None, None, "COORDINATE_PARSE_FAILED"

    if not bool(coord_mask.any()):

        return None, None, "NO_EXACT_COORDINATE_ON_DATE"

    candidates = date_df.loc[coord_mask].copy()

    # ---------------------------------------------------------------
    # Real finite values only
    # ---------------------------------------------------------------

    candidates["_numeric_value"] = pd.to_numeric(
        candidates[feature_col],
        errors="coerce",
    )

    candidates = candidates[
        np.isfinite(candidates["_numeric_value"])
    ].copy()

    if candidates.empty:

        return None, None, "NO_REAL_VALUE_AT_EXACT_LOCATION"

    # ---------------------------------------------------------------
    # Multiple exact records
    #
    # Scientific safety:
    # DO NOT average.
    #
    # We accept the first deterministic exact observation only when
    # all exact matching records carry the same value.
    # ---------------------------------------------------------------

    values = candidates["_numeric_value"].astype(float).tolist()

    if len(values) > 1:

        first = values[0]

        all_same = all(
            math.isclose(
                first,
                value,
                rel_tol=1e-12,
                abs_tol=1e-12,
            )
            for value in values[1:]
        )

        if not all_same:

            return (
                None,
                None,
                "CONFLICTING_EXACT_VALUES",
            )

    value = float(values[0])

    row = candidates.iloc[0]

    match = {
        "source_file": str(source["path"]),
        "source_rows": source["rows"],
        "feature": feature,
        "source_latitude": safe_float(
            row[lat_col]
        ),
        "source_longitude": safe_float(
            row[lon_col]
        ),
        "source_date": str(
            row[date_col]
        ),
        "source_value": value,
        "match_type": "EXACT_DATE_EXACT_COORDINATE",
        "coordinate_tolerance": COORD_DECIMAL_TOLERANCE,
        "candidate_count": len(candidates),
    }

    return (
        value,
        match,
        "RECOVERED",
    )


# =====================================================================
# TARGETED SOURCE SEARCH
# =====================================================================

def search_feature(
    sources: List[Dict],
    target_lat: float,
    target_lon: float,
    target_date: pd.Timestamp,
    feature: str,
) -> Tuple[Optional[float], Optional[Dict], List[Dict]]:

    attempts = []

    for source in sources:

        if feature not in source["usable_features"]:
            continue

        value, match, reason = find_exact_historical_value(
            source=source,
            target_lat=target_lat,
            target_lon=target_lon,
            target_date=target_date,
            feature=feature,
        )

        attempts.append(
            {
                "source_file": str(source["path"]),
                "feature": feature,
                "reason": reason,
            }
        )

        if value is not None:

            return value, match, attempts

    return None, None, attempts


# =====================================================================
# SOURCE PREPARATION
# =====================================================================

def prepare_sources() -> List[Dict]:

    print_header("3. DISCOVERING LOCAL HISTORICAL SOURCES")

    paths = discover_csv_files()

    print(f"CSV files discovered: {len(paths)}")

    sources = []

    for index, path in enumerate(paths, start=1):

        info = inspect_source(path)

        if info is None:
            continue

        sources.append(info)

        print(
            f"[SOURCE {len(sources)}] {path}"
        )

        print(
            f"          rows={info['rows']:,} "
            f"features={info['usable_features']} "
            f"date column={info['date_col']}"
        )

    print()
    print(
        f"Usable local historical sources: "
        f"{len(sources)}"
    )

    return sources


# =====================================================================
# TARGET EXTRACTION
# =====================================================================

def get_verified_negatives(
    df: pd.DataFrame,
) -> pd.DataFrame:

    if "sargassum_label" not in df.columns:

        raise RuntimeError(
            "Input does not contain sargassum_label."
        )

    labels = pd.to_numeric(
        df["sargassum_label"],
        errors="coerce",
    )

    negatives = df.loc[
        labels == 0
    ].copy()

    return negatives


# =====================================================================
# COLUMN INITIALIZATION
# =====================================================================

def initialize_output_columns(
    output: pd.DataFrame,
) -> pd.DataFrame:

    columns_defaults = {

        "step55_sst_recovered": False,

        "step55_current_speed_recovered": False,

        "step55_kd490_recovered": False,

        "step55_recovery_complete": False,

        "step55_recovery_status": "",

        "step55_unresolved_features": "",

        "step55_sst_source": "",

        "step55_current_speed_source": "",

        "step55_kd490_source": "",

        "step55_sst_match_type": "",

        "step55_current_speed_match_type": "",

        "step55_kd490_match_type": "",

        "step55_sst_provenance": "",

        "step55_current_speed_provenance": "",

        "step55_kd490_provenance": "",

    }

    for column, default in columns_defaults.items():

        if column not in output.columns:

            output[column] = default

        else:

            output[column] = output[column].astype(object)

    return output


# =====================================================================
# MAIN
# =====================================================================

def main():

    start_time = time.time()

    print_header(
        "SARGAWATCH STEP 55\n"
        "TARGETED NEGATIVE HISTORICAL ENVIRONMENTAL ACQUISITION"
    )

    print()
    print("SCIENTIFIC SAFETY MODE")
    print("  Verified labels only")
    print("  Existing labels preserved")
    print("  Real environmental values only")
    print("  Exact historical date only")
    print("  Exact coordinate/grid-cell match only")
    print("  No nearest-date matching")
    print("  No interpolation")
    print("  No extrapolation")
    print("  No imputation")
    print("  No synthetic values")
    print("  No spatial averaging")
    print("  No temporal averaging")
    print("  No internet")
    print("  No ML training")
    print()

    # -----------------------------------------------------------------
    # 1. LOAD STEP 54
    # -----------------------------------------------------------------

    print_header("1. LOADING STEP 54 DATASET")

    if not INPUT_FILE.exists():

        raise FileNotFoundError(
            f"Step 54 input not found:\n{INPUT_FILE}"
        )

    output = pd.read_csv(
        INPUT_FILE,
        low_memory=False,
    )

    original = output.copy(deep=True)

    print(
        f"Input file:\n  {INPUT_FILE}"
    )

    print(
        f"Rows loaded: {len(output)}"
    )

    print(
        f"Columns loaded: {len(output.columns)}"
    )

    # -----------------------------------------------------------------
    # 2. VALIDATE LABELS
    # -----------------------------------------------------------------

    print_header("2. VALIDATING VERIFIED LABELS")

    if "sargassum_label" not in output.columns:

        raise RuntimeError(
            "Required column sargassum_label is missing."
        )

    labels = pd.to_numeric(
        output["sargassum_label"],
        errors="coerce",
    )

    invalid_labels = labels.notna() & ~labels.isin(
        [0, 1]
    )

    print(
        f"Invalid/non-binary labels: "
        f"{int(invalid_labels.sum())}"
    )

    if invalid_labels.any():

        raise RuntimeError(
            "Invalid labels detected. "
            "Step 55 will not continue."
        )

    positive_count = int(
        (labels == 1).sum()
    )

    negative_count = int(
        (labels == 0).sum()
    )

    print(
        f"Verified positive labels: {positive_count}"
    )

    print(
        f"Verified negative labels: {negative_count}"
    )

    if negative_count != 2:

        raise RuntimeError(
            "Step 55 expects exactly 2 verified negative "
            "records based on the current verified dataset."
        )

    # -----------------------------------------------------------------
    # 3. DISCOVER SOURCES
    # -----------------------------------------------------------------

    sources = prepare_sources()

    # -----------------------------------------------------------------
    # 4. PREPARE OUTPUT
    # -----------------------------------------------------------------

    print_header("4. PREPARING TARGETED RECOVERY")

    output = initialize_output_columns(output)

    negatives = get_verified_negatives(output)

    print(
        f"Verified negative records: {len(negatives)}"
    )

    # -----------------------------------------------------------------
    # Audit structures
    # -----------------------------------------------------------------

    audit_records = []
    match_records = []
    unresolved_records = []

    # -----------------------------------------------------------------
    # 5. PROCESS EACH VERIFIED NEGATIVE
    # -----------------------------------------------------------------

    print_header(
        "5. TARGETED HISTORICAL RECOVERY"
    )

    for idx in negatives.index:

        target_lat = safe_float(
            output.loc[idx, "latitude"]
            if "latitude" in output.columns
            else output.loc[idx, "target_latitude"]
        )

        target_lon = safe_float(
            output.loc[idx, "longitude"]
            if "longitude" in output.columns
            else output.loc[idx, "target_longitude"]
        )

        if target_lat is None and "target_latitude" in output.columns:

            target_lat = safe_float(
                output.loc[idx, "target_latitude"]
            )

        if target_lon is None and "target_longitude" in output.columns:

            target_lon = safe_float(
                output.loc[idx, "target_longitude"]
            )

        # -------------------------------------------------------------
        # Date
        # -------------------------------------------------------------

        target_date_value = None

        for date_column in [
            "observation_date",
            "eventDate",
            "event_date",
            "date",
        ]:

            if date_column in output.columns:

                candidate = output.loc[
                    idx,
                    date_column,
                ]

                parsed = parse_target_date(
                    candidate
                )

                if parsed is not None:

                    target_date_value = parsed
                    break

        print()
        print("-" * 70)
        print(
            f"NEGATIVE RECORD index={idx}"
        )
        print(
            f"  latitude  = {target_lat}"
        )
        print(
            f"  longitude = {target_lon}"
        )
        print(
            f"  date      = {target_date_value}"
        )

        if (
            target_lat is None
            or target_lon is None
            or target_date_value is None
        ):

            output.loc[
                idx,
                "step55_recovery_status",
            ] = "TARGET_METADATA_INCOMPLETE"

            output.loc[
                idx,
                "step55_unresolved_features",
            ] = ",".join(TARGET_FEATURES)

            unresolved_records.append(
                {
                    "row_index": idx,
                    "latitude": target_lat,
                    "longitude": target_lon,
                    "target_date": (
                        str(target_date_value)
                        if target_date_value is not None
                        else ""
                    ),
                    "feature": "ALL_TARGET_FEATURES",
                    "reason": "TARGET_METADATA_INCOMPLETE",
                }
            )

            continue

        recovered_features = []
        unresolved_features = []

        # -------------------------------------------------------------
        # Recover each missing target feature
        # -------------------------------------------------------------

        for feature in TARGET_FEATURES:

            current_value = safe_float(
                output.loc[idx, feature]
                if feature in output.columns
                else None
            )

            # ---------------------------------------------------------
            # Existing real value
            #
            # Preserve it. Do not overwrite.
            # ---------------------------------------------------------

            if current_value is not None:

                recovered_features.append(feature)

                output.loc[
                    idx,
                    f"step55_{feature.lower().replace('_', '_')}_recovered"
                    if feature != "Kd_490"
                    else "step55_kd490_recovered"
                ] = False

                audit_records.append(
                    {
                        "row_index": idx,
                        "latitude": target_lat,
                        "longitude": target_lon,
                        "target_date": target_date_value.date().isoformat(),
                        "feature": feature,
                        "status": "EXISTING_VALUE_PRESERVED",
                        "value": current_value,
                        "source_file": "",
                        "match_type": "EXISTING_TARGET_VALUE",
                    }
                )

                continue

            # ---------------------------------------------------------
            # Targeted exact historical search
            # ---------------------------------------------------------

            value, match, attempts = search_feature(
                sources=sources,
                target_lat=target_lat,
                target_lon=target_lon,
                target_date=target_date_value,
                feature=feature,
            )

            # ---------------------------------------------------------
            # Recovered
            # ---------------------------------------------------------

            if value is not None and match is not None:

                output.loc[
                    idx,
                    feature,
                ] = value

                if feature == "sst":

                    output.loc[
                        idx,
                        "step55_sst_recovered",
                    ] = True

                    output.loc[
                        idx,
                        "step55_sst_source",
                    ] = match["source_file"]

                    output.loc[
                        idx,
                        "step55_sst_match_type",
                    ] = match["match_type"]

                    output.loc[
                        idx,
                        "step55_sst_provenance",
                    ] = (
                        "REAL_HISTORICAL_EXACT_DATE_EXACT_COORDINATE"
                    )

                elif feature == "current_speed":

                    output.loc[
                        idx,
                        "step55_current_speed_recovered",
                    ] = True

                    output.loc[
                        idx,
                        "step55_current_speed_source",
                    ] = match["source_file"]

                    output.loc[
                        idx,
                        "step55_current_speed_match_type",
                    ] = match["match_type"]

                    output.loc[
                        idx,
                        "step55_current_speed_provenance",
                    ] = (
                        "REAL_HISTORICAL_EXACT_DATE_EXACT_COORDINATE"
                    )

                elif feature == "Kd_490":

                    output.loc[
                        idx,
                        "step55_kd490_recovered",
                    ] = True

                    output.loc[
                        idx,
                        "step55_kd490_source",
                    ] = match["source_file"]

                    output.loc[
                        idx,
                        "step55_kd490_match_type",
                    ] = match["match_type"]

                    output.loc[
                        idx,
                        "step55_kd490_provenance",
                    ] = (
                        "REAL_HISTORICAL_EXACT_DATE_EXACT_COORDINATE"
                    )

                recovered_features.append(
                    feature
                )

                match_records.append(
                    {
                        "row_index": idx,
                        "latitude": target_lat,
                        "longitude": target_lon,
                        "target_date": target_date_value.date().isoformat(),
                        "feature": feature,
                        "value": value,
                        "source_file": match["source_file"],
                        "source_latitude": match["source_latitude"],
                        "source_longitude": match["source_longitude"],
                        "source_date": match["source_date"],
                        "match_type": match["match_type"],
                        "candidate_count": match["candidate_count"],
                        "coordinate_tolerance": match["coordinate_tolerance"],
                    }
                )

                audit_records.append(
                    {
                        "row_index": idx,
                        "latitude": target_lat,
                        "longitude": target_lon,
                        "target_date": target_date_value.date().isoformat(),
                        "feature": feature,
                        "status": "RECOVERED",
                        "value": value,
                        "source_file": match["source_file"],
                        "match_type": match["match_type"],
                    }
                )

                print(
                    f"  {feature:<15}: "
                    f"{value} "
                    f"({match['match_type']})"
                )

            # ---------------------------------------------------------
            # Not recovered
            # ---------------------------------------------------------

            else:

                unresolved_features.append(
                    feature
                )

                reasons = sorted(
                    set(
                        attempt["reason"]
                        for attempt in attempts
                    )
                )

                reason_text = (
                    ";".join(reasons)
                    if reasons
                    else "NO_USABLE_LOCAL_SOURCE"
                )

                unresolved_records.append(
                    {
                        "row_index": idx,
                        "latitude": target_lat,
                        "longitude": target_lon,
                        "target_date": target_date_value.date().isoformat(),
                        "feature": feature,
                        "reason": reason_text,
                    }
                )

                audit_records.append(
                    {
                        "row_index": idx,
                        "latitude": target_lat,
                        "longitude": target_lon,
                        "target_date": target_date_value.date().isoformat(),
                        "feature": feature,
                        "status": "UNRESOLVED",
                        "value": "",
                        "source_file": "",
                        "match_type": reason_text,
                    }
                )

                print(
                    f"  {feature:<15}: NOT FOUND"
                )

        # -------------------------------------------------------------
        # Determine completeness
        # -------------------------------------------------------------

        complete = True

        for feature in FEATURES:

            value = safe_float(
                output.loc[idx, feature]
                if feature in output.columns
                else None
            )

            if value is None:

                complete = False

        output.loc[
            idx,
            "step55_recovery_complete",
        ] = bool(complete)

        if complete:

            output.loc[
                idx,
                "step55_recovery_status",
            ] = "COMPLETE_REAL_FEATURES"

            output.loc[
                idx,
                "step55_unresolved_features",
            ] = ""

        else:

            output.loc[
                idx,
                "step55_recovery_status",
            ] = "INCOMPLETE_REAL_FEATURES"

            output.loc[
                idx,
                "step55_unresolved_features",
            ] = ",".join(
                [
                    feature
                    for feature in FEATURES
                    if safe_float(
                        output.loc[idx, feature]
                    ) is None
                ]
            )

    # -----------------------------------------------------------------
    # 6. SCIENTIFIC VALIDATION
    # -----------------------------------------------------------------

    print_header("6. SCIENTIFIC VALIDATION")

    # ---------------------------------------------------------------
    # Row preservation
    # ---------------------------------------------------------------

    rows_preserved = (
        len(output) == len(original)
    )

    print(
        f"Original rows: {len(original)}"
    )

    print(
        f"Output rows:   {len(output)}"
    )

    print(
        f"All rows preserved: "
        f"{'YES' if rows_preserved else 'NO'}"
    )

    if not rows_preserved:

        raise RuntimeError(
            "Row count changed. "
            "Step 55 cannot continue."
        )

    # ---------------------------------------------------------------
    # Labels unchanged
    # ---------------------------------------------------------------

    original_labels = pd.to_numeric(
        original["sargassum_label"],
        errors="coerce",
    )

    output_labels = pd.to_numeric(
        output["sargassum_label"],
        errors="coerce",
    )

    labels_preserved = (
        original_labels.equals(output_labels)
    )

    print(
        f"Labels preserved: "
        f"{'YES' if labels_preserved else 'NO'}"
    )

    if not labels_preserved:

        raise RuntimeError(
            "Label values changed. "
            "Step 55 cannot continue."
        )

    # ---------------------------------------------------------------
    # Positive records unchanged
    # ---------------------------------------------------------------

    positive_indices = original.index[
        original_labels == 1
    ]

    positives_unchanged = True

    for idx in positive_indices:

        for feature in FEATURES:

            old = safe_float(
                original.loc[idx, feature]
                if feature in original.columns
                else None
            )

            new = safe_float(
                output.loc[idx, feature]
                if feature in output.columns
                else None
            )

            if old is None and new is None:
                continue

            if old is None or new is None:

                positives_unchanged = False
                break

            if not math.isclose(
                old,
                new,
                rel_tol=1e-12,
                abs_tol=1e-12,
            ):

                positives_unchanged = False
                break

        if not positives_unchanged:
            break

    print(
        f"Positive environmental values preserved: "
        f"{'YES' if positives_unchanged else 'NO'}"
    )

    if not positives_unchanged:

        raise RuntimeError(
            "Positive record values were modified."
        )

    # ---------------------------------------------------------------
    # Final negative counts
    # ---------------------------------------------------------------

    final_labels = pd.to_numeric(
        output["sargassum_label"],
        errors="coerce",
    )

    negative_indices = output.index[
        final_labels == 0
    ]

    complete_positive = 0
    complete_negative = 0

    for idx in output.index:

        complete = all(
            value_is_real(
                output.loc[idx, feature]
            )
            for feature in FEATURES
        )

        if not complete:
            continue

        label = final_labels.loc[idx]

        if label == 1:
            complete_positive += 1

        elif label == 0:
            complete_negative += 1

    print(
        f"Complete positive records: "
        f"{complete_positive}"
    )

    print(
        f"Complete negative records: "
        f"{complete_negative}"
    )

    # -----------------------------------------------------------------
    # 7. WRITE OUTPUTS
    # -----------------------------------------------------------------

    print_header(
        "7. WRITING STEP 55 OUTPUTS"
    )

    PROCESSED_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    output.to_csv(
        OUTPUT_FILE,
        index=False,
    )

    pd.DataFrame(
        audit_records
    ).to_csv(
        AUDIT_FILE,
        index=False,
    )

    pd.DataFrame(
        match_records
    ).to_csv(
        MATCHES_FILE,
        index=False,
    )

    pd.DataFrame(
        unresolved_records
    ).to_csv(
        UNRESOLVED_FILE,
        index=False,
    )

    # -----------------------------------------------------------------
    # Summary
    # -----------------------------------------------------------------

    total_rows = len(output)

    total_positives = int(
        (final_labels == 1).sum()
    )

    total_negatives = int(
        (final_labels == 0).sum()
    )

    negative_complete_count = 0

    for idx in negative_indices:

        complete = all(
            value_is_real(
                output.loc[idx, feature]
            )
            for feature in FEATURES
        )

        if complete:
            negative_complete_count += 1

    ml_ready = (
        total_positives >= 2
        and negative_complete_count >= 2
        and total_positives + negative_complete_count >= 8
    )

    summary = pd.DataFrame(
        [
            {
                "step": 55,
                "input_file": str(INPUT_FILE),
                "output_file": str(OUTPUT_FILE),
                "total_verified_records": total_rows,
                "verified_positive_records": total_positives,
                "verified_negative_records": total_negatives,
                "complete_positive_records": complete_positive,
                "complete_negative_records": complete_negative,
                "negative_records_required_for_binary_ml": 2,
                "negative_records_complete_for_binary_ml": negative_complete_count,
                "rows_preserved": rows_preserved,
                "labels_preserved": labels_preserved,
                "positive_values_preserved": positives_unchanged,
                "synthetic_values": 0,
                "imputation": 0,
                "interpolation": 0,
                "extrapolation": 0,
                "nearest_date_matching": 0,
                "nearest_coordinate_matching": 0,
                "spatial_averaging": 0,
                "temporal_averaging": 0,
                "internet_access": 0,
                "ml_training_performed": 0,
                "binary_ml_ready_after_step55": ml_ready,
                "status": (
                    "READY_FOR_STEP56"
                    if ml_ready
                    else "ML_STILL_BLOCKED"
                ),
            }
        ]
    )

    summary.to_csv(
        SUMMARY_FILE,
        index=False,
    )

    # -----------------------------------------------------------------
    # 8. FINAL REPORT
    # -----------------------------------------------------------------

    print_header(
        "STEP 55 COMPLETE"
    )

    print()
    print(
        "TARGETED VERIFIED NEGATIVES"
    )
    print("-" * 70)

    print(
        f"Verified negative records: "
        f"{total_negatives}"
    )

    print(
        f"Complete negative records: "
        f"{negative_complete_count}"
    )

    print(
        f"Required complete negatives: "
        f"2"
    )

    print()
    print(
        "FINAL ML READINESS"
    )
    print("-" * 70)

    if ml_ready:

        print(
            "[READY]"
        )

        print(
            "Both verified negative records now contain "
            "all four real environmental features."
        )

        print()
        print(
            "NEXT STEP:"
        )

        print(
            "Run Step 56 for the final independent "
            "ML readiness gate and binary model training."
        )

    else:

        print(
            "[STILL BLOCKED]"
        )

        print(
            "Complete verified negative records: "
            f"{negative_complete_count}"
        )

        print(
            "Required complete verified negatives: 2"
        )

        print()
        print(
            "The binary ML gate remains scientifically blocked."
        )

        print(
            "No fake unblocking was performed."
        )

    print()
    print(
        "SCIENTIFIC SAFETY"
    )
    print("-" * 70)

    print(
        f"Rows preserved:               "
        f"{'YES' if rows_preserved else 'NO'}"
    )

    print(
        f"Labels preserved:             "
        f"{'YES' if labels_preserved else 'NO'}"
    )

    print(
        f"Positive values preserved:    "
        f"{'YES' if positives_unchanged else 'NO'}"
    )

    print(
        "Synthetic values:             0"
    )

    print(
        "Imputation:                   0"
    )

    print(
        "Interpolation:               0"
    )

    print(
        "Extrapolation:               0"
    )

    print(
        "Nearest-date matching:       0"
    )

    print(
        "Nearest-coordinate matching: 0"
    )

    print(
        "Spatial averaging:           0"
    )

    print(
        "Temporal averaging:          0"
    )

    print(
        "Internet access:             0"
    )

    print(
        "ML training:                 0"
    )

    print()
    print(
        "OUTPUT FILES"
    )
    print("-" * 70)

    print(
        f"Recovery output:\n  {OUTPUT_FILE}"
    )

    print(
        f"Audit:\n  {AUDIT_FILE}"
    )

    print(
        f"Matches:\n  {MATCHES_FILE}"
    )

    print(
        f"Unresolved:\n  {UNRESOLVED_FILE}"
    )

    print(
        f"Summary:\n  {SUMMARY_FILE}"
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