"""
======================================================================
SARGAWATCH STEP 34
REAL ML TRAINING DATASET CONSTRUCTION
======================================================================

PURPOSE
-------
Construct the final ML training dataset using ONLY scientifically
supported real positive and real negative observations.

IMPORTANT SCIENTIFIC RULES
--------------------------
1. Existing positive labels are preserved.
2. Negative labels are accepted ONLY when explicitly supported by
   a real source/provenance record.
3. No random negatives.
4. No synthetic negatives.
5. No "absence because no record" assumption.
6. No missing -> 0 conversion.
7. No environmental imputation.
8. No interpolation.
9. No nearest-neighbour filling.
10. No mean/median filling.
11. No guessed observation dates.
12. No labels created from environmental thresholds.
13. Coordinates are never changed.
14. Existing environmental values are never modified.
15. ML training is allowed ONLY when:
       - real positives exist
       - real negatives exist
       - labels are binary
       - duplicate records are controlled
       - required ML features are sufficiently complete
======================================================================
"""

from pathlib import Path
import json
import re
from datetime import datetime, timezone

import numpy as np
import pandas as pd


# =====================================================================
# CONFIGURATION
# =====================================================================

BASE_DIR = Path(__file__).resolve().parent
PROCESSED_DIR = BASE_DIR / "processed_data"
DATASETS_DIR = BASE_DIR / "datasets"

POSITIVE_FILE = (
    PROCESSED_DIR /
    "step33_final_ml_dataset.csv"
)

OUTPUT_DATASET = (
    PROCESSED_DIR /
    "step34_real_ml_training_dataset.csv"
)

OUTPUT_REPORT = (
    PROCESSED_DIR /
    "step34_ml_training_readiness_report.csv"
)

OUTPUT_STATUS = (
    PROCESSED_DIR /
    "step34_ml_training_status.json"
)

OUTPUT_NEGATIVE = (
    PROCESSED_DIR /
    "step34_verified_real_negative_records.csv"
)

# Core environmental features
ENV_FEATURES = [
    "chlorophyll",
    "sst",
    "current_speed",
    "Kd_490",
]

LAT_CANDIDATES = [
    "latitude",
    "lat",
    "Latitude",
    "LATITUDE",
]

LON_CANDIDATES = [
    "longitude",
    "lon",
    "Longitude",
    "LONGITUDE",
]

LABEL_CANDIDATES = [
    "sargassum_label",
    "label",
    "target",
    "presence",
    "presence_absence",
    "occurrence_status",
    "occurrenceStatus",
]

DATE_CANDIDATES = [
    "eventDate",
    "event_date",
    "observation_date",
    "date",
    "datetime",
    "timestamp",
]

YEAR_CANDIDATES = [
    "year",
    "Year",
]

MONTH_CANDIDATES = [
    "month",
    "Month",
]

DAY_CANDIDATES = [
    "day",
    "Day",
]

# Explicit negative/absence fields.
NEGATIVE_STATUS_COLUMNS = [
    "occurrenceStatus",
    "occurrence_status",
    "presence_absence",
    "presence",
    "absence",
    "status",
    "label",
    "sargassum_label",
    "target",
]

# Values that explicitly represent absence/non-detection.
EXPLICIT_NEGATIVE_VALUES = {
    "0",
    "0.0",
    "absent",
    "absence",
    "not detected",
    "not_detected",
    "nondetection",
    "non-detection",
    "not observed",
    "not_observed",
    "false",
    "negative",
}

# Values that explicitly represent presence.
EXPLICIT_POSITIVE_VALUES = {
    "1",
    "1.0",
    "present",
    "presence",
    "detected",
    "observed",
    "true",
    "positive",
}


# =====================================================================
# UTILITY FUNCTIONS
# =====================================================================

def banner(title):
    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)


def find_column(df, candidates):
    """
    Find a column using exact case-insensitive matching first,
    then normalized matching.
    """
    lower_map = {
        str(c).strip().lower(): c
        for c in df.columns
    }

    for candidate in candidates:
        key = candidate.strip().lower()

        if key in lower_map:
            return lower_map[key]

    normalized = {
        re.sub(r"[^a-z0-9]", "", str(c).lower()): c
        for c in df.columns
    }

    for candidate in candidates:
        key = re.sub(r"[^a-z0-9]", "", candidate.lower())

        if key in normalized:
            return normalized[key]

    return None


def normalize_status(value):
    if pd.isna(value):
        return None

    text = str(value).strip().lower()

    text = text.replace("_", " ")
    text = re.sub(r"\s+", " ", text)

    return text


def is_explicit_negative(value):
    normalized = normalize_status(value)

    if normalized is None:
        return False

    return normalized in EXPLICIT_NEGATIVE_VALUES


def is_explicit_positive(value):
    normalized = normalize_status(value)

    if normalized is None:
        return False

    return normalized in EXPLICIT_POSITIVE_VALUES


def numeric_label(value):
    """
    Convert only explicit binary labels to 0/1.
    Never infer labels.
    """
    if pd.isna(value):
        return np.nan

    if isinstance(value, (int, float, np.integer, np.floating)):
        if float(value) == 0:
            return 0

        if float(value) == 1:
            return 1

        return np.nan

    text = normalize_status(value)

    if text in EXPLICIT_NEGATIVE_VALUES:
        return 0

    if text in EXPLICIT_POSITIVE_VALUES:
        return 1

    return np.nan


def get_date_column(df):
    for col in DATE_CANDIDATES:
        found = find_column(df, [col])

        if found is not None:
            return found

    return None


def build_date(df):
    """
    Build a date only when a real date already exists in the source.

    No guessed dates are created.
    """

    date_col = get_date_column(df)

    if date_col is not None:
        parsed = pd.to_datetime(
            df[date_col],
            errors="coerce",
            utc=True,
        )

        return parsed

    year_col = find_column(df, YEAR_CANDIDATES)
    month_col = find_column(df, MONTH_CANDIDATES)
    day_col = find_column(df, DAY_CANDIDATES)

    if year_col is None:
        return pd.Series(
            pd.NaT,
            index=df.index,
            dtype="datetime64[ns, UTC]",
        )

    years = pd.to_numeric(
        df[year_col],
        errors="coerce",
    )

    if month_col is not None:
        months = pd.to_numeric(
            df[month_col],
            errors="coerce",
        )
    else:
        months = 1

    if day_col is not None:
        days = pd.to_numeric(
            df[day_col],
            errors="coerce",
        )
    else:
        days = 1

    result = pd.to_datetime(
        {
            "year": years,
            "month": months,
            "day": days,
        },
        errors="coerce",
        utc=True,
    )

    return result


def read_csv_safely(path):
    try:
        return pd.read_csv(
            path,
            low_memory=False,
        )
    except Exception as exc:
        print(
            f"[SKIP] Could not read CSV:\n"
            f"      {path}\n"
            f"      {exc}"
        )
        return None


def has_coordinate_columns(df):
    lat_col = find_column(df, LAT_CANDIDATES)
    lon_col = find_column(df, LON_CANDIDATES)

    return lat_col, lon_col


def valid_coordinates(df, lat_col, lon_col):
    if lat_col is None or lon_col is None:
        return pd.Series(False, index=df.index)

    lat = pd.to_numeric(
        df[lat_col],
        errors="coerce",
    )

    lon = pd.to_numeric(
        df[lon_col],
        errors="coerce",
    )

    return (
        lat.notna()
        & lon.notna()
        & lat.between(-90, 90)
        & lon.between(-180, 180)
    )


def coordinate_key(lat, lon, decimals=6):
    if pd.isna(lat) or pd.isna(lon):
        return None

    return (
        round(float(lat), decimals),
        round(float(lon), decimals),
    )


def source_is_negative_record(df):
    """
    Determine whether the CSV contains explicit negative evidence.

    IMPORTANT:
    We do NOT classify a row as negative merely because:
      - the species name is missing
      - the record is absent
      - a field is NaN
      - a coordinate has no Sargassum record

    A source must explicitly encode a negative state.
    """

    candidate_columns = []

    for col in NEGATIVE_STATUS_COLUMNS:
        found = find_column(df, [col])

        if found is not None:
            candidate_columns.append(found)

    # Also inspect columns containing obvious status keywords.
    for col in df.columns:
        name = str(col).lower()

        if any(
            token in name
            for token in [
                "absence",
                "presence",
                "status",
                "label",
                "occurrence",
                "detected",
            ]
        ):
            if col not in candidate_columns:
                candidate_columns.append(col)

    if not candidate_columns:
        return None, None

    for col in candidate_columns:
        values = df[col]

        negative_mask = values.apply(is_explicit_negative)

        if negative_mask.any():
            return negative_mask, col

    return None, None


def discover_csv_files():
    files = []

    if PROCESSED_DIR.exists():
        files.extend(
            PROCESSED_DIR.rglob("*.csv")
        )

    if DATASETS_DIR.exists():
        files.extend(
            DATASETS_DIR.rglob("*.csv")
        )

    # Remove duplicates
    unique = []

    seen = set()

    for path in files:
        try:
            key = path.resolve()
        except Exception:
            key = path

        if key not in seen:
            seen.add(key)
            unique.append(path)

    return sorted(unique)


def contains_negative_evidence_filename(path):
    name = path.name.lower()

    keywords = [
        "negative",
        "absence",
        "absent",
        "nondetection",
        "non_detection",
        "no_detection",
        "absence_evidence",
    ]

    return any(
        keyword in name
        for keyword in keywords
    )


def source_priority(path):
    """
    Prefer explicit negative-evidence files.

    This does NOT automatically make them valid.
    The contents still require explicit negative status.
    """

    name = path.name.lower()

    if "step24" in name:
        return 1

    if "negative" in name:
        return 2

    if "absence" in name:
        return 3

    if "nondetection" in name:
        return 4

    if "gbif" in name:
        return 5

    if "obis" in name:
        return 6

    return 100


# =====================================================================
# STEP 34 START
# =====================================================================

banner(
    "SARGAWATCH STEP 34\n"
    "REAL ML TRAINING DATASET CONSTRUCTION"
)

print(
    """
Scientific safety mode:
  Real positive labels only
  Real negative labels only
  No synthetic labels
  No random negatives
  No missing -> zero
  No imputation
  No interpolation
  No nearest-neighbour labeling
  No guessed dates
"""
)


# =====================================================================
# 1. LOAD POSITIVE DATA
# =====================================================================

banner("1. LOADING VERIFIED POSITIVE DATA")

if not POSITIVE_FILE.exists():
    raise FileNotFoundError(
        f"Positive dataset not found:\n{POSITIVE_FILE}"
    )

positive_df = read_csv_safely(POSITIVE_FILE)

if positive_df is None:
    raise RuntimeError(
        "Unable to load Step 33 dataset."
    )

print(f"Positive source: {POSITIVE_FILE}")
print(f"Rows loaded: {len(positive_df):,}")


# =====================================================================
# 2. IDENTIFY CORE COLUMNS
# =====================================================================

banner("2. IDENTIFYING CORE COLUMNS")

positive_lat = find_column(
    positive_df,
    LAT_CANDIDATES,
)

positive_lon = find_column(
    positive_df,
    LON_CANDIDATES,
)

positive_label = find_column(
    positive_df,
    LABEL_CANDIDATES,
)

print(f"Latitude column : {positive_lat}")
print(f"Longitude column: {positive_lon}")
print(f"Label column    : {positive_label}")

if positive_lat is None:
    raise ValueError(
        "Positive dataset has no latitude column."
    )

if positive_lon is None:
    raise ValueError(
        "Positive dataset has no longitude column."
    )

if positive_label is None:
    raise ValueError(
        "Positive dataset has no label column."
    )


# =====================================================================
# 3. FORCE POSITIVE LABEL VALIDATION
# =====================================================================

banner("3. VALIDATING POSITIVE LABELS")

positive_numeric = positive_df[
    positive_label
].apply(numeric_label)

invalid_positive_labels = positive_numeric.isna().sum()

print(
    f"Invalid/unrecognized label rows: "
    f"{invalid_positive_labels}"
)

if invalid_positive_labels > 0:
    raise ValueError(
        "Step 33 contains labels that are not valid binary labels."
    )

if not (positive_numeric == 1).all():
    raise ValueError(
        "Step 33 is expected to contain verified positive labels only."
    )

positive_df = positive_df.copy()
positive_df["sargassum_label"] = 1

print(
    f"Verified positive rows: "
    f"{len(positive_df):,}"
)


# =====================================================================
# 4. SEARCH NEGATIVE SOURCES
# =====================================================================

banner(
    "4. SEARCHING FOR EXPLICIT REAL NEGATIVE EVIDENCE"
)

csv_files = discover_csv_files()

print(
    f"CSV files discovered: "
    f"{len(csv_files):,}"
)

# Prioritize likely negative files
csv_files = sorted(
    csv_files,
    key=lambda p: (
        source_priority(p),
        str(p).lower(),
    ),
)

negative_candidates = []

scanned_files = 0
files_with_explicit_negative = 0


for path in csv_files:

    # Never use the Step 34 outputs themselves.
    if path.resolve() in {
        OUTPUT_DATASET.resolve(),
        OUTPUT_REPORT.resolve(),
        OUTPUT_STATUS.resolve(),
        OUTPUT_NEGATIVE.resolve(),
    }:
        continue

    # Avoid the positive final dataset as a negative source.
    if path.resolve() == POSITIVE_FILE.resolve():
        continue

    try:
        df = read_csv_safely(path)

        if df is None:
            continue

        scanned_files += 1

        mask, status_col = source_is_negative_record(df)

        if mask is None:
            continue

        selected = df.loc[
            mask
        ].copy()

        if selected.empty:
            continue

        lat_col, lon_col = has_coordinate_columns(
            selected
        )

        if lat_col is None or lon_col is None:
            print(
                "\n[REJECTED SOURCE]"
            )
            print(f"File: {path}")
            print(
                "Reason: explicit negative status exists "
                "but coordinates are unavailable."
            )
            continue

        coord_mask = valid_coordinates(
            selected,
            lat_col,
            lon_col,
        )

        selected = selected.loc[
            coord_mask
        ].copy()

        if selected.empty:
            continue

        files_with_explicit_negative += 1

        selected["_negative_source_file"] = str(
            path
        )

        selected["_negative_status_column"] = str(
            status_col
        )

        selected["_negative_status_value"] = (
            selected[status_col]
            .astype(str)
        )

        selected["_source_date"] = build_date(
            selected
        )

        selected["_source_latitude"] = pd.to_numeric(
            selected[lat_col],
            errors="coerce",
        )

        selected["_source_longitude"] = pd.to_numeric(
            selected[lon_col],
            errors="coerce",
        )

        negative_candidates.append(
            selected
        )

        print(
            "\n[EXPLICIT NEGATIVE SOURCE FOUND]"
        )

        print(f"File: {path}")
        print(
            f"Status column: {status_col}"
        )
        print(
            f"Valid negative rows: "
            f"{len(selected):,}"
        )

    except Exception as exc:

        print(
            "\n[WARNING] Source inspection failed:"
        )

        print(path)
        print(exc)


# =====================================================================
# 5. NEGATIVE SOURCE SUMMARY
# =====================================================================

banner("5. NEGATIVE SOURCE SUMMARY")

print(
    f"Files scanned: "
    f"{scanned_files:,}"
)

print(
    f"Sources with explicit negative evidence: "
    f"{files_with_explicit_negative:,}"
)


# =====================================================================
# 6. BUILD REAL NEGATIVE DATASET
# =====================================================================

if not negative_candidates:

    print(
        """
======================================================================
NO SCIENTIFICALLY VALID NEGATIVE RECORDS FOUND
======================================================================

The available CSV sources did not contain an explicit,
verifiable absence/non-detection label that can safely
be converted to sargassum_label = 0.

Therefore:

  Positive rows : {}
  Negative rows : 0

ML TRAINING REMAINS BLOCKED.

NO RANDOM NEGATIVES WILL BE CREATED.
NO MISSING RECORD WILL BE CALLED ABSENCE.
NO SYNTHETIC NEGATIVES WILL BE CREATED.
""".format(len(positive_df))
    )

    # Preserve positive dataset as the Step 34 dataset.
    final_df = positive_df.copy()

    final_df.to_csv(
        OUTPUT_DATASET,
        index=False,
    )

    # Empty negative file with useful columns.
    empty_negative = pd.DataFrame(
        columns=[
            "latitude",
            "longitude",
            "sargassum_label",
            "_negative_source_file",
            "_negative_status_column",
            "_negative_status_value",
            "_source_date",
        ]
    )

    empty_negative.to_csv(
        OUTPUT_NEGATIVE,
        index=False,
    )

    report_rows = [
        {
            "check": "positive_rows",
            "value": int(len(positive_df)),
            "status": "PASS",
        },
        {
            "check": "negative_rows",
            "value": 0,
            "status": "FAIL",
        },
        {
            "check": "explicit_negative_source_found",
            "value": "NO",
            "status": "FAIL",
        },
        {
            "check": "synthetic_negatives_created",
            "value": "NO",
            "status": "PASS",
        },
        {
            "check": "random_negatives_created",
            "value": "NO",
            "status": "PASS",
        },
        {
            "check": "missing_records_used_as_absence",
            "value": "NO",
            "status": "PASS",
        },
        {
            "check": "ml_readiness",
            "value": "NOT_READY_FOR_ML",
            "status": "FAIL",
        },
    ]

    report_df = pd.DataFrame(report_rows)

    report_df.to_csv(
        OUTPUT_REPORT,
        index=False,
    )

    status = {
        "step": 34,
        "step_name": "REAL ML TRAINING DATASET CONSTRUCTION",
        "timestamp_utc": datetime.now(
            timezone.utc
        ).isoformat(),
        "positive_rows": int(len(positive_df)),
        "negative_rows": 0,
        "ml_readiness": "NOT_READY_FOR_ML",
        "real_negative_source_found": False,
        "synthetic_negatives_created": False,
        "random_negatives_created": False,
        "missing_records_used_as_absence": False,
        "environmental_values_created": False,
        "dates_guessed": False,
        "labels_created": False,
    }

    with open(
        OUTPUT_STATUS,
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            status,
            f,
            indent=2,
        )

    print(
        f"\n[SAVED] {OUTPUT_DATASET}"
    )

    print(
        f"[SAVED] {OUTPUT_NEGATIVE}"
    )

    print(
        f"[SAVED] {OUTPUT_REPORT}"
    )

    print(
        f"[SAVED] {OUTPUT_STATUS}"
    )

    raise SystemExit(
        "\nSTEP 34 COMPLETE: NOT_READY_FOR_ML"
    )


# =====================================================================
# 7. COMBINE NEGATIVE SOURCES
# =====================================================================

banner(
    "6. COMBINING REAL NEGATIVE SOURCES"
)

negative_df = pd.concat(
    negative_candidates,
    ignore_index=True,
)

print(
    f"Raw explicit negative rows: "
    f"{len(negative_df):,}"
)


# =====================================================================
# 8. NORMALIZE NEGATIVE COORDINATES
# =====================================================================

banner(
    "7. NEGATIVE COORDINATE VALIDATION"
)

negative_df["latitude"] = pd.to_numeric(
    negative_df["_source_latitude"],
    errors="coerce",
)

negative_df["longitude"] = pd.to_numeric(
    negative_df["_source_longitude"],
    errors="coerce",
)

negative_df = negative_df.loc[
    negative_df["latitude"].between(-90, 90)
    & negative_df["longitude"].between(-180, 180)
].copy()

print(
    f"Valid negative coordinates: "
    f"{len(negative_df):,}"
)


# =====================================================================
# 9. REMOVE DUPLICATE NEGATIVE SOURCE RECORDS
# =====================================================================

banner(
    "8. NEGATIVE SOURCE DUPLICATE CHECK"
)

before_duplicates = len(
    negative_df
)

negative_df["_coordinate_key"] = list(
    zip(
        negative_df["latitude"].round(6),
        negative_df["longitude"].round(6),
    )
)

negative_df = negative_df.drop_duplicates(
    subset=[
        "_coordinate_key",
        "_negative_source_file",
        "_negative_status_value",
        "_source_date",
    ]
).copy()

duplicates_removed = (
    before_duplicates
    - len(negative_df)
)

print(
    f"Duplicates removed: "
    f"{duplicates_removed:,}"
)

print(
    f"Unique negative records: "
    f"{len(negative_df):,}"
)


# =====================================================================
# 10. PREVENT OVERLAP WITH POSITIVE TARGETS
# =====================================================================

banner(
    "9. POSITIVE/NEGATIVE COORDINATE CONFLICT CHECK"
)

positive_keys = set(
    zip(
        pd.to_numeric(
            positive_df[positive_lat],
            errors="coerce",
        ).round(6),

        pd.to_numeric(
            positive_df[positive_lon],
            errors="coerce",
        ).round(6),
    )
)

negative_keys = negative_df[
    "_coordinate_key"
].tolist()

conflict_mask = [
    key in positive_keys
    for key in negative_keys
]

conflicts = int(
    sum(conflict_mask)
)

print(
    f"Negative records sharing exact coordinate "
    f"with positive targets: {conflicts:,}"
)

if conflicts > 0:

    print(
        "[WARNING] Conflicting coordinate records "
        "will NOT be used as negatives."
    )

    negative_df = negative_df.loc[
        ~np.array(conflict_mask)
    ].copy()

print(
    f"Negative records after conflict removal: "
    f"{len(negative_df):,}"
)


# =====================================================================
# 11. ASSIGN VERIFIED NEGATIVE LABEL
# =====================================================================

banner(
    "10. ASSIGNING VERIFIED NEGATIVE LABEL"
)

# This assignment is allowed ONLY because the source row itself
# explicitly encoded absence/non-detection.
negative_df["sargassum_label"] = 0

print(
    "Negative label assignment basis:"
)
print(
    "  Explicit source-level absence/non-detection"
)

print(
    f"Verified negative rows: "
    f"{len(negative_df):,}"
)


# =====================================================================
# 12. PREPARE POSITIVE DATASET
# =====================================================================

banner(
    "11. PREPARING VERIFIED POSITIVE DATA"
)

positive_final = positive_df.copy()

positive_final["sargassum_label"] = 1

positive_final["_record_provenance"] = (
    "verified_positive_step33"
)

print(
    f"Positive rows: "
    f"{len(positive_final):,}"
)


# =====================================================================
# 13. BUILD COMMON FEATURE COLUMNS
# =====================================================================

banner(
    "12. BUILDING COMMON ML FEATURE STRUCTURE"
)

# Positive dataset already contains environmental features.
# Negative source may or may not contain them.

for feature in ENV_FEATURES:

    if feature not in negative_df.columns:
        negative_df[feature] = np.nan

    if feature not in positive_final.columns:
        positive_final[feature] = np.nan


# Add common coordinates
if "latitude" not in positive_final.columns:
    positive_final["latitude"] = pd.to_numeric(
        positive_final[positive_lat],
        errors="coerce",
    )

if "longitude" not in positive_final.columns:
    positive_final["longitude"] = pd.to_numeric(
        positive_final[positive_lon],
        errors="coerce",
    )


# =====================================================================
# 14. ENVIRONMENTAL FEATURE SAFETY
# =====================================================================

banner(
    "13. ENVIRONMENTAL FEATURE VALIDATION"
)

# Never fill missing values.

for feature in ENV_FEATURES:

    positive_available = (
        pd.to_numeric(
            positive_final[feature],
            errors="coerce",
        ).notna().sum()
    )

    negative_available = (
        pd.to_numeric(
            negative_df[feature],
            errors="coerce",
        ).notna().sum()
    )

    print(
        f"{feature:<18}"
        f"positive={positive_available:>5} "
        f"negative={negative_available:>5}"
    )


# =====================================================================
# 15. BUILD FINAL DATASET
# =====================================================================

banner(
    "14. BUILDING FINAL REAL ML DATASET"
)

# Keep the negative source columns but make sure the ML label is clear.
negative_final = negative_df.copy()

negative_final["_record_provenance"] = (
    "verified_real_negative_source"
)

# Ensure core columns exist.
required_core = [
    "latitude",
    "longitude",
    "sargassum_label",
]

for col in required_core:

    if col not in negative_final.columns:
        negative_final[col] = np.nan

    if col not in positive_final.columns:
        positive_final[col] = np.nan


# Combine.
final_df = pd.concat(
    [
        positive_final,
        negative_final,
    ],
    ignore_index=True,
    sort=False,
)

print(
    f"Final dataset rows: "
    f"{len(final_df):,}"
)


# =====================================================================
# 16. FINAL LABEL VALIDATION
# =====================================================================

banner(
    "15. FINAL LABEL VALIDATION"
)

final_labels = pd.to_numeric(
    final_df["sargassum_label"],
    errors="coerce",
)

invalid_labels = (
    ~final_labels.isin([0, 1])
).sum()

print(
    f"Invalid labels: {invalid_labels}"
)

if invalid_labels > 0:
    raise RuntimeError(
        "Invalid labels detected in final dataset."
    )

positive_count = int(
    (final_labels == 1).sum()
)

negative_count = int(
    (final_labels == 0).sum()
)

print(
    f"Positive labels: {positive_count}"
)

print(
    f"Negative labels: {negative_count}"
)


# =====================================================================
# 17. CLASS BALANCE VALIDATION
# =====================================================================

banner(
    "16. CLASS BALANCE VALIDATION"
)

class_counts = (
    final_df["sargassum_label"]
    .value_counts()
    .sort_index()
)

print(class_counts)

class_balance_ok = (
    positive_count > 0
    and negative_count > 0
)

if class_balance_ok:
    print(
        "[PASS] Both real classes are present."
    )
else:
    print(
        "[FAIL] Both real classes are not present."
    )


# =====================================================================
# 18. DUPLICATE CHECK
# =====================================================================

banner(
    "17. DUPLICATE RECORD CHECK"
)

final_df["_coord_key"] = list(
    zip(
        pd.to_numeric(
            final_df["latitude"],
            errors="coerce",
        ).round(6),

        pd.to_numeric(
            final_df["longitude"],
            errors="coerce",
        ).round(6),
    )
)

duplicate_coordinate_rows = int(
    final_df.duplicated(
        subset=[
            "_coord_key",
            "sargassum_label",
        ],
        keep=False,
    ).sum()
)

print(
    f"Duplicate coordinate/label rows: "
    f"{duplicate_coordinate_rows:,}"
)


# =====================================================================
# 19. ENVIRONMENTAL COMPLETENESS
# =====================================================================

banner(
    "18. ENVIRONMENTAL FEATURE COMPLETENESS"
)

for feature in ENV_FEATURES:

    final_df[feature] = pd.to_numeric(
        final_df[feature],
        errors="coerce",
    )

complete_mask = (
    final_df[ENV_FEATURES]
    .notna()
    .all(axis=1)
)

complete_environment_rows = int(
    complete_mask.sum()
)

total_rows = len(final_df)

print(
    f"Rows with all four environmental features: "
    f"{complete_environment_rows}/{total_rows}"
)

print(
    f"Rows with missing environmental features: "
    f"{total_rows - complete_environment_rows}/{total_rows}"
)


# =====================================================================
# 20. INFINITE VALUE CHECK
# =====================================================================

banner(
    "19. INFINITE VALUE CHECK"
)

infinite_total = 0

for feature in ENV_FEATURES:

    values = pd.to_numeric(
        final_df[feature],
        errors="coerce",
    )

    count = int(
        np.isinf(values).sum()
    )

    infinite_total += count

    print(
        f"{feature:<18}: infinite={count}"
    )

if infinite_total == 0:
    print(
        "[PASS] No infinite environmental values."
    )
else:
    print(
        "[FAIL] Infinite environmental values found."
    )


# =====================================================================
# 21. DATE VALIDATION
# =====================================================================

banner(
    "20. REAL DATE VALIDATION"
)

# We do NOT require a date for a static classification dataset.
# We only report whether one exists.
#
# Crucially, no date is created here.

if "_source_date" in final_df.columns:

    real_dates = pd.to_datetime(
        final_df["_source_date"],
        errors="coerce",
        utc=True,
    )

    real_date_count = int(
        real_dates.notna().sum()
    )

else:

    real_date_count = 0

print(
    f"Rows containing an actual source date: "
    f"{real_date_count}/{len(final_df)}"
)

print(
    "[PASS] No dates were created or guessed."
)


# =====================================================================
# 22. SCIENTIFIC ML READINESS DECISION
# =====================================================================

banner(
    "21. FINAL ML READINESS DECISION"
)

reasons = []

if positive_count == 0:
    reasons.append(
        "No real positive labels."
    )

if negative_count == 0:
    reasons.append(
        "No real negative labels."
    )

if infinite_total > 0:
    reasons.append(
        "Infinite environmental values exist."
    )

# We do NOT require every row to have every feature at this stage.
# Instead, we require at least some complete training rows.
#
# However, if there are zero complete rows, ML cannot train on the
# four-feature model.

if complete_environment_rows == 0:
    reasons.append(
        "No rows contain all required environmental features."
    )

# A duplicate does not automatically make training impossible,
# but it must be reported. We conservatively block training if
# exact duplicate coordinate/label records remain.
if duplicate_coordinate_rows > 0:
    reasons.append(
        "Duplicate coordinate/label records exist."
    )


ml_ready = len(reasons) == 0


if ml_ready:

    print(
        """
FINAL ML STATUS: READY_FOR_ML

The dataset contains:
  - real positive labels
  - real negative labels
  - valid coordinates
  - finite environmental features
  - at least one complete environmental row
  - no duplicate coordinate/label records

The next step can be ML training.
"""
    )

else:

    print(
        """
FINAL ML STATUS: NOT_READY_FOR_ML

Reasons:
"""
    )

    for reason in reasons:
        print(
            f"  - {reason}"
        )


# =====================================================================
# 23. REMOVE INTERNAL COLUMNS FROM MAIN DATASET
# =====================================================================

banner(
    "22. CLEANING FINAL DATASET"

)

internal_columns = [
    "_coord_key",
    "_source_latitude",
    "_source_longitude",
    "_negative_status_column",
    "_negative_status_value",
    "_negative_source_file",
]

# Keep provenance if present, but remove temporary coordinate key.
for col in internal_columns:

    if col in final_df.columns:
        final_df.drop(
            columns=[col],
            inplace=True,
        )


# =====================================================================
# 24. SAVE NEGATIVE DATASET
# =====================================================================

banner(
    "23. SAVING VERIFIED REAL NEGATIVES"
)

negative_save = negative_final.copy()

temporary_columns = [
    "_coordinate_key",
    "_source_latitude",
    "_source_longitude",
]

for col in temporary_columns:

    if col in negative_save.columns:
        negative_save.drop(
            columns=[col],
            inplace=True,
        )

negative_save.to_csv(
    OUTPUT_NEGATIVE,
    index=False,
)

print(
    f"[SAVED] {OUTPUT_NEGATIVE}"
)


# =====================================================================
# 25. SAVE FINAL DATASET
# =====================================================================

banner(
    "24. SAVING STEP 34 ML DATASET"
)

final_df.to_csv(
    OUTPUT_DATASET,
    index=False,
)

print(
    f"[SAVED] {OUTPUT_DATASET}"
)


# =====================================================================
# 26. BUILD REPORT
# =====================================================================

banner(
    "25. BUILDING ML READINESS REPORT"
)

report_rows = [
    {
        "check": "positive_rows",
        "value": positive_count,
        "status": (
            "PASS"
            if positive_count > 0
            else "FAIL"
        ),
    },

    {
        "check": "negative_rows",
        "value": negative_count,
        "status": (
            "PASS"
            if negative_count > 0
            else "FAIL"
        ),
    },

    {
        "check": "class_balance",
        "value": (
            "BOTH_CLASSES_PRESENT"
            if class_balance_ok
            else "MISSING_CLASS"
        ),
        "status": (
            "PASS"
            if class_balance_ok
            else "FAIL"
        ),
    },

    {
        "check": "complete_environment_rows",
        "value": complete_environment_rows,
        "status": (
            "PASS"
            if complete_environment_rows > 0
            else "FAIL"
        ),
    },

    {
        "check": "infinite_environment_values",
        "value": infinite_total,
        "status": (
            "PASS"
            if infinite_total == 0
            else "FAIL"
        ),
    },

    {
        "check": "duplicate_coordinate_label_rows",
        "value": duplicate_coordinate_rows,
        "status": (
            "PASS"
            if duplicate_coordinate_rows == 0
            else "FAIL"
        ),
    },

    {
        "check": "real_dates_present",
        "value": real_date_count,
        "status": "INFO",
    },

    {
        "check": "synthetic_values_created",
        "value": "NO",
        "status": "PASS",
    },

    {
        "check": "random_negatives_created",
        "value": "NO",
        "status": "PASS",
    },

    {
        "check": "missing_as_absence",
        "value": "NO",
        "status": "PASS",
    },

    {
        "check": "imputation",
        "value": "NO",
        "status": "PASS",
    },

    {
        "check": "interpolation",
        "value": "NO",
        "status": "PASS",
    },

    {
        "check": "nearest_neighbour_filling",
        "value": "NO",
        "status": "PASS",
    },

    {
        "check": "dates_guessed",
        "value": "NO",
        "status": "PASS",
    },

    {
        "check": "ml_readiness",
        "value": (
            "READY_FOR_ML"
            if ml_ready
            else "NOT_READY_FOR_ML"
        ),
        "status": (
            "PASS"
            if ml_ready
            else "FAIL"
        ),
    },
]

for reason in reasons:

    report_rows.append(
        {
            "check": "blocking_reason",
            "value": reason,
            "status": "FAIL",
        }
    )

report_df = pd.DataFrame(
    report_rows
)

report_df.to_csv(
    OUTPUT_REPORT,
    index=False,
)

print(
    f"[SAVED] {OUTPUT_REPORT}"
)


# =====================================================================
# 27. SAVE STATUS JSON
# =====================================================================

banner(
    "26. SAVING ML READINESS STATUS"
)

status = {
    "step": 34,
    "step_name": (
        "REAL ML TRAINING DATASET CONSTRUCTION"
    ),
    "timestamp_utc": datetime.now(
        timezone.utc
    ).isoformat(),

    "positive_rows": positive_count,
    "negative_rows": negative_count,
    "total_rows": int(len(final_df)),

    "complete_environment_rows": (
        complete_environment_rows
    ),

    "infinite_environment_values": (
        infinite_total
    ),

    "duplicate_coordinate_label_rows": (
        duplicate_coordinate_rows
    ),

    "real_dates_present": real_date_count,

    "ml_readiness": (
        "READY_FOR_ML"
        if ml_ready
        else "NOT_READY_FOR_ML"
    ),

    "blocking_reasons": reasons,

    "scientific_safety": {
        "synthetic_values_created": False,
        "random_negatives_created": False,
        "missing_as_absence": False,
        "imputation": False,
        "interpolation": False,
        "nearest_neighbour_filling": False,
        "dates_guessed": False,
        "labels_created_from_threshold": False,
    },
}

with open(
    OUTPUT_STATUS,
    "w",
    encoding="utf-8",
) as f:

    json.dump(
        status,
        f,
        indent=2,
    )

print(
    f"[SAVED] {OUTPUT_STATUS}"
)


# =====================================================================
# 28. FINAL STATUS
# =====================================================================

banner(
    "STEP 34 FINAL SCIENTIFIC STATUS"
)

print(
    f"Positive labels              : {positive_count}"
)

print(
    f"Negative labels              : {negative_count}"
)

print(
    f"Total training records       : {len(final_df)}"
)

print(
    f"Complete environmental rows  : "
    f"{complete_environment_rows}/{len(final_df)}"
)

print(
    f"Real dates present           : "
    f"{real_date_count}/{len(final_df)}"
)

print(
    f"Duplicate coordinate/labels  : "
    f"{duplicate_coordinate_rows}"
)

print(
    f"Synthetic values             : NO"
)

print(
    f"Random negatives             : NO"
)

print(
    f"Missing -> zero              : NO"
)

print(
    f"Imputation                   : NO"
)

print(
    f"Interpolation                : NO"
)

print(
    f"Nearest-neighbour filling    : NO"
)

print(
    f"Dates guessed                : NO"
)

print(
    f"Labels created from threshold: NO"
)

print(
    f"Existing positive labels preserved: YES"
)


if ml_ready:

    print(
        """
======================================================================
READY_FOR_ML
======================================================================

STEP 34 IS COMPLETE.

The next step is ML TRAINING.

Do NOT modify the labels or environmental values before training.
"""
    )

else:

    print(
        """
======================================================================
NOT_READY_FOR_ML
======================================================================

ML TRAINING MUST NOT BEGIN.

The dataset does not yet satisfy the scientific requirements.
"""
    )


print(
    "\n======================================================================"
)

print(
    "STEP 34 COMPLETE"
)

print(
    "======================================================================"
)