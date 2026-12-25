"""
======================================================================
SARGAWATCH STEP 50
FINAL ML READINESS GATE
======================================================================

PURPOSE
-------
Determine whether the scientifically verified Sargassum records can
be used for ML training WITHOUT creating, modifying, or fabricating
labels or environmental values.

STEP 50 IS AN AUDIT / GATE ONLY.

SCIENTIFIC SAFETY RULES
-----------------------
1. Existing verified labels are NEVER modified.
2. No labels are created.
3. No negative labels are created.
4. No positive labels are created.
5. No environmental values are created.
6. No synthetic values.
7. No random values.
8. No mean/median imputation.
9. No missing-to-zero conversion.
10. No interpolation.
11. No extrapolation.
12. No spatial averaging.
13. No distance expansion.
14. No environmental value is inferred from availability alone.
15. A source observation does NOT prove Sargassum absence.
16. Missing environmental data does NOT mean absence.
17. No internet access.
18. No ML training.
19. No prediction.
20. Original input files are read-only.

IMPORTANT
---------
Step 50 does NOT decide that a record is positive or negative.

It only checks whether EXISTING VERIFIED records have enough
scientifically supported information to be considered ML-ready.

OUTPUT
------
step50_final_ml_readiness_audit.csv
step50_final_ml_ready_dataset.csv
step50_ml_blocked_records.csv
step50_ml_readiness_summary.csv
======================================================================
"""

from pathlib import Path
from datetime import datetime
import hashlib
import pandas as pd
import numpy as np


# ======================================================================
# CONFIGURATION
# ======================================================================

BASE_DIR = Path(__file__).resolve().parent
PROCESSED_DIR = BASE_DIR / "processed_data"

OUTPUT_AUDIT = (
    PROCESSED_DIR / "step50_final_ml_readiness_audit.csv"
)

OUTPUT_READY = (
    PROCESSED_DIR / "step50_final_ml_ready_dataset.csv"
)

OUTPUT_BLOCKED = (
    PROCESSED_DIR / "step50_ml_blocked_records.csv"
)

OUTPUT_SUMMARY = (
    PROCESSED_DIR / "step50_ml_readiness_summary.csv"
)


# ======================================================================
# POSSIBLE INPUT FILES
# ======================================================================

POSITIVE_CANDIDATES = [
    PROCESSED_DIR / "step45_complete_positive_records.csv",
    PROCESSED_DIR / "step45_final_ml_candidate_dataset.csv",
    PROCESSED_DIR / "step41_final_environmental_dataset.csv",
    PROCESSED_DIR / "step33_final_ml_dataset.csv",
]

NEGATIVE_CANDIDATES = [
    PROCESSED_DIR / "step42_3_gbif_absence_verified_report.csv",
    PROCESSED_DIR / "step42_3_verified_gbif_negative_labels.csv",
    PROCESSED_DIR / "step42_verified_negative_labels.csv",
    PROCESSED_DIR / "step45_complete_verified_negative_records.csv",
]


# ======================================================================
# REQUIRED ENVIRONMENTAL FEATURES
# ======================================================================

REQUIRED_FEATURES = [
    "chlorophyll",
    "sst",
    "current_speed",
    "Kd_490",
]


LATITUDE_ALIASES = [
    "latitude",
    "lat",
    "Latitude",
    "LATITUDE",
    "y",
]

LONGITUDE_ALIASES = [
    "longitude",
    "lon",
    "Longitude",
    "LONGITUDE",
    "x",
]

DATE_ALIASES = [
    "date",
    "Date",
    "DATE",
    "observation_date",
    "target_date",
    "sample_date",
    "datetime",
    "time",
]

LABEL_ALIASES = [
    "label",
    "class",
    "target",
    "sargassum_label",
    "presence",
    "presence_label",
    "y",
]


# ======================================================================
# SAFETY
# ======================================================================

print()
print("=" * 70)
print("SARGAWATCH STEP 50")
print("FINAL ML READINESS GATE")
print("=" * 70)

print()
print("SCIENTIFIC SAFETY MODE")
print()
print("  Read-only audit")
print("  Existing labels preserved")
print("  No labels created")
print("  No positive labels created")
print("  No negative labels created")
print("  No synthetic values")
print("  No imputation")
print("  No interpolation")
print("  No extrapolation")
print("  No spatial averaging")
print("  No distance expansion")
print("  No internet access")
print("  No ML training")
print("  No prediction")
print()


# ======================================================================
# UTILITY FUNCTIONS
# ======================================================================

def normalize_name(value):
    """Normalize a column name for matching."""
    return (
        str(value)
        .strip()
        .lower()
        .replace(" ", "_")
        .replace("-", "_")
    )


def find_column(df, aliases):
    """
    Find a column using case-insensitive normalized matching.
    """
    normalized = {
        normalize_name(col): col
        for col in df.columns
    }

    for alias in aliases:
        key = normalize_name(alias)

        if key in normalized:
            return normalized[key]

    return None


def find_feature_column(df, feature):
    """
    Find environmental feature column using conservative aliases.
    """

    candidates = {
        "chlorophyll": [
            "chlorophyll",
            "chlorophyll_a",
            "chlor_a",
            "chl",
            "chla",
            "CHL",
        ],
        "sst": [
            "sst",
            "sea_surface_temperature",
            "temperature",
            "sst_c",
        ],
        "current_speed": [
            "current_speed",
            "current_velocity",
            "current_magnitude",
            "ocean_current_speed",
        ],
        "Kd_490": [
            "Kd_490",
            "kd_490",
            "kd490",
            "turbidity",
            "diffuse_attenuation",
        ],
    }

    aliases = candidates.get(feature, [feature])

    return find_column(df, aliases)


def safe_read_csv(path):
    """
    Read CSV safely.

    Empty CSV is NOT a scientific source error.
    """
    try:
        if not path.exists():
            return None, "NOT_FOUND"

        if path.stat().st_size == 0:
            return pd.DataFrame(), "EMPTY"

        df = pd.read_csv(path)

        if df.empty:
            return df, "EMPTY"

        return df, "AUDITED"

    except pd.errors.EmptyDataError:
        return pd.DataFrame(), "EMPTY"

    except Exception as exc:
        return None, f"READ_ERROR: {type(exc).__name__}: {exc}"


def choose_existing_file(candidates):
    """
    Choose the first existing non-empty candidate.

    Empty files are skipped rather than treated as failures.
    """

    for path in candidates:

        if not path.exists():
            continue

        try:
            if path.stat().st_size == 0:
                continue

            df = pd.read_csv(path)

            if df.empty:
                continue

            return path, df

        except (
            pd.errors.EmptyDataError,
            pd.errors.ParserError,
        ):
            continue

        except Exception:
            continue

    return None, None


def sha256_file(path):
    """
    Create a checksum for provenance tracking.
    """
    try:
        h = hashlib.sha256()

        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b""):
                h.update(chunk)

        return h.hexdigest()

    except Exception:
        return ""


def numeric_series(df, column):
    """
    Convert a feature to numeric ONLY for validation.

    This does NOT fill or alter the original dataset.
    """
    if column is None:
        return None

    return pd.to_numeric(df[column], errors="coerce")


def has_forbidden_processing_columns(df):
    """
    Detect provenance columns suggesting synthetic/imputed/
    interpolated/extrapolated/spatially averaged processing.

    Detection only.
    """

    forbidden_terms = [
        "imputed",
        "interpolated",
        "extrapolated",
        "synthetic",
        "spatial_average",
        "spatial_mean",
        "distance_expanded",
        "expanded_distance",
        "estimated",
        "filled",
        "fill_value",
    ]

    matches = []

    for col in df.columns:

        normalized = normalize_name(col)

        for term in forbidden_terms:

            if term in normalized:
                matches.append(col)
                break

    return matches


def value_is_reasonable_coordinate(value, minimum, maximum):
    try:
        value = float(value)
        return minimum <= value <= maximum
    except Exception:
        return False


# ======================================================================
# FIND VERIFIED POSITIVE DATA
# ======================================================================

print("=" * 70)
print("1. LOCATING VERIFIED POSITIVE DATA")
print("-" * 70)

positive_path, positive_df = choose_existing_file(
    POSITIVE_CANDIDATES
)

if positive_path is None:

    print("WARNING: No usable positive-record input found.")

    positive_df = pd.DataFrame()

else:

    print(f"Positive input:")
    print(f"  {positive_path}")
    print(f"  Rows: {len(positive_df):,}")

    print(
        f"  SHA256: {sha256_file(positive_path)}"
    )


# ======================================================================
# FIND VERIFIED NEGATIVE DATA
# ======================================================================

print()
print("=" * 70)
print("2. LOCATING VERIFIED NEGATIVE DATA")
print("-" * 70)

negative_path, negative_df = choose_existing_file(
    NEGATIVE_CANDIDATES
)

if negative_path is None:

    print("WARNING: No usable negative-record input found.")

    negative_df = pd.DataFrame()

else:

    print("Negative input:")
    print(f"  {negative_path}")
    print(f"  Rows: {len(negative_df):,}")

    print(
        f"  SHA256: {sha256_file(negative_path)}"
    )


# ======================================================================
# LABEL EXTRACTION
# ======================================================================

def determine_label(df, forced_label=None):

    if forced_label is not None:
        return pd.Series(
            [forced_label] * len(df),
            index=df.index,
            dtype="Int64"
        )

    label_col = find_column(df, LABEL_ALIASES)

    if label_col is None:
        return pd.Series(
            [pd.NA] * len(df),
            index=df.index,
            dtype="Int64"
        )

    numeric = pd.to_numeric(
        df[label_col],
        errors="coerce"
    )

    result = pd.Series(
        [pd.NA] * len(df),
        index=df.index,
        dtype="Int64"
    )

    result.loc[numeric == 0] = 0
    result.loc[numeric == 1] = 1

    return result


# ======================================================================
# PREPARE COMBINED AUDIT DATASET
# ======================================================================

print()
print("=" * 70)
print("3. BUILDING READ-ONLY AUDIT VIEW")
print("-" * 70)

frames = []

if not positive_df.empty:

    p = positive_df.copy()

    # Label is assigned ONLY because the source itself is explicitly
    # identified as verified positive.
    p["_step50_source_class"] = 1

    frames.append(p)


if not negative_df.empty:

    n = negative_df.copy()

    # Label is assigned ONLY because the source itself is explicitly
    # identified as verified negative.
    n["_step50_source_class"] = 0

    frames.append(n)


if frames:

    combined = pd.concat(
        frames,
        ignore_index=True,
        sort=False
    )

else:

    combined = pd.DataFrame()


print(f"Combined audit records: {len(combined):,}")


# ======================================================================
# AUDIT RECORDS
# ======================================================================

audit_rows = []
ready_indices = []
blocked_indices = []


for index, row in combined.iterrows():

    print(
        f"\rAuditing record {index + 1}/{len(combined)}",
        end=""
    )

    source_class = row.get(
        "_step50_source_class",
        pd.NA
    )

    # --------------------------------------------------------------
    # Coordinates
    # --------------------------------------------------------------

    lat_col = find_column(
        combined,
        LATITUDE_ALIASES
    )

    lon_col = find_column(
        combined,
        LONGITUDE_ALIASES
    )

    date_col = find_column(
        combined,
        DATE_ALIASES
    )

    latitude = (
        row[lat_col]
        if lat_col is not None
        else np.nan
    )

    longitude = (
        row[lon_col]
        if lon_col is not None
        else np.nan
    )

    observation_date = (
        row[date_col]
        if date_col is not None
        else ""
    )

    coordinate_valid = (
        value_is_reasonable_coordinate(
            latitude,
            -90,
            90
        )
        and
        value_is_reasonable_coordinate(
            longitude,
            -180,
            180
        )
    )

    # --------------------------------------------------------------
    # Date
    # --------------------------------------------------------------

    date_valid = False

    if date_col is not None:

        try:

            parsed_date = pd.to_datetime(
                observation_date,
                errors="coerce"
            )

            date_valid = pd.notna(parsed_date)

        except Exception:

            date_valid = False

    # --------------------------------------------------------------
    # Environmental features
    # --------------------------------------------------------------

    feature_columns = {}

    feature_available = {}

    feature_finite = {}

    for feature in REQUIRED_FEATURES:

        column = find_feature_column(
            combined,
            feature
        )

        feature_columns[feature] = column

        if column is None:

            feature_available[feature] = False
            feature_finite[feature] = False

        else:

            value = pd.to_numeric(
                pd.Series([row[column]]),
                errors="coerce"
            ).iloc[0]

            feature_available[feature] = (
                pd.notna(value)
            )

            feature_finite[feature] = (
                pd.notna(value)
                and
                np.isfinite(value)
            )

    all_environmental_features = all(
        feature_finite.values()
    )

    # --------------------------------------------------------------
    # Forbidden processing
    # --------------------------------------------------------------

    forbidden_columns = (
        has_forbidden_processing_columns(
            combined
        )
    )

    forbidden_processing_detected = (
        len(forbidden_columns) > 0
    )

    # --------------------------------------------------------------
    # Source verification
    # --------------------------------------------------------------

    verified_source = (
        source_class in [0, 1]
    )

    # --------------------------------------------------------------
    # Duplicate detection
    # --------------------------------------------------------------

    duplicate_record = False

    if coordinate_valid and date_valid:

        try:

            same_coordinate = (
                pd.to_numeric(
                    combined[lat_col],
                    errors="coerce"
                )
                ==
                float(latitude)
            )

            same_longitude = (
                pd.to_numeric(
                    combined[lon_col],
                    errors="coerce"
                )
                ==
                float(longitude)
            )

            parsed_dates = pd.to_datetime(
                combined[date_col],
                errors="coerce"
            )

            target_parsed_date = pd.to_datetime(
                observation_date,
                errors="coerce"
            )

            same_date = (
                parsed_dates.dt.normalize()
                ==
                target_parsed_date.normalize()
            )

            duplicate_count = int(
                (
                    same_coordinate
                    & same_longitude
                    & same_date
                ).sum()
            )

            duplicate_record = duplicate_count > 1

        except Exception:

            duplicate_record = False

    # --------------------------------------------------------------
    # Final readiness
    # --------------------------------------------------------------

    blocking_reasons = []

    if not verified_source:
        blocking_reasons.append(
            "UNVERIFIED_LABEL_SOURCE"
        )

    if not coordinate_valid:
        blocking_reasons.append(
            "INVALID_OR_MISSING_COORDINATES"
        )

    if not date_valid:
        blocking_reasons.append(
            "INVALID_OR_MISSING_DATE"
        )

    for feature in REQUIRED_FEATURES:

        if not feature_finite[feature]:

            blocking_reasons.append(
                f"MISSING_OR_INVALID_{feature}"
            )

    if forbidden_processing_detected:

        blocking_reasons.append(
            "FORBIDDEN_PROCESSING_COLUMN_DETECTED"
        )

    if duplicate_record:

        blocking_reasons.append(
            "POSSIBLE_DUPLICATE_RECORD"
        )

    record_ready = (
        len(blocking_reasons) == 0
    )

    if record_ready:
        ready_indices.append(index)
    else:
        blocked_indices.append(index)

    # --------------------------------------------------------------
    # Audit row
    # --------------------------------------------------------------

    audit_rows.append(
        {
            "step": 50,
            "record_index": index,
            "source_class": source_class,
            "verified_source": verified_source,

            "latitude": latitude,
            "longitude": longitude,
            "observation_date": observation_date,

            "coordinate_valid": coordinate_valid,
            "date_valid": date_valid,

            "chlorophyll_available":
                feature_finite["chlorophyll"],

            "sst_available":
                feature_finite["sst"],

            "current_speed_available":
                feature_finite["current_speed"],

            "Kd_490_available":
                feature_finite["Kd_490"],

            "all_environmental_features_complete":
                all_environmental_features,

            "forbidden_processing_detected":
                forbidden_processing_detected,

            "possible_duplicate":
                duplicate_record,

            "ml_ready":
                record_ready,

            "blocking_reason":
                "; ".join(blocking_reasons)
                if blocking_reasons
                else "",
        }
    )


print()


# ======================================================================
# CREATE OUTPUT DATAFRAMES
# ======================================================================

audit_df = pd.DataFrame(audit_rows)

if ready_indices:

    ready_df = combined.loc[
        ready_indices
    ].copy()

else:

    ready_df = pd.DataFrame()


if blocked_indices:

    blocked_df = combined.loc[
        blocked_indices
    ].copy()

else:

    blocked_df = pd.DataFrame()


# ======================================================================
# REMOVE INTERNAL AUDIT COLUMN FROM READY DATASET
# ======================================================================

if "_step50_source_class" in ready_df.columns:

    # IMPORTANT:
    # This column is NOT used to create labels.
    # It is only an audit classification derived from the
    # already-verified source.
    #
    # We keep the existing original label if one exists.
    #
    # If the input has no label column, we do NOT create one.

    ready_df = ready_df.drop(
        columns=["_step50_source_class"]
    )


# ======================================================================
# SAVE OUTPUTS
# ======================================================================

PROCESSED_DIR.mkdir(
    parents=True,
    exist_ok=True
)

audit_df.to_csv(
    OUTPUT_AUDIT,
    index=False
)

ready_df.to_csv(
    OUTPUT_READY,
    index=False
)

blocked_df.to_csv(
    OUTPUT_BLOCKED,
    index=False
)


# ======================================================================
# SUMMARY STATISTICS
# ======================================================================

total_records = len(combined)

ready_count = len(ready_df)

blocked_count = len(blocked_df)

positive_count = 0
negative_count = 0

if not audit_df.empty:

    positive_count = int(
        (
            audit_df["source_class"] == 1
        ).sum()
    )

    negative_count = int(
        (
            audit_df["source_class"] == 0
        ).sum()
    )


ready_positive_count = 0
ready_negative_count = 0

if not audit_df.empty:

    ready_positive_count = int(
        (
            (audit_df["source_class"] == 1)
            &
            (audit_df["ml_ready"] == True)
        ).sum()
    )

    ready_negative_count = int(
        (
            (audit_df["source_class"] == 0)
            &
            (audit_df["ml_ready"] == True)
        ).sum()
    )


blocked_positive_count = 0
blocked_negative_count = 0

if not audit_df.empty:

    blocked_positive_count = int(
        (
            (audit_df["source_class"] == 1)
            &
            (audit_df["ml_ready"] == False)
        ).sum()
    )

    blocked_negative_count = int(
        (
            (audit_df["source_class"] == 0)
            &
            (audit_df["ml_ready"] == False)
        ).sum()
    )


# ======================================================================
# ML READINESS DECISION
# ======================================================================

if total_records == 0:

    readiness = "BLOCKED"

    readiness_reason = (
        "NO_VERIFIED_RECORDS_AVAILABLE"
    )

elif ready_count == 0:

    readiness = "BLOCKED"

    readiness_reason = (
        "NO_RECORDS_PASSED_ML_READINESS_GATE"
    )

elif ready_negative_count == 0:

    readiness = "BLOCKED"

    readiness_reason = (
        "NO_VERIFIED_NEGATIVE_RECORD_PASSED_GATE"
    )

elif ready_positive_count == 0:

    readiness = "BLOCKED"

    readiness_reason = (
        "NO_VERIFIED_POSITIVE_RECORD_PASSED_GATE"
    )

else:

    readiness = "READY"

    readiness_reason = (
        "VERIFIED_POSITIVE_AND_NEGATIVE_RECORDS_PASSED_GATE"
    )


# ======================================================================
# SCIENTIFIC SAFETY COUNTS
# ======================================================================

labels_created = 0
positive_labels_created = 0
negative_labels_created = 0

synthetic_values_created = 0
imputation_performed = 0
interpolation_performed = 0
extrapolation_performed = 0
spatial_averaging_performed = 0
distance_expansion_performed = 0
ml_training_performed = 0
prediction_performed = 0
internet_access_used = 0


# ======================================================================
# SUMMARY
# ======================================================================

summary = pd.DataFrame(
    [
        {
            "step": 50,
            "audit_name":
                "FINAL_ML_READINESS_GATE",

            "total_verified_records":
                total_records,

            "verified_positive_records":
                positive_count,

            "verified_negative_records":
                negative_count,

            "ml_ready_records":
                ready_count,

            "ml_ready_positive_records":
                ready_positive_count,

            "ml_ready_negative_records":
                ready_negative_count,

            "blocked_records":
                blocked_count,

            "blocked_positive_records":
                blocked_positive_count,

            "blocked_negative_records":
                blocked_negative_count,

            "labels_created":
                labels_created,

            "positive_labels_created":
                positive_labels_created,

            "negative_labels_created":
                negative_labels_created,

            "synthetic_values_created":
                synthetic_values_created,

            "imputation_performed":
                imputation_performed,

            "interpolation_performed":
                interpolation_performed,

            "extrapolation_performed":
                extrapolation_performed,

            "spatial_averaging_performed":
                spatial_averaging_performed,

            "distance_expansion_performed":
                distance_expansion_performed,

            "ml_training_performed":
                ml_training_performed,

            "prediction_performed":
                prediction_performed,

            "internet_access_used":
                internet_access_used,

            "ml_readiness":
                readiness,

            "scientific_interpretation":
                readiness_reason,

            "timestamp":
                datetime.now().isoformat(),
        }
    ]
)

summary.to_csv(
    OUTPUT_SUMMARY,
    index=False
)


# ======================================================================
# FINAL REPORT
# ======================================================================

print()
print("=" * 70)
print("STEP 50 COMPLETE")
print("=" * 70)

print()
print("VERIFIED RECORDS")
print("-" * 70)

print(
    f"Total verified records:       {total_records:,}"
)

print(
    f"Verified positive records:    {positive_count:,}"
)

print(
    f"Verified negative records:    {negative_count:,}"
)

print()
print("ML READINESS")
print("-" * 70)

print(
    f"ML-ready records:             {ready_count:,}"
)

print(
    f"ML-ready positive records:    {ready_positive_count:,}"
)

print(
    f"ML-ready negative records:    {ready_negative_count:,}"
)

print(
    f"Blocked records:              {blocked_count:,}"
)

print()
print(
    f"FINAL ML READINESS:            {readiness}"
)

print(
    f"Reason:                        {readiness_reason}"
)

print()
print("SCIENTIFIC SAFETY")
print("-" * 70)

print(
    f"Labels created:               {labels_created}"
)

print(
    f"Positive labels created:      {positive_labels_created}"
)

print(
    f"Negative labels created:      {negative_labels_created}"
)

print(
    f"Synthetic values:             {synthetic_values_created}"
)

print(
    f"Imputation:                   {imputation_performed}"
)

print(
    f"Interpolation:                {interpolation_performed}"
)

print(
    f"Extrapolation:                 {extrapolation_performed}"
)

print(
    f"Spatial averaging:            {spatial_averaging_performed}"
)

print(
    f"Distance expansion:           {distance_expansion_performed}"
)

print(
    f"ML training:                  {ml_training_performed}"
)

print(
    f"Prediction:                   {prediction_performed}"
)

print(
    f"Internet access:              {internet_access_used}"
)

print()
print("OUTPUT FILES")
print("-" * 70)

print(f"Audit:")
print(f"  {OUTPUT_AUDIT}")

print()
print(f"ML-ready dataset:")
print(f"  {OUTPUT_READY}")

print()
print(f"Blocked records:")
print(f"  {OUTPUT_BLOCKED}")

print()
print(f"Summary:")
print(f"  {OUTPUT_SUMMARY}")

print()
print("=" * 70)
print("SCIENTIFIC INTERPRETATION")
print("=" * 70)

print()
print(
    "Step 50 is a final ML readiness gate only."
)

print(
    "Existing verified labels were preserved."
)

print(
    "No new labels were created."
)

print(
    "No environmental values were created."
)

print(
    "No missing environmental values were filled."
)

print(
    "No interpolation or extrapolation was performed."
)

print(
    "No spatial averaging or distance expansion was performed."
)

print(
    "No environmental source observation was interpreted as absence."
)

print(
    "No ML training or prediction was performed."
)

print()

if readiness == "READY":

    print(
        "RESULT: VERIFIED DATA PASSED THE ML READINESS GATE."
    )

    print(
        "NEXT STEP: ML TRAINING AND INDEPENDENT EVALUATION."
    )

else:

    print(
        "RESULT: ML TRAINING IS BLOCKED."
    )

    print(
        "NO DATA WAS FABRICATED TO FORCE READINESS."
    )

print()
print("=" * 70)
print("STEP 50 FINISHED")
print("=" * 70)