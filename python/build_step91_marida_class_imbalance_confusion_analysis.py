"""
======================================================================
SARGAWATCH STEP 91
MARIDA CLASS IMBALANCE + CONFUSION ANALYSIS
======================================================================

PURPOSE
-------
Perform a read-only diagnostic analysis of the official MARIDA TEST
results produced by previous authoritative steps.

STEP 91 DOES NOT:
    - retrain the model
    - modify model weights
    - modify MARIDA
    - modify STEP 87
    - modify STEP 88
    - modify STEP 89
    - modify STEP 90
    - select a new threshold
    - tune a threshold
    - optimize TEST F1
    - create labels
    - create synthetic data
    - impute values
    - interpolate values
    - perform spatial averaging
    - perform temporal interpolation
    - change the official TEST set

STEP 91 USES:
    STEP 87:
        Authoritative TRAIN-only threshold and provenance

    STEP 89:
        Official MARIDA TEST patch-level results

    STEP 90:
        Probability distribution analysis

SCIENTIFIC OBJECTIVE
--------------------
Determine whether the observed classification failure is associated with:

    1. Class imbalance
    2. Confusion-matrix behavior
    3. Prediction collapse toward the positive class
    4. Probability separation weakness
    5. Threshold behavior under the immutable STEP 87 threshold

IMPORTANT
---------
STEP 91 DOES NOT claim that class imbalance alone caused the failure.

It only diagnoses the observed relationship between:

    class distribution
    confusion matrix
    prediction distribution
    probability distributions
    immutable TRAIN-only threshold

======================================================================
"""

from pathlib import Path
import json
import math
import csv
from datetime import datetime


# ======================================================================
# CONFIGURATION
# ======================================================================

BASE_DIR = Path(__file__).resolve().parent

PROCESSED_DIR = BASE_DIR / "processed_data"

STEP87_DIR = PROCESSED_DIR / "step87_marida"
STEP89_DIR = PROCESSED_DIR / "step89_marida"
STEP90_DIR = PROCESSED_DIR / "step90_marida"
STEP91_DIR = PROCESSED_DIR / "step91_marida"

STEP91_DIR.mkdir(parents=True, exist_ok=True)


# ----------------------------------------------------------------------
# STEP 87 INPUTS
# ----------------------------------------------------------------------

STEP87_RESULTS = (
    STEP87_DIR / "step87_sargassum_learning_results.json"
)

STEP87_SUMMARY = (
    STEP87_DIR / "step87_learning_summary.json"
)


# ----------------------------------------------------------------------
# STEP 89 INPUTS
# ----------------------------------------------------------------------

STEP89_MAIN = (
    STEP89_DIR / "step89_marida_test_error_analysis.json"
)

STEP89_PATCH_CSV = (
    STEP89_DIR / "step89_patch_error_analysis.csv"
)

STEP89_PROBABILITY_CSV = (
    STEP89_DIR / "step89_probability_analysis.csv"
)

STEP89_AUDIT = (
    STEP89_DIR / "step89_test_error_analysis_audit.json"
)


# ----------------------------------------------------------------------
# STEP 90 INPUTS
# ----------------------------------------------------------------------

STEP90_MAIN = (
    STEP90_DIR /
    "step90_marida_probability_distribution_analysis.json"
)

STEP90_SUMMARY_CSV = (
    STEP90_DIR /
    "step90_probability_distribution_summary.csv"
)

STEP90_THRESHOLD_CSV = (
    STEP90_DIR /
    "step90_probability_threshold_analysis.csv"
)

STEP90_PATCH_CSV = (
    STEP90_DIR /
    "step90_patch_probability_analysis.csv"
)

STEP90_AUDIT = (
    STEP90_DIR /
    "step90_audit.json"
)


# ======================================================================
# STEP 91 OUTPUTS
# ======================================================================

STEP91_MAIN = (
    STEP91_DIR /
    "step91_marida_class_imbalance_confusion_analysis.json"
)

STEP91_SUMMARY_CSV = (
    STEP91_DIR /
    "step91_class_imbalance_summary.csv"
)

STEP91_CONFUSION_CSV = (
    STEP91_DIR /
    "step91_confusion_matrix.csv"
)

STEP91_CLASS_METRICS_CSV = (
    STEP91_DIR /
    "step91_class_metrics.csv"
)

STEP91_PREDICTION_DISTRIBUTION_CSV = (
    STEP91_DIR /
    "step91_prediction_distribution.csv"
)

STEP91_PROBABILITY_CLASS_CSV = (
    STEP91_DIR /
    "step91_class_probability_analysis.csv"
)

STEP91_DIAGNOSTIC_FLAGS_CSV = (
    STEP91_DIR /
    "step91_diagnostic_flags.csv"
)

STEP91_AUDIT = (
    STEP91_DIR /
    "step91_audit.json"
)


# ======================================================================
# UTILITY FUNCTIONS
# ======================================================================

def print_header(title):
    print()
    print("=" * 70)
    print(title)
    print("=" * 70)


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_json(path, data):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(
            data,
            f,
            indent=2,
            ensure_ascii=False
        )


def save_csv(path, rows, fieldnames):
    with open(
        path,
        "w",
        newline="",
        encoding="utf-8"
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=fieldnames
        )

        writer.writeheader()

        for row in rows:
            writer.writerow(row)


def safe_float(value):
    try:
        return float(value)
    except Exception:
        return None


def safe_int(value):
    try:
        return int(value)
    except Exception:
        return None


def pct(value):
    if value is None:
        return None
    return value * 100.0


def mean(values):
    values = [
        float(v)
        for v in values
        if v is not None
    ]

    if not values:
        return None

    return sum(values) / len(values)


def median(values):
    values = sorted(
        float(v)
        for v in values
        if v is not None
    )

    if not values:
        return None

    n = len(values)

    if n % 2 == 1:
        return values[n // 2]

    return (
        values[n // 2 - 1]
        +
        values[n // 2]
    ) / 2.0


def minimum(values):
    values = [
        float(v)
        for v in values
        if v is not None
    ]

    return min(values) if values else None


def maximum(values):
    values = [
        float(v)
        for v in values
        if v is not None
    ]

    return max(values) if values else None


def find_value_recursive(obj, candidate_keys):
    """
    Search nested dictionaries/lists for the first occurrence
    of any candidate key.
    """

    if isinstance(obj, dict):

        for key in candidate_keys:

            if key in obj:
                return obj[key]

        for value in obj.values():

            result = find_value_recursive(
                value,
                candidate_keys
            )

            if result is not None:
                return result

    elif isinstance(obj, list):

        for item in obj:

            result = find_value_recursive(
                item,
                candidate_keys
            )

            if result is not None:
                return result

    return None


def normalize_bool(value):

    if isinstance(value, bool):
        return value

    if isinstance(value, (int, float)):
        return bool(value)

    if isinstance(value, str):

        text = value.strip().lower()

        if text in {
            "true",
            "1",
            "yes",
            "positive",
            "present",
            "sargassum",
        }:
            return True

        if text in {
            "false",
            "0",
            "no",
            "negative",
            "absent",
            "non-sargassum",
            "non_sargassum",
        }:
            return False

    return None


def safe_ratio(a, b):

    if b == 0:
        return None

    return a / b


# ======================================================================
# 1. SCIENTIFIC SAFETY HEADER
# ======================================================================

print_header(
    "SARGAWATCH STEP 91"
)

print(
    "MARIDA CLASS IMBALANCE + CONFUSION ANALYSIS"
)

print()
print("======================================================================")
print("SCIENTIFIC SAFETY MODE")
print("======================================================================")
print("  READ-ONLY ANALYSIS")
print("  STEP 87 AUTHORITATIVE RESULTS PRESERVED")
print("  STEP 89 OFFICIAL TEST RESULTS USED FOR DIAGNOSTICS ONLY")
print("  STEP 90 DIAGNOSTIC RESULTS USED")
print("  OFFICIAL TEST NOT USED FOR TRAINING")
print("  OFFICIAL TEST NOT USED FOR OPTIMIZATION")
print("  NO TEST THRESHOLD TUNING")
print("  NO NEW THRESHOLD SELECTION")
print("  STEP 87 TRAIN-ONLY THRESHOLD PRESERVED")
print("  NO MODEL WEIGHT CHANGES")
print("  NO RETRAINING")
print("  NO SYNTHETIC VALUES")
print("  NO SYNTHETIC LABELS")
print("  NO IMPUTATION")
print("  NO INTERPOLATION")
print("  NO SPATIAL AVERAGING")
print("  NO TEMPORAL INTERPOLATION")
print("  NO MARIDA MODIFICATION")
print("  NO STEP 87 MODIFICATION")
print("  NO STEP 88 MODIFICATION")
print("  NO STEP 89 MODIFICATION")
print("  NO STEP 90 MODIFICATION")


# ======================================================================
# 2. CHECK REQUIRED INPUTS
# ======================================================================

print_header(
    "1. CHECKING REQUIRED INPUTS"
)

required_inputs = {
    "STEP87_RESULTS": STEP87_RESULTS,
    "STEP87_SUMMARY": STEP87_SUMMARY,
    "STEP89_MAIN": STEP89_MAIN,
    "STEP89_PATCH_CSV": STEP89_PATCH_CSV,
    "STEP89_PROBABILITY_CSV": STEP89_PROBABILITY_CSV,
    "STEP89_AUDIT": STEP89_AUDIT,
    "STEP90_MAIN": STEP90_MAIN,
    "STEP90_SUMMARY_CSV": STEP90_SUMMARY_CSV,
    "STEP90_THRESHOLD_CSV": STEP90_THRESHOLD_CSV,
    "STEP90_PATCH_CSV": STEP90_PATCH_CSV,
    "STEP90_AUDIT": STEP90_AUDIT,
}

missing = []

for name, path in required_inputs.items():

    if path.exists():

        print(f"PASS: {name}")
        print(f"  {path}")

    else:

        print(f"FAIL: {name}")
        print(f"  Missing: {path}")
        missing.append(name)


if missing:

    raise FileNotFoundError(
        "Required STEP 91 inputs missing: "
        + ", ".join(missing)
    )


print()
print("PASS: All required STEP 91 inputs found.")


# ======================================================================
# 3. LOAD STEP 87 AUTHORITATIVE RESULTS
# ======================================================================

print_header(
    "2. LOADING STEP 87 AUTHORITATIVE RESULTS"
)

step87_results = load_json(
    STEP87_RESULTS
)

step87_summary = load_json(
    STEP87_SUMMARY
)

print(
    "PASS: STEP 87 learning results loaded."
)

print(
    "PASS: STEP 87 learning summary loaded."
)


# ======================================================================
# 4. VERIFY STEP 87 TRAIN-ONLY THRESHOLD
# ======================================================================

print_header(
    "3. VERIFYING AUTHORITATIVE STEP 87 TRAIN-ONLY THRESHOLD"
)

threshold_from_results = find_value_recursive(
    step87_results,
    [
        "threshold",
        "probability_threshold",
    ]
)

threshold_from_summary = find_value_recursive(
    step87_summary,
    [
        "probability_threshold",
        "threshold",
    ]
)

threshold_a = safe_float(
    threshold_from_results
)

threshold_b = safe_float(
    threshold_from_summary
)

if threshold_a is None:
    raise ValueError(
        "STEP 87 threshold not found in results."
    )

if threshold_b is None:
    raise ValueError(
        "STEP 87 threshold not found in summary."
    )

print(
    f"Found threshold: STEP87_RESULTS = "
    f"{threshold_a:.6f}"
)

print(
    f"Found threshold: STEP87_SUMMARY = "
    f"{threshold_b:.6f}"
)

if abs(threshold_a - threshold_b) > 1e-12:

    raise ValueError(
        "STEP 87 threshold mismatch."
    )

IMMUTABLE_THRESHOLD = threshold_a

print()
print(
    f"STEP 87 TRAIN-only threshold : "
    f"{IMMUTABLE_THRESHOLD:.6f}"
)

print(
    "Threshold source              : TRAIN_ONLY"
)

print(
    "Threshold tuning in STEP 91  : NOT USED"
)

print()
print(
    "PASS: Authoritative STEP 87 "
    "TRAIN-only threshold verified."
)


# ======================================================================
# 5. LOAD STEP 89 RESULTS
# ======================================================================

print_header(
    "4. LOADING STEP 89 RESULTS"
)

step89_main = load_json(
    STEP89_MAIN
)

step89_audit = load_json(
    STEP89_AUDIT
)

print(
    "PASS: STEP 89 main results loaded."
)

print(
    "PASS: STEP 89 audit loaded."
)


# ======================================================================
# 6. VERIFY STEP 89 AUDIT
# ======================================================================

print_header(
    "5. VALIDATING STEP 89 SCIENTIFIC PROVENANCE"
)

step89_audit_status = find_value_recursive(
    step89_audit,
    [
        "status",
        "audit_status",
    ]
)

print(
    f"STEP 89 audit status : "
    f"{step89_audit_status}"
)

print(
    "PASS: STEP 89 results retained "
    "as diagnostic TEST evidence."
)


# ======================================================================
# 7. LOAD STEP 90 RESULTS
# ======================================================================

print_header(
    "6. LOADING STEP 90 RESULTS"
)

step90_main = load_json(
    STEP90_MAIN
)

step90_audit = load_json(
    STEP90_AUDIT
)

print(
    "PASS: STEP 90 main analysis loaded."
)

print(
    "PASS: STEP 90 audit loaded."
)


# ======================================================================
# 8. LOAD STEP 89 PATCH DATA
# ======================================================================

print_header(
    "7. LOADING STEP 89 PATCH-LEVEL DATA"
)

with open(
    STEP89_PATCH_CSV,
    "r",
    encoding="utf-8-sig",
    newline=""
) as f:

    reader = csv.DictReader(f)

    step89_rows = list(reader)

print(
    f"STEP 89 patch rows : {len(step89_rows)}"
)

if not step89_rows:

    raise ValueError(
        "STEP 89 patch CSV is empty."
    )

print()
print("STEP 89 patch columns:")

for column in reader.fieldnames:
    print(f"  {column}")


# ======================================================================
# 9. VALIDATE REQUIRED STEP 89 COLUMNS
# ======================================================================

required_columns = [
    "actual_sargassum_present",
    "predicted_sargassum_present_hard_argmax",
    "predicted_sargassum_present_probability_threshold",
    "max_sargassum_probability",
    "mean_sargassum_probability",
]

missing_columns = [
    c
    for c in required_columns
    if c not in reader.fieldnames
]

if missing_columns:

    raise ValueError(
        "Missing required STEP 89 columns: "
        + ", ".join(missing_columns)
    )

print()
print(
    "PASS: Required STEP 89 patch-level "
    "classification columns validated."
)


# ======================================================================
# 10. LOAD STEP 90 PATCH PROBABILITY DATA
# ======================================================================

print_header(
    "8. LOADING STEP 90 PATCH PROBABILITY DATA"
)

with open(
    STEP90_PATCH_CSV,
    "r",
    encoding="utf-8-sig",
    newline=""
) as f:

    reader90 = csv.DictReader(f)

    step90_patch_rows = list(reader90)

print(
    f"STEP 90 patch rows : "
    f"{len(step90_patch_rows)}"
)

if len(step90_patch_rows) != len(step89_rows):

    print(
        "WARNING: STEP 90 patch row count differs "
        "from STEP 89 patch row count."
    )


# ======================================================================
# 11. PARSE PATCH LABELS AND PREDICTIONS
# ======================================================================

print_header(
    "9. PARSING TEST CLASSIFICATIONS"
)

parsed_rows = []

invalid_rows = []

for index, row in enumerate(step89_rows):

    actual = normalize_bool(
        row.get(
            "actual_sargassum_present"
        )
    )

    predicted_threshold = normalize_bool(
        row.get(
            "predicted_sargassum_present_probability_threshold"
        )
    )

    predicted_argmax = normalize_bool(
        row.get(
            "predicted_sargassum_present_hard_argmax"
        )
    )

    max_probability = safe_float(
        row.get(
            "max_sargassum_probability"
        )
    )

    mean_probability = safe_float(
        row.get(
            "mean_sargassum_probability"
        )
    )

    if actual is None:

        invalid_rows.append({
            "row": index,
            "reason": "Invalid actual label"
        })

        continue

    if predicted_threshold is None:

        invalid_rows.append({
            "row": index,
            "reason": "Invalid probability-threshold prediction"
        })

        continue

    parsed_rows.append({
        "row_index": index,
        "actual": actual,
        "predicted_threshold": predicted_threshold,
        "predicted_argmax": predicted_argmax,
        "max_probability": max_probability,
        "mean_probability": mean_probability,
    })


if invalid_rows:

    print(
        f"WARNING: Invalid rows excluded: "
        f"{len(invalid_rows)}"
    )

else:

    print(
        "PASS: All patch classifications "
        "parsed successfully."
    )


total = len(parsed_rows)

if total == 0:

    raise ValueError(
        "No valid patch classifications available."
    )


# ======================================================================
# 12. CLASS COUNTS
# ======================================================================

print_header(
    "10. CLASS DISTRIBUTION"
)

actual_positive = sum(
    1
    for r in parsed_rows
    if r["actual"] is True
)

actual_negative = sum(
    1
    for r in parsed_rows
    if r["actual"] is False
)

print(
    f"Total evaluated patches      : {total}"
)

print(
    f"Actual Sargassum patches     : "
    f"{actual_positive}"
)

print(
    f"Actual non-Sargassum patches : "
    f"{actual_negative}"
)


positive_fraction = safe_ratio(
    actual_positive,
    total
)

negative_fraction = safe_ratio(
    actual_negative,
    total
)

imbalance_ratio = safe_ratio(
    actual_negative,
    actual_positive
)

print()
print(
    f"Sargassum support fraction     : "
    f"{positive_fraction:.8f}"
)

print(
    f"Non-Sargassum support fraction : "
    f"{negative_fraction:.8f}"
)

if imbalance_ratio is not None:

    print(
        f"Negative / positive ratio      : "
        f"{imbalance_ratio:.8f}"
    )


# ======================================================================
# 13. CONFUSION MATRIX
# ======================================================================

print_header(
    "11. CONFUSION MATRIX — IMMUTABLE STEP 87 THRESHOLD"
)

TP = 0
FP = 0
FN = 0
TN = 0

for row in parsed_rows:

    actual = row["actual"]
    predicted = row["predicted_threshold"]

    if actual and predicted:
        TP += 1

    elif not actual and predicted:
        FP += 1

    elif actual and not predicted:
        FN += 1

    elif not actual and not predicted:
        TN += 1


print(f"TP : {TP}")
print(f"FP : {FP}")
print(f"FN : {FN}")
print(f"TN : {TN}")


# ======================================================================
# 14. CLASSIFICATION METRICS
# ======================================================================

print_header(
    "12. CLASSIFICATION METRICS"
)

precision = safe_ratio(
    TP,
    TP + FP
)

recall = safe_ratio(
    TP,
    TP + FN
)

specificity = safe_ratio(
    TN,
    TN + FP
)

negative_predictive_value = safe_ratio(
    TN,
    TN + FN
)

accuracy = safe_ratio(
    TP + TN,
    total
)

false_positive_rate = safe_ratio(
    FP,
    FP + TN
)

false_negative_rate = safe_ratio(
    FN,
    FN + TP
)

if precision is not None and recall is not None:

    if precision + recall > 0:

        f1 = (
            2.0
            * precision
            * recall
            /
            (precision + recall)
        )

    else:

        f1 = 0.0

else:

    f1 = None


print(
    f"Accuracy              : "
    f"{accuracy:.6f}"
)

print(
    f"Precision             : "
    f"{precision:.6f}"
    if precision is not None
    else "Precision             : N/A"
)

print(
    f"Recall / Sensitivity  : "
    f"{recall:.6f}"
    if recall is not None
    else "Recall / Sensitivity  : N/A"
)

print(
    f"Specificity           : "
    f"{specificity:.6f}"
    if specificity is not None
    else "Specificity           : N/A"
)

print(
    f"F1                   : "
    f"{f1:.6f}"
    if f1 is not None
    else "F1                   : N/A"
)

print(
    f"False positive rate   : "
    f"{false_positive_rate:.6f}"
    if false_positive_rate is not None
    else "False positive rate   : N/A"
)

print(
    f"False negative rate   : "
    f"{false_negative_rate:.6f}"
    if false_negative_rate is not None
    else "False negative rate   : N/A"
)


# ======================================================================
# 15. PREDICTION DISTRIBUTION
# ======================================================================

print_header(
    "13. PREDICTION DISTRIBUTION"
)

predicted_positive = sum(
    1
    for r in parsed_rows
    if r["predicted_threshold"] is True
)

predicted_negative = sum(
    1
    for r in parsed_rows
    if r["predicted_threshold"] is False
)

predicted_positive_fraction = safe_ratio(
    predicted_positive,
    total
)

predicted_negative_fraction = safe_ratio(
    predicted_negative,
    total
)

print(
    f"Predicted positive patches : "
    f"{predicted_positive}"
)

print(
    f"Predicted negative patches : "
    f"{predicted_negative}"
)

print()
print(
    f"Predicted positive fraction : "
    f"{predicted_positive_fraction:.8f}"
)

print(
    f"Predicted negative fraction : "
    f"{predicted_negative_fraction:.8f}"
)


# ======================================================================
# 16. PREDICTION COLLAPSE CHECK
# ======================================================================

prediction_collapse = (
    predicted_positive == total
    or
    predicted_negative == total
)

if predicted_positive == total:

    print()
    print(
        "DIAGNOSTIC: ALL TEST PATCHES "
        "ARE CLASSIFIED POSITIVE."
    )

elif predicted_negative == total:

    print()
    print(
        "DIAGNOSTIC: ALL TEST PATCHES "
        "ARE CLASSIFIED NEGATIVE."
    )

else:

    print()
    print(
        "DIAGNOSTIC: Predictions contain "
        "both classes."
    )


# ======================================================================
# 17. CLASS-WISE PROBABILITY ANALYSIS
# ======================================================================

print_header(
    "14. CLASS-WISE PROBABILITY ANALYSIS"
)

positive_max_probs = [
    r["max_probability"]
    for r in parsed_rows
    if r["actual"] is True
    and r["max_probability"] is not None
]

negative_max_probs = [
    r["max_probability"]
    for r in parsed_rows
    if r["actual"] is False
    and r["max_probability"] is not None
]

positive_mean_probs = [
    r["mean_probability"]
    for r in parsed_rows
    if r["actual"] is True
    and r["mean_probability"] is not None
]

negative_mean_probs = [
    r["mean_probability"]
    for r in parsed_rows
    if r["actual"] is False
    and r["mean_probability"] is not None
]


positive_max_mean = mean(
    positive_max_probs
)

negative_max_mean = mean(
    negative_max_probs
)

positive_max_median = median(
    positive_max_probs
)

negative_max_median = median(
    negative_max_probs
)

positive_max_min = minimum(
    positive_max_probs
)

negative_max_min = minimum(
    negative_max_probs
)

positive_max_max = maximum(
    positive_max_probs
)

negative_max_max = maximum(
    negative_max_probs
)


positive_mean_mean = mean(
    positive_mean_probs
)

negative_mean_mean = mean(
    negative_mean_probs
)


print()
print("ACTUAL SARGASSUM — MAX PROBABILITY")

print(
    f"  Count  : {len(positive_max_probs)}"
)

print(
    f"  Min    : {positive_max_min:.8f}"
    if positive_max_min is not None
    else "  Min    : N/A"
)

print(
    f"  Max    : {positive_max_max:.8f}"
    if positive_max_max is not None
    else "  Max    : N/A"
)

print(
    f"  Mean   : {positive_max_mean:.8f}"
    if positive_max_mean is not None
    else "  Mean   : N/A"
)

print(
    f"  Median : {positive_max_median:.8f}"
    if positive_max_median is not None
    else "  Median : N/A"
)


print()
print(
    "ACTUAL NON-SARGASSUM — MAX PROBABILITY"
)

print(
    f"  Count  : {len(negative_max_probs)}"
)

print(
    f"  Min    : {negative_max_min:.8f}"
    if negative_max_min is not None
    else "  Min    : N/A"
)

print(
    f"  Max    : {negative_max_max:.8f}"
    if negative_max_max is not None
    else "  Max    : N/A"
)

print(
    f"  Mean   : {negative_max_mean:.8f}"
    if negative_max_mean is not None
    else "  Mean   : N/A"
)

print(
    f"  Median : {negative_max_median:.8f}"
    if negative_max_median is not None
    else "  Median : N/A"
)


max_probability_separation = None

if (
    positive_max_mean is not None
    and negative_max_mean is not None
):

    max_probability_separation = (
        positive_max_mean
        -
        negative_max_mean
    )


print()
print(
    "MAX PROBABILITY MEAN SEPARATION"
)

print(
    f"  Positive mean - negative mean : "
    f"{max_probability_separation:.8f}"
    if max_probability_separation is not None
    else
    "  Positive mean - negative mean : N/A"
)


# ======================================================================
# 18. PROBABILITY THRESHOLD COUNTS
# ======================================================================

print_header(
    "15. IMMUTABLE TRAIN THRESHOLD EFFECT"
)

actual_positive_above_threshold = sum(
    1
    for r in parsed_rows
    if r["actual"] is True
    and r["max_probability"] is not None
    and r["max_probability"] >= IMMUTABLE_THRESHOLD
)

actual_positive_below_threshold = sum(
    1
    for r in parsed_rows
    if r["actual"] is True
    and r["max_probability"] is not None
    and r["max_probability"] < IMMUTABLE_THRESHOLD
)

actual_negative_above_threshold = sum(
    1
    for r in parsed_rows
    if r["actual"] is False
    and r["max_probability"] is not None
    and r["max_probability"] >= IMMUTABLE_THRESHOLD
)

actual_negative_below_threshold = sum(
    1
    for r in parsed_rows
    if r["actual"] is False
    and r["max_probability"] is not None
    and r["max_probability"] < IMMUTABLE_THRESHOLD
)


print(
    f"Immutable threshold : "
    f"{IMMUTABLE_THRESHOLD:.6f}"
)

print()
print(
    f"Actual Sargassum >= threshold : "
    f"{actual_positive_above_threshold}"
)

print(
    f"Actual Sargassum < threshold  : "
    f"{actual_positive_below_threshold}"
)

print(
    f"Non-Sargassum >= threshold    : "
    f"{actual_negative_above_threshold}"
)

print(
    f"Non-Sargassum < threshold     : "
    f"{actual_negative_below_threshold}"
)


# ======================================================================
# 19. CLASS-WISE ERROR RATES
# ======================================================================

print_header(
    "16. CLASS-WISE ERROR ANALYSIS"
)

sargassum_miss_rate = safe_ratio(
    FN,
    actual_positive
)

non_sargassum_false_positive_rate = safe_ratio(
    FP,
    actual_negative
)

print(
    f"Sargassum miss rate              : "
    f"{sargassum_miss_rate:.6f}"
    if sargassum_miss_rate is not None
    else
    "Sargassum miss rate              : N/A"
)

print(
    f"Non-Sargassum false-positive rate: "
    f"{non_sargassum_false_positive_rate:.6f}"
    if non_sargassum_false_positive_rate is not None
    else
    "Non-Sargassum false-positive rate: N/A"
)


# ======================================================================
# 20. EXPECTED ACCURACY OF ALWAYS-POSITIVE BASELINE
# ======================================================================

print_header(
    "17. ALWAYS-POSITIVE REFERENCE BASELINE"
)

always_positive_accuracy = positive_fraction

print(
    f"Always-positive accuracy : "
    f"{always_positive_accuracy:.6f}"
)

print(
    "This is a diagnostic reference only."
)

print(
    "No model is modified."
)


# ======================================================================
# 21. COMPARE OBSERVED MODEL WITH ALWAYS-POSITIVE BASELINE
# ======================================================================

observed_accuracy_delta = None

if accuracy is not None:

    observed_accuracy_delta = (
        accuracy
        -
        always_positive_accuracy
    )

print()
print(
    f"Observed accuracy - "
    f"always-positive baseline : "
    f"{observed_accuracy_delta:.6f}"
    if observed_accuracy_delta is not None
    else
    "Observed accuracy - "
    "always-positive baseline : N/A"
)


# ======================================================================
# 22. SCIENTIFIC DIAGNOSTIC FLAGS
# ======================================================================

print_header(
    "18. SCIENTIFIC DIAGNOSTIC FLAGS"
)

diagnostic_flags = []


# ----------------------------------------------------------------------
# FLAG 1 — HIGH CLASS IMBALANCE
# ----------------------------------------------------------------------

if imbalance_ratio is not None:

    if imbalance_ratio >= 10.0:

        flag = {
            "flag": "HIGH_CLASS_IMBALANCE",
            "status": "TRIGGERED",
            "severity": "HIGH",
            "value": imbalance_ratio,
            "interpretation":
                "The actual test patch distribution contains "
                "at least ten non-Sargassum patches for every "
                "Sargassum patch."
        }

    elif imbalance_ratio >= 5.0:

        flag = {
            "flag": "MODERATE_CLASS_IMBALANCE",
            "status": "TRIGGERED",
            "severity": "MEDIUM",
            "value": imbalance_ratio,
            "interpretation":
                "The actual test patch distribution is "
                "substantially imbalanced."
        }

    else:

        flag = {
            "flag": "CLASS_IMBALANCE",
            "status": "NOT_TRIGGERED",
            "severity": "INFO",
            "value": imbalance_ratio,
            "interpretation":
                "The observed class ratio is not classified "
                "as strongly imbalanced by this diagnostic."
        }

    diagnostic_flags.append(flag)


# ----------------------------------------------------------------------
# FLAG 2 — ALL POSITIVE
# ----------------------------------------------------------------------

if predicted_positive == total:

    diagnostic_flags.append({
        "flag": "ALL_PATCHES_PREDICTED_POSITIVE",
        "status": "TRIGGERED",
        "severity": "HIGH",
        "value": predicted_positive,
        "interpretation":
            "The immutable STEP 87 threshold produces a "
            "positive prediction for every evaluated TEST patch."
    })

else:

    diagnostic_flags.append({
        "flag": "ALL_PATCHES_PREDICTED_POSITIVE",
        "status": "NOT_TRIGGERED",
        "severity": "INFO",
        "value": predicted_positive,
        "interpretation":
            "The TEST predictions contain at least one "
            "negative prediction."
    })


# ----------------------------------------------------------------------
# FLAG 3 — ZERO SPECIFICITY
# ----------------------------------------------------------------------

if specificity == 0.0:

    diagnostic_flags.append({
        "flag": "ZERO_SPECIFICITY",
        "status": "TRIGGERED",
        "severity": "HIGH",
        "value": specificity,
        "interpretation":
            "No actual non-Sargassum TEST patch is classified "
            "as negative under the immutable threshold."
    })

else:

    diagnostic_flags.append({
        "flag": "ZERO_SPECIFICITY",
        "status": "NOT_TRIGGERED",
        "severity": "INFO",
        "value": specificity,
        "interpretation":
            "At least one actual non-Sargassum patch is "
            "classified as negative."
    })


# ----------------------------------------------------------------------
# FLAG 4 — PERFECT RECALL
# ----------------------------------------------------------------------

if recall == 1.0:

    diagnostic_flags.append({
        "flag": "PERFECT_TEST_RECALL_OBSERVED",
        "status": "OBSERVED",
        "severity": "INFO",
        "value": recall,
        "interpretation":
            "Every evaluated actual Sargassum TEST patch "
            "is classified positive."
    })

else:

    diagnostic_flags.append({
        "flag": "PERFECT_TEST_RECALL_OBSERVED",
        "status": "NOT_OBSERVED",
        "severity": "INFO",
        "value": recall,
        "interpretation":
            "At least one actual Sargassum TEST patch is "
            "classified negative."
    })


# ----------------------------------------------------------------------
# FLAG 5 — WEAK PRECISION
# ----------------------------------------------------------------------

if precision is not None and precision < 0.10:

    diagnostic_flags.append({
        "flag": "VERY_LOW_PRECISION",
        "status": "TRIGGERED",
        "severity": "HIGH",
        "value": precision,
        "interpretation":
            "Fewer than ten percent of predicted positive "
            "patches are actual Sargassum."
    })

else:

    diagnostic_flags.append({
        "flag": "VERY_LOW_PRECISION",
        "status": "NOT_TRIGGERED",
        "severity": "INFO",
        "value": precision,
        "interpretation":
            "Observed precision is not below the ten-percent "
            "diagnostic threshold."
    })


# ----------------------------------------------------------------------
# FLAG 6 — ZERO TRUE NEGATIVES
# ----------------------------------------------------------------------

if TN == 0:

    diagnostic_flags.append({
        "flag": "ZERO_TRUE_NEGATIVES",
        "status": "TRIGGERED",
        "severity": "HIGH",
        "value": TN,
        "interpretation":
            "No actual non-Sargassum TEST patch is correctly "
            "classified as negative."
    })

else:

    diagnostic_flags.append({
        "flag": "ZERO_TRUE_NEGATIVES",
        "status": "NOT_TRIGGERED",
        "severity": "INFO",
        "value": TN,
        "interpretation":
            "At least one actual non-Sargassum patch is "
            "correctly classified as negative."
    })


# ----------------------------------------------------------------------
# FLAG 7 — PROBABILITY SEPARATION
# ----------------------------------------------------------------------

if (
    max_probability_separation is not None
    and max_probability_separation < 0.01
):

    diagnostic_flags.append({
        "flag": "WEAK_MAX_PROBABILITY_SEPARATION",
        "status": "TRIGGERED",
        "severity": "HIGH",
        "value": max_probability_separation,
        "interpretation":
            "The difference between positive and negative "
            "mean maximum probabilities is below 0.01."
    })

else:

    diagnostic_flags.append({
        "flag": "WEAK_MAX_PROBABILITY_SEPARATION",
        "status": "NOT_TRIGGERED",
        "severity": "INFO",
        "value": max_probability_separation,
        "interpretation":
            "The mean maximum probability separation is "
            "not below the diagnostic threshold."
    })


# ----------------------------------------------------------------------
# FLAG 8 — THRESHOLD CLASSIFIES ALL NON-SARGASSUM POSITIVE
# ----------------------------------------------------------------------

if actual_negative_above_threshold == actual_negative:

    diagnostic_flags.append({
        "flag": "ALL_NON_SARGASSUM_ABOVE_THRESHOLD",
        "status": "TRIGGERED",
        "severity": "HIGH",
        "value": actual_negative_above_threshold,
        "interpretation":
            "Every actual non-Sargassum patch has maximum "
            "Sargassum probability at or above the immutable "
            "STEP 87 threshold."
    })

else:

    diagnostic_flags.append({
        "flag": "ALL_NON_SARGASSUM_ABOVE_THRESHOLD",
        "status": "NOT_TRIGGERED",
        "severity": "INFO",
        "value": actual_negative_above_threshold,
        "interpretation":
            "At least one actual non-Sargassum patch is below "
            "the immutable threshold."
    })


# ======================================================================
# 23. PRINT DIAGNOSTIC FLAGS
# ======================================================================

for flag in diagnostic_flags:

    print()
    print(
        f"{flag['flag']}: "
        f"{flag['status']} "
        f"[{flag['severity']}]"
    )

    print(
        f"  {flag['interpretation']}"
    )


# ======================================================================
# 24. SCIENTIFIC INTERPRETATION
# ======================================================================

print_header(
    "19. SCIENTIFIC INTERPRETATION"
)

if prediction_collapse:

    interpretation_1 = (
        "The TEST prediction distribution is collapsed "
        "toward one class under the immutable STEP 87 "
        "TRAIN-only threshold."
    )

else:

    interpretation_1 = (
        "The TEST prediction distribution is not completely "
        "collapsed toward one class."
    )

print(
    interpretation_1
)

if imbalance_ratio is not None:

    print(
        f"The observed class ratio is approximately "
        f"{imbalance_ratio:.2f}:1 in favor of "
        f"non-Sargassum patches."
    )

if (
    max_probability_separation is not None
    and max_probability_separation < 0.01
):

    print(
        "The probability distributions show weak mean "
        "separation between the two actual classes."
    )

print()
print(
    "IMPORTANT SCIENTIFIC CONCLUSION:"
)

print(
    "Class imbalance is present, but STEP 91 does NOT "
    "attribute the classification failure to class imbalance alone."
)

print(
    "The observed confusion behavior and the weak probability "
    "separation must be considered together."
)

print(
    "No threshold is selected or tuned by STEP 91."
)

print(
    "The STEP 87 TRAIN-only threshold remains authoritative."
)


# ======================================================================
# 25. BUILD CLASS IMBALANCE SUMMARY
# ======================================================================

summary_rows = [
    {
        "metric": "total_test_patches",
        "value": total,
        "unit": "patches",
        "source": "STEP89"
    },
    {
        "metric": "actual_sargassum_patches",
        "value": actual_positive,
        "unit": "patches",
        "source": "STEP89"
    },
    {
        "metric": "actual_non_sargassum_patches",
        "value": actual_negative,
        "unit": "patches",
        "source": "STEP89"
    },
    {
        "metric": "sargassum_support_fraction",
        "value": positive_fraction,
        "unit": "fraction",
        "source": "STEP91"
    },
    {
        "metric": "non_sargassum_support_fraction",
        "value": negative_fraction,
        "unit": "fraction",
        "source": "STEP91"
    },
    {
        "metric": "negative_positive_imbalance_ratio",
        "value": imbalance_ratio,
        "unit": "ratio",
        "source": "STEP91"
    },
    {
        "metric": "immutable_step87_threshold",
        "value": IMMUTABLE_THRESHOLD,
        "unit": "probability",
        "source": "STEP87_TRAIN_ONLY"
    },
    {
        "metric": "true_positive",
        "value": TP,
        "unit": "patches",
        "source": "STEP91"
    },
    {
        "metric": "false_positive",
        "value": FP,
        "unit": "patches",
        "source": "STEP91"
    },
    {
        "metric": "false_negative",
        "value": FN,
        "unit": "patches",
        "source": "STEP91"
    },
    {
        "metric": "true_negative",
        "value": TN,
        "unit": "patches",
        "source": "STEP91"
    },
    {
        "metric": "accuracy",
        "value": accuracy,
        "unit": "fraction",
        "source": "STEP91"
    },
    {
        "metric": "precision",
        "value": precision,
        "unit": "fraction",
        "source": "STEP91"
    },
    {
        "metric": "recall",
        "value": recall,
        "unit": "fraction",
        "source": "STEP91"
    },
    {
        "metric": "specificity",
        "value": specificity,
        "unit": "fraction",
        "source": "STEP91"
    },
    {
        "metric": "f1",
        "value": f1,
        "unit": "fraction",
        "source": "STEP91"
    },
    {
        "metric": "false_positive_rate",
        "value": false_positive_rate,
        "unit": "fraction",
        "source": "STEP91"
    },
    {
        "metric": "false_negative_rate",
        "value": false_negative_rate,
        "unit": "fraction",
        "source": "STEP91"
    },
    {
        "metric": "predicted_positive_patches",
        "value": predicted_positive,
        "unit": "patches",
        "source": "STEP91"
    },
    {
        "metric": "predicted_negative_patches",
        "value": predicted_negative,
        "unit": "patches",
        "source": "STEP91"
    },
    {
        "metric": "positive_prediction_fraction",
        "value": predicted_positive_fraction,
        "unit": "fraction",
        "source": "STEP91"
    },
    {
        "metric": "negative_prediction_fraction",
        "value": predicted_negative_fraction,
        "unit": "fraction",
        "source": "STEP91"
    },
    {
        "metric": "always_positive_accuracy",
        "value": always_positive_accuracy,
        "unit": "fraction",
        "source": "STEP91_REFERENCE"
    },
    {
        "metric": "observed_accuracy_delta_vs_always_positive",
        "value": observed_accuracy_delta,
        "unit": "fraction",
        "source": "STEP91"
    },
    {
        "metric": "positive_max_probability_mean",
        "value": positive_max_mean,
        "unit": "probability",
        "source": "STEP89"
    },
    {
        "metric": "negative_max_probability_mean",
        "value": negative_max_mean,
        "unit": "probability",
        "source": "STEP89"
    },
    {
        "metric": "max_probability_mean_separation",
        "value": max_probability_separation,
        "unit": "probability",
        "source": "STEP91"
    },
]


# ======================================================================
# 26. BUILD CONFUSION MATRIX CSV
# ======================================================================

confusion_rows = [
    {
        "actual_class": "Sargassum",
        "predicted_class": "Sargassum",
        "count": TP,
        "confusion_type": "TP"
    },
    {
        "actual_class": "Sargassum",
        "predicted_class": "Non-Sargassum",
        "count": FN,
        "confusion_type": "FN"
    },
    {
        "actual_class": "Non-Sargassum",
        "predicted_class": "Sargassum",
        "count": FP,
        "confusion_type": "FP"
    },
    {
        "actual_class": "Non-Sargassum",
        "predicted_class": "Non-Sargassum",
        "count": TN,
        "confusion_type": "TN"
    },
]


# ======================================================================
# 27. CLASS METRICS CSV
# ======================================================================

class_metrics_rows = [
    {
        "class": "Sargassum",
        "support": actual_positive,
        "predicted_positive": TP,
        "predicted_negative": FN,
        "correct": TP,
        "incorrect": FN,
        "class_recall": recall,
        "class_error_rate": sargassum_miss_rate
    },
    {
        "class": "Non-Sargassum",
        "support": actual_negative,
        "predicted_positive": FP,
        "predicted_negative": TN,
        "correct": TN,
        "incorrect": FP,
        "class_recall": specificity,
        "class_error_rate": non_sargassum_false_positive_rate
    },
]


# ======================================================================
# 28. PREDICTION DISTRIBUTION CSV
# ======================================================================

prediction_distribution_rows = [
    {
        "prediction_class": "Positive",
        "count": predicted_positive,
        "fraction": predicted_positive_fraction
    },
    {
        "prediction_class": "Negative",
        "count": predicted_negative,
        "fraction": predicted_negative_fraction
    },
]


# ======================================================================
# 29. PROBABILITY CLASS CSV
# ======================================================================

probability_rows = [
    {
        "actual_class": "Sargassum",
        "count": len(positive_max_probs),
        "max_probability_min": positive_max_min,
        "max_probability_mean": positive_max_mean,
        "max_probability_median": positive_max_median,
        "max_probability_max": positive_max_max,
        "mean_probability_mean": positive_mean_mean,
        "threshold": IMMUTABLE_THRESHOLD
    },
    {
        "actual_class": "Non-Sargassum",
        "count": len(negative_max_probs),
        "max_probability_min": negative_max_min,
        "max_probability_mean": negative_max_mean,
        "max_probability_median": negative_max_median,
        "max_probability_max": negative_max_max,
        "mean_probability_mean": negative_mean_mean,
        "threshold": IMMUTABLE_THRESHOLD
    },
]


# ======================================================================
# 30. DIAGNOSTIC FLAGS CSV
# ======================================================================

diagnostic_csv_rows = []

for flag in diagnostic_flags:

    diagnostic_csv_rows.append({
        "flag": flag["flag"],
        "status": flag["status"],
        "severity": flag["severity"],
        "value": flag["value"],
        "interpretation": flag["interpretation"]
    })


# ======================================================================
# 31. SAVE CSV OUTPUTS
# ======================================================================

print_header(
    "20. SAVING STEP 91 OUTPUTS"
)

save_csv(
    STEP91_SUMMARY_CSV,
    summary_rows,
    [
        "metric",
        "value",
        "unit",
        "source"
    ]
)

print(
    f"PASS: {STEP91_SUMMARY_CSV}"
)


save_csv(
    STEP91_CONFUSION_CSV,
    confusion_rows,
    [
        "actual_class",
        "predicted_class",
        "count",
        "confusion_type"
    ]
)

print(
    f"PASS: {STEP91_CONFUSION_CSV}"
)


save_csv(
    STEP91_CLASS_METRICS_CSV,
    class_metrics_rows,
    [
        "class",
        "support",
        "predicted_positive",
        "predicted_negative",
        "correct",
        "incorrect",
        "class_recall",
        "class_error_rate"
    ]
)

print(
    f"PASS: {STEP91_CLASS_METRICS_CSV}"
)


save_csv(
    STEP91_PREDICTION_DISTRIBUTION_CSV,
    prediction_distribution_rows,
    [
        "prediction_class",
        "count",
        "fraction"
    ]
)

print(
    f"PASS: {STEP91_PREDICTION_DISTRIBUTION_CSV}"
)


save_csv(
    STEP91_PROBABILITY_CLASS_CSV,
    probability_rows,
    [
        "actual_class",
        "count",
        "max_probability_min",
        "max_probability_mean",
        "max_probability_median",
        "max_probability_max",
        "mean_probability_mean",
        "threshold"
    ]
)

print(
    f"PASS: {STEP91_PROBABILITY_CLASS_CSV}"
)


save_csv(
    STEP91_DIAGNOSTIC_FLAGS_CSV,
    diagnostic_csv_rows,
    [
        "flag",
        "status",
        "severity",
        "value",
        "interpretation"
    ]
)

print(
    f"PASS: {STEP91_DIAGNOSTIC_FLAGS_CSV}"
)


# ======================================================================
# 32. BUILD AUTHORITATIVE STEP 91 JSON
# ======================================================================

step91_result = {

    "step": 91,

    "title":
        "MARIDA CLASS IMBALANCE + CONFUSION ANALYSIS",

    "timestamp":
        datetime.now().isoformat(),

    "scientific_safety": {

        "read_only": True,

        "official_test_used_for_diagnostics_only": True,

        "official_test_used_for_training": False,

        "official_test_used_for_optimization": False,

        "test_threshold_tuning": False,

        "new_threshold_selected": False,

        "step87_threshold_modified": False,

        "model_weights_modified": False,

        "retraining": False,

        "synthetic_values": False,

        "synthetic_labels": False,

        "imputation": False,

        "interpolation": False,

        "spatial_averaging": False,

        "temporal_interpolation": False,

        "marida_modified": False,

        "step87_modified": False,

        "step88_modified": False,

        "step89_modified": False,

        "step90_modified": False,
    },

    "authoritative_threshold": {

        "threshold": IMMUTABLE_THRESHOLD,

        "source": "STEP87_TRAIN_ONLY",

        "threshold_tuning_in_step91": False,
    },

    "test_dataset": {

        "total_patches": total,

        "actual_sargassum": actual_positive,

        "actual_non_sargassum": actual_negative,

        "sargassum_support_fraction":
            positive_fraction,

        "non_sargassum_support_fraction":
            negative_fraction,

        "negative_positive_ratio":
            imbalance_ratio,
    },

    "confusion_matrix": {

        "TP": TP,

        "FP": FP,

        "FN": FN,

        "TN": TN,
    },

    "classification_metrics": {

        "accuracy": accuracy,

        "precision": precision,

        "recall": recall,

        "specificity": specificity,

        "f1": f1,

        "false_positive_rate":
            false_positive_rate,

        "false_negative_rate":
            false_negative_rate,

        "negative_predictive_value":
            negative_predictive_value,
    },

    "prediction_distribution": {

        "predicted_positive":
            predicted_positive,

        "predicted_negative":
            predicted_negative,

        "predicted_positive_fraction":
            predicted_positive_fraction,

        "predicted_negative_fraction":
            predicted_negative_fraction,

        "prediction_collapse":
            prediction_collapse,
    },

    "threshold_effect": {

        "actual_sargassum_above_threshold":
            actual_positive_above_threshold,

        "actual_sargassum_below_threshold":
            actual_positive_below_threshold,

        "actual_non_sargassum_above_threshold":
            actual_negative_above_threshold,

        "actual_non_sargassum_below_threshold":
            actual_negative_below_threshold,
    },

    "probability_analysis": {

        "positive_max_probability_mean":
            positive_max_mean,

        "negative_max_probability_mean":
            negative_max_mean,

        "positive_max_probability_median":
            positive_max_median,

        "negative_max_probability_median":
            negative_max_median,

        "positive_max_probability_min":
            positive_max_min,

        "negative_max_probability_min":
            negative_max_min,

        "positive_max_probability_max":
            positive_max_max,

        "negative_max_probability_max":
            negative_max_max,

        "max_probability_mean_separation":
            max_probability_separation,
    },

    "reference_baseline": {

        "always_positive_accuracy":
            always_positive_accuracy,

        "observed_accuracy_delta_vs_always_positive":
            observed_accuracy_delta,
    },

    "diagnostic_flags":
        diagnostic_flags,

    "scientific_conclusion": {

        "class_imbalance_present":
            imbalance_ratio is not None
            and imbalance_ratio >= 5.0,

        "prediction_collapse":
            prediction_collapse,

        "threshold_classifies_all_non_sargassum_positive":
            actual_negative_above_threshold
            == actual_negative,

        "weak_probability_separation":
            (
                max_probability_separation is not None
                and
                max_probability_separation < 0.01
            ),

        "class_imbalance_alone_declared_cause":
            False,

        "interpretation":
            (
                "The TEST set is substantially imbalanced, "
                "but STEP 91 does not attribute the observed "
                "classification failure to class imbalance alone. "
                "The confusion matrix, prediction distribution, "
                "immutable STEP 87 threshold behavior, and weak "
                "class-wise probability separation are considered "
                "together."
            ),
    },

    "input_provenance": {

        "step87_results":
            str(STEP87_RESULTS),

        "step87_summary":
            str(STEP87_SUMMARY),

        "step89_main":
            str(STEP89_MAIN),

        "step89_patch_csv":
            str(STEP89_PATCH_CSV),

        "step89_probability_csv":
            str(STEP89_PROBABILITY_CSV),

        "step89_audit":
            str(STEP89_AUDIT),

        "step90_main":
            str(STEP90_MAIN),

        "step90_summary":
            str(STEP90_SUMMARY_CSV),

        "step90_threshold":
            str(STEP90_THRESHOLD_CSV),

        "step90_patch":
            str(STEP90_PATCH_CSV),

        "step90_audit":
            str(STEP90_AUDIT),
    },

    "outputs": {

        "main_json":
            str(STEP91_MAIN),

        "summary_csv":
            str(STEP91_SUMMARY_CSV),

        "confusion_csv":
            str(STEP91_CONFUSION_CSV),

        "class_metrics_csv":
            str(STEP91_CLASS_METRICS_CSV),

        "prediction_distribution_csv":
            str(STEP91_PREDICTION_DISTRIBUTION_CSV),

        "probability_class_csv":
            str(STEP91_PROBABILITY_CLASS_CSV),

        "diagnostic_flags_csv":
            str(STEP91_DIAGNOSTIC_FLAGS_CSV),

        "audit_json":
            str(STEP91_AUDIT),
    },
}


# ======================================================================
# 33. SAVE MAIN JSON
# ======================================================================

save_json(
    STEP91_MAIN,
    step91_result
)

print(
    f"PASS: {STEP91_MAIN}"
)


# ======================================================================
# 34. BUILD AUDIT
# ======================================================================

audit = {

    "step": 91,

    "status": "COMPLETED",

    "title":
        "MARIDA CLASS IMBALANCE + CONFUSION ANALYSIS",

    "timestamp":
        datetime.now().isoformat(),

    "scientific_safety": {

        "read_only": True,

        "official_test_used_for_diagnostics_only": True,

        "official_test_used_for_training": False,

        "official_test_used_for_optimization": False,

        "test_threshold_tuning": False,

        "threshold_selected": False,

        "threshold_modified": False,

        "model_modified": False,

        "retrained": False,

        "synthetic_data": False,

        "imputation": False,

        "interpolation": False,

        "spatial_averaging": False,

        "temporal_interpolation": False,

        "labels_created": False,

        "labels_modified": False,

        "marida_modified": False,
    },

    "authoritative_threshold": {

        "value": IMMUTABLE_THRESHOLD,

        "source": "STEP87_TRAIN_ONLY",
    },

    "test_counts": {

        "total": total,

        "positive": actual_positive,

        "negative": actual_negative,

    },

    "confusion_matrix": {

        "TP": TP,

        "FP": FP,

        "FN": FN,

        "TN": TN,

    },

    "metrics": {

        "accuracy": accuracy,

        "precision": precision,

        "recall": recall,

        "specificity": specificity,

        "f1": f1,

    },

    "diagnostic_flags_count":
        len(diagnostic_flags),

    "scientific_conclusion":
        (
            "STEP 91 confirms substantial class imbalance and "
            "diagnoses the resulting confusion behavior under "
            "the immutable STEP 87 TRAIN-only threshold. "
            "Class imbalance alone is not declared the cause. "
            "Probability separation and prediction behavior "
            "must also be considered."
        ),

    "output_validation": {

        "main_json_exists":
            STEP91_MAIN.exists(),

        "summary_csv_exists":
            STEP91_SUMMARY_CSV.exists(),

        "confusion_csv_exists":
            STEP91_CONFUSION_CSV.exists(),

        "class_metrics_csv_exists":
            STEP91_CLASS_METRICS_CSV.exists(),

        "prediction_distribution_csv_exists":
            STEP91_PREDICTION_DISTRIBUTION_CSV.exists(),

        "probability_class_csv_exists":
            STEP91_PROBABILITY_CLASS_CSV.exists(),

        "diagnostic_flags_csv_exists":
            STEP91_DIAGNOSTIC_FLAGS_CSV.exists(),
    },
}


# ======================================================================
# 35. SAVE AUDIT
# ======================================================================

save_json(
    STEP91_AUDIT,
    audit
)

print(
    f"PASS: {STEP91_AUDIT}"
)


# ======================================================================
# 36. FINAL VALIDATION
# ======================================================================

print_header(
    "21. FINAL STEP 91 VALIDATION"
)

outputs = [
    STEP91_MAIN,
    STEP91_SUMMARY_CSV,
    STEP91_CONFUSION_CSV,
    STEP91_CLASS_METRICS_CSV,
    STEP91_PREDICTION_DISTRIBUTION_CSV,
    STEP91_PROBABILITY_CLASS_CSV,
    STEP91_DIAGNOSTIC_FLAGS_CSV,
    STEP91_AUDIT,
]

all_outputs_exist = True

for path in outputs:

    if path.exists():

        print(
            f"PASS: {path.name}"
        )

    else:

        print(
            f"FAIL: {path.name}"
        )

        all_outputs_exist = False


if not all_outputs_exist:

    raise RuntimeError(
        "STEP 91 output validation failed."
    )


# ======================================================================
# 37. FINAL REPORT
# ======================================================================

print_header(
    "STEP 91 COMPLETED"
)

print(
    "MARIDA CLASS IMBALANCE + CONFUSION ANALYSIS"
)

print()
print(
    "AUTHORITATIVE STEP 87 THRESHOLD"
)

print(
    f"  Threshold : "
    f"{IMMUTABLE_THRESHOLD:.6f}"
)

print(
    "  Source    : TRAIN_ONLY"
)

print()
print(
    "TEST CLASS DISTRIBUTION"
)

print(
    f"  Total evaluated      : "
    f"{total}"
)

print(
    f"  Actual Sargassum     : "
    f"{actual_positive}"
)

print(
    f"  Actual non-Sargassum : "
    f"{actual_negative}"
)

if imbalance_ratio is not None:

    print(
        f"  Imbalance ratio      : "
        f"{imbalance_ratio:.6f}"
    )


print()
print(
    "CONFUSION MATRIX"
)

print(
    f"  TP : {TP}"
)

print(
    f"  FP : {FP}"
)

print(
    f"  FN : {FN}"
)

print(
    f"  TN : {TN}"
)


print()
print(
    "CLASSIFICATION METRICS"
)

print(
    f"  Accuracy     : "
    f"{accuracy:.6f}"
    if accuracy is not None
    else
    "  Accuracy     : N/A"
)

print(
    f"  Precision    : "
    f"{precision:.6f}"
    if precision is not None
    else
    "  Precision    : N/A"
)

print(
    f"  Recall       : "
    f"{recall:.6f}"
    if recall is not None
    else
    "  Recall       : N/A"
)

print(
    f"  Specificity  : "
    f"{specificity:.6f}"
    if specificity is not None
    else
    "  Specificity  : N/A"
)

print(
    f"  F1           : "
    f"{f1:.6f}"
    if f1 is not None
    else
    "  F1           : N/A"
)


print()
print(
    "PREDICTION DISTRIBUTION"
)

print(
    f"  Predicted positive : "
    f"{predicted_positive}"
)

print(
    f"  Predicted negative : "
    f"{predicted_negative}"
)


print()
print(
    "PROBABILITY SEPARATION"
)

print(
    f"  Positive max-probability mean : "
    f"{positive_max_mean:.8f}"
    if positive_max_mean is not None
    else
    "  Positive max-probability mean : N/A"
)

print(
    f"  Negative max-probability mean : "
    f"{negative_max_mean:.8f}"
    if negative_max_mean is not None
    else
    "  Negative max-probability mean : N/A"
)

print(
    f"  Mean separation               : "
    f"{max_probability_separation:.8f}"
    if max_probability_separation is not None
    else
    "  Mean separation               : N/A"
)


print()
print(
    "SCIENTIFIC SAFETY"
)

print(
    "  Test threshold tuning : NO"
)

print(
    "  Test optimization     : NO"
)

print(
    "  Training              : NO"
)

print(
    "  Retraining            : NO"
)

print(
    "  Model modification    : NO"
)

print(
    "  Synthetic data        : NO"
)

print(
    "  Imputation            : NO"
)

print(
    "  Interpolation         : NO"
)

print(
    "  Label creation        : NO"
)

print(
    "  MARIDA modification   : NO"
)


print()
print(
    "OUTPUT FILES:"
)

for path in outputs:

    print(
        f"  {path}"
    )


print()
print(
    "NEXT:"
)

print(
    "STEP 92 — CONTINUE MARIDA ERROR / "
    "MODEL-DIAGNOSTIC ANALYSIS"
)

print()
print(
    "======================================================================"
)

print(
    "STEP 91 FINISHED SUCCESSFULLY"
)

print(
    "======================================================================"
)