"""
======================================================================
SARGAWATCH STEP 92
MARIDA MODEL ERROR PATTERN ANALYSIS
======================================================================

PURPOSE
-------
Perform a read-only diagnostic analysis of the official MARIDA TEST
patch-level classification results.

STEP 92 CONTINUES FROM:

    STEP 87:
        Authoritative TRAIN-only threshold and provenance

    STEP 89:
        Official MARIDA TEST patch-level results

    STEP 90:
        Probability distribution analysis

    STEP 91:
        Class imbalance + confusion analysis

SCIENTIFIC OBJECTIVE
--------------------
Determine where the observed MARIDA classification errors occur
within the probability and prediction space.

STEP 92 ANALYZES:

    1. True positives
    2. False positives
    3. False negatives
    4. True negatives
    5. Error frequency by probability range
    6. Error behavior relative to the immutable STEP 87 threshold
    7. False-positive probability behavior
    8. False-negative probability behavior
    9. Difference between argmax and threshold predictions
   10. Whether errors indicate:
           - threshold-region ambiguity
           - weak probability separation
           - systematic positive prediction behavior
           - systematic negative prediction behavior
           - other observable error patterns

IMPORTANT
---------
STEP 92 DOES NOT:

    - retrain the model
    - modify model weights
    - modify MARIDA
    - modify STEP 87
    - modify STEP 88
    - modify STEP 89
    - modify STEP 90
    - modify STEP 91
    - select a new threshold
    - tune a threshold
    - optimize TEST F1
    - optimize TEST accuracy
    - create labels
    - create synthetic data
    - impute values
    - interpolate values
    - perform spatial averaging
    - perform temporal interpolation
    - change the official TEST set

SCIENTIFIC SAFETY PRINCIPLE
---------------------------
STEP 92 only diagnoses the behavior already produced by the
authoritative evaluation pipeline.

No corrective action is performed in STEP 92.
======================================================================
"""

from pathlib import Path
import csv
import json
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
STEP92_DIR = PROCESSED_DIR / "step92_marida"

STEP92_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ======================================================================
# STEP 87 INPUTS
# ======================================================================

STEP87_RESULTS = (
    STEP87_DIR /
    "step87_sargassum_learning_results.json"
)

STEP87_SUMMARY = (
    STEP87_DIR /
    "step87_learning_summary.json"
)


# ======================================================================
# STEP 89 INPUTS
# ======================================================================

STEP89_MAIN = (
    STEP89_DIR /
    "step89_marida_test_error_analysis.json"
)

STEP89_PATCH_CSV = (
    STEP89_DIR /
    "step89_patch_error_analysis.csv"
)

STEP89_AUDIT = (
    STEP89_DIR /
    "step89_test_error_analysis_audit.json"
)


# ======================================================================
# STEP 90 INPUTS
# ======================================================================

STEP90_MAIN = (
    STEP90_DIR /
    "step90_marida_probability_distribution_analysis.json"
)

STEP90_AUDIT = (
    STEP90_DIR /
    "step90_audit.json"
)


# ======================================================================
# STEP 91 INPUT
# ======================================================================

STEP91_MAIN = (
    STEP91_DIR /
    "step91_marida_class_imbalance_confusion_analysis.json"
)

STEP91_AUDIT = (
    STEP91_DIR /
    "step91_audit.json"
)


# ======================================================================
# STEP 92 OUTPUTS
# ======================================================================

STEP92_MAIN = (
    STEP92_DIR /
    "step92_marida_model_error_pattern_analysis.json"
)

STEP92_SUMMARY_CSV = (
    STEP92_DIR /
    "step92_error_pattern_summary.csv"
)

STEP92_PROBABILITY_RANGE_CSV = (
    STEP92_DIR /
    "step92_error_by_probability_range.csv"
)

STEP92_PREDICTION_TYPE_CSV = (
    STEP92_DIR /
    "step92_error_by_prediction_type.csv"
)

STEP92_AUDIT = (
    STEP92_DIR /
    "step92_audit.json"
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
    with open(
        path,
        "r",
        encoding="utf-8"
    ) as f:
        return json.load(f)


def save_json(path, data):
    with open(
        path,
        "w",
        encoding="utf-8"
    ) as f:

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
        if value is None:
            return None

        text = str(value).strip()

        if text == "":
            return None

        return float(text)

    except Exception:

        return None


def safe_int(value):

    try:
        if value is None:
            return None

        return int(float(value))

    except Exception:

        return None


def normalize_bool(value):

    if isinstance(value, bool):
        return value

    if isinstance(value, (int, float)):

        if value == 1:
            return True

        if value == 0:
            return False

    if isinstance(value, str):

        text = value.strip().lower()

        if text in {
            "true",
            "1",
            "yes",
            "positive",
            "present",
            "sargassum",
            "sargassum_present",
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
            "non_sargassum_present",
        }:

            return False

    return None


def safe_ratio(a, b):

    if b is None:
        return None

    if b == 0:
        return None

    return a / b


def mean(values):

    cleaned = [
        float(v)
        for v in values
        if v is not None
    ]

    if not cleaned:
        return None

    return sum(cleaned) / len(cleaned)


def median(values):

    cleaned = sorted(
        float(v)
        for v in values
        if v is not None
    )

    if not cleaned:
        return None

    n = len(cleaned)

    if n % 2 == 1:

        return cleaned[n // 2]

    return (
        cleaned[n // 2 - 1]
        +
        cleaned[n // 2]
    ) / 2.0


def minimum(values):

    cleaned = [
        float(v)
        for v in values
        if v is not None
    ]

    if not cleaned:
        return None

    return min(cleaned)


def maximum(values):

    cleaned = [
        float(v)
        for v in values
        if v is not None
    ]

    if not cleaned:
        return None

    return max(cleaned)


def find_value_recursive(obj, candidate_keys):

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


def classify_error(actual, predicted):

    if actual is True and predicted is True:

        return "TP"

    if actual is False and predicted is True:

        return "FP"

    if actual is True and predicted is False:

        return "FN"

    if actual is False and predicted is False:

        return "TN"

    return "UNKNOWN"


def probability_range(probability):

    if probability is None:
        return "UNKNOWN"

    if probability < 0.10:
        return "0.00-0.09"

    if probability < 0.20:
        return "0.10-0.19"

    if probability < 0.30:
        return "0.20-0.29"

    if probability < 0.40:
        return "0.30-0.39"

    if probability < 0.50:
        return "0.40-0.49"

    if probability < 0.60:
        return "0.50-0.59"

    if probability < 0.70:
        return "0.60-0.69"

    if probability < 0.80:
        return "0.70-0.79"

    if probability < 0.90:
        return "0.80-0.89"

    return "0.90-1.00"


def threshold_region(probability, threshold):

    if probability is None:
        return "UNKNOWN"

    if threshold is None:
        return "UNKNOWN"

    distance = abs(
        probability - threshold
    )

    if distance <= 0.05:
        return "WITHIN_0.05"

    if distance <= 0.10:
        return "WITHIN_0.10"

    return "MORE_THAN_0.10"


def prediction_relation(
    predicted_threshold,
    predicted_argmax
):

    if (
        predicted_threshold is None
        or predicted_argmax is None
    ):

        return "UNKNOWN"

    if predicted_threshold == predicted_argmax:

        return "AGREE"

    return "DISAGREE"


# ======================================================================
# 1. SCIENTIFIC SAFETY HEADER
# ======================================================================

print_header(
    "SARGAWATCH STEP 92"
)

print(
    "MARIDA MODEL ERROR PATTERN ANALYSIS"
)

print()
print(
    "======================================================================"
)

print(
    "SCIENTIFIC SAFETY MODE"
)

print(
    "======================================================================"
)

print(
    "  READ-ONLY ANALYSIS"
)

print(
    "  STEP 87 AUTHORITATIVE RESULTS PRESERVED"
)

print(
    "  STEP 89 OFFICIAL TEST RESULTS USED FOR DIAGNOSTICS ONLY"
)

print(
    "  STEP 90 RESULTS USED FOR PROVENANCE"
)

print(
    "  STEP 91 RESULTS USED FOR PROVENANCE"
)

print(
    "  OFFICIAL TEST NOT USED FOR TRAINING"
)

print(
    "  OFFICIAL TEST NOT USED FOR OPTIMIZATION"
)

print(
    "  NO TEST THRESHOLD TUNING"
)

print(
    "  NO NEW THRESHOLD SELECTION"
)

print(
    "  STEP 87 TRAIN-ONLY THRESHOLD PRESERVED"
)

print(
    "  NO MODEL WEIGHT CHANGES"
)

print(
    "  NO RETRAINING"
)

print(
    "  NO SYNTHETIC VALUES"
)

print(
    "  NO SYNTHETIC LABELS"
)

print(
    "  NO IMPUTATION"
)

print(
    "  NO INTERPOLATION"
)

print(
    "  NO SPATIAL AVERAGING"
)

print(
    "  NO TEMPORAL INTERPOLATION"
)

print(
    "  NO MARIDA MODIFICATION"
)

print(
    "  NO PREVIOUS STEP MODIFICATION"
)


# ======================================================================
# 2. CHECK REQUIRED INPUTS
# ======================================================================

print_header(
    "1. CHECKING REQUIRED INPUTS"
)

required_inputs = {

    "STEP87_RESULTS":
        STEP87_RESULTS,

    "STEP87_SUMMARY":
        STEP87_SUMMARY,

    "STEP89_MAIN":
        STEP89_MAIN,

    "STEP89_PATCH_CSV":
        STEP89_PATCH_CSV,

    "STEP89_AUDIT":
        STEP89_AUDIT,

    "STEP90_MAIN":
        STEP90_MAIN,

    "STEP90_AUDIT":
        STEP90_AUDIT,

    "STEP91_MAIN":
        STEP91_MAIN,

    "STEP91_AUDIT":
        STEP91_AUDIT,
}

missing = []

for name, path in required_inputs.items():

    if path.exists():

        print(
            f"PASS: {name}"
        )

        print(
            f"  {path}"
        )

    else:

        print(
            f"FAIL: {name}"
        )

        print(
            f"  Missing: {path}"
        )

        missing.append(name)


if missing:

    raise FileNotFoundError(
        "Required STEP 92 inputs missing: "
        +
        ", ".join(missing)
    )


print()
print(
    "PASS: All required STEP 92 inputs found."
)


# ======================================================================
# 3. LOAD STEP 87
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
# 4. VERIFY STEP 87 THRESHOLD
# ======================================================================

print_header(
    "3. VERIFYING STEP 87 TRAIN-ONLY THRESHOLD"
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
    f"STEP87_RESULTS threshold : "
    f"{threshold_a:.8f}"
)

print(
    f"STEP87_SUMMARY threshold : "
    f"{threshold_b:.8f}"
)

if abs(threshold_a - threshold_b) > 1e-12:

    raise ValueError(
        "STEP 87 threshold mismatch."
    )


IMMUTABLE_THRESHOLD = threshold_a

print()
print(
    f"IMMUTABLE STEP 87 THRESHOLD : "
    f"{IMMUTABLE_THRESHOLD:.8f}"
)

print(
    "Threshold source : TRAIN_ONLY"
)

print(
    "Threshold tuning in STEP 92 : NO"
)

print()
print(
    "PASS: STEP 87 authoritative threshold verified."
)


# ======================================================================
# 5. LOAD STEP 89
# ======================================================================

print_header(
    "4. LOADING STEP 89 OFFICIAL TEST RESULTS"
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
# 6. LOAD STEP 90
# ======================================================================

print_header(
    "5. LOADING STEP 90 PROBABILITY ANALYSIS"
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
# 7. LOAD STEP 91
# ======================================================================

print_header(
    "6. LOADING STEP 91 CONFUSION ANALYSIS"
)

step91_main = load_json(
    STEP91_MAIN
)

step91_audit = load_json(
    STEP91_AUDIT
)

print(
    "PASS: STEP 91 main analysis loaded."
)

print(
    "PASS: STEP 91 audit loaded."
)


# ======================================================================
# 8. VERIFY AUDITS
# ======================================================================

print_header(
    "7. VERIFYING PREVIOUS STEP PROVENANCE"
)

step89_status = find_value_recursive(
    step89_audit,
    [
        "status",
        "audit_status",
    ]
)

step90_status = find_value_recursive(
    step90_audit,
    [
        "status",
        "audit_status",
    ]
)

step91_status = find_value_recursive(
    step91_audit,
    [
        "status",
        "audit_status",
    ]
)

print(
    f"STEP 89 audit status : {step89_status}"
)

print(
    f"STEP 90 audit status : {step90_status}"
)

print(
    f"STEP 91 audit status : {step91_status}"
)

print()
print(
    "PASS: Previous diagnostic provenance loaded."
)


# ======================================================================
# 9. LOAD STEP 89 PATCH DATA
# ======================================================================

print_header(
    "8. LOADING STEP 89 PATCH-LEVEL DATA"
)

with open(
    STEP89_PATCH_CSV,
    "r",
    encoding="utf-8-sig",
    newline=""
) as f:

    reader = csv.DictReader(f)

    step89_rows = list(reader)

    step89_fieldnames = (
        reader.fieldnames
        if reader.fieldnames is not None
        else []
    )


print(
    f"STEP 89 patch rows : "
    f"{len(step89_rows)}"
)

if not step89_rows:

    raise ValueError(
        "STEP 89 patch CSV is empty."
    )


print()
print(
    "STEP 89 patch columns:"
)

for column in step89_fieldnames:

    print(
        f"  {column}"
    )


# ======================================================================
# 10. VALIDATE REQUIRED COLUMNS
# ======================================================================

print_header(
    "9. VALIDATING STEP 89 CLASSIFICATION COLUMNS"
)

required_columns = [

    "actual_sargassum_present",

    "predicted_sargassum_present_hard_argmax",

    "predicted_sargassum_present_probability_threshold",

    "max_sargassum_probability",

    "mean_sargassum_probability",
]

missing_columns = [

    column

    for column in required_columns

    if column not in step89_fieldnames
]


if missing_columns:

    raise ValueError(
        "Missing required STEP 89 columns: "
        +
        ", ".join(missing_columns)
    )


print(
    "PASS: Required STEP 89 classification "
    "columns validated."
)


# ======================================================================
# 11. PARSE PATCH DATA
# ======================================================================

print_header(
    "10. PARSING TEST ERROR PATTERNS"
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
            "reason":
                "Invalid probability-threshold prediction"
        })

        continue

    error_type = classify_error(
        actual,
        predicted_threshold
    )

    parsed_rows.append({

        "row_index":
            index,

        "actual":
            actual,

        "predicted_threshold":
            predicted_threshold,

        "predicted_argmax":
            predicted_argmax,

        "max_probability":
            max_probability,

        "mean_probability":
            mean_probability,

        "error_type":
            error_type,

        "probability_range":
            probability_range(
                max_probability
            ),

        "threshold_region":
            threshold_region(
                max_probability,
                IMMUTABLE_THRESHOLD
            ),

        "prediction_relation":
            prediction_relation(
                predicted_threshold,
                predicted_argmax
            ),

        "threshold_distance":
            (
                abs(
                    max_probability
                    -
                    IMMUTABLE_THRESHOLD
                )
                if max_probability is not None
                else None
            ),
    })


if invalid_rows:

    print(
        f"WARNING: Invalid rows excluded : "
        f"{len(invalid_rows)}"
    )

else:

    print(
        "PASS: All patch classifications parsed."
    )


total = len(parsed_rows)

if total == 0:

    raise ValueError(
        "No valid patch classifications available."
    )


# ======================================================================
# 12. CONFUSION MATRIX
# ======================================================================

print_header(
    "11. CONFUSION MATRIX"
)

TP = sum(
    1
    for row in parsed_rows
    if row["error_type"] == "TP"
)

FP = sum(
    1
    for row in parsed_rows
    if row["error_type"] == "FP"
)

FN = sum(
    1
    for row in parsed_rows
    if row["error_type"] == "FN"
)

TN = sum(
    1
    for row in parsed_rows
    if row["error_type"] == "TN"
)


print(
    f"TP : {TP}"
)

print(
    f"FP : {FP}"
)

print(
    f"FN : {FN}"
)

print(
    f"TN : {TN}"
)


# ======================================================================
# 13. ACTUAL CLASS COUNTS
# ======================================================================

print_header(
    "12. ACTUAL CLASS DISTRIBUTION"
)

actual_positive = sum(
    1
    for row in parsed_rows
    if row["actual"] is True
)

actual_negative = sum(
    1
    for row in parsed_rows
    if row["actual"] is False
)


print(
    f"Actual Sargassum     : "
    f"{actual_positive}"
)

print(
    f"Actual non-Sargassum : "
    f"{actual_negative}"
)


# ======================================================================
# 14. ERROR COUNTS
# ======================================================================

print_header(
    "13. ERROR DISTRIBUTION"
)

total_errors = FP + FN

error_fraction = safe_ratio(
    total_errors,
    total
)

false_positive_fraction = safe_ratio(
    FP,
    total
)

false_negative_fraction = safe_ratio(
    FN,
    total
)


print(
    f"Total errors          : {total_errors}"
)

print(
    f"False positives       : {FP}"
)

print(
    f"False negatives       : {FN}"
)

print(
    f"Error fraction        : "
    f"{error_fraction:.8f}"
    if error_fraction is not None
    else
    "Error fraction        : N/A"
)


# ======================================================================
# 15. PROBABILITY STATISTICS BY ERROR TYPE
# ======================================================================

print_header(
    "14. PROBABILITY STATISTICS BY ERROR TYPE"
)

tp_probabilities = [
    row["max_probability"]
    for row in parsed_rows
    if row["error_type"] == "TP"
    and row["max_probability"] is not None
]

fp_probabilities = [
    row["max_probability"]
    for row in parsed_rows
    if row["error_type"] == "FP"
    and row["max_probability"] is not None
]

fn_probabilities = [
    row["max_probability"]
    for row in parsed_rows
    if row["error_type"] == "FN"
    and row["max_probability"] is not None
]

tn_probabilities = [
    row["max_probability"]
    for row in parsed_rows
    if row["error_type"] == "TN"
    and row["max_probability"] is not None
]


tp_mean_probability = mean(
    tp_probabilities
)

fp_mean_probability = mean(
    fp_probabilities
)

fn_mean_probability = mean(
    fn_probabilities
)

tn_mean_probability = mean(
    tn_probabilities
)


tp_median_probability = median(
    tp_probabilities
)

fp_median_probability = median(
    fp_probabilities
)

fn_median_probability = median(
    fn_probabilities
)

tn_median_probability = median(
    tn_probabilities
)


print()
print(
    "TRUE POSITIVES"
)

print(
    f"  Count  : {len(tp_probabilities)}"
)

print(
    f"  Mean   : "
    f"{tp_mean_probability:.8f}"
    if tp_mean_probability is not None
    else
    "  Mean   : N/A"
)

print(
    f"  Median : "
    f"{tp_median_probability:.8f}"
    if tp_median_probability is not None
    else
    "  Median : N/A"
)


print()
print(
    "FALSE POSITIVES"
)

print(
    f"  Count  : {len(fp_probabilities)}"
)

print(
    f"  Mean   : "
    f"{fp_mean_probability:.8f}"
    if fp_mean_probability is not None
    else
    "  Mean   : N/A"
)

print(
    f"  Median : "
    f"{fp_median_probability:.8f}"
    if fp_median_probability is not None
    else
    "  Median : N/A"
)


print()
print(
    "FALSE NEGATIVES"
)

print(
    f"  Count  : {len(fn_probabilities)}"
)

print(
    f"  Mean   : "
    f"{fn_mean_probability:.8f}"
    if fn_mean_probability is not None
    else
    "  Mean   : N/A"
)

print(
    f"  Median : "
    f"{fn_median_probability:.8f}"
    if fn_median_probability is not None
    else
    "  Median : N/A"
)


print()
print(
    "TRUE NEGATIVES"
)

print(
    f"  Count  : {len(tn_probabilities)}"
)

print(
    f"  Mean   : "
    f"{tn_mean_probability:.8f}"
    if tn_mean_probability is not None
    else
    "  Mean   : N/A"
)

print(
    f"  Median : "
    f"{tn_median_probability:.8f}"
    if tn_median_probability is not None
    else
    "  Median : N/A"
)


# ======================================================================
# 16. ERROR PROBABILITY RELATION TO THRESHOLD
# ======================================================================

print_header(
    "15. ERROR DISTANCE FROM IMMUTABLE THRESHOLD"
)

error_rows = [
    row
    for row in parsed_rows
    if row["error_type"] in {
        "FP",
        "FN"
    }
]

error_distances = [
    row["threshold_distance"]
    for row in error_rows
    if row["threshold_distance"] is not None
]

mean_error_threshold_distance = mean(
    error_distances
)

median_error_threshold_distance = median(
    error_distances
)

print(
    f"Total error rows : "
    f"{len(error_rows)}"
)

print(
    f"Mean absolute distance from threshold : "
    f"{mean_error_threshold_distance:.8f}"
    if mean_error_threshold_distance is not None
    else
    "Mean absolute distance from threshold : N/A"
)

print(
    f"Median absolute distance from threshold : "
    f"{median_error_threshold_distance:.8f}"
    if median_error_threshold_distance is not None
    else
    "Median absolute distance from threshold : N/A"
)


# ======================================================================
# 17. ERRORS NEAR THRESHOLD
# ======================================================================

print_header(
    "16. THRESHOLD-REGION ERROR ANALYSIS"
)

errors_within_005 = sum(
    1
    for row in error_rows
    if row["threshold_distance"] is not None
    and row["threshold_distance"] <= 0.05
)

errors_within_010 = sum(
    1
    for row in error_rows
    if row["threshold_distance"] is not None
    and row["threshold_distance"] <= 0.10
)

errors_more_than_010 = sum(
    1
    for row in error_rows
    if row["threshold_distance"] is not None
    and row["threshold_distance"] > 0.10
)


error_near_threshold_fraction = safe_ratio(
    errors_within_005,
    len(error_rows)
)

error_within_010_fraction = safe_ratio(
    errors_within_010,
    len(error_rows)
)

error_far_threshold_fraction = safe_ratio(
    errors_more_than_010,
    len(error_rows)
)


print(
    f"Errors within ±0.05 threshold : "
    f"{errors_within_005}"
)

print(
    f"Errors within ±0.10 threshold : "
    f"{errors_within_010}"
)

print(
    f"Errors >0.10 from threshold   : "
    f"{errors_more_than_010}"
)

print()

print(
    f"Fraction errors within ±0.05 : "
    f"{error_near_threshold_fraction:.8f}"
    if error_near_threshold_fraction is not None
    else
    "Fraction errors within ±0.05 : N/A"
)

print(
    f"Fraction errors within ±0.10 : "
    f"{error_within_010_fraction:.8f}"
    if error_within_010_fraction is not None
    else
    "Fraction errors within ±0.10 : N/A"
)

print(
    f"Fraction errors >0.10 away   : "
    f"{error_far_threshold_fraction:.8f}"
    if error_far_threshold_fraction is not None
    else
    "Fraction errors >0.10 away   : N/A"
)


# ======================================================================
# 18. FALSE POSITIVE ANALYSIS
# ======================================================================

print_header(
    "17. FALSE-POSITIVE ANALYSIS"
)

fp_near_threshold = sum(
    1
    for row in parsed_rows
    if row["error_type"] == "FP"
    and row["threshold_distance"] is not None
    and row["threshold_distance"] <= 0.05
)

fp_far_above_threshold = sum(
    1
    for row in parsed_rows
    if row["error_type"] == "FP"
    and row["max_probability"] is not None
    and row["max_probability"]
        > IMMUTABLE_THRESHOLD + 0.10
)

fp_fraction_near_threshold = safe_ratio(
    fp_near_threshold,
    FP
)

fp_fraction_far_above = safe_ratio(
    fp_far_above_threshold,
    FP
)


print(
    f"False positives                     : "
    f"{FP}"
)

print(
    f"FP within ±0.05 threshold           : "
    f"{fp_near_threshold}"
)

print(
    f"FP >0.10 above threshold            : "
    f"{fp_far_above_threshold}"
)

print()

print(
    f"Fraction FP within ±0.05            : "
    f"{fp_fraction_near_threshold:.8f}"
    if fp_fraction_near_threshold is not None
    else
    "Fraction FP within ±0.05            : N/A"
)

print(
    f"Fraction FP >0.10 above threshold   : "
    f"{fp_fraction_far_above:.8f}"
    if fp_fraction_far_above is not None
    else
    "Fraction FP >0.10 above threshold   : N/A"
)


# ======================================================================
# 19. FALSE NEGATIVE ANALYSIS
# ======================================================================

print_header(
    "18. FALSE-NEGATIVE ANALYSIS"
)

fn_near_threshold = sum(
    1
    for row in parsed_rows
    if row["error_type"] == "FN"
    and row["threshold_distance"] is not None
    and row["threshold_distance"] <= 0.05
)

fn_far_below_threshold = sum(
    1
    for row in parsed_rows
    if row["error_type"] == "FN"
    and row["max_probability"] is not None
    and row["max_probability"]
        < IMMUTABLE_THRESHOLD - 0.10
)

fn_fraction_near_threshold = safe_ratio(
    fn_near_threshold,
    FN
)

fn_fraction_far_below = safe_ratio(
    fn_far_below_threshold,
    FN
)


print(
    f"False negatives                    : "
    f"{FN}"
)

print(
    f"FN within ±0.05 threshold          : "
    f"{fn_near_threshold}"
)

print(
    f"FN >0.10 below threshold           : "
    f"{fn_far_below_threshold}"
)

print()

print(
    f"Fraction FN within ±0.05           : "
    f"{fn_fraction_near_threshold:.8f}"
    if fn_fraction_near_threshold is not None
    else
    "Fraction FN within ±0.05           : N/A"
)

print(
    f"Fraction FN >0.10 below threshold  : "
    f"{fn_fraction_far_below:.8f}"
    if fn_fraction_far_below is not None
    else
    "Fraction FN >0.10 below threshold  : N/A"
)


# ======================================================================
# 20. ARGMAX VS THRESHOLD PREDICTION
# ======================================================================

print_header(
    "19. ARGMAX VS IMMUTABLE-THRESHOLD PREDICTIONS"
)

prediction_agreement = sum(
    1
    for row in parsed_rows
    if row["prediction_relation"] == "AGREE"
)

prediction_disagreement = sum(
    1
    for row in parsed_rows
    if row["prediction_relation"] == "DISAGREE"
)

prediction_unknown = sum(
    1
    for row in parsed_rows
    if row["prediction_relation"] == "UNKNOWN"
)

agreement_fraction = safe_ratio(
    prediction_agreement,
    total
)

disagreement_fraction = safe_ratio(
    prediction_disagreement,
    total
)


print(
    f"Prediction agreement    : "
    f"{prediction_agreement}"
)

print(
    f"Prediction disagreement : "
    f"{prediction_disagreement}"
)

print(
    f"Unknown relation        : "
    f"{prediction_unknown}"
)

print()

print(
    f"Agreement fraction      : "
    f"{agreement_fraction:.8f}"
    if agreement_fraction is not None
    else
    "Agreement fraction      : N/A"
)

print(
    f"Disagreement fraction   : "
    f"{disagreement_fraction:.8f}"
    if disagreement_fraction is not None
    else
    "Disagreement fraction   : N/A"
)


# ======================================================================
# 21. ERROR TYPES BY PROBABILITY RANGE
# ======================================================================

print_header(
    "20. ERROR DISTRIBUTION BY PROBABILITY RANGE"
)

probability_ranges = [

    "0.00-0.09",

    "0.10-0.19",

    "0.20-0.29",

    "0.30-0.39",

    "0.40-0.49",

    "0.50-0.59",

    "0.60-0.69",

    "0.70-0.79",

    "0.80-0.89",

    "0.90-1.00",

    "UNKNOWN",
]


probability_range_rows = []

for probability_bin in probability_ranges:

    rows_in_bin = [

        row

        for row in parsed_rows

        if row["probability_range"]
        == probability_bin
    ]

    bin_total = len(rows_in_bin)

    bin_tp = sum(
        1
        for row in rows_in_bin
        if row["error_type"] == "TP"
    )

    bin_fp = sum(
        1
        for row in rows_in_bin
        if row["error_type"] == "FP"
    )

    bin_fn = sum(
        1
        for row in rows_in_bin
        if row["error_type"] == "FN"
    )

    bin_tn = sum(
        1
        for row in rows_in_bin
        if row["error_type"] == "TN"
    )

    bin_errors = bin_fp + bin_fn

    bin_error_rate = safe_ratio(
        bin_errors,
        bin_total
    )

    probability_range_rows.append({

        "probability_range":
            probability_bin,

        "total_patches":
            bin_total,

        "TP":
            bin_tp,

        "FP":
            bin_fp,

        "FN":
            bin_fn,

        "TN":
            bin_tn,

        "errors":
            bin_errors,

        "error_rate":
            bin_error_rate,
    })


for row in probability_range_rows:

    if row["total_patches"] > 0:

        print(
            f"{row['probability_range']:>10} "
            f"Total={row['total_patches']:>6} "
            f"TP={row['TP']:>6} "
            f"FP={row['FP']:>6} "
            f"FN={row['FN']:>6} "
            f"TN={row['TN']:>6} "
            f"Errors={row['errors']:>6}"
        )


# ======================================================================
# 22. PREDICTION TYPE ERROR ANALYSIS
# ======================================================================

print_header(
    "21. ERROR ANALYSIS BY PREDICTION TYPE"
)

prediction_type_rows = [

    {
        "prediction_type":
            "Threshold Prediction",

        "total":
            total,

        "positive":
            sum(
                1
                for row in parsed_rows
                if row["predicted_threshold"] is True
            ),

        "negative":
            sum(
                1
                for row in parsed_rows
                if row["predicted_threshold"] is False
            ),

        "TP":
            TP,

        "FP":
            FP,

        "FN":
            FN,

        "TN":
            TN,
    },

    {
        "prediction_type":
            "Argmax Prediction",

        "total":
            sum(
                1
                for row in parsed_rows
                if row["predicted_argmax"] is not None
            ),

        "positive":
            sum(
                1
                for row in parsed_rows
                if row["predicted_argmax"] is True
            ),

        "negative":
            sum(
                1
                for row in parsed_rows
                if row["predicted_argmax"] is False
            ),

        "TP":
            sum(
                1
                for row in parsed_rows
                if row["actual"] is True
                and row["predicted_argmax"] is True
            ),

        "FP":
            sum(
                1
                for row in parsed_rows
                if row["actual"] is False
                and row["predicted_argmax"] is True
            ),

        "FN":
            sum(
                1
                for row in parsed_rows
                if row["actual"] is True
                and row["predicted_argmax"] is False
            ),

        "TN":
            sum(
                1
                for row in parsed_rows
                if row["actual"] is False
                and row["predicted_argmax"] is False
            ),
    },
]


for row in prediction_type_rows:

    print()
    print(
        row["prediction_type"]
    )

    print(
        f"  Total    : {row['total']}"
    )

    print(
        f"  Positive : {row['positive']}"
    )

    print(
        f"  Negative : {row['negative']}"
    )

    print(
        f"  TP       : {row['TP']}"
    )

    print(
        f"  FP       : {row['FP']}"
    )

    print(
        f"  FN       : {row['FN']}"
    )

    print(
        f"  TN       : {row['TN']}"
    )


# ======================================================================
# 23. SYSTEMATIC POSITIVE / NEGATIVE BEHAVIOR
# ======================================================================

print_header(
    "22. SYSTEMATIC PREDICTION BEHAVIOR"
)

predicted_positive = sum(
    1
    for row in parsed_rows
    if row["predicted_threshold"] is True
)

predicted_negative = sum(
    1
    for row in parsed_rows
    if row["predicted_threshold"] is False
)

predicted_positive_fraction = safe_ratio(
    predicted_positive,
    total
)

predicted_negative_fraction = safe_ratio(
    predicted_negative,
    total
)


positive_prediction_dominance = (
    predicted_positive_fraction is not None
    and
    predicted_positive_fraction >= 0.90
)

negative_prediction_dominance = (
    predicted_negative_fraction is not None
    and
    predicted_negative_fraction >= 0.90
)


if positive_prediction_dominance:

    prediction_bias_pattern = (
        "STRONG_POSITIVE_PREDICTION_DOMINANCE"
    )

elif negative_prediction_dominance:

    prediction_bias_pattern = (
        "STRONG_NEGATIVE_PREDICTION_DOMINANCE"
    )

else:

    prediction_bias_pattern = (
        "NO_EXTREME_PREDICTION_DOMINANCE"
    )


print(
    f"Predicted positive : "
    f"{predicted_positive}"
)

print(
    f"Predicted negative : "
    f"{predicted_negative}"
)

print(
    f"Positive fraction  : "
    f"{predicted_positive_fraction:.8f}"
    if predicted_positive_fraction is not None
    else
    "Positive fraction  : N/A"
)

print(
    f"Negative fraction  : "
    f"{predicted_negative_fraction:.8f}"
    if predicted_negative_fraction is not None
    else
    "Negative fraction  : N/A"
)

print()

print(
    f"Prediction pattern : "
    f"{prediction_bias_pattern}"
)


# ======================================================================
# 24. PROBABILITY SEPARATION
# ======================================================================

print_header(
    "23. CLASS PROBABILITY SEPARATION"
)

positive_probabilities = [
    row["max_probability"]
    for row in parsed_rows
    if row["actual"] is True
    and row["max_probability"] is not None
]

negative_probabilities = [
    row["max_probability"]
    for row in parsed_rows
    if row["actual"] is False
    and row["max_probability"] is not None
]


positive_probability_mean = mean(
    positive_probabilities
)

negative_probability_mean = mean(
    negative_probabilities
)

positive_probability_median = median(
    positive_probabilities
)

negative_probability_median = median(
    negative_probabilities
)


probability_separation = None

if (
    positive_probability_mean is not None
    and
    negative_probability_mean is not None
):

    probability_separation = (
        positive_probability_mean
        -
        negative_probability_mean
    )


print(
    f"Positive probability mean : "
    f"{positive_probability_mean:.8f}"
    if positive_probability_mean is not None
    else
    "Positive probability mean : N/A"
)

print(
    f"Negative probability mean : "
    f"{negative_probability_mean:.8f}"
    if negative_probability_mean is not None
    else
    "Negative probability mean : N/A"
)

print(
    f"Mean separation           : "
    f"{probability_separation:.8f}"
    if probability_separation is not None
    else
    "Mean separation           : N/A"
)


# ======================================================================
# 25. DIAGNOSTIC FLAGS
# ======================================================================

print_header(
    "24. SCIENTIFIC DIAGNOSTIC FLAGS"
)

diagnostic_flags = []


# ----------------------------------------------------------------------
# FLAG 1 — ERROR CONCENTRATION NEAR THRESHOLD
# ----------------------------------------------------------------------

if (
    error_near_threshold_fraction is not None
    and
    error_near_threshold_fraction >= 0.50
):

    diagnostic_flags.append({

        "flag":
            "ERRORS_CONCENTRATED_NEAR_THRESHOLD",

        "status":
            "TRIGGERED",

        "severity":
            "MEDIUM",

        "value":
            error_near_threshold_fraction,

        "interpretation":
            (
                "At least half of the observed classification "
                "errors occur within 0.05 of the immutable "
                "STEP 87 TRAIN-only threshold."
            ),
    })

else:

    diagnostic_flags.append({

        "flag":
            "ERRORS_CONCENTRATED_NEAR_THRESHOLD",

        "status":
            "NOT_TRIGGERED",

        "severity":
            "INFO",

        "value":
            error_near_threshold_fraction,

        "interpretation":
            (
                "The observed errors are not predominantly "
                "concentrated within 0.05 of the immutable "
                "STEP 87 threshold."
            ),
    })


# ----------------------------------------------------------------------
# FLAG 2 — ERRORS FAR FROM THRESHOLD
# ----------------------------------------------------------------------

if (
    error_far_threshold_fraction is not None
    and
    error_far_threshold_fraction >= 0.50
):

    diagnostic_flags.append({

        "flag":
            "ERRORS_FAR_FROM_THRESHOLD",

        "status":
            "TRIGGERED",

        "severity":
            "HIGH",

        "value":
            error_far_threshold_fraction,

        "interpretation":
            (
                "At least half of the observed errors occur "
                "more than 0.10 away from the immutable threshold."
            ),
    })

else:

    diagnostic_flags.append({

        "flag":
            "ERRORS_FAR_FROM_THRESHOLD",

        "status":
            "NOT_TRIGGERED",

        "severity":
            "INFO",

        "value":
            error_far_threshold_fraction,

        "interpretation":
            (
                "The majority of errors are not located more "
                "than 0.10 away from the immutable threshold."
            ),
    })


# ----------------------------------------------------------------------
# FLAG 3 — STRONG POSITIVE DOMINANCE
# ----------------------------------------------------------------------

if positive_prediction_dominance:

    diagnostic_flags.append({

        "flag":
            "STRONG_POSITIVE_PREDICTION_DOMINANCE",

        "status":
            "TRIGGERED",

        "severity":
            "HIGH",

        "value":
            predicted_positive_fraction,

        "interpretation":
            (
                "At least ninety percent of evaluated TEST "
                "patches are predicted positive under the "
                "immutable STEP 87 threshold."
            ),
    })

else:

    diagnostic_flags.append({

        "flag":
            "STRONG_POSITIVE_PREDICTION_DOMINANCE",

        "status":
            "NOT_TRIGGERED",

        "severity":
            "INFO",

        "value":
            predicted_positive_fraction,

        "interpretation":
            (
                "The TEST prediction distribution does not "
                "contain at least ninety percent positive predictions."
            ),
    })


# ----------------------------------------------------------------------
# FLAG 4 — STRONG NEGATIVE DOMINANCE
# ----------------------------------------------------------------------

if negative_prediction_dominance:

    diagnostic_flags.append({

        "flag":
            "STRONG_NEGATIVE_PREDICTION_DOMINANCE",

        "status":
            "TRIGGERED",

        "severity":
            "HIGH",

        "value":
            predicted_negative_fraction,

        "interpretation":
            (
                "At least ninety percent of evaluated TEST "
                "patches are predicted negative under the "
                "immutable STEP 87 threshold."
            ),
    })

else:

    diagnostic_flags.append({

        "flag":
            "STRONG_NEGATIVE_PREDICTION_DOMINANCE",

        "status":
            "NOT_TRIGGERED",

        "severity":
            "INFO",

        "value":
            predicted_negative_fraction,

        "interpretation":
            (
                "The TEST prediction distribution does not "
                "contain at least ninety percent negative predictions."
            ),
    })


# ----------------------------------------------------------------------
# FLAG 5 — HIGH FALSE POSITIVE RATE
# ----------------------------------------------------------------------

fp_rate = safe_ratio(
    FP,
    actual_negative
)

if (
    fp_rate is not None
    and
    fp_rate >= 0.50
):

    diagnostic_flags.append({

        "flag":
            "HIGH_NON_SARGASSUM_FALSE_POSITIVE_RATE",

        "status":
            "TRIGGERED",

        "severity":
            "HIGH",

        "value":
            fp_rate,

        "interpretation":
            (
                "At least half of actual non-Sargassum "
                "patches are classified positive."
            ),
    })

else:

    diagnostic_flags.append({

        "flag":
            "HIGH_NON_SARGASSUM_FALSE_POSITIVE_RATE",

        "status":
            "NOT_TRIGGERED",

        "severity":
            "INFO",

        "value":
            fp_rate,

        "interpretation":
            (
                "The false-positive rate among actual "
                "non-Sargassum patches is below the 0.50 diagnostic threshold."
            ),
    })


# ----------------------------------------------------------------------
# FLAG 6 — HIGH FALSE NEGATIVE RATE
# ----------------------------------------------------------------------

fn_rate = safe_ratio(
    FN,
    actual_positive
)

if (
    fn_rate is not None
    and
    fn_rate >= 0.50
):

    diagnostic_flags.append({

        "flag":
            "HIGH_SARGASSUM_FALSE_NEGATIVE_RATE",

        "status":
            "TRIGGERED",

        "severity":
            "HIGH",

        "value":
            fn_rate,

        "interpretation":
            (
                "At least half of actual Sargassum "
                "patches are classified negative."
            ),
    })

else:

    diagnostic_flags.append({

        "flag":
            "HIGH_SARGASSUM_FALSE_NEGATIVE_RATE",

        "status":
            "NOT_TRIGGERED",

        "severity":
            "INFO",

        "value":
            fn_rate,

        "interpretation":
            (
                "The false-negative rate among actual "
                "Sargassum patches is below the 0.50 diagnostic threshold."
            ),
    })


# ----------------------------------------------------------------------
# FLAG 7 — WEAK PROBABILITY SEPARATION
# ----------------------------------------------------------------------

if (
    probability_separation is not None
    and
    probability_separation < 0.01
):

    diagnostic_flags.append({

        "flag":
            "WEAK_CLASS_PROBABILITY_SEPARATION",

        "status":
            "TRIGGERED",

        "severity":
            "HIGH",

        "value":
            probability_separation,

        "interpretation":
            (
                "The mean maximum Sargassum probability difference "
                "between actual positive and actual negative patches "
                "is below 0.01."
            ),
    })

else:

    diagnostic_flags.append({

        "flag":
            "WEAK_CLASS_PROBABILITY_SEPARATION",

        "status":
            "NOT_TRIGGERED",

        "severity":
            "INFO",

        "value":
            probability_separation,

        "interpretation":
            (
                "The mean maximum probability separation is "
                "not below the 0.01 diagnostic threshold."
            ),
    })


# ----------------------------------------------------------------------
# FLAG 8 — ARGMAX/THRESHOLD DISAGREEMENT
# ----------------------------------------------------------------------

if (
    disagreement_fraction is not None
    and
    disagreement_fraction >= 0.10
):

    diagnostic_flags.append({

        "flag":
            "ARGMAX_THRESHOLD_DISAGREEMENT",

        "status":
            "TRIGGERED",

        "severity":
            "MEDIUM",

        "value":
            disagreement_fraction,

        "interpretation":
            (
                "At least ten percent of patches have different "
                "class decisions between argmax and the immutable "
                "STEP 87 threshold prediction."
            ),
    })

else:

    diagnostic_flags.append({

        "flag":
            "ARGMAX_THRESHOLD_DISAGREEMENT",

        "status":
            "NOT_TRIGGERED",

        "severity":
            "INFO",

        "value":
            disagreement_fraction,

        "interpretation":
            (
                "Argmax and immutable-threshold predictions "
                "are broadly consistent."
            ),
    })


# ----------------------------------------------------------------------
# FLAG 9 — FALSE POSITIVES FAR ABOVE THRESHOLD
# ----------------------------------------------------------------------

if FP > 0:

    fp_far_fraction = safe_ratio(
        fp_far_above_threshold,
        FP
    )

else:

    fp_far_fraction = None


if (
    fp_far_fraction is not None
    and
    fp_far_fraction >= 0.50
):

    diagnostic_flags.append({

        "flag":
            "FALSE_POSITIVES_FAR_ABOVE_THRESHOLD",

        "status":
            "TRIGGERED",

        "severity":
            "HIGH",

        "value":
            fp_far_fraction,

        "interpretation":
            (
                "At least half of false positives have maximum "
                "Sargassum probability more than 0.10 above "
                "the immutable threshold."
            ),
    })

else:

    diagnostic_flags.append({

        "flag":
            "FALSE_POSITIVES_FAR_ABOVE_THRESHOLD",

        "status":
            "NOT_TRIGGERED",

        "severity":
            "INFO",

        "value":
            fp_far_fraction,

        "interpretation":
            (
                "False positives are not predominantly located "
                "more than 0.10 above the immutable threshold."
            ),
    })


# ----------------------------------------------------------------------
# FLAG 10 — FALSE NEGATIVES FAR BELOW THRESHOLD
# ----------------------------------------------------------------------

if FN > 0:

    fn_far_fraction = safe_ratio(
        fn_far_below_threshold,
        FN
    )

else:

    fn_far_fraction = None


if (
    fn_far_fraction is not None
    and
    fn_far_fraction >= 0.50
):

    diagnostic_flags.append({

        "flag":
            "FALSE_NEGATIVES_FAR_BELOW_THRESHOLD",

        "status":
            "TRIGGERED",

        "severity":
            "HIGH",

        "value":
            fn_far_fraction,

        "interpretation":
            (
                "At least half of false negatives have maximum "
                "Sargassum probability more than 0.10 below "
                "the immutable threshold."
            ),
    })

else:

    diagnostic_flags.append({

        "flag":
            "FALSE_NEGATIVES_FAR_BELOW_THRESHOLD",

        "status":
            "NOT_TRIGGERED",

        "severity":
            "INFO",

        "value":
            fn_far_fraction,

        "interpretation":
            (
                "False negatives are not predominantly located "
                "more than 0.10 below the immutable threshold."
            ),
    })


# ======================================================================
# 26. PRINT DIAGNOSTIC FLAGS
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
# 27. SCIENTIFIC INTERPRETATION
# ======================================================================

print_header(
    "25. SCIENTIFIC INTERPRETATION"
)

print(
    "STEP 92 diagnoses the observed TEST errors "
    "without modifying the evaluation."
)

print()

if (
    error_near_threshold_fraction is not None
    and
    error_near_threshold_fraction >= 0.50
):

    threshold_interpretation = (
        "A substantial proportion of errors occurs close "
        "to the immutable threshold, indicating that threshold-region "
        "ambiguity may contribute to the observed errors."
    )

else:

    threshold_interpretation = (
        "The majority of observed errors are not concentrated "
        "within 0.05 of the immutable threshold."
    )


print(
    threshold_interpretation
)

print()

if (
    error_far_threshold_fraction is not None
    and
    error_far_threshold_fraction >= 0.50
):

    separation_interpretation = (
        "A substantial proportion of errors occurs far from "
        "the immutable threshold, indicating that the observed "
        "failure cannot be characterized solely as threshold-region "
        "ambiguity."
    )

else:

    separation_interpretation = (
        "The majority of errors are not more than 0.10 away "
        "from the immutable threshold."
    )


print(
    separation_interpretation
)

print()

if positive_prediction_dominance:

    print(
        "The threshold prediction distribution shows strong "
        "positive prediction dominance."
    )

elif negative_prediction_dominance:

    print(
        "The threshold prediction distribution shows strong "
        "negative prediction dominance."
    )

else:

    print(
        "The threshold prediction distribution does not show "
        "extreme dominance toward one class."
    )


print()

if (
    probability_separation is not None
    and
    probability_separation < 0.01
):

    print(
        "The observed class-wise probability separation is weak."
    )

else:

    print(
        "The observed class-wise probability separation is "
        "not below the STEP 92 diagnostic threshold."
    )


print()

print(
    "IMPORTANT SCIENTIFIC CONCLUSION:"
)

print(
    "STEP 92 identifies observable error patterns but does "
    "not assign causality beyond the evidence contained in "
    "the official TEST results."
)

print(
    "No threshold is selected or tuned by STEP 92."
)

print(
    "The STEP 87 TRAIN-only threshold remains authoritative."
)

print(
    "Any future corrective modeling step must be justified "
    "separately and must not use the official TEST set for optimization."
)


# ======================================================================
# 28. BUILD SUMMARY CSV
# ======================================================================

summary_rows = [

    {
        "metric":
            "total_test_patches",

        "value":
            total,

        "unit":
            "patches",

        "source":
            "STEP89",
    },

    {
        "metric":
            "true_positive",

        "value":
            TP,

        "unit":
            "patches",

        "source":
            "STEP92",
    },

    {
        "metric":
            "false_positive",

        "value":
            FP,

        "unit":
            "patches",

        "source":
            "STEP92",
    },

    {
        "metric":
            "false_negative",

        "value":
            FN,

        "unit":
            "patches",

        "source":
            "STEP92",
    },

    {
        "metric":
            "true_negative",

        "value":
            TN,

        "unit":
            "patches",

        "source":
            "STEP92",
    },

    {
        "metric":
            "total_errors",

        "value":
            total_errors,

        "unit":
            "patches",

        "source":
            "STEP92",
    },

    {
        "metric":
            "error_fraction",

        "value":
            error_fraction,

        "unit":
            "fraction",

        "source":
            "STEP92",
    },

    {
        "metric":
            "immutable_step87_threshold",

        "value":
            IMMUTABLE_THRESHOLD,

        "unit":
            "probability",

        "source":
            "STEP87_TRAIN_ONLY",
    },

    {
        "metric":
            "mean_error_threshold_distance",

        "value":
            mean_error_threshold_distance,

        "unit":
            "probability_distance",

        "source":
            "STEP92",
    },

    {
        "metric":
            "median_error_threshold_distance",

        "value":
            median_error_threshold_distance,

        "unit":
            "probability_distance",

        "source":
            "STEP92",
    },

    {
        "metric":
            "errors_within_005",

        "value":
            errors_within_005,

        "unit":
            "patches",

        "source":
            "STEP92",
    },

    {
        "metric":
            "errors_within_010",

        "value":
            errors_within_010,

        "unit":
            "patches",

        "source":
            "STEP92",
    },

    {
        "metric":
            "errors_more_than_010_from_threshold",

        "value":
            errors_more_than_010,

        "unit":
            "patches",

        "source":
            "STEP92",
    },

    {
        "metric":
            "false_positive_mean_probability",

        "value":
            fp_mean_probability,

        "unit":
            "probability",

        "source":
            "STEP89",
    },

    {
        "metric":
            "false_negative_mean_probability",

        "value":
            fn_mean_probability,

        "unit":
            "probability",

        "source":
            "STEP89",
    },

    {
        "metric":
            "true_positive_mean_probability",

        "value":
            tp_mean_probability,

        "unit":
            "probability",

        "source":
            "STEP89",
    },

    {
        "metric":
            "true_negative_mean_probability",

        "value":
            tn_mean_probability,

        "unit":
            "probability",

        "source":
            "STEP89",
    },

    {
        "metric":
            "false_positive_rate",

        "value":
            fp_rate,

        "unit":
            "fraction",

        "source":
            "STEP92",
    },

    {
        "metric":
            "false_negative_rate",

        "value":
            fn_rate,

        "unit":
            "fraction",

        "source":
            "STEP92",
    },

    {
        "metric":
            "predicted_positive",

        "value":
            predicted_positive,

        "unit":
            "patches",

        "source":
            "STEP92",
    },

    {
        "metric":
            "predicted_negative",

        "value":
            predicted_negative,

        "unit":
            "patches",

        "source":
            "STEP92",
    },

    {
        "metric":
            "predicted_positive_fraction",

        "value":
            predicted_positive_fraction,

        "unit":
            "fraction",

        "source":
            "STEP92",
    },

    {
        "metric":
            "predicted_negative_fraction",

        "value":
            predicted_negative_fraction,

        "unit":
            "fraction",

        "source":
            "STEP92",
    },

    {
        "metric":
            "argmax_threshold_agreement",

        "value":
            agreement_fraction,

        "unit":
            "fraction",

        "source":
            "STEP92",
    },

    {
        "metric":
            "argmax_threshold_disagreement",

        "value":
            disagreement_fraction,

        "unit":
            "fraction",

        "source":
            "STEP92",
    },

    {
        "metric":
            "positive_probability_mean",

        "value":
            positive_probability_mean,

        "unit":
            "probability",

        "source":
            "STEP89",
    },

    {
        "metric":
            "negative_probability_mean",

        "value":
            negative_probability_mean,

        "unit":
            "probability",

        "source":
            "STEP89",
    },

    {
        "metric":
            "probability_separation",

        "value":
            probability_separation,

        "unit":
            "probability",

        "source":
            "STEP92",
    },
]


# ======================================================================
# 29. SAVE CSV OUTPUTS
# ======================================================================

print_header(
    "26. SAVING STEP 92 OUTPUTS"
)

save_csv(
    STEP92_SUMMARY_CSV,
    summary_rows,
    [
        "metric",
        "value",
        "unit",
        "source",
    ]
)

print(
    f"PASS: {STEP92_SUMMARY_CSV}"
)


save_csv(
    STEP92_PROBABILITY_RANGE_CSV,
    probability_range_rows,
    [
        "probability_range",
        "total_patches",
        "TP",
        "FP",
        "FN",
        "TN",
        "errors",
        "error_rate",
    ]
)

print(
    f"PASS: {STEP92_PROBABILITY_RANGE_CSV}"
)


save_csv(
    STEP92_PREDICTION_TYPE_CSV,
    prediction_type_rows,
    [
        "prediction_type",
        "total",
        "positive",
        "negative",
        "TP",
        "FP",
        "FN",
        "TN",
    ]
)

print(
    f"PASS: {STEP92_PREDICTION_TYPE_CSV}"
)


# ======================================================================
# 30. BUILD AUTHORITATIVE STEP 92 JSON
# ======================================================================

step92_result = {

    "step":
        92,

    "title":
        "MARIDA MODEL ERROR PATTERN ANALYSIS",

    "timestamp":
        datetime.now().isoformat(),

    "scientific_safety": {

        "read_only":
            True,

        "official_test_used_for_diagnostics_only":
            True,

        "official_test_used_for_training":
            False,

        "official_test_used_for_optimization":
            False,

        "test_threshold_tuning":
            False,

        "new_threshold_selected":
            False,

        "step87_threshold_modified":
            False,

        "model_weights_modified":
            False,

        "retraining":
            False,

        "synthetic_values":
            False,

        "synthetic_labels":
            False,

        "imputation":
            False,

        "interpolation":
            False,

        "spatial_averaging":
            False,

        "temporal_interpolation":
            False,

        "marida_modified":
            False,

        "previous_steps_modified":
            False,
    },

    "authoritative_threshold": {

        "threshold":
            IMMUTABLE_THRESHOLD,

        "source":
            "STEP87_TRAIN_ONLY",

        "threshold_tuning_in_step92":
            False,
    },

    "test_dataset": {

        "total_patches":
            total,

        "actual_sargassum":
            actual_positive,

        "actual_non_sargassum":
            actual_negative,
    },

    "confusion_matrix": {

        "TP":
            TP,

        "FP":
            FP,

        "FN":
            FN,

        "TN":
            TN,
    },

    "error_analysis": {

        "total_errors":
            total_errors,

        "error_fraction":
            error_fraction,

        "false_positive_fraction":
            false_positive_fraction,

        "false_negative_fraction":
            false_negative_fraction,

        "false_positive_rate":
            fp_rate,

        "false_negative_rate":
            fn_rate,
    },

    "probability_error_analysis": {

        "true_positive_mean_probability":
            tp_mean_probability,

        "false_positive_mean_probability":
            fp_mean_probability,

        "false_negative_mean_probability":
            fn_mean_probability,

        "true_negative_mean_probability":
            tn_mean_probability,

        "true_positive_median_probability":
            tp_median_probability,

        "false_positive_median_probability":
            fp_median_probability,

        "false_negative_median_probability":
            fn_median_probability,

        "true_negative_median_probability":
            tn_median_probability,
    },

    "threshold_distance_analysis": {

        "mean_error_threshold_distance":
            mean_error_threshold_distance,

        "median_error_threshold_distance":
            median_error_threshold_distance,

        "errors_within_005":
            errors_within_005,

        "errors_within_010":
            errors_within_010,

        "errors_more_than_010":
            errors_more_than_010,

        "fraction_errors_within_005":
            error_near_threshold_fraction,

        "fraction_errors_within_010":
            error_within_010_fraction,

        "fraction_errors_more_than_010":
            error_far_threshold_fraction,
    },

    "false_positive_analysis": {

        "count":
            FP,

        "near_threshold_count":
            fp_near_threshold,

        "far_above_threshold_count":
            fp_far_above_threshold,

        "near_threshold_fraction":
            fp_fraction_near_threshold,

        "far_above_threshold_fraction":
            fp_fraction_far_above,
    },

    "false_negative_analysis": {

        "count":
            FN,

        "near_threshold_count":
            fn_near_threshold,

        "far_below_threshold_count":
            fn_far_below_threshold,

        "near_threshold_fraction":
            fn_fraction_near_threshold,

        "far_below_threshold_fraction":
            fn_fraction_far_below,
    },

    "prediction_behavior": {

        "predicted_positive":
            predicted_positive,

        "predicted_negative":
            predicted_negative,

        "predicted_positive_fraction":
            predicted_positive_fraction,

        "predicted_negative_fraction":
            predicted_negative_fraction,

        "prediction_pattern":
            prediction_bias_pattern,

        "argmax_threshold_agreement":
            prediction_agreement,

        "argmax_threshold_disagreement":
            prediction_disagreement,

        "argmax_threshold_agreement_fraction":
            agreement_fraction,

        "argmax_threshold_disagreement_fraction":
            disagreement_fraction,
    },

    "probability_separation": {

        "positive_probability_mean":
            positive_probability_mean,

        "negative_probability_mean":
            negative_probability_mean,

        "positive_probability_median":
            positive_probability_median,

        "negative_probability_median":
            negative_probability_median,

        "mean_probability_separation":
            probability_separation,
    },

    "diagnostic_flags":
        diagnostic_flags,

    "scientific_conclusion": {

        "errors_concentrated_near_threshold":
            (
                error_near_threshold_fraction is not None
                and
                error_near_threshold_fraction >= 0.50
            ),

        "errors_far_from_threshold":
            (
                error_far_threshold_fraction is not None
                and
                error_far_threshold_fraction >= 0.50
            ),

        "strong_positive_prediction_dominance":
            positive_prediction_dominance,

        "strong_negative_prediction_dominance":
            negative_prediction_dominance,

        "weak_probability_separation":
            (
                probability_separation is not None
                and
                probability_separation < 0.01
            ),

        "argmax_threshold_disagreement_observed":
            (
                disagreement_fraction is not None
                and
                disagreement_fraction >= 0.10
            ),

        "class_imbalance_declared_cause":
            False,

        "threshold_tuning_performed":
            False,

        "interpretation":
            (
                "STEP 92 identifies observable MARIDA TEST "
                "error patterns using the official patch-level "
                "results and the immutable STEP 87 TRAIN-only "
                "threshold. The analysis does not assign "
                "causality beyond the observed evidence. "
                "Threshold-region behavior, probability behavior, "
                "false-positive behavior, false-negative behavior, "
                "and prediction dominance are evaluated together."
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

        "step89_audit":
            str(STEP89_AUDIT),

        "step90_main":
            str(STEP90_MAIN),

        "step90_audit":
            str(STEP90_AUDIT),

        "step91_main":
            str(STEP91_MAIN),

        "step91_audit":
            str(STEP91_AUDIT),
    },

    "outputs": {

        "main_json":
            str(STEP92_MAIN),

        "summary_csv":
            str(STEP92_SUMMARY_CSV),

        "probability_range_csv":
            str(STEP92_PROBABILITY_RANGE_CSV),

        "prediction_type_csv":
            str(STEP92_PREDICTION_TYPE_CSV),

        "audit_json":
            str(STEP92_AUDIT),
    },
}


# ======================================================================
# 31. SAVE MAIN JSON
# ======================================================================

save_json(
    STEP92_MAIN,
    step92_result
)

print(
    f"PASS: {STEP92_MAIN}"
)


# ======================================================================
# 32. BUILD AUDIT
# ======================================================================

audit = {

    "step":
        92,

    "status":
        "COMPLETED",

    "title":
        "MARIDA MODEL ERROR PATTERN ANALYSIS",

    "timestamp":
        datetime.now().isoformat(),

    "scientific_safety": {

        "read_only":
            True,

        "official_test_used_for_diagnostics_only":
            True,

        "official_test_used_for_training":
            False,

        "official_test_used_for_optimization":
            False,

        "test_threshold_tuning":
            False,

        "threshold_selected":
            False,

        "threshold_modified":
            False,

        "model_modified":
            False,

        "retrained":
            False,

        "synthetic_data":
            False,

        "imputation":
            False,

        "interpolation":
            False,

        "spatial_averaging":
            False,

        "temporal_interpolation":
            False,

        "labels_created":
            False,

        "labels_modified":
            False,

        "marida_modified":
            False,

        "previous_steps_modified":
            False,
    },

    "authoritative_threshold": {

        "value":
            IMMUTABLE_THRESHOLD,

        "source":
            "STEP87_TRAIN_ONLY",
    },

    "test_counts": {

        "total":
            total,

        "positive":
            actual_positive,

        "negative":
            actual_negative,
    },

    "confusion_matrix": {

        "TP":
            TP,

        "FP":
            FP,

        "FN":
            FN,

        "TN":
            TN,
    },

    "error_analysis": {

        "total_errors":
            total_errors,

        "errors_within_005":
            errors_within_005,

        "errors_within_010":
            errors_within_010,

        "errors_more_than_010":
            errors_more_than_010,
    },

    "prediction_analysis": {

        "predicted_positive":
            predicted_positive,

        "predicted_negative":
            predicted_negative,

        "argmax_threshold_agreement":
            prediction_agreement,

        "argmax_threshold_disagreement":
            prediction_disagreement,
    },

    "diagnostic_flags_count":
        len(diagnostic_flags),

    "scientific_conclusion":
        (
            "STEP 92 completed read-only MARIDA model error "
            "pattern analysis using the official TEST results. "
            "No threshold tuning, model modification, retraining, "
            "label creation, synthetic data generation, imputation, "
            "interpolation, or TEST optimization was performed."
        ),

    "output_validation": {

        "main_json_exists":
            STEP92_MAIN.exists(),

        "summary_csv_exists":
            STEP92_SUMMARY_CSV.exists(),

        "probability_range_csv_exists":
            STEP92_PROBABILITY_RANGE_CSV.exists(),

        "prediction_type_csv_exists":
            STEP92_PREDICTION_TYPE_CSV.exists(),
    },
}


# ======================================================================
# 33. SAVE AUDIT
# ======================================================================

save_json(
    STEP92_AUDIT,
    audit
)

print(
    f"PASS: {STEP92_AUDIT}"
)


# ======================================================================
# 34. FINAL VALIDATION
# ======================================================================

print_header(
    "27. FINAL STEP 92 VALIDATION"
)

outputs = [

    STEP92_MAIN,

    STEP92_SUMMARY_CSV,

    STEP92_PROBABILITY_RANGE_CSV,

    STEP92_PREDICTION_TYPE_CSV,

    STEP92_AUDIT,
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
        "STEP 92 output validation failed."
    )


# ======================================================================
# 35. FINAL REPORT
# ======================================================================

print_header(
    "STEP 92 COMPLETED"
)

print(
    "MARIDA MODEL ERROR PATTERN ANALYSIS"
)

print()

print(
    "AUTHORITATIVE STEP 87 THRESHOLD"
)

print(
    f"  Threshold : "
    f"{IMMUTABLE_THRESHOLD:.8f}"
)

print(
    "  Source    : TRAIN_ONLY"
)

print()

print(
    "TEST DATASET"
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
    "ERROR ANALYSIS"
)

print(
    f"  Total errors : "
    f"{total_errors}"
)

print(
    f"  FP          : "
    f"{FP}"
)

print(
    f"  FN          : "
    f"{FN}"
)

print()

print(
    "THRESHOLD DISTANCE"
)

print(
    f"  Errors within ±0.05 : "
    f"{errors_within_005}"
)

print(
    f"  Errors within ±0.10 : "
    f"{errors_within_010}"
)

print(
    f"  Errors >0.10 away   : "
    f"{errors_more_than_010}"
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
    "ARGMAX VS THRESHOLD"
)

print(
    f"  Agreement    : "
    f"{prediction_agreement}"
)

print(
    f"  Disagreement : "
    f"{prediction_disagreement}"
)

print()

print(
    "PROBABILITY SEPARATION"
)

print(
    f"  Positive mean : "
    f"{positive_probability_mean:.8f}"
    if positive_probability_mean is not None
    else
    "  Positive mean : N/A"
)

print(
    f"  Negative mean : "
    f"{negative_probability_mean:.8f}"
    if negative_probability_mean is not None
    else
    "  Negative mean : N/A"
)

print(
    f"  Separation    : "
    f"{probability_separation:.8f}"
    if probability_separation is not None
    else
    "  Separation    : N/A"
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
    "  Label creation       : NO"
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
    "STEP 93 — CONTINUE MARIDA DIAGNOSTIC ANALYSIS "
    "ONLY IF JUSTIFIED BY STEP 92 EVIDENCE"
)

print()

print(
    "======================================================================"
)

print(
    "STEP 92 FINISHED SUCCESSFULLY"
)

print(
    "======================================================================"
)