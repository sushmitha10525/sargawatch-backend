
"""
======================================================================
SARGAWATCH STEP 89
MARIDA OFFICIAL TEST ERROR ANALYSIS
======================================================================

PURPOSE
-------
Read-only deep error analysis of the official MARIDA TEST evaluation
produced by STEP 88.

STEP 89 DOES NOT:
    - train
    - retrain
    - modify model weights
    - optimize the TEST split
    - tune threshold on TEST
    - modify MARIDA
    - create labels
    - create synthetic values
    - impute
    - interpolate
    - spatially average
    - temporally interpolate

STEP 89 ONLY ANALYZES:
    - Step 88 independent TEST results
    - Step 88 class metrics
    - Step 88 confusion matrix
    - Step 88 patch results
    - Step 88 excluded patches
    - Step 87 TRAIN-derived threshold provenance

IMPORTANT STEP 88 SCHEMA
------------------------
Class metrics:
    support
    predicted_pixels
    true_positive
    false_positive
    false_negative
    precision
    recall
    f1
    iou
    dice

Patch results:
    actual_sargassum_pixels
    predicted_sargassum_pixels_hard_argmax
    predicted_sargassum_pixels_probability_threshold
    max_sargassum_probability
    mean_sargassum_probability
    actual_sargassum_present
    predicted_sargassum_present_hard_argmax
    predicted_sargassum_present_probability_threshold

SCIENTIFIC SAFETY
-----------------
REAL MARIDA DATA ONLY
STEP 88 OUTPUTS ONLY
OFFICIAL TEST NOT USED FOR TRAINING
OFFICIAL TEST NOT USED FOR OPTIMIZATION
NO TEST THRESHOLD TUNING
STEP 87 TRAIN-ONLY THRESHOLD PRESERVED
NO MODEL WEIGHT CHANGES
NO RETRAINING
NO SYNTHETIC VALUES
NO ARTIFICIAL LABELS
NO IMPUTATION
NO INTERPOLATION
NO SPATIAL AVERAGING
NO TEMPORAL INTERPOLATION
NO MARIDA MODIFICATION

ADDITIONAL AUDIT SAFETY
-----------------------
STEP 88 CLASS METRICS ARE CROSS-CHECKED AGAINST CONFUSION MATRIX
TEST PATCH IDS ARE CHECKED FOR DUPLICATES
TEST SPLIT VALUES ARE CHECKED
EXCLUDED PATCH IDS ARE CHECKED
EVALUATED + EXCLUDED PATCH ACCOUNTING IS CHECKED
CSV BOOLEAN VALUES ARE EXPLICITLY PARSED
NO STRING-TO-BOOLEAN SILENT CONVERSION
======================================================================
"""

import os

os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

import json
import traceback
from pathlib import Path

import numpy as np
import pandas as pd


# ======================================================================
# PATHS
# ======================================================================

BASE_DIR = Path(__file__).resolve().parent

STEP88_DIR = (
    BASE_DIR
    / "processed_data"
    / "step88_marida"
)

STEP88_RESULTS_PATH = (
    STEP88_DIR
    / "step88_independent_test_results.json"
)

STEP88_CLASS_METRICS_PATH = (
    STEP88_DIR
    / "step88_test_class_metrics.csv"
)

STEP88_CONFUSION_PATH = (
    STEP88_DIR
    / "step88_test_confusion_matrix.csv"
)

STEP88_PATCH_RESULTS_PATH = (
    STEP88_DIR
    / "step88_test_patch_results.csv"
)

STEP88_EXCLUDED_PATH = (
    STEP88_DIR
    / "step88_excluded_invalid_test_images.csv"
)

STEP87_DIR = (
    BASE_DIR
    / "processed_data"
    / "step87_marida"
)

STEP87_RESULTS_PATH = (
    STEP87_DIR
    / "step87_sargassum_learning_results.json"
)

OUTPUT_DIR = (
    BASE_DIR
    / "processed_data"
    / "step89_marida"
)

RESULTS_PATH = (
    OUTPUT_DIR
    / "step89_marida_test_error_analysis.json"
)

CLASS_ANALYSIS_PATH = (
    OUTPUT_DIR
    / "step89_class_error_analysis.csv"
)

PATCH_ANALYSIS_PATH = (
    OUTPUT_DIR
    / "step89_patch_error_analysis.csv"
)

PROBABILITY_ANALYSIS_PATH = (
    OUTPUT_DIR
    / "step89_probability_analysis.csv"
)

DIAGNOSTIC_FLAGS_PATH = (
    OUTPUT_DIR
    / "step89_diagnostic_flags.csv"
)

EXCLUDED_ANALYSIS_PATH = (
    OUTPUT_DIR
    / "step89_excluded_test_analysis.csv"
)

CONFUSION_ANALYSIS_PATH = (
    OUTPUT_DIR
    / "step89_confusion_error_analysis.csv"
)

AUDIT_PATH = (
    OUTPUT_DIR
    / "step89_test_error_analysis_audit.json"
)


# ======================================================================
# CONFIGURATION
# ======================================================================

NUM_CLASSES = 16

DENSE_SARGASSUM_CLASS = 2
SPARSE_SARGASSUM_CLASS = 3

EXPECTED_OFFICIAL_TEST_PATCHES = 359
EXPECTED_EVALUATED_PATCHES = 356
EXPECTED_EXCLUDED_PATCHES = 3

# Step 88 should normally identify these rows as TEST.
# This accepts TEST case-insensitively.
EXPECTED_TEST_SPLIT = "TEST"

EPS = 1e-12


# ======================================================================
# PRINT HELPERS
# ======================================================================

def banner(title):
    print()
    print("=" * 70)
    print(title)
    print("=" * 70)


def safe_float(value):
    value = float(value)

    if not np.isfinite(value):
        raise RuntimeError(
            f"Non-finite value encountered: {value}"
        )

    return value


def safe_int(value):
    return int(value)


def json_dump(path, data):
    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with open(
        path,
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(
            data,
            f,
            indent=2,
            ensure_ascii=False,
        )


def finite_or_zero(value):
    try:
        value = float(value)
    except Exception:
        return 0.0

    if not np.isfinite(value):
        return 0.0

    return value


# ======================================================================
# EXPLICIT BOOLEAN PARSER
# ======================================================================

def parse_bool_series(
    series,
    column_name,
):
    """
    Explicitly convert boolean-like CSV values.

    IMPORTANT
    ---------
    Do NOT use:

        series.astype(bool)

    because strings such as "False" are non-empty strings and
    therefore become True.

    Accepted values:
        TRUE
        FALSE
        1
        0

    Case-insensitive and whitespace-tolerant.
    """

    normalized = (
        series
        .astype(str)
        .str.strip()
        .str.upper()
    )

    mapping = {
        "TRUE": True,
        "FALSE": False,
        "1": True,
        "0": False,
    }

    parsed = normalized.map(mapping)

    if parsed.isna().any():

        bad_values = sorted(
            normalized[
                parsed.isna()
            ]
            .unique()
            .tolist()
        )

        raise RuntimeError(
            f"Invalid boolean values in "
            f"{column_name}: {bad_values}"
        )

    return parsed.astype(bool)


# ======================================================================
# INPUT CHECK
# ======================================================================

def check_inputs():
    banner(
        "1. LOADING STEP 89 DIAGNOSTIC INPUTS"
    )

    required = [
        (
            STEP88_RESULTS_PATH,
            "Step 88 independent test results",
        ),
        (
            STEP88_CLASS_METRICS_PATH,
            "Step 88 class metrics",
        ),
        (
            STEP88_CONFUSION_PATH,
            "Step 88 confusion matrix",
        ),
        (
            STEP88_PATCH_RESULTS_PATH,
            "Step 88 patch results",
        ),
        (
            STEP88_EXCLUDED_PATH,
            "Step 88 excluded-patch file",
        ),
        (
            STEP87_RESULTS_PATH,
            "Step 87 learning results",
        ),
    ]

    for path, label in required:

        if not path.exists():
            raise FileNotFoundError(
                f"Missing {label}:\n{path}"
            )

        print(
            f"PASS: {label} found:"
        )

        print(path)

    print()

    print(
        "PASS: All required Step 89 inputs found."
    )


# ======================================================================
# LOAD STEP 88 RESULTS
# ======================================================================

def load_step88_results():

    with open(
        STEP88_RESULTS_PATH,
        "r",
        encoding="utf-8",
    ) as f:

        results = json.load(f)

    if not isinstance(
        results,
        dict,
    ):

        raise RuntimeError(
            "Step 88 results JSON is not an object."
        )

    return results


# ======================================================================
# LOAD CLASS METRICS
# ======================================================================

def load_class_metrics():

    class_df = pd.read_csv(
        STEP88_CLASS_METRICS_PATH
    )

    required_columns = [
        "class",
        "support",
        "predicted_pixels",
        "true_positive",
        "false_positive",
        "false_negative",
        "precision",
        "recall",
        "f1",
        "iou",
        "dice",
    ]

    missing = [
        c
        for c in required_columns
        if c not in class_df.columns
    ]

    if missing:

        raise RuntimeError(
            "Step 88 class metrics missing columns: "
            f"{missing}"
        )

    if len(class_df) != NUM_CLASSES:

        raise RuntimeError(
            "Unexpected Step 88 class metric row count: "
            f"{len(class_df)}; expected {NUM_CLASSES}"
        )

    class_df["class"] = (
        pd.to_numeric(
            class_df["class"],
            errors="raise",
        )
        .astype(int)
    )

    class_df = (
        class_df
        .sort_values("class")
        .reset_index(drop=True)
    )

    expected_classes = list(
        range(NUM_CLASSES)
    )

    actual_classes = (
        class_df["class"].tolist()
    )

    if actual_classes != expected_classes:

        raise RuntimeError(
            "Step 88 class IDs are invalid. "
            f"Expected {expected_classes}, "
            f"found {actual_classes}"
        )

    return class_df


# ======================================================================
# LOAD CONFUSION MATRIX
# ======================================================================

def load_confusion():

    confusion_df = pd.read_csv(
        STEP88_CONFUSION_PATH,
        index_col=0,
    )

    if confusion_df.shape != (
        NUM_CLASSES,
        NUM_CLASSES,
    ):

        raise RuntimeError(
            "Unexpected confusion matrix shape: "
            f"{confusion_df.shape}"
        )

    confusion = (
        confusion_df
        .apply(
            pd.to_numeric,
            errors="raise",
        )
        .to_numpy(
            dtype=np.int64
        )
    )

    if np.any(
        confusion < 0
    ):

        raise RuntimeError(
            "Confusion matrix contains negative counts."
        )

    return confusion


# ======================================================================
# LOAD PATCH RESULTS
# ======================================================================

def load_patch_results():

    patch_df = pd.read_csv(
        STEP88_PATCH_RESULTS_PATH
    )

    required_columns = [
        "split",
        "patch_id",
        "pixels",
        "correct_pixels",
        "pixel_accuracy",
        "actual_sargassum_present",
        "predicted_sargassum_present_hard_argmax",
        "predicted_sargassum_present_probability_threshold",
        "actual_sargassum_pixels",
        "predicted_sargassum_pixels_hard_argmax",
        "predicted_sargassum_pixels_probability_threshold",
        "max_sargassum_probability",
        "mean_sargassum_probability",
    ]

    missing = [
        c
        for c in required_columns
        if c not in patch_df.columns
    ]

    if missing:

        raise RuntimeError(
            "Step 88 patch results missing columns: "
            f"{missing}"
        )

    if len(patch_df) != EXPECTED_EVALUATED_PATCHES:

        raise RuntimeError(
            "Unexpected evaluated patch count: "
            f"{len(patch_df)}; expected "
            f"{EXPECTED_EVALUATED_PATCHES}"
        )

    # --------------------------------------------------------------
    # CHECK PATCH IDS
    # --------------------------------------------------------------

    if patch_df["patch_id"].isna().any():

        raise RuntimeError(
            "Step 88 patch results contain missing patch IDs."
        )

    if patch_df["patch_id"].duplicated().any():

        duplicates = (
            patch_df.loc[
                patch_df["patch_id"].duplicated(
                    keep=False
                ),
                "patch_id",
            ]
            .astype(str)
            .tolist()
        )

        raise RuntimeError(
            "Duplicate TEST patch IDs found: "
            f"{duplicates}"
        )

    # --------------------------------------------------------------
    # CHECK SPLIT
    # --------------------------------------------------------------

    split_values = (
        patch_df["split"]
        .astype(str)
        .str.strip()
        .str.upper()
    )

    unique_splits = sorted(
        split_values.unique().tolist()
    )

    print()
    print(
        f"Step 88 patch split values: "
        f"{unique_splits}"
    )

    if not split_values.eq(
        EXPECTED_TEST_SPLIT
    ).all():

        raise RuntimeError(
            "Step 88 patch results contain "
            "non-TEST split rows: "
            f"{unique_splits}"
        )

    print(
        "PASS: All evaluated patch rows are TEST rows."
    )

    return patch_df


# ======================================================================
# LOAD EXCLUDED PATCHES
# ======================================================================

def load_excluded():

    excluded_df = pd.read_csv(
        STEP88_EXCLUDED_PATH
    )

    if len(excluded_df) != EXPECTED_EXCLUDED_PATCHES:

        raise RuntimeError(
            "Unexpected excluded patch count: "
            f"{len(excluded_df)}; expected "
            f"{EXPECTED_EXCLUDED_PATCHES}"
        )

    required_columns = [
        "patch_id",
        "reason",
    ]

    missing = [
        c
        for c in required_columns
        if c not in excluded_df.columns
    ]

    if missing:

        raise RuntimeError(
            "Step 88 excluded-patch file missing columns: "
            f"{missing}"
        )

    if excluded_df["patch_id"].isna().any():

        raise RuntimeError(
            "Excluded TEST file contains missing patch IDs."
        )

    if excluded_df["patch_id"].duplicated().any():

        duplicates = (
            excluded_df.loc[
                excluded_df["patch_id"].duplicated(
                    keep=False
                ),
                "patch_id",
            ]
            .astype(str)
            .tolist()
        )

        raise RuntimeError(
            "Duplicate excluded TEST patch IDs found: "
            f"{duplicates}"
        )

    return excluded_df


# ======================================================================
# LOAD STEP 87 THRESHOLD
# ======================================================================

def load_step87_threshold():

    banner(
        "3. VERIFYING STEP 87 THRESHOLD PROVENANCE"
    )

    with open(
        STEP87_RESULTS_PATH,
        "r",
        encoding="utf-8",
    ) as f:

        results = json.load(f)

    try:

        calibration = results[
            "probability_calibration"
        ]

        threshold = float(
            calibration[
                "threshold"
            ]
        )

        source = str(
            calibration[
                "threshold_selected_from"
            ]
        ).strip().upper()

    except (
        KeyError,
        TypeError,
        ValueError,
    ) as exc:

        raise RuntimeError(
            "Could not read Step 87 threshold "
            "or provenance."
        ) from exc

    if not np.isfinite(
        threshold
    ):

        raise RuntimeError(
            "Step 87 threshold is non-finite."
        )

    if not (
        0.0 < threshold < 1.0
    ):

        raise RuntimeError(
            "Step 87 threshold outside (0,1): "
            f"{threshold}"
        )

    print(
        f"Step 87 threshold : {threshold:.6f}"
    )

    print(
        f"Threshold source   : {source}"
    )

    if source != "TRAIN_ONLY":

        raise RuntimeError(
            "Invalid Step 87 threshold provenance: "
            f"{source}"
        )

    print()

    print(
        "PASS: Threshold provenance is TRAIN_ONLY."
    )

    return threshold


# ======================================================================
# STRUCTURAL VALIDATION
# ======================================================================

def validate_step88_outputs(
    step88_results,
    class_df,
    confusion,
    patch_df,
    excluded_df,
):

    banner(
        "2. READING STEP 88 RESULTS"
    )

    required_result_keys = [
        "official_test_patches",
        "evaluated_test_patches",
        "excluded_test_patches",
    ]

    for key in required_result_keys:

        if key not in step88_results:

            raise RuntimeError(
                "Step 88 results JSON missing key: "
                f"{key}"
            )

    official_test = int(
        step88_results[
            "official_test_patches"
        ]
    )

    evaluated = int(
        step88_results[
            "evaluated_test_patches"
        ]
    )

    excluded = int(
        step88_results[
            "excluded_test_patches"
        ]
    )

    print(
        f"Class metric rows : {len(class_df)}"
    )

    print(
        f"Confusion shape   : {confusion.shape}"
    )

    print(
        f"Patch rows        : {len(patch_df)}"
    )

    print(
        f"Excluded rows     : {len(excluded_df)}"
    )

    print()

    if official_test != EXPECTED_OFFICIAL_TEST_PATCHES:

        raise RuntimeError(
            "Official TEST patch count mismatch: "
            f"{official_test}"
        )

    if evaluated != EXPECTED_EVALUATED_PATCHES:

        raise RuntimeError(
            "Evaluated TEST patch count mismatch: "
            f"{evaluated}"
        )

    if excluded != EXPECTED_EXCLUDED_PATCHES:

        raise RuntimeError(
            "Excluded TEST patch count mismatch: "
            f"{excluded}"
        )

    if (
        evaluated
        + excluded
        != official_test
    ):

        raise RuntimeError(
            "Evaluated + excluded does not equal "
            "official TEST count."
        )

    print(
        "Official TEST patches : "
        f"{official_test}"
    )

    print(
        "Evaluated patches      : "
        f"{evaluated}"
    )

    print(
        "Excluded patches       : "
        f"{excluded}"
    )

    print()

    print(
        "PASS: Step 88 outputs are structurally valid."
    )


# ======================================================================
# CLASS METRICS ↔ CONFUSION MATRIX AUDIT
# ======================================================================

def validate_class_metrics_against_confusion(
    class_df,
    confusion,
):

    banner(
        "3. CLASS METRICS ↔ CONFUSION MATRIX AUDIT"
    )

    rows = []

    for class_id in range(
        NUM_CLASSES
    ):

        row = class_df[
            class_df["class"] == class_id
        ].iloc[0]

        confusion_actual = int(
            confusion[
                class_id,
                :
            ].sum()
        )

        confusion_predicted = int(
            confusion[
                :,
                class_id
            ].sum()
        )

        confusion_tp = int(
            confusion[
                class_id,
                class_id
            ]
        )

        confusion_fp = (
            confusion_predicted
            - confusion_tp
        )

        confusion_fn = (
            confusion_actual
            - confusion_tp
        )

        step88_support = int(
            row["support"]
        )

        step88_predicted = int(
            row["predicted_pixels"]
        )

        step88_tp = int(
            row["true_positive"]
        )

        step88_fp = int(
            row["false_positive"]
        )

        step88_fn = int(
            row["false_negative"]
        )

        checks = {
            "support_matches": (
                step88_support
                == confusion_actual
            ),
            "predicted_matches": (
                step88_predicted
                == confusion_predicted
            ),
            "tp_matches": (
                step88_tp
                == confusion_tp
            ),
            "fp_matches": (
                step88_fp
                == confusion_fp
            ),
            "fn_matches": (
                step88_fn
                == confusion_fn
            ),
        }

        all_match = all(
            checks.values()
        )

        rows.append(
            {
                "class": class_id,
                "step88_support": step88_support,
                "confusion_actual_pixels": (
                    confusion_actual
                ),
                "step88_predicted_pixels": (
                    step88_predicted
                ),
                "confusion_predicted_pixels": (
                    confusion_predicted
                ),
                "step88_true_positive": step88_tp,
                "confusion_true_positive": confusion_tp,
                "step88_false_positive": step88_fp,
                "confusion_false_positive": confusion_fp,
                "step88_false_negative": step88_fn,
                "confusion_false_negative": confusion_fn,
                "support_matches": checks[
                    "support_matches"
                ],
                "predicted_matches": checks[
                    "predicted_matches"
                ],
                "tp_matches": checks[
                    "tp_matches"
                ],
                "fp_matches": checks[
                    "fp_matches"
                ],
                "fn_matches": checks[
                    "fn_matches"
                ],
                "all_metrics_match": all_match,
            }
        )

        if not all_match:

            raise RuntimeError(
                "Step 88 class metrics do not match "
                "the confusion matrix for class "
                f"{class_id}: {checks}"
            )

    audit_df = pd.DataFrame(
        rows
    )

    print(
        "PASS: Step 88 class metrics match "
        "the confusion matrix for all 16 classes."
    )

    return audit_df


# ======================================================================
# CLASS IMBALANCE ANALYSIS
# ======================================================================

def analyze_class_imbalance(
    class_df,
    confusion,
):

    banner(
        "4. CLASS IMBALANCE ANALYSIS"
    )

    total_pixels = int(
        confusion.sum()
    )

    if total_pixels <= 0:

        raise RuntimeError(
            "Confusion matrix contains zero pixels."
        )

    print(
        f"Total TEST pixels : {total_pixels}"
    )

    rows = []

    for class_id in range(
        NUM_CLASSES
    ):

        row = class_df[
            class_df["class"] == class_id
        ].iloc[0]

        actual_pixels = int(
            row["support"]
        )

        predicted_pixels = int(
            row["predicted_pixels"]
        )

        f1 = finite_or_zero(
            row["f1"]
        )

        support_fraction = (
            actual_pixels
            / total_pixels
        )

        rows.append(
            {
                "class": class_id,
                "actual_pixels": actual_pixels,
                "predicted_pixels": predicted_pixels,
                "support_fraction": safe_float(
                    support_fraction
                ),
                "f1": safe_float(f1),
            }
        )

    result_df = pd.DataFrame(
        rows
    )

    dense = result_df[
        result_df["class"]
        == DENSE_SARGASSUM_CLASS
    ].iloc[0]

    sparse = result_df[
        result_df["class"]
        == SPARSE_SARGASSUM_CLASS
    ].iloc[0]

    print()
    print(
        "DENSE SARGASSUM:"
    )

    print(
        f"  Actual pixels     : "
        f"{int(dense['actual_pixels'])}"
    )

    print(
        f"  Predicted pixels  : "
        f"{int(dense['predicted_pixels'])}"
    )

    print(
        f"  Support fraction  : "
        f"{dense['support_fraction']:.8f}"
    )

    print(
        f"  F1                : "
        f"{dense['f1']:.8f}"
    )

    print()
    print(
        "SPARSE SARGASSUM:"
    )

    print(
        f"  Actual pixels     : "
        f"{int(sparse['actual_pixels'])}"
    )

    print(
        f"  Predicted pixels  : "
        f"{int(sparse['predicted_pixels'])}"
    )

    print(
        f"  Support fraction  : "
        f"{sparse['support_fraction']:.8f}"
    )

    print(
        f"  F1                : "
        f"{sparse['f1']:.8f}"
    )

    return result_df


# ======================================================================
# CONFUSION MATRIX ANALYSIS
# ======================================================================

def analyze_confusion(
    confusion,
):

    banner(
        "5. CONFUSION MATRIX ANALYSIS"
    )

    total_pixels = int(
        confusion.sum()
    )

    print(
        f"Total confusion pixels : "
        f"{total_pixels}"
    )

    rows = []

    for class_id in range(
        NUM_CLASSES
    ):

        actual = int(
            confusion[
                class_id,
                :
            ].sum()
        )

        predicted = int(
            confusion[
                :,
                class_id
            ].sum()
        )

        tp = int(
            confusion[
                class_id,
                class_id
            ]
        )

        fp = (
            predicted
            - tp
        )

        fn = (
            actual
            - tp
        )

        recall = (
            tp / actual
            if actual > 0
            else 0.0
        )

        precision = (
            tp / predicted
            if predicted > 0
            else 0.0
        )

        row = {
            "class": class_id,
            "actual_pixels": actual,
            "predicted_pixels": predicted,
            "true_positive": tp,
            "false_positive": fp,
            "false_negative": fn,
            "recall": safe_float(
                recall
            ),
            "precision": safe_float(
                precision
            ),
        }

        if actual > tp:

            error_row = (
                confusion[
                    class_id,
                    :
                ].copy()
            )

            error_row[
                class_id
            ] = 0

            dominant_destination = int(
                np.argmax(
                    error_row
                )
            )

            dominant_error_pixels = int(
                error_row[
                    dominant_destination
                ]
            )

        else:

            dominant_destination = -1
            dominant_error_pixels = 0

        row[
            "dominant_error_destination"
        ] = dominant_destination

        row[
            "dominant_error_pixels"
        ] = dominant_error_pixels

        rows.append(row)

    result_df = pd.DataFrame(
        rows
    )

    for class_id in [
        DENSE_SARGASSUM_CLASS,
        SPARSE_SARGASSUM_CLASS,
    ]:

        row = result_df[
            result_df["class"]
            == class_id
        ].iloc[0]

        print()
        print(
            f"Class {class_id}:"
        )

        print(
            f"  Actual    : "
            f"{int(row['actual_pixels'])}"
        )

        print(
            f"  Predicted : "
            f"{int(row['predicted_pixels'])}"
        )

        print(
            f"  Recall    : "
            f"{row['recall']:.8f}"
        )

        print(
            f"  Precision : "
            f"{row['precision']:.8f}"
        )

        print(
            "  Dominant error destination : "
            f"{int(row['dominant_error_destination'])}"
        )

        print(
            "  Dominant error pixels      : "
            f"{int(row['dominant_error_pixels'])}"
        )

    return result_df


# ======================================================================
# PROBABILITY ANALYSIS
# ======================================================================

def analyze_probability(
    patch_df,
    threshold,
):

    banner(
        "6. SARGASSUM PROBABILITY ANALYSIS"
    )

    print(
        f"Probability threshold : "
        f"{threshold:.6f}"
    )

    max_prob = pd.to_numeric(
        patch_df[
            "max_sargassum_probability"
        ],
        errors="coerce",
    )

    mean_prob = pd.to_numeric(
        patch_df[
            "mean_sargassum_probability"
        ],
        errors="coerce",
    )

    if not np.all(
        np.isfinite(
            max_prob.to_numpy()
        )
    ):

        raise RuntimeError(
            "Non-finite max probability found."
        )

    if not np.all(
        np.isfinite(
            mean_prob.to_numpy()
        )
    ):

        raise RuntimeError(
            "Non-finite mean probability found."
        )

    actual_present = parse_bool_series(
        patch_df[
            "actual_sargassum_present"
        ],
        "actual_sargassum_present",
    )

    positive_max = max_prob[
        actual_present
    ]

    negative_max = max_prob[
        ~actual_present
    ]

    positive_mean = mean_prob[
        actual_present
    ]

    negative_mean = mean_prob[
        ~actual_present
    ]

    if len(
        positive_max
    ) == 0:

        raise RuntimeError(
            "No actual Sargassum patches found "
            "in evaluated TEST set."
        )

    if len(
        negative_max
    ) == 0:

        raise RuntimeError(
            "No actual non-Sargassum patches found "
            "in evaluated TEST set."
        )

    def stats(series):

        if len(series) == 0:

            return {
                "count": 0,
                "minimum": 0.0,
                "maximum": 0.0,
                "mean": 0.0,
                "median": 0.0,
            }

        return {
            "count": int(
                len(series)
            ),
            "minimum": safe_float(
                series.min()
            ),
            "maximum": safe_float(
                series.max()
            ),
            "mean": safe_float(
                series.mean()
            ),
            "median": safe_float(
                series.median()
            ),
        }

    all_max = stats(
        max_prob
    )

    all_mean = stats(
        mean_prob
    )

    positive_max_stats = stats(
        positive_max
    )

    negative_max_stats = stats(
        negative_max
    )

    positive_mean_stats = stats(
        positive_mean
    )

    negative_mean_stats = stats(
        negative_mean
    )

    positive_max_mean = (
        positive_max_stats["mean"]
    )

    negative_max_mean = (
        negative_max_stats["mean"]
    )

    separation = (
        positive_max_mean
        - negative_max_mean
    )

    print()
    print(
        "MAX SARGASSUM PROBABILITY"
    )

    print(
        f"  Minimum : "
        f"{all_max['minimum']:.8f}"
    )

    print(
        f"  Maximum : "
        f"{all_max['maximum']:.8f}"
    )

    print(
        f"  Mean    : "
        f"{all_max['mean']:.8f}"
    )

    print(
        f"  Median  : "
        f"{all_max['median']:.8f}"
    )

    print()
    print(
        "MEAN SARGASSUM PROBABILITY"
    )

    print(
        f"  Minimum : "
        f"{all_mean['minimum']:.8f}"
    )

    print(
        f"  Maximum : "
        f"{all_mean['maximum']:.8f}"
    )

    print(
        f"  Mean    : "
        f"{all_mean['mean']:.8f}"
    )

    print(
        f"  Median  : "
        f"{all_mean['median']:.8f}"
    )

    print()
    print(
        "ACTUAL SARGASSUM PATCHES — MAX PROBABILITY"
    )

    print(
        f"  Count  : "
        f"{positive_max_stats['count']}"
    )

    print(
        f"  Min    : "
        f"{positive_max_stats['minimum']:.8f}"
    )

    print(
        f"  Max    : "
        f"{positive_max_stats['maximum']:.8f}"
    )

    print(
        f"  Mean   : "
        f"{positive_max_stats['mean']:.8f}"
    )

    print(
        f"  Median : "
        f"{positive_max_stats['median']:.8f}"
    )

    print()
    print(
        "ACTUAL NON-SARGASSUM PATCHES — MAX PROBABILITY"
    )

    print(
        f"  Count  : "
        f"{negative_max_stats['count']}"
    )

    print(
        f"  Min    : "
        f"{negative_max_stats['minimum']:.8f}"
    )

    print(
        f"  Max    : "
        f"{negative_max_stats['maximum']:.8f}"
    )

    print(
        f"  Mean   : "
        f"{negative_max_stats['mean']:.8f}"
    )

    print(
        f"  Median : "
        f"{negative_max_stats['median']:.8f}"
    )

    print()
    print(
        "PROBABILITY SEPARATION:"
    )

    print(
        "  Positive max-probability mean "
        "- negative max-probability mean : "
        f"{separation:.8f}"
    )

    analysis = {
        "threshold": safe_float(
            threshold
        ),

        "all_max_probability": all_max,

        "all_mean_probability": all_mean,

        "actual_sargassum_max_probability": (
            positive_max_stats
        ),

        "actual_non_sargassum_max_probability": (
            negative_max_stats
        ),

        "actual_sargassum_mean_probability": (
            positive_mean_stats
        ),

        "actual_non_sargassum_mean_probability": (
            negative_mean_stats
        ),

        "positive_minus_negative_max_mean": (
            safe_float(
                separation
            )
        ),
    }

    rows = []

    for group_name, series in [
        (
            "all_patches_max_probability",
            max_prob,
        ),
        (
            "actual_sargassum_max_probability",
            positive_max,
        ),
        (
            "actual_non_sargassum_max_probability",
            negative_max,
        ),
        (
            "actual_sargassum_mean_probability",
            positive_mean,
        ),
        (
            "actual_non_sargassum_mean_probability",
            negative_mean,
        ),
    ]:

        s = stats(
            series
        )

        rows.append(
            {
                "group": group_name,
                "count": s["count"],
                "minimum": s["minimum"],
                "maximum": s["maximum"],
                "mean": s["mean"],
                "median": s["median"],
            }
        )

    probability_df = pd.DataFrame(
        rows
    )

    return (
        analysis,
        probability_df,
    )


# ======================================================================
# PATCH PRESENCE COUNTS
# ======================================================================

def calculate_presence_counts(
    actual,
    predicted,
):

    actual = np.asarray(
        actual,
        dtype=bool,
    )

    predicted = np.asarray(
        predicted,
        dtype=bool,
    )

    if len(actual) != len(predicted):

        raise RuntimeError(
            "Actual and predicted patch presence "
            "arrays have different lengths."
        )

    tp = int(
        np.count_nonzero(
            actual
            & predicted
        )
    )

    fp = int(
        np.count_nonzero(
            ~actual
            & predicted
        )
    )

    fn = int(
        np.count_nonzero(
            actual
            & ~predicted
        )
    )

    tn = int(
        np.count_nonzero(
            ~actual
            & ~predicted
        )
    )

    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
    }


# ======================================================================
# PATCH LEVEL ANALYSIS
# ======================================================================

def analyze_patch_errors(
    patch_df,
    threshold,
):

    banner(
        "7. PATCH-LEVEL ERROR ANALYSIS"
    )

    actual_presence = parse_bool_series(
        patch_df[
            "actual_sargassum_present"
        ],
        "actual_sargassum_present",
    )

    hard_presence = parse_bool_series(
        patch_df[
            "predicted_sargassum_present_hard_argmax"
        ],
        "predicted_sargassum_present_hard_argmax",
    )

    threshold_presence = parse_bool_series(
        patch_df[
            "predicted_sargassum_present_probability_threshold"
        ],
        "predicted_sargassum_present_probability_threshold",
    )

    hard_counts = calculate_presence_counts(
        actual_presence,
        hard_presence,
    )

    threshold_counts = calculate_presence_counts(
        actual_presence,
        threshold_presence,
    )

    print()
    print(
        "PATCH PRESENCE — HARD ARGMAX"
    )

    print(
        f"  TP : {hard_counts['tp']}"
    )

    print(
        f"  FP : {hard_counts['fp']}"
    )

    print(
        f"  FN : {hard_counts['fn']}"
    )

    print(
        f"  TN : {hard_counts['tn']}"
    )

    print()
    print(
        "PATCH PRESENCE — TRAIN-DERIVED THRESHOLD"
    )

    print(
        f"  TP : {threshold_counts['tp']}"
    )

    print(
        f"  FP : {threshold_counts['fp']}"
    )

    print(
        f"  FN : {threshold_counts['fn']}"
    )

    print(
        f"  TN : {threshold_counts['tn']}"
    )

    patch_analysis = patch_df.copy()

    patch_analysis[
        "threshold"
    ] = safe_float(
        threshold
    )

    # --------------------------------------------------------------
    # EXPLICIT BOOLEAN COLUMNS
    # --------------------------------------------------------------

    patch_analysis[
        "actual_sargassum_present_parsed"
    ] = actual_presence

    patch_analysis[
        "predicted_sargassum_present_hard_argmax_parsed"
    ] = hard_presence

    patch_analysis[
        "predicted_sargassum_present_probability_threshold_parsed"
    ] = threshold_presence

    # --------------------------------------------------------------
    # PROBABILITY THRESHOLD CHECK
    # --------------------------------------------------------------

    max_probability = pd.to_numeric(
        patch_analysis[
            "max_sargassum_probability"
        ],
        errors="coerce",
    )

    if not np.all(
        np.isfinite(
            max_probability.to_numpy()
        )
    ):

        raise RuntimeError(
            "Non-finite maximum Sargassum probability "
            "found during patch analysis."
        )

    patch_analysis[
        "probability_above_threshold"
    ] = (
        max_probability
        >= threshold
    )

    # --------------------------------------------------------------
    # CROSS-CHECK STORED THRESHOLD PREDICTION
    # --------------------------------------------------------------

    stored_threshold_prediction = (
        threshold_presence.to_numpy()
    )

    calculated_threshold_prediction = (
        max_probability.to_numpy()
        >= threshold
    )

    threshold_prediction_matches = np.array_equal(
        stored_threshold_prediction,
        calculated_threshold_prediction,
    )

    print()
    print(
        "Threshold prediction cross-check:"
    )

    print(
        "  Stored Step 88 prediction matches "
        "max_probability >= Step 87 threshold : "
        f"{threshold_prediction_matches}"
    )

    if not threshold_prediction_matches:

        mismatch_count = int(
            np.count_nonzero(
                stored_threshold_prediction
                != calculated_threshold_prediction
            )
        )

        raise RuntimeError(
            "Step 88 threshold presence predictions "
            "do not match max_sargassum_probability "
            "against the Step 87 TRAIN-only threshold. "
            f"Mismatches: {mismatch_count}"
        )

    print(
        "PASS: Stored probability-threshold patch "
        "predictions are consistent with the "
        "TRAIN-derived threshold."
    )

    return (
        patch_analysis,
        hard_counts,
        threshold_counts,
    )


# ======================================================================
# EXCLUDED PATCH ANALYSIS
# ======================================================================

def analyze_excluded(
    excluded_df,
):

    banner(
        "8. EXCLUDED TEST PATCH ANALYSIS"
    )

    print(
        f"Excluded TEST rows : "
        f"{len(excluded_df)}"
    )

    rows = []

    for _, row in excluded_df.iterrows():

        patch_id = str(
            row[
                "patch_id"
            ]
        )

        reason = str(
            row[
                "reason"
            ]
        )

        print()
        print(
            f"Patch: {patch_id}"
        )

        print(
            f"Reason: {reason}"
        )

        rows.append(
            {
                "patch_id": patch_id,
                "reason": reason,
                "status": "excluded",
            }
        )

    return pd.DataFrame(
        rows
    )


# ======================================================================
# PATCH ACCOUNTING AUDIT
# ======================================================================

def validate_patch_accounting(
    patch_df,
    excluded_df,
    official_test_count,
):

    banner(
        "8A. TEST PATCH ACCOUNTING AUDIT"
    )

    evaluated_ids = set(
        patch_df[
            "patch_id"
        ]
        .astype(str)
        .tolist()
    )

    excluded_ids = set(
        excluded_df[
            "patch_id"
        ]
        .astype(str)
        .tolist()
    )

    overlap = (
        evaluated_ids
        & excluded_ids
    )

    if overlap:

        raise RuntimeError(
            "Patch IDs occur in both evaluated "
            "and excluded TEST sets: "
            f"{sorted(overlap)}"
        )

    total_unique = (
        len(evaluated_ids)
        + len(excluded_ids)
    )

    print(
        f"Evaluated unique patch IDs : "
        f"{len(evaluated_ids)}"
    )

    print(
        f"Excluded unique patch IDs  : "
        f"{len(excluded_ids)}"
    )

    print(
        f"Combined unique patch IDs  : "
        f"{total_unique}"
    )

    print(
        f"Official TEST patches      : "
        f"{official_test_count}"
    )

    if total_unique != official_test_count:

        raise RuntimeError(
            "Unique evaluated + excluded patch IDs "
            "do not equal official TEST patch count."
        )

    print()
    print(
        "PASS: TEST patch accounting is complete."
    )


# ======================================================================
# DIAGNOSTIC FLAGS
# ======================================================================

def determine_diagnostic_flags(
    class_df,
    confusion_df,
    patch_df,
    probability_analysis,
    hard_counts,
    threshold_counts,
    excluded_df,
    official_test_count,
    evaluated_count,
):

    banner(
        "9. DIAGNOSTIC FLAGS"
    )

    flags = []

    def add_flag(
        name,
        status,
        severity,
        observation,
    ):

        flags.append(
            {
                "flag": name,
                "status": status,
                "severity": severity,
                "observation": observation,
            }
        )

    # --------------------------------------------------------------
    # 1. HARD ARGMAX ZERO DETECTION
    # --------------------------------------------------------------

    hard_tp = int(
        hard_counts["tp"]
    )

    hard_fp = int(
        hard_counts["fp"]
    )

    hard_fn = int(
        hard_counts["fn"]
    )

    hard_tn = int(
        hard_counts["tn"]
    )

    if (
        hard_tp == 0
        and hard_fp == 0
        and hard_fn > 0
    ):

        add_flag(
            "HARD_ARGMAX_NO_SARGASSUM_DETECTION",
            "TRIGGERED",
            "HIGH",
            (
                "Hard argmax predicted zero "
                "Sargassum-positive patches."
            ),
        )

    else:

        add_flag(
            "HARD_ARGMAX_NO_SARGASSUM_DETECTION",
            "NOT_TRIGGERED",
            "INFO",
            (
                "Hard argmax produced at least "
                "some positive patch predictions."
            ),
        )

    # --------------------------------------------------------------
    # 2. HARD PIXEL ZERO PREDICTION
    # --------------------------------------------------------------

    dense = class_df[
        class_df["class"]
        == DENSE_SARGASSUM_CLASS
    ].iloc[0]

    sparse = class_df[
        class_df["class"]
        == SPARSE_SARGASSUM_CLASS
    ].iloc[0]

    dense_predicted = int(
        dense[
            "predicted_pixels"
        ]
    )

    sparse_predicted = int(
        sparse[
            "predicted_pixels"
        ]
    )

    if (
        dense_predicted == 0
        and sparse_predicted == 0
    ):

        add_flag(
            "HARD_ARGMAX_ZERO_SARGASSUM_PIXELS",
            "TRIGGERED",
            "HIGH",
            (
                "Neither Dense nor Sparse "
                "Sargassum received any hard "
                "argmax predicted pixels."
            ),
        )

    else:

        add_flag(
            "HARD_ARGMAX_ZERO_SARGASSUM_PIXELS",
            "NOT_TRIGGERED",
            "INFO",
            (
                "At least one Sargassum class "
                "received hard predictions."
            ),
        )

    # --------------------------------------------------------------
    # 3. CLASS IMBALANCE
    # --------------------------------------------------------------

    total_pixels = int(
        class_df[
            "support"
        ].sum()
    )

    dense_support = int(
        dense[
            "support"
        ]
    )

    sparse_support = int(
        sparse[
            "support"
        ]
    )

    combined_support = (
        dense_support
        + sparse_support
    )

    if combined_support > 0:

        fraction = (
            combined_support
            / max(
                1,
                total_pixels,
            )
        )

    else:

        fraction = 0.0

    if fraction < 0.001:

        add_flag(
            "EXTREME_SARGASSUM_CLASS_IMBALANCE",
            "TRIGGERED",
            "HIGH",
            (
                "Combined Dense + Sparse "
                "Sargassum support is below "
                "0.1% of TEST pixels."
            ),
        )

    else:

        add_flag(
            "EXTREME_SARGASSUM_CLASS_IMBALANCE",
            "NOT_TRIGGERED",
            "INFO",
            (
                "Combined Sargassum support is "
                "not below the 0.1% diagnostic threshold."
            ),
        )

    # --------------------------------------------------------------
    # 4. THRESHOLD ALL-POSITIVE PATCH BEHAVIOR
    #
    # CORRECT LOGIC:
    #
    # predicted_positive = TP + FP
    #
    # NOT:
    #
    # FP == evaluated_count
    # --------------------------------------------------------------

    threshold_tp = int(
        threshold_counts["tp"]
    )

    threshold_fp = int(
        threshold_counts["fp"]
    )

    threshold_fn = int(
        threshold_counts["fn"]
    )

    threshold_tn = int(
        threshold_counts["tn"]
    )

    threshold_predicted_positive = (
        threshold_tp
        + threshold_fp
    )

    threshold_predicted_negative = (
        threshold_fn
        + threshold_tn
    )

    if (
        threshold_predicted_positive
        == evaluated_count
        and threshold_tp == 0
    ):

        add_flag(
            "THRESHOLD_ALL_PATCHES_FALSE_POSITIVE",
            "TRIGGERED",
            "HIGH",
            (
                "The TRAIN-derived threshold "
                "classifies every evaluated TEST "
                "patch as Sargassum-positive, "
                "while producing zero patch-level TP."
            ),
        )

    elif (
        threshold_predicted_positive
        == evaluated_count
    ):

        add_flag(
            "THRESHOLD_ALL_PATCHES_POSITIVE",
            "TRIGGERED",
            "HIGH",
            (
                "The TRAIN-derived threshold "
                "classifies every evaluated TEST "
                "patch as Sargassum-positive."
            ),
        )

    else:

        add_flag(
            "THRESHOLD_ALL_PATCHES_POSITIVE",
            "NOT_TRIGGERED",
            "INFO",
            (
                "The TRAIN-derived threshold does "
                "not classify every TEST patch as positive."
            ),
        )

    # --------------------------------------------------------------
    # 5. PROBABILITY SEPARATION
    # --------------------------------------------------------------

    separation = float(
        probability_analysis[
            "positive_minus_negative_max_mean"
        ]
    )

    if separation <= 0.005:

        add_flag(
            "WEAK_PROBABILITY_SEPARATION",
            "TRIGGERED",
            "HIGH",
            (
                "Maximum Sargassum probability "
                "shows weak separation between "
                "actual Sargassum and non-Sargassum "
                "patches."
            ),
        )

    else:

        add_flag(
            "WEAK_PROBABILITY_SEPARATION",
            "NOT_TRIGGERED",
            "INFO",
            (
                "Probability separation exceeds "
                "the Step 89 diagnostic threshold."
            ),
        )

    # --------------------------------------------------------------
    # 6. PROBABILITY FLOOR ABOVE THRESHOLD
    # --------------------------------------------------------------

    all_max_min = float(
        probability_analysis[
            "all_max_probability"
        ][
            "minimum"
        ]
    )

    threshold_value = float(
        probability_analysis[
            "threshold"
        ]
    )

    if (
        all_max_min
        >= threshold_value
    ):

        add_flag(
            "MAX_PROBABILITY_FLOOR_ABOVE_THRESHOLD",
            "TRIGGERED",
            "HIGH",
            (
                "Even the minimum patch-level "
                "maximum Sargassum probability is "
                "above the TRAIN-derived threshold."
            ),
        )

    else:

        add_flag(
            "MAX_PROBABILITY_FLOOR_ABOVE_THRESHOLD",
            "NOT_TRIGGERED",
            "INFO",
            (
                "At least one TEST patch has maximum "
                "Sargassum probability below threshold."
            ),
        )

    # --------------------------------------------------------------
    # 7. EXCLUDED PATCHES
    # --------------------------------------------------------------

    if len(excluded_df) > 0:

        reasons = (
            excluded_df[
                "reason"
            ]
            .astype(str)
            .str.upper()
            .tolist()
        )

        nonfinite_count = sum(
            "NON_FINITE"
            in reason
            for reason in reasons
        )

        if nonfinite_count > 0:

            add_flag(
                "NONFINITE_TEST_IMAGES_EXCLUDED",
                "TRIGGERED",
                "MEDIUM",
                (
                    f"{nonfinite_count} TEST patches "
                    "were excluded because real image "
                    "values were non-finite."
                ),
            )

        else:

            add_flag(
                "NONFINITE_TEST_IMAGES_EXCLUDED",
                "NOT_TRIGGERED",
                "INFO",
                (
                    "Excluded TEST patches do not "
                    "contain a NON_FINITE reason."
                ),
            )

    else:

        add_flag(
            "NONFINITE_TEST_IMAGES_EXCLUDED",
            "NOT_TRIGGERED",
            "INFO",
            "No TEST patches were excluded.",
        )

    # --------------------------------------------------------------
    # 8. TEST COMPLETENESS
    # --------------------------------------------------------------

    if (
        evaluated_count
        + len(excluded_df)
        == official_test_count
    ):

        add_flag(
            "TEST_ACCOUNTING_COMPLETE",
            "PASS",
            "INFO",
            (
                "Evaluated + excluded TEST patches "
                "equal the official TEST count."
            ),
        )

    else:

        add_flag(
            "TEST_ACCOUNTING_COMPLETE",
            "FAIL",
            "HIGH",
            (
                "Evaluated + excluded TEST patches "
                "do not equal official TEST count."
            ),
        )

    # --------------------------------------------------------------
    # 9. THRESHOLD PROVENANCE
    # --------------------------------------------------------------

    add_flag(
        "THRESHOLD_TUNED_ON_TEST",
        "NOT_USED",
        "INFO",
        (
            "Step 89 uses the Step 87 TRAIN-only "
            "threshold without modification."
        ),
    )

    # --------------------------------------------------------------
    # 10. MODEL TRAINING
    # --------------------------------------------------------------

    add_flag(
        "TEST_TRAINING",
        "NOT_USED",
        "INFO",
        (
            "Step 89 performs read-only analysis."
        ),
    )

    # --------------------------------------------------------------
    # 11. TEST OPTIMIZATION
    # --------------------------------------------------------------

    add_flag(
        "TEST_OPTIMIZATION",
        "NOT_USED",
        "INFO",
        (
            "Step 89 does not optimize, tune, "
            "or modify the official TEST evaluation."
        ),
    )

    result_df = pd.DataFrame(
        flags
    )

    for _, row in result_df.iterrows():

        print(
            f"{row['flag']}: "
            f"{row['status']} "
            f"[{row['severity']}]"
        )

        print(
            f"  {row['observation']}"
        )

    return result_df


# ======================================================================
# SCIENTIFIC INTERPRETATION
# ======================================================================

def generate_interpretation(
    class_df,
    probability_analysis,
    hard_counts,
    threshold_counts,
    excluded_df,
):

    dense = class_df[
        class_df["class"]
        == DENSE_SARGASSUM_CLASS
    ].iloc[0]

    sparse = class_df[
        class_df["class"]
        == SPARSE_SARGASSUM_CLASS
    ].iloc[0]

    dense_recall = finite_or_zero(
        dense["recall"]
    )

    sparse_recall = finite_or_zero(
        sparse["recall"]
    )

    separation = finite_or_zero(
        probability_analysis[
            "positive_minus_negative_max_mean"
        ]
    )

    threshold_fp = int(
        threshold_counts["fp"]
    )

    threshold_tp = int(
        threshold_counts["tp"]
    )

    hard_tp = int(
        hard_counts["tp"]
    )

    threshold_predicted_positive = (
        threshold_tp
        + threshold_fp
    )

    evaluated_count = (
        threshold_tp
        + threshold_fp
        + threshold_counts["fn"]
        + threshold_counts["tn"]
    )

    interpretation = []

    if (
        dense_recall == 0.0
        and sparse_recall == 0.0
    ):

        interpretation.append(
            "The official TEST evaluation "
            "demonstrates zero pixel-level recall "
            "for both Dense and Sparse Sargassum."
        )

    if hard_tp == 0:

        interpretation.append(
            "Hard argmax produced no "
            "patch-level Sargassum true positives."
        )

    if (
        threshold_tp > 0
        and threshold_fp > 0
    ):

        interpretation.append(
            "The TRAIN-derived probability threshold "
            "detects actual Sargassum patches but also "
            "produces false-positive patch detections."
        )

    if (
        threshold_predicted_positive
        == evaluated_count
    ):

        interpretation.append(
            "The TRAIN-derived probability threshold "
            "classifies every evaluated TEST patch "
            "as Sargassum-positive."
        )

    if separation <= 0.005:

        interpretation.append(
            "The TEST probability distributions "
            "show weak separation between actual "
            "Sargassum and non-Sargassum patches."
        )

    if len(excluded_df) > 0:

        interpretation.append(
            f"{len(excluded_df)} official TEST patches "
            "were excluded by Step 88 because their "
            "real image values were non-finite."
        )

    interpretation.append(
        "These observations are diagnostic only. "
        "Step 89 does not retrain or modify the model."
    )

    return interpretation


# ======================================================================
# SAVE OUTPUTS
# ======================================================================

def save_outputs(
    step88_results,
    class_df,
    class_analysis_df,
    confusion_analysis_df,
    patch_analysis_df,
    probability_analysis,
    probability_df,
    diagnostic_df,
    excluded_analysis_df,
    class_metric_audit_df,
    hard_counts,
    threshold_counts,
    threshold,
    interpretation,
):

    banner(
        "10. SAVING STEP 89 RESULTS"
    )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    # --------------------------------------------------------------
    # CLASS ANALYSIS
    # --------------------------------------------------------------

    class_analysis_df.to_csv(
        CLASS_ANALYSIS_PATH,
        index=False,
    )

    # --------------------------------------------------------------
    # CONFUSION ANALYSIS
    # --------------------------------------------------------------

    confusion_analysis_df.to_csv(
        CONFUSION_ANALYSIS_PATH,
        index=False,
    )

    # --------------------------------------------------------------
    # PATCH ANALYSIS
    # --------------------------------------------------------------

    patch_analysis_df.to_csv(
        PATCH_ANALYSIS_PATH,
        index=False,
    )

    # --------------------------------------------------------------
    # PROBABILITY ANALYSIS
    # --------------------------------------------------------------

    probability_df.to_csv(
        PROBABILITY_ANALYSIS_PATH,
        index=False,
    )

    # --------------------------------------------------------------
    # DIAGNOSTIC FLAGS
    # --------------------------------------------------------------

    diagnostic_df.to_csv(
        DIAGNOSTIC_FLAGS_PATH,
        index=False,
    )

    # --------------------------------------------------------------
    # EXCLUDED
    # --------------------------------------------------------------

    excluded_analysis_df.to_csv(
        EXCLUDED_ANALYSIS_PATH,
        index=False,
    )

    # --------------------------------------------------------------
    # COMPLETE JSON
    # --------------------------------------------------------------

    complete_results = {

        "step": 89,

        "step_name": (
            "MARIDA OFFICIAL TEST ERROR ANALYSIS"
        ),

        "source": {

            "step88_results": str(
                STEP88_RESULTS_PATH
            ),

            "step88_class_metrics": str(
                STEP88_CLASS_METRICS_PATH
            ),

            "step88_confusion_matrix": str(
                STEP88_CONFUSION_PATH
            ),

            "step88_patch_results": str(
                STEP88_PATCH_RESULTS_PATH
            ),

            "step88_excluded": str(
                STEP88_EXCLUDED_PATH
            ),

            "step87_results": str(
                STEP87_RESULTS_PATH
            ),
        },

        "official_test": {

            "official_test_patches": int(
                step88_results[
                    "official_test_patches"
                ]
            ),

            "evaluated_test_patches": int(
                step88_results[
                    "evaluated_test_patches"
                ]
            ),

            "excluded_test_patches": int(
                step88_results[
                    "excluded_test_patches"
                ]
            ),
        },

        "threshold": {

            "value": safe_float(
                threshold
            ),

            "source": (
                "STEP 87 TRAIN ONLY"
            ),

            "test_tuning": False,
        },

        "hard_argmax_patch_presence": {

            "true_positive": int(
                hard_counts["tp"]
            ),

            "false_positive": int(
                hard_counts["fp"]
            ),

            "false_negative": int(
                hard_counts["fn"]
            ),

            "true_negative": int(
                hard_counts["tn"]
            ),
        },

        "probability_threshold_patch_presence": {

            "true_positive": int(
                threshold_counts["tp"]
            ),

            "false_positive": int(
                threshold_counts["fp"]
            ),

            "false_negative": int(
                threshold_counts["fn"]
            ),

            "true_negative": int(
                threshold_counts["tn"]
            ),
        },

        "probability_analysis": (
            probability_analysis
        ),

        "class_imbalance": (
            class_analysis_df
            .to_dict(
                orient="records"
            )
        ),

        "confusion_analysis": (
            confusion_analysis_df
            .to_dict(
                orient="records"
            )
        ),

        "class_metric_confusion_audit": (
            class_metric_audit_df
            .to_dict(
                orient="records"
            )
        ),

        "diagnostic_flags": (
            diagnostic_df
            .to_dict(
                orient="records"
            )
        ),

        "excluded_test_analysis": (
            excluded_analysis_df
            .to_dict(
                orient="records"
            )
        ),

        "scientific_interpretation": (
            interpretation
        ),

        "scientific_safety": {

            "read_only": True,

            "step88_outputs_only": True,

            "official_test_used_for_training": False,

            "official_test_used_for_optimization": False,

            "test_threshold_tuning": False,

            "threshold_source": (
                "STEP 87 TRAIN ONLY"
            ),

            "model_weights_changed": False,

            "retraining": False,

            "synthetic_values_created": False,

            "artificial_labels_created": False,

            "imputation": False,

            "interpolation": False,

            "spatial_averaging": False,

            "temporal_interpolation": False,

            "marida_modified": False,

            "step88_outputs_modified": False,
        },
    }

    json_dump(
        RESULTS_PATH,
        complete_results,
    )

    # --------------------------------------------------------------
    # AUDIT
    # --------------------------------------------------------------

    audit = {

        "step": 89,

        "status": "COMPLETED",

        "analysis_type": (
            "READ_ONLY OFFICIAL TEST ERROR ANALYSIS"
        ),

        "official_test_patches": int(
            step88_results[
                "official_test_patches"
            ]
        ),

        "evaluated_test_patches": int(
            step88_results[
                "evaluated_test_patches"
            ]
        ),

        "excluded_test_patches": int(
            step88_results[
                "excluded_test_patches"
            ]
        ),

        "probability_threshold": safe_float(
            threshold
        ),

        "threshold_source": (
            "STEP 87 TRAIN ONLY"
        ),

        "test_threshold_tuning": False,

        "test_training": False,

        "test_optimization": False,

        "model_weights_changed": False,

        "synthetic_data": False,

        "artificial_labels": False,

        "imputation": False,

        "interpolation": False,

        "spatial_averaging": False,

        "temporal_interpolation": False,

        "marida_modified": False,

        "step88_outputs_modified": False,

        "step89_is_read_only": True,

        "class_metrics_match_confusion_matrix": True,

        "evaluated_patch_ids_unique": True,

        "excluded_patch_ids_unique": True,

        "evaluated_excluded_patch_ids_disjoint": True,

        "test_patch_accounting_complete": True,

        "boolean_values_explicitly_parsed": True,

        "threshold_prediction_cross_check": True,
    }

    json_dump(
        AUDIT_PATH,
        audit,
    )

    print()

    print(
        "Saved:"
    )

    print(
        RESULTS_PATH
    )

    print(
        CLASS_ANALYSIS_PATH
    )

    print(
        CONFUSION_ANALYSIS_PATH
    )

    print(
        PATCH_ANALYSIS_PATH
    )

    print(
        PROBABILITY_ANALYSIS_PATH
    )

    print(
        DIAGNOSTIC_FLAGS_PATH
    )

    print(
        EXCLUDED_ANALYSIS_PATH
    )

    print(
        AUDIT_PATH
    )


# ======================================================================
# FINAL REPORT
# ======================================================================

def print_final_report(
    probability_analysis,
    hard_counts,
    threshold_counts,
    diagnostic_df,
    excluded_df,
    interpretation,
):

    banner(
        "STEP 89 COMPLETED"
    )

    print(
        "MARIDA OFFICIAL TEST ERROR ANALYSIS"
    )

    print()

    print(
        "PATCH PRESENCE — HARD ARGMAX"
    )

    print(
        f"  TP : {hard_counts['tp']}"
    )

    print(
        f"  FP : {hard_counts['fp']}"
    )

    print(
        f"  FN : {hard_counts['fn']}"
    )

    print(
        f"  TN : {hard_counts['tn']}"
    )

    print()

    print(
        "PATCH PRESENCE — TRAIN-DERIVED THRESHOLD"
    )

    print(
        f"  Threshold : "
        f"{probability_analysis['threshold']:.6f}"
    )

    print(
        f"  TP : {threshold_counts['tp']}"
    )

    print(
        f"  FP : {threshold_counts['fp']}"
    )

    print(
        f"  FN : {threshold_counts['fn']}"
    )

    print(
        f"  TN : {threshold_counts['tn']}"
    )

    predicted_positive = (
        threshold_counts["tp"]
        + threshold_counts["fp"]
    )

    evaluated = (
        threshold_counts["tp"]
        + threshold_counts["fp"]
        + threshold_counts["fn"]
        + threshold_counts["tn"]
    )

    print()

    print(
        "THRESHOLD PATCH ACCOUNTING"
    )

    print(
        f"  Predicted positive : "
        f"{predicted_positive}"
    )

    print(
        f"  Evaluated patches  : "
        f"{evaluated}"
    )

    if predicted_positive == evaluated:

        print(
            "  Result             : "
            "ALL EVALUATED PATCHES POSITIVE"
        )

    else:

        print(
            "  Result             : "
            "NOT ALL PATCHES POSITIVE"
        )

    print()

    print(
        "PROBABILITY SEPARATION"
    )

    print(
        "  Positive max-probability mean "
        "- negative max-probability mean : "
        f"{probability_analysis['positive_minus_negative_max_mean']:.8f}"
    )

    print()

    print(
        "EXCLUDED TEST PATCHES"
    )

    print(
        f"  Count : {len(excluded_df)}"
    )

    print()

    print(
        "DIAGNOSTIC FLAGS"
    )

    triggered = diagnostic_df[
        diagnostic_df["status"]
        == "TRIGGERED"
    ]

    if len(triggered) == 0:

        print(
            "  No diagnostic flags triggered."
        )

    else:

        for _, row in triggered.iterrows():

            print(
                f"  {row['flag']} "
                f"[{row['severity']}]"
            )

            print(
                f"    {row['observation']}"
            )

    print()

    print(
        "SCIENTIFIC INTERPRETATION"
    )

    for item in interpretation:

        print(
            f"  - {item}"
        )

    print()

    print(
        "=" * 70
    )

    print(
        "SCIENTIFIC SAFETY CONFIRMED"
    )

    print(
        "=" * 70
    )

    print(
        "  TEST training        : NO"
    )

    print(
        "  TEST optimization    : NO"
    )

    print(
        "  TEST threshold tune  : NO"
    )

    print(
        "  Model modification  : NO"
    )

    print(
        "  Synthetic data      : NO"
    )

    print(
        "  Artificial labels   : NO"
    )

    print(
        "  Imputation          : NO"
    )

    print(
        "  Interpolation      : NO"
    )

    print(
        "  MARIDA modification: NO"
    )


# ======================================================================
# MAIN
# ======================================================================

def main():

    banner(
        "SARGAWATCH STEP 89\n"
        "MARIDA OFFICIAL TEST ERROR ANALYSIS"
    )

    banner(
        "SCIENTIFIC SAFETY MODE"
    )

    safety_lines = [

        "READ-ONLY ANALYSIS",

        "STEP 88 OUTPUTS ONLY",

        "OFFICIAL TEST NOT USED FOR TRAINING",

        "OFFICIAL TEST NOT USED FOR OPTIMIZATION",

        "NO TEST THRESHOLD TUNING",

        "STEP 87 TRAIN-ONLY THRESHOLD PRESERVED",

        "NO MODEL WEIGHT CHANGES",

        "NO RETRAINING",

        "NO SYNTHETIC VALUES",

        "NO ARTIFICIAL LABELS",

        "NO IMPUTATION",

        "NO INTERPOLATION",

        "NO SPATIAL AVERAGING",

        "NO TEMPORAL INTERPOLATION",

        "NO MARIDA MODIFICATION",
    ]

    for line in safety_lines:

        print(
            f"  {line}"
        )

    try:

        # ----------------------------------------------------------
        # INPUTS
        # ----------------------------------------------------------

        check_inputs()

        # ----------------------------------------------------------
        # READ STEP 88
        # ----------------------------------------------------------

        step88_results = (
            load_step88_results()
        )

        class_df = (
            load_class_metrics()
        )

        confusion = (
            load_confusion()
        )

        patch_df = (
            load_patch_results()
        )

        excluded_df = (
            load_excluded()
        )

        # ----------------------------------------------------------
        # VALIDATE STEP 88
        # ----------------------------------------------------------

        validate_step88_outputs(
            step88_results=step88_results,
            class_df=class_df,
            confusion=confusion,
            patch_df=patch_df,
            excluded_df=excluded_df,
        )

        # ----------------------------------------------------------
        # STEP 87 THRESHOLD
        # ----------------------------------------------------------

        threshold = (
            load_step87_threshold()
        )

        # ----------------------------------------------------------
        # CLASS METRICS ↔ CONFUSION AUDIT
        # ----------------------------------------------------------

        class_metric_audit_df = (
            validate_class_metrics_against_confusion(
                class_df=class_df,
                confusion=confusion,
            )
        )

        # ----------------------------------------------------------
        # CLASS IMBALANCE
        # ----------------------------------------------------------

        class_analysis_df = (
            analyze_class_imbalance(
                class_df=class_df,
                confusion=confusion,
            )
        )

        # ----------------------------------------------------------
        # CONFUSION
        # ----------------------------------------------------------

        confusion_analysis_df = (
            analyze_confusion(
                confusion=confusion,
            )
        )

        # ----------------------------------------------------------
        # PROBABILITY
        # ----------------------------------------------------------

        (
            probability_analysis,
            probability_df,
        ) = analyze_probability(
            patch_df=patch_df,
            threshold=threshold,
        )

        # ----------------------------------------------------------
        # PATCH ERROR
        # ----------------------------------------------------------

        (
            patch_analysis_df,
            hard_counts,
            threshold_counts,
        ) = analyze_patch_errors(
            patch_df=patch_df,
            threshold=threshold,
        )

        # ----------------------------------------------------------
        # EXCLUDED
        # ----------------------------------------------------------

        excluded_analysis_df = (
            analyze_excluded(
                excluded_df
            )
        )

        # ----------------------------------------------------------
        # PATCH ACCOUNTING
        # ----------------------------------------------------------

        validate_patch_accounting(
            patch_df=patch_df,
            excluded_df=excluded_df,
            official_test_count=int(
                step88_results[
                    "official_test_patches"
                ]
            ),
        )

        # ----------------------------------------------------------
        # FLAGS
        # ----------------------------------------------------------

        diagnostic_df = (
            determine_diagnostic_flags(
                class_df=class_df,

                confusion_df=(
                    confusion_analysis_df
                ),

                patch_df=(
                    patch_analysis_df
                ),

                probability_analysis=(
                    probability_analysis
                ),

                hard_counts=(
                    hard_counts
                ),

                threshold_counts=(
                    threshold_counts
                ),

                excluded_df=(
                    excluded_df
                ),

                official_test_count=int(
                    step88_results[
                        "official_test_patches"
                    ]
                ),

                evaluated_count=int(
                    step88_results[
                        "evaluated_test_patches"
                    ]
                ),
            )
        )

        # ----------------------------------------------------------
        # INTERPRETATION
        # ----------------------------------------------------------

        interpretation = (
            generate_interpretation(
                class_df=class_df,

                probability_analysis=(
                    probability_analysis
                ),

                hard_counts=(
                    hard_counts
                ),

                threshold_counts=(
                    threshold_counts
                ),

                excluded_df=(
                    excluded_df
                ),
            )
        )

        # ----------------------------------------------------------
        # SAVE
        # ----------------------------------------------------------

        save_outputs(

            step88_results=(
                step88_results
            ),

            class_df=(
                class_df
            ),

            class_analysis_df=(
                class_analysis_df
            ),

            confusion_analysis_df=(
                confusion_analysis_df
            ),

            patch_analysis_df=(
                patch_analysis_df
            ),

            probability_analysis=(
                probability_analysis
            ),

            probability_df=(
                probability_df
            ),

            diagnostic_df=(
                diagnostic_df
            ),

            excluded_analysis_df=(
                excluded_analysis_df
            ),

            class_metric_audit_df=(
                class_metric_audit_df
            ),

            hard_counts=(
                hard_counts
            ),

            threshold_counts=(
                threshold_counts
            ),

            threshold=(
                threshold
            ),

            interpretation=(
                interpretation
            ),
        )

        # ----------------------------------------------------------
        # REPORT
        # ----------------------------------------------------------

        print_final_report(

            probability_analysis=(
                probability_analysis
            ),

            hard_counts=(
                hard_counts
            ),

            threshold_counts=(
                threshold_counts
            ),

            diagnostic_df=(
                diagnostic_df
            ),

            excluded_df=(
                excluded_df
            ),

            interpretation=(
                interpretation
            ),
        )

        print()

        print(
            "=" * 70
        )

        print(
            "STEP 89 FINISHED SUCCESSFULLY"
        )

        print(
            "=" * 70
        )

    except Exception as exc:

        print()

        print(
            "=" * 70
        )

        print(
            "STEP 89 FAILED"
        )

        print(
            "=" * 70
        )

        print(
            f"ERROR: {exc}"
        )

        traceback.print_exc()

        raise


if __name__ == "__main__":
    main()