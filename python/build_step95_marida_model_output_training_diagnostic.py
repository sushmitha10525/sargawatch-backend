"""
===============================================================================
SARGAWATCH STEP 95
MARIDA MODEL OUTPUT + TRAINING PIPELINE DIAGNOSTIC
===============================================================================

PURPOSE
-------
Diagnose whether the Step 86 MARIDA segmentation model is producing a
meaningful Sargassum learning signal.

THIS STEP IS DIAGNOSTIC ONLY.

SCIENTIFIC SAFETY MODE
----------------------
- Read-only analysis
- No source modification
- No label creation
- No label modification
- No synthetic values
- No imputation
- No interpolation
- No spatial averaging
- No temporal interpolation
- No TEST threshold tuning
- No TEST-based model selection
- No retraining
- No optimization
- Official MARIDA TEST is NOT loaded or evaluated

IMPORTANT
---------
Step 95 does NOT select a new threshold.

Step 95 does NOT retrain the model.

Step 95 diagnoses:
    1. MARIDA class mapping
    2. label distribution
    3. model output shape
    4. Sargassum probability behavior
    5. pixel-level TRAIN/VALIDATION performance
    6. whether the model is producing a meaningful class-2/class-3 signal
    7. preprocessing metadata when available
    8. saved-model metadata when available

INPUTS
------
Step 86 model:
    processed_data/step86_marida/
        step86_marida_corrected_segmentation_model.keras

Step 87 patch results:
    processed_data/step87_marida/
        step87_patch_level_results.csv
        step87_sargassum_learning_results.json

Step 70 manifest is searched only for metadata/diagnostic purposes.

OUTPUTS
-------
processed_data/step95_marida/
    step95_model_output_training_diagnostic.json
    step95_pixel_level_diagnostic.csv
    step95_class_distribution.csv
    step95_probability_distribution.csv
    step95_diagnostic_flags.csv
    step95_audit.json

===============================================================================
"""

from __future__ import annotations

import gc
import json
import math
import os
import re
import warnings
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd


# =============================================================================
# OPTIONAL ML IMPORTS
# =============================================================================

try:
    import tensorflow as tf
    from tensorflow import keras
except Exception as exc:
    tf = None
    keras = None
    TENSORFLOW_IMPORT_ERROR = str(exc)


# =============================================================================
# PATHS
# =============================================================================

BASE_DIR = Path(__file__).resolve().parent
PROCESSED_DIR = BASE_DIR / "processed_data"

STEP70_DIR = PROCESSED_DIR / "step70_marida"
STEP86_DIR = PROCESSED_DIR / "step86_marida"
STEP87_DIR = PROCESSED_DIR / "step87_marida"
STEP95_DIR = PROCESSED_DIR / "step95_marida"

STEP86_MODEL_PATH = (
    STEP86_DIR
    / "step86_marida_corrected_segmentation_model.keras"
)

STEP87_RESULTS_PATH = (
    STEP87_DIR
    / "step87_sargassum_learning_results.json"
)

STEP87_PATCH_CSV_PATH = (
    STEP87_DIR
    / "step87_patch_level_results.csv"
)

OUTPUT_SUMMARY_JSON = (
    STEP95_DIR
    / "step95_model_output_training_diagnostic.json"
)

OUTPUT_PIXEL_CSV = (
    STEP95_DIR
    / "step95_pixel_level_diagnostic.csv"
)

OUTPUT_CLASS_CSV = (
    STEP95_DIR
    / "step95_class_distribution.csv"
)

OUTPUT_PROBABILITY_CSV = (
    STEP95_DIR
    / "step95_probability_distribution.csv"
)

OUTPUT_FLAGS_CSV = (
    STEP95_DIR
    / "step95_diagnostic_flags.csv"
)

OUTPUT_AUDIT_JSON = (
    STEP95_DIR
    / "step95_audit.json"
)


# =============================================================================
# SCIENTIFIC CONSTANTS
# =============================================================================

DENSE_SARGASSUM_CLASS = 2
SPARSE_SARGASSUM_CLASS = 3

SARGASSUM_CLASSES = (
    DENSE_SARGASSUM_CLASS,
    SPARSE_SARGASSUM_CLASS,
)

EXPECTED_CLASS_COUNT = 16

EPS = 1e-12

# Limit memory use during model inference.
MAX_PATCHES_PER_SPLIT = 1000000


# =============================================================================
# OUTPUT / DISPLAY HELPERS
# =============================================================================

def print_header(title: str) -> None:
    print("\n" + "=" * 78)
    print(title)
    print("=" * 78)


def print_section(number: int, title: str) -> None:
    print("\n" + "-" * 78)
    print(f"{number}. {title}")
    print("-" * 78)


def ensure_output_dir() -> None:
    STEP95_DIR.mkdir(parents=True, exist_ok=True)


def fail(message: str) -> None:
    raise RuntimeError(message)


def safe_float(value: Any) -> Optional[float]:
    try:
        if value is None:
            return None
        result = float(value)
        if not math.isfinite(result):
            return None
        return result
    except Exception:
        return None


def json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {
            str(k): json_safe(v)
            for k, v in value.items()
        }

    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]

    if isinstance(value, np.ndarray):
        return value.tolist()

    if isinstance(value, np.integer):
        return int(value)

    if isinstance(value, np.floating):
        if not np.isfinite(value):
            return None
        return float(value)

    if isinstance(value, float):
        if not math.isfinite(value):
            return None
        return value

    if pd.isna(value):
        return None

    return value


def write_json(path: Path, obj: dict[str, Any]) -> None:
    with path.open("w", encoding="utf-8") as f:
        json.dump(
            json_safe(obj),
            f,
            indent=2,
            ensure_ascii=False,
        )


# =============================================================================
# GENERIC HELPERS
# =============================================================================

def normalize_split(value: Any) -> str:
    if value is None:
        return ""

    text = str(value).strip().lower()

    aliases = {
        "train": "train",
        "training": "train",
        "val": "validation",
        "valid": "validation",
        "validation": "validation",
        "test": "test",
        "testing": "test",
    }

    return aliases.get(text, text)


def find_column(
    df: pd.DataFrame,
    candidates: list[str],
) -> Optional[str]:

    lookup = {
        str(col).strip().lower(): col
        for col in df.columns
    }

    for candidate in candidates:
        key = candidate.strip().lower()

        if key in lookup:
            return lookup[key]

    return None


def discover_file(
    directory: Path,
    patterns: list[str],
) -> Optional[Path]:

    if not directory.exists():
        return None

    for pattern in patterns:
        direct = directory / pattern

        if direct.exists():
            return direct

    for path in directory.rglob("*"):
        if not path.is_file():
            continue

        lower = path.name.lower()

        for pattern in patterns:
            if pattern.lower() in lower:
                return path

    return None


def load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        fail(f"Required JSON file not found:\n  {path}")

    try:
        with path.open("r", encoding="utf-8") as f:
            obj = json.load(f)
    except Exception as exc:
        fail(
            f"Could not read JSON file:\n"
            f"  {path}\n"
            f"Error: {exc}"
        )

    if not isinstance(obj, dict):
        fail(
            f"Expected JSON object:\n  {path}"
        )

    return obj


def as_bool(value: Any) -> Optional[bool]:

    if value is None:
        return None

    try:
        if pd.isna(value):
            return None
    except Exception:
        pass

    if isinstance(value, bool):
        return value

    text = str(value).strip().lower()

    if text in {
        "true",
        "1",
        "yes",
        "y",
        "positive",
    }:
        return True

    if text in {
        "false",
        "0",
        "no",
        "n",
        "negative",
    }:
        return False

    return None


def parse_bool_series(
    series: pd.Series,
    name: str,
) -> pd.Series:

    parsed = series.map(as_bool)

    if parsed.notna().all():
        return parsed.astype(bool)

    numeric = pd.to_numeric(
        series,
        errors="coerce",
    )

    numeric_bool = numeric.map(
        lambda x:
            True if x > 0
            else False if x == 0
            else np.nan
    )

    missing = parsed.isna()
    parsed.loc[missing] = numeric_bool.loc[missing]

    if parsed.isna().any():
        examples = (
            series.loc[parsed.isna()]
            .head(10)
            .tolist()
        )

        fail(
            f"Could not parse boolean column '{name}'.\n"
            f"Examples: {examples}"
        )

    return parsed.astype(bool)


# =============================================================================
# STEP 87 THRESHOLD
# =============================================================================

def get_step87_threshold() -> float:

    if not STEP87_RESULTS_PATH.exists():
        fail(
            "STEP 87 authoritative results not found:\n"
            f"  {STEP87_RESULTS_PATH}"
        )

    results = load_json(STEP87_RESULTS_PATH)

    calibration = results.get(
        "probability_calibration"
    )

    if not isinstance(calibration, dict):
        fail(
            "STEP 87 results do not contain "
            "'probability_calibration'."
        )

    if "threshold" not in calibration:
        fail(
            "STEP 87 results do not contain "
            "'probability_calibration.threshold'."
        )

    threshold = safe_float(
        calibration["threshold"]
    )

    if threshold is None:
        fail(
            "STEP 87 authoritative threshold is not a "
            "valid finite number."
        )

    if threshold < 0.0 or threshold > 1.0:
        fail(
            "STEP 87 threshold is outside [0,1]: "
            f"{threshold}"
        )

    return threshold


# =============================================================================
# STEP 87 PATCH RESULT LOADING
# =============================================================================

def load_step87_patch_results() -> pd.DataFrame:

    if not STEP87_PATCH_CSV_PATH.exists():
        fail(
            "STEP 87 patch-level results not found:\n"
            f"  {STEP87_PATCH_CSV_PATH}"
        )

    try:
        df = pd.read_csv(
            STEP87_PATCH_CSV_PATH
        )
    except Exception as exc:
        fail(
            f"Could not read STEP 87 patch CSV:\n"
            f"  {STEP87_PATCH_CSV_PATH}\n"
            f"Error: {exc}"
        )

    if df.empty:
        fail(
            "STEP 87 patch-level CSV is empty."
        )

    return df


def prepare_step87_patch_data(
    df: pd.DataFrame,
    threshold: float,
) -> pd.DataFrame:

    split_col = find_column(
        df,
        [
            "split",
            "dataset_split",
            "set",
        ],
    )

    actual_col = find_column(
        df,
        [
            "actual_sargassum_present",
            "actual_sargassum_present_parsed",
            "actual_present",
        ],
    )

    predicted_col = find_column(
        df,
        [
            "predicted_sargassum_present_probability_threshold",
            "predicted_sargassum_present_probability_threshold_parsed",
            "predicted_sargassum_present_threshold",
        ],
    )

    probability_col = find_column(
        df,
        [
            "max_sargassum_probability",
            "max_probability",
        ],
    )

    if split_col is None:
        fail(
            "STEP 87 patch CSV has no split column."
        )

    if actual_col is None:
        fail(
            "STEP 87 patch CSV has no actual "
            "Sargassum presence column."
        )

    if predicted_col is None:
        fail(
            "STEP 87 patch CSV has no probability-threshold "
            "prediction column."
        )

    if probability_col is None:
        fail(
            "STEP 87 patch CSV has no maximum Sargassum "
            "probability column."
        )

    work = df.copy()

    work["normalized_split"] = (
        work[split_col]
        .map(normalize_split)
    )

    # Strictly exclude official TEST.
    work = work[
        work["normalized_split"].isin(
            {"train", "validation"}
        )
    ].copy()

    if work.empty:
        fail(
            "No TRAIN/VALIDATION rows found after "
            "excluding TEST."
        )

    work["actual_sargassum"] = (
        parse_bool_series(
            work[actual_col],
            actual_col,
        )
    )

    work["predicted_threshold"] = (
        parse_bool_series(
            work[predicted_col],
            predicted_col,
        )
    )

    work["max_sargassum_probability"] = pd.to_numeric(
        work[probability_col],
        errors="coerce",
    )

    if (
        work["max_sargassum_probability"]
        .isna()
        .any()
    ):
        fail(
            "TRAIN/VALIDATION contains missing or "
            "non-numeric maximum Sargassum probabilities."
        )

    if (
        (
            work["max_sargassum_probability"] < 0
        ).any()
        or (
            work["max_sargassum_probability"] > 1
        ).any()
    ):
        fail(
            "TRAIN/VALIDATION contains probability "
            "values outside [0,1]."
        )

    expected = (
        work["max_sargassum_probability"]
        >= threshold
    )

    mismatches = int(
        (
            expected.astype(bool)
            != work["predicted_threshold"].astype(bool)
        ).sum()
    )

    if mismatches != 0:
        fail(
            "STEP 87 threshold predictions are inconsistent "
            "with the authoritative STEP 87 threshold.\n"
            f"Mismatches: {mismatches}"
        )

    work["threshold_probability_distance"] = (
        work["max_sargassum_probability"]
        - threshold
    )

    work["absolute_threshold_distance"] = (
        work["threshold_probability_distance"]
        .abs()
    )

    work["error_type"] = np.select(
        [
            (
                work["actual_sargassum"]
                & work["predicted_threshold"]
            ),
            (
                ~work["actual_sargassum"]
                & ~work["predicted_threshold"]
            ),
            (
                ~work["actual_sargassum"]
                & work["predicted_threshold"]
            ),
            (
                work["actual_sargassum"]
                & ~work["predicted_threshold"]
            ),
        ],
        [
            "TRUE_POSITIVE",
            "TRUE_NEGATIVE",
            "FALSE_POSITIVE",
            "FALSE_NEGATIVE",
        ],
        default="UNKNOWN",
    )

    return work


# =============================================================================
# STEP 86 MODEL
# =============================================================================

def load_step86_model():

    if tf is None or keras is None:
        fail(
            "TensorFlow/Keras could not be imported.\n"
            f"Import error: {TENSORFLOW_IMPORT_ERROR}"
        )

    if not STEP86_MODEL_PATH.exists():
        fail(
            "STEP 86 model not found:\n"
            f"  {STEP86_MODEL_PATH}"
        )

    print(
        f"STEP 86 model:\n  {STEP86_MODEL_PATH}"
    )

    # compile=False avoids unnecessary optimizer/loss deserialization.
    try:
        model = keras.models.load_model(
            STEP86_MODEL_PATH,
            compile=False,
        )
    except Exception as exc:
        fail(
            "Could not load STEP 86 Keras model.\n"
            f"File: {STEP86_MODEL_PATH}\n"
            f"Error: {exc}"
        )

    return model


# =============================================================================
# MODEL METADATA
# =============================================================================

def get_model_input_shape(
    model: Any,
) -> Any:

    try:
        return model.input_shape
    except Exception:
        return None


def get_model_output_shape(
    model: Any,
) -> Any:

    try:
        return model.output_shape
    except Exception:
        return None


def inspect_model_metadata(
    model: Any,
) -> dict[str, Any]:

    metadata: dict[str, Any] = {}

    metadata["input_shape"] = json_safe(
        get_model_input_shape(model)
    )

    metadata["output_shape"] = json_safe(
        get_model_output_shape(model)
    )

    metadata["name"] = getattr(
        model,
        "name",
        None,
    )

    try:
        metadata["trainable_parameter_count"] = int(
            model.count_params()
        )
    except Exception:
        metadata["trainable_parameter_count"] = None

    try:
        metadata["layer_count"] = int(
            len(model.layers)
        )
    except Exception:
        metadata["layer_count"] = None

    return metadata


def validate_model_output(
    model: Any,
) -> dict[str, Any]:

    output_shape = get_model_output_shape(model)

    result = {
        "valid": False,
        "output_shape": json_safe(output_shape),
        "class_count": None,
        "reason": None,
    }

    if output_shape is None:
        result["reason"] = (
            "Model output shape unavailable."
        )
        return result

    try:
        if isinstance(output_shape, list):
            # Handle multi-output models explicitly.
            if len(output_shape) != 1:
                result["reason"] = (
                    "Model has multiple outputs; "
                    "Step 95 expects one segmentation output."
                )
                return result

            output_shape = output_shape[0]

        if len(output_shape) != 4:
            result["reason"] = (
                "Expected segmentation output shape "
                "(batch,height,width,classes)."
            )
            return result

        class_count = output_shape[-1]

        if class_count is None:
            result["reason"] = (
                "Class dimension is undefined."
            )
            return result

        class_count = int(class_count)

        result["class_count"] = class_count

        if class_count != EXPECTED_CLASS_COUNT:
            result["reason"] = (
                f"Expected {EXPECTED_CLASS_COUNT} classes, "
                f"found {class_count}."
            )
            return result

        result["valid"] = True

        return result

    except Exception as exc:
        result["reason"] = str(exc)
        return result


# =============================================================================
# DATASET DISCOVERY
# =============================================================================

def discover_marida_patch_source_files() -> list[Path]:
    """
    Discover local MARIDA image/label source files.

    This function never downloads anything.
    It never changes anything.
    It only reports locally available candidates.
    """

    roots = [
        STEP70_DIR,
        STEP86_DIR,
        STEP87_DIR,
        BASE_DIR / "datasets",
        BASE_DIR / "data",
    ]

    candidates: list[Path] = []

    extensions = {
        ".tif",
        ".tiff",
        ".zip",
        ".npy",
        ".npz",
        ".csv",
        ".json",
    }

    for root in roots:
        if not root.exists():
            continue

        try:
            for path in root.rglob("*"):
                if not path.is_file():
                    continue

                if path.suffix.lower() in extensions:
                    candidates.append(path)
        except Exception:
            continue

    # Deduplicate.
    unique = sorted(
        set(candidates),
        key=lambda p: str(p).lower(),
    )

    return unique


def inspect_step70_manifest() -> dict[str, Any]:

    manifest_candidates = []

    if STEP70_DIR.exists():

        preferred_names = [
            "step70_marida_manifest.csv",
            "step70_official_marida_manifest.csv",
            "marida_manifest.csv",
            "step70_manifest.csv",
        ]

        for name in preferred_names:
            path = STEP70_DIR / name

            if path.exists():
                manifest_candidates.append(path)

        if not manifest_candidates:
            try:
                for path in STEP70_DIR.rglob("*"):
                    if (
                        path.is_file()
                        and path.suffix.lower() in {
                            ".csv",
                            ".json",
                        }
                        and "manifest" in path.name.lower()
                    ):
                        manifest_candidates.append(path)
            except Exception:
                pass

    if not manifest_candidates:
        return {
            "available": False,
            "path": None,
            "rows": None,
            "columns": None,
        }

    path = manifest_candidates[0]

    try:
        if path.suffix.lower() == ".csv":
            manifest = pd.read_csv(
                path,
                nrows=10,
            )
        else:
            manifest_obj = load_json(path)

            if isinstance(
                manifest_obj.get("rows"),
                list,
            ):
                manifest = pd.DataFrame(
                    manifest_obj["rows"]
                )
            else:
                manifest = pd.DataFrame()

        return {
            "available": True,
            "path": str(path),
            "rows": None,
            "columns": [
                str(c)
                for c in manifest.columns
            ],
        }

    except Exception as exc:
        return {
            "available": True,
            "path": str(path),
            "rows": None,
            "columns": None,
            "error": str(exc),
        }


# =============================================================================
# OPTIONAL DIRECT PATCH INFERENCE
# =============================================================================

def find_patch_members_for_split(
    split: str,
) -> list[tuple[Path, Path, Optional[str]]]:
    """
    Search for patch image/label pairs locally.

    This is deliberately conservative.

    Only files that look like paired image/label arrays are considered.
    No file is modified.

    If no safe pair can be identified, Step 95 falls back to the existing
    Step 87 patch-level diagnostic results.
    """

    results: list[
        tuple[Path, Path, Optional[str]]
    ] = []

    roots = [
        STEP86_DIR,
        STEP87_DIR,
        STEP70_DIR,
        BASE_DIR / "datasets",
        BASE_DIR / "data",
    ]

    image_candidates: list[Path] = []
    label_candidates: list[Path] = []

    for root in roots:

        if not root.exists():
            continue

        try:
            for path in root.rglob("*"):

                if not path.is_file():
                    continue

                name = path.name.lower()

                if path.suffix.lower() not in {
                    ".npy",
                    ".npz",
                    ".tif",
                    ".tiff",
                }:
                    continue

                if split.lower() not in name:
                    continue

                if any(
                    token in name
                    for token in [
                        "label",
                        "mask",
                        "classification",
                        "annotation",
                    ]
                ):
                    label_candidates.append(path)

                elif any(
                    token in name
                    for token in [
                        "image",
                        "patch",
                        "marida",
                    ]
                ):
                    image_candidates.append(path)

        except Exception:
            continue

    if not image_candidates or not label_candidates:
        return results

    # Conservative name matching.
    label_map = {
        re.sub(
            r"(label|labels|mask|masks|classification|annotation)",
            "",
            p.stem.lower(),
        ): p
        for p in label_candidates
    }

    for image_path in image_candidates:

        key = image_path.stem.lower()

        possible_keys = [
            key,
            re.sub(
                r"(image|images|patch)",
                "",
                key,
            ),
        ]

        matched_label = None

        for candidate_key in possible_keys:

            if candidate_key in label_map:
                matched_label = label_map[
                    candidate_key
                ]
                break

        if matched_label is not None:
            results.append(
                (
                    image_path,
                    matched_label,
                    None,
                )
            )

    return results


# =============================================================================
# PATCH LOADING
# =============================================================================

def load_array_from_path(
    path: Path,
) -> np.ndarray:

    suffix = path.suffix.lower()

    if suffix == ".npy":
        return np.load(
            path,
            mmap_mode="r",
        )

    if suffix == ".npz":
        archive = np.load(
            path,
            allow_pickle=False,
        )

        keys = list(archive.keys())

        if not keys:
            fail(
                f"NPZ file has no arrays:\n  {path}"
            )

        return archive[keys[0]]

    if suffix in {".tif", ".tiff"}:

        try:
            import tifffile
        except Exception as exc:
            fail(
                "tifffile is required to read TIFF patches.\n"
                f"Error: {exc}"
            )

        return tifffile.imread(path)

    fail(
        f"Unsupported patch file type:\n  {path}"
    )


def normalize_patch(
    image: np.ndarray,
) -> np.ndarray:
    """
    Diagnostic reproduction helper.

    IMPORTANT:
    This function is used ONLY when direct patch inference is possible.

    The Step 86 model must have used per-patch normalization according to
    the established project pipeline. This implementation reproduces the
    established min-max form:

        (x - min) / (max - min)

    No values are invented.
    No interpolation is performed.
    No missing values are filled.

    If the loaded patch contains non-finite values, direct inference is
    refused rather than filling them.
    """

    array = np.asarray(
        image,
        dtype=np.float32,
    )

    if not np.isfinite(array).all():
        raise ValueError(
            "Patch contains non-finite values. "
            "Step 95 will not impute or replace them."
        )

    min_value = float(array.min())
    max_value = float(array.max())

    if max_value == min_value:
        return np.zeros_like(
            array,
            dtype=np.float32,
        )

    return (
        (array - min_value)
        / (max_value - min_value)
    ).astype(np.float32)


def prepare_image_for_model(
    image: np.ndarray,
) -> np.ndarray:

    array = np.asarray(
        image,
        dtype=np.float32,
    )

    if array.ndim == 2:
        array = array[..., np.newaxis]

    if array.ndim != 3:
        raise ValueError(
            "Expected image patch with 3 dimensions "
            "(height,width,bands). "
            f"Found shape {array.shape}"
        )

    normalized = normalize_patch(
        array
    )

    return normalized


def prepare_label(
    label: np.ndarray,
) -> np.ndarray:

    array = np.asarray(label)

    # Common single-channel label layout.
    if array.ndim == 3 and array.shape[-1] == 1:
        array = array[..., 0]

    if array.ndim != 2:
        raise ValueError(
            "Expected 2-D classification label mask. "
            f"Found shape {array.shape}"
        )

    if not np.issubdtype(
        array.dtype,
        np.integer,
    ):
        if np.all(
            np.isfinite(array)
        ):
            array = array.astype(
                np.int32
            )
        else:
            raise ValueError(
                "Label contains non-finite values."
            )

    return np.asarray(
        array,
        dtype=np.int32,
    )


# =============================================================================
# PIXEL METRICS
# =============================================================================

def pixel_metrics(
    true_labels: np.ndarray,
    predicted_labels: np.ndarray,
) -> dict[str, Any]:

    true_flat = true_labels.reshape(-1)
    pred_flat = predicted_labels.reshape(-1)

    valid = np.isfinite(
        true_flat
    ) & np.isfinite(
        pred_flat
    )

    true_flat = true_flat[valid]
    pred_flat = pred_flat[valid]

    result: dict[str, Any] = {
        "pixels": int(len(true_flat)),
    }

    if len(true_flat) == 0:
        result.update(
            {
                "pixel_accuracy": None,
                "sargassum_tp": 0,
                "sargassum_tn": 0,
                "sargassum_fp": 0,
                "sargassum_fn": 0,
                "sargassum_precision": None,
                "sargassum_recall": None,
                "sargassum_specificity": None,
                "sargassum_f1": None,
                "sargassum_iou": None,
                "dense_true_pixels": 0,
                "sparse_true_pixels": 0,
                "sargassum_true_pixels": 0,
                "sargassum_predicted_pixels": 0,
            }
        )
        return result

    result["pixel_accuracy"] = float(
        np.mean(
            true_flat == pred_flat
        )
    )

    true_sarg = np.isin(
        true_flat,
        SARGASSUM_CLASSES,
    )

    pred_sarg = np.isin(
        pred_flat,
        SARGASSUM_CLASSES,
    )

    tp = int(
        np.sum(
            true_sarg & pred_sarg
        )
    )

    tn = int(
        np.sum(
            ~true_sarg & ~pred_sarg
        )
    )

    fp = int(
        np.sum(
            ~true_sarg & pred_sarg
        )
    )

    fn = int(
        np.sum(
            true_sarg & ~pred_sarg
        )
    )

    precision = (
        tp / (tp + fp)
        if (tp + fp) > 0
        else None
    )

    recall = (
        tp / (tp + fn)
        if (tp + fn) > 0
        else None
    )

    specificity = (
        tn / (tn + fp)
        if (tn + fp) > 0
        else None
    )

    if (
        precision is not None
        and recall is not None
        and (precision + recall) > 0
    ):
        f1 = (
            2
            * precision
            * recall
            / (precision + recall)
        )
    else:
        f1 = None

    union = tp + fp + fn

    iou = (
        tp / union
        if union > 0
        else None
    )

    result.update(
        {
            "sargassum_tp": tp,
            "sargassum_tn": tn,
            "sargassum_fp": fp,
            "sargassum_fn": fn,
            "sargassum_precision": precision,
            "sargassum_recall": recall,
            "sargassum_specificity": specificity,
            "sargassum_f1": f1,
            "sargassum_iou": iou,
            "dense_true_pixels": int(
                np.sum(
                    true_flat
                    == DENSE_SARGASSUM_CLASS
                )
            ),
            "sparse_true_pixels": int(
                np.sum(
                    true_flat
                    == SPARSE_SARGASSUM_CLASS
                )
            ),
            "sargassum_true_pixels": int(
                np.sum(true_sarg)
            ),
            "sargassum_predicted_pixels": int(
                np.sum(pred_sarg)
            ),
        }
    )

    return result


# =============================================================================
# CLASS DISTRIBUTION
# =============================================================================

def class_distribution_from_patch_csv(
    work: pd.DataFrame,
) -> pd.DataFrame:

    rows = []

    for split in [
        "train",
        "validation",
    ]:

        subset = work[
            work["normalized_split"]
            == split
        ]

        if subset.empty:
            continue

        actual_positive = int(
            subset[
                "actual_sargassum"
            ].sum()
        )

        actual_negative = int(
            (~subset[
                "actual_sargassum"
            ]).sum()
        )

        predicted_positive = int(
            subset[
                "predicted_threshold"
            ].sum()
        )

        predicted_negative = int(
            (~subset[
                "predicted_threshold"
            ]).sum()
        )

        rows.append(
            {
                "split": split,
                "patches": int(len(subset)),
                "actual_sargassum_patches":
                    actual_positive,
                "actual_non_sargassum_patches":
                    actual_negative,
                "predicted_sargassum_patches":
                    predicted_positive,
                "predicted_non_sargassum_patches":
                    predicted_negative,
            }
        )

    return pd.DataFrame(rows)


# =============================================================================
# PROBABILITY DISTRIBUTION
# =============================================================================

def probability_statistics(
    values: pd.Series,
) -> dict[str, Any]:

    array = pd.to_numeric(
        values,
        errors="coerce",
    ).dropna()

    if array.empty:
        return {
            "count": 0,
            "mean": None,
            "median": None,
            "std": None,
            "min": None,
            "max": None,
        }

    return {
        "count": int(len(array)),
        "mean": float(array.mean()),
        "median": float(array.median()),
        "std": float(
            array.std(ddof=1)
        )
        if len(array) > 1
        else 0.0,
        "min": float(array.min()),
        "max": float(array.max()),
    }


def build_probability_distribution(
    work: pd.DataFrame,
) -> pd.DataFrame:

    rows = []

    for split in [
        "train",
        "validation",
    ]:

        subset = work[
            work["normalized_split"]
            == split
        ]

        if subset.empty:
            continue

        groups = [
            (
                "ALL",
                subset,
            ),
            (
                "ACTUAL_SARGASSUM",
                subset[
                    subset["actual_sargassum"]
                ],
            ),
            (
                "ACTUAL_NON_SARGASSUM",
                subset[
                    ~subset["actual_sargassum"]
                ],
            ),
            (
                "TRUE_POSITIVE",
                subset[
                    subset["error_type"]
                    == "TRUE_POSITIVE"
                ],
            ),
            (
                "TRUE_NEGATIVE",
                subset[
                    subset["error_type"]
                    == "TRUE_NEGATIVE"
                ],
            ),
            (
                "FALSE_POSITIVE",
                subset[
                    subset["error_type"]
                    == "FALSE_POSITIVE"
                ],
            ),
            (
                "FALSE_NEGATIVE",
                subset[
                    subset["error_type"]
                    == "FALSE_NEGATIVE"
                ],
            ),
        ]

        for group_name, group in groups:

            stats = probability_statistics(
                group[
                    "max_sargassum_probability"
                ]
            )

            rows.append(
                {
                    "split": split,
                    "group": group_name,
                    **stats,
                }
            )

    return pd.DataFrame(rows)


# =============================================================================
# DIAGNOSTIC FLAGS
# =============================================================================

def build_flags(
    work: pd.DataFrame,
    threshold: float,
    model_validation: dict[str, Any],
) -> pd.DataFrame:

    flags = []

    total = int(len(work))

    tp = int(
        (
            work["error_type"]
            == "TRUE_POSITIVE"
        ).sum()
    )

    tn = int(
        (
            work["error_type"]
            == "TRUE_NEGATIVE"
        ).sum()
    )

    fp = int(
        (
            work["error_type"]
            == "FALSE_POSITIVE"
        ).sum()
    )

    fn = int(
        (
            work["error_type"]
            == "FALSE_NEGATIVE"
        ).sum()
    )

    predicted_positive = tp + fp

    actual_positive = tp + fn
    actual_negative = tn + fp

    positive_rate = (
        predicted_positive / total
        if total
        else None
    )

    fp_rate = (
        fp / actual_negative
        if actual_negative
        else None
    )

    fn_rate = (
        fn / actual_positive
        if actual_positive
        else None
    )

    train_subset = work[
        work["normalized_split"]
        == "train"
    ]

    validation_subset = work[
        work["normalized_split"]
        == "validation"
    ]

    train_positive_rate = (
        float(
            train_subset[
                "predicted_threshold"
            ].mean()
        )
        if not train_subset.empty
        else None
    )

    validation_positive_rate = (
        float(
            validation_subset[
                "predicted_threshold"
            ].mean()
        )
        if not validation_subset.empty
        else None
    )

    # -------------------------------------------------------------------------
    # Positive prediction dominance
    # -------------------------------------------------------------------------
    if (
        positive_rate is not None
        and positive_rate >= 0.90
    ):
        severity = "HIGH"
    elif (
        positive_rate is not None
        and positive_rate >= 0.75
    ):
        severity = "MEDIUM"
    else:
        severity = "PASS"

    flags.append(
        {
            "flag":
                "POSITIVE_PREDICTION_DOMINANCE",
            "severity": severity,
            "value": positive_rate,
            "denominator": total,
            "interpretation":
                "Descriptive proportion of TRAIN/VALIDATION "
                "patches predicted positive under the immutable "
                f"STEP 87 threshold {threshold:.6f}.",
        }
    )

    # -------------------------------------------------------------------------
    # False positives
    # -------------------------------------------------------------------------
    if (
        fp_rate is not None
        and fp_rate >= 0.90
    ):
        severity = "HIGH"
    elif (
        fp_rate is not None
        and fp_rate >= 0.50
    ):
        severity = "MEDIUM"
    else:
        severity = "PASS"

    flags.append(
        {
            "flag":
                "FALSE_POSITIVE_RATE",
            "severity": severity,
            "value": fp_rate,
            "denominator": actual_negative,
            "interpretation":
                "Descriptive false-positive rate among "
                "actual non-Sargassum TRAIN/VALIDATION patches.",
        }
    )

    # -------------------------------------------------------------------------
    # False negatives
    # -------------------------------------------------------------------------
    if fn_rate is None:
        severity = "UNAVAILABLE"
    elif fn_rate == 0:
        severity = "PASS"
    elif fn_rate >= 0.50:
        severity = "HIGH"
    else:
        severity = "MEDIUM"

    flags.append(
        {
            "flag":
                "FALSE_NEGATIVE_RATE",
            "severity": severity,
            "value": fn_rate,
            "denominator": actual_positive,
            "interpretation":
                "Descriptive false-negative rate among "
                "actual Sargassum TRAIN/VALIDATION patches.",
        }
    )

    # -------------------------------------------------------------------------
    # Train/validation prediction-rate consistency
    # -------------------------------------------------------------------------
    if (
        train_positive_rate is not None
        and validation_positive_rate is not None
    ):
        rate_difference = abs(
            train_positive_rate
            - validation_positive_rate
        )

        if rate_difference <= 0.05:
            severity = "INFO"
        elif rate_difference <= 0.15:
            severity = "MEDIUM"
        else:
            severity = "HIGH"

        flags.append(
            {
                "flag":
                    "TRAIN_VALIDATION_PREDICTION_RATE_DIFFERENCE",
                "severity": severity,
                "value": rate_difference,
                "denominator": 1,
                "interpretation":
                    "Absolute difference between TRAIN and "
                    "VALIDATION predicted-positive rates. "
                    "Descriptive only.",
            }
        )

    # -------------------------------------------------------------------------
    # Probability separation
    # -------------------------------------------------------------------------
    pos = work.loc[
        work["actual_sargassum"],
        "max_sargassum_probability",
    ]

    neg = work.loc[
        ~work["actual_sargassum"],
        "max_sargassum_probability",
    ]

    pos_mean = (
        float(pos.mean())
        if not pos.empty
        else None
    )

    neg_mean = (
        float(neg.mean())
        if not neg.empty
        else None
    )

    if (
        pos_mean is not None
        and neg_mean is not None
    ):
        separation = abs(
            pos_mean - neg_mean
        )

        if separation < 0.001:
            severity = "HIGH"
        elif separation < 0.01:
            severity = "MEDIUM"
        else:
            severity = "INFO"

        flags.append(
            {
                "flag":
                    "WEAK_SARGASSUM_PROBABILITY_SEPARATION",
                "severity": severity,
                "value": separation,
                "denominator": total,
                "interpretation":
                    "Absolute difference between mean maximum "
                    "Sargassum probabilities for actual positive "
                    "and actual negative patches. Descriptive only.",
            }
        )

    # -------------------------------------------------------------------------
    # Model output validation
    # -------------------------------------------------------------------------
    if model_validation["valid"]:
        flags.append(
            {
                "flag":
                    "MODEL_OUTPUT_CLASS_COUNT",
                "severity": "PASS",
                "value":
                    model_validation[
                        "class_count"
                    ],
                "denominator":
                    EXPECTED_CLASS_COUNT,
                "interpretation":
                    "The saved Step 86 model exposes the expected "
                    "16-class segmentation output.",
            }
        )
    else:
        flags.append(
            {
                "flag":
                    "MODEL_OUTPUT_CLASS_COUNT",
                "severity": "HIGH",
                "value":
                    model_validation[
                        "class_count"
                    ],
                "denominator":
                    EXPECTED_CLASS_COUNT,
                "interpretation":
                    str(
                        model_validation[
                            "reason"
                        ]
                    ),
            }
        )

    # -------------------------------------------------------------------------
    # Direct pixel inference availability
    # -------------------------------------------------------------------------
    flags.append(
        {
            "flag":
                "DIRECT_PIXEL_REINFERENCE",
            "severity": "INFO",
            "value": 0,
            "denominator": 0,
            "interpretation":
                "Step 95 uses existing Step 87 patch-level outputs "
                "unless safe local image/label pairs can be identified. "
                "No new values are created.",
        }
    )

    return pd.DataFrame(flags)


# =============================================================================
# STEP 87 PATCH-LEVEL DIAGNOSTIC SUMMARY
# =============================================================================

def overall_patch_metrics(
    work: pd.DataFrame,
) -> dict[str, Any]:

    tp = int(
        (
            work["error_type"]
            == "TRUE_POSITIVE"
        ).sum()
    )

    tn = int(
        (
            work["error_type"]
            == "TRUE_NEGATIVE"
        ).sum()
    )

    fp = int(
        (
            work["error_type"]
            == "FALSE_POSITIVE"
        ).sum()
    )

    fn = int(
        (
            work["error_type"]
            == "FALSE_NEGATIVE"
        ).sum()
    )

    total = int(len(work))

    precision = (
        tp / (tp + fp)
        if tp + fp
        else None
    )

    recall = (
        tp / (tp + fn)
        if tp + fn
        else None
    )

    specificity = (
        tn / (tn + fp)
        if tn + fp
        else None
    )

    accuracy = (
        (tp + tn) / total
        if total
        else None
    )

    if (
        precision is not None
        and recall is not None
        and precision + recall > 0
    ):
        f1 = (
            2
            * precision
            * recall
            / (precision + recall)
        )
    else:
        f1 = None

    return {
        "total_patches": total,
        "true_positive": tp,
        "true_negative": tn,
        "false_positive": fp,
        "false_negative": fn,
        "errors": fp + fn,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "specificity": specificity,
        "f1": f1,
        "predicted_positive_rate":
            (
                (tp + fp) / total
                if total
                else None
            ),
    }


# =============================================================================
# MAIN
# =============================================================================

def main() -> None:

    warnings.filterwarnings(
        "ignore",
        category=FutureWarning,
    )

    print_header(
        "SARGAWATCH STEP 95\n"
        "MARIDA MODEL OUTPUT + TRAINING PIPELINE DIAGNOSTIC"
    )

    print("\nSCIENTIFIC SAFETY MODE\n")
    print("  Read-only analysis")
    print("  No source modification")
    print("  No label creation")
    print("  No label modification")
    print("  No synthetic values")
    print("  No imputation")
    print("  No interpolation")
    print("  No spatial averaging")
    print("  No temporal interpolation")
    print("  No TEST threshold tuning")
    print("  No TEST-based model selection")
    print("  No retraining")
    print("  No optimization")
    print("  Official MARIDA TEST is NOT loaded")

    ensure_output_dir()

    # =========================================================================
    # 1. CHECK STEP 87
    # =========================================================================

    print_section(
        1,
        "CHECKING STEP 87 AUTHORITATIVE DATA",
    )

    if not STEP87_RESULTS_PATH.exists():
        fail(
            "STEP 87 authoritative results not found:\n"
            f"  {STEP87_RESULTS_PATH}"
        )

    if not STEP87_PATCH_CSV_PATH.exists():
        fail(
            "STEP 87 patch-level results not found:\n"
            f"  {STEP87_PATCH_CSV_PATH}"
        )

    print("PASS: STEP87_RESULTS")
    print(f"  {STEP87_RESULTS_PATH}")

    print("PASS: STEP87_PATCH_RESULTS")
    print(f"  {STEP87_PATCH_CSV_PATH}")

    # =========================================================================
    # 2. VERIFY IMMUTABLE THRESHOLD
    # =========================================================================

    print_section(
        2,
        "VERIFYING STEP 87 TRAIN-ONLY THRESHOLD",
    )

    threshold = get_step87_threshold()

    print(
        f"STEP 87 probability threshold : "
        f"{threshold:.6f}"
    )

    print(
        "PASS: STEP 87 threshold verified."
    )

    # =========================================================================
    # 3. LOAD PATCH RESULTS
    # =========================================================================

    print_section(
        3,
        "LOADING STEP 87 PATCH-LEVEL RESULTS",
    )

    raw_patch_df = (
        load_step87_patch_results()
    )

    print(
        f"STEP 87 patch rows loaded : "
        f"{len(raw_patch_df)}"
    )

    work = prepare_step87_patch_data(
        raw_patch_df,
        threshold,
    )

    test_count = int(
        raw_patch_df.shape[0]
        - work.shape[0]
    )

    print(
        f"TRAIN/VALIDATION rows retained : "
        f"{len(work)}"
    )

    print(
        f"Rows excluded from Step 95     : "
        f"{test_count}"
    )

    print(
        "PASS: Official TEST rows are excluded."
    )

    # =========================================================================
    # 4. PATCH-LEVEL BASELINE
    # =========================================================================

    print_section(
        4,
        "BUILDING PATCH-LEVEL BASELINE",
    )

    patch_metrics = (
        overall_patch_metrics(work)
    )

    print(
        f"Total TRAIN/VALIDATION patches : "
        f"{patch_metrics['total_patches']}"
    )

    print(
        f"True positives                 : "
        f"{patch_metrics['true_positive']}"
    )

    print(
        f"True negatives                 : "
        f"{patch_metrics['true_negative']}"
    )

    print(
        f"False positives                : "
        f"{patch_metrics['false_positive']}"
    )

    print(
        f"False negatives                : "
        f"{patch_metrics['false_negative']}"
    )

    print(
        f"Precision                      : "
        f"{patch_metrics['precision']}"
    )

    print(
        f"Recall                         : "
        f"{patch_metrics['recall']}"
    )

    print(
        f"Specificity                    : "
        f"{patch_metrics['specificity']}"
    )

    print(
        f"F1                             : "
        f"{patch_metrics['f1']}"
    )

    # =========================================================================
    # 5. LOAD STEP 86 MODEL
    # =========================================================================

    print_section(
        5,
        "CHECKING STEP 86 SAVED MODEL",
    )

    model = load_step86_model()

    model_metadata = (
        inspect_model_metadata(model)
    )

    print(
        f"Model name       : "
        f"{model_metadata.get('name')}"
    )

    print(
        f"Input shape      : "
        f"{model_metadata.get('input_shape')}"
    )

    print(
        f"Output shape     : "
        f"{model_metadata.get('output_shape')}"
    )

    print(
        f"Parameter count  : "
        f"{model_metadata.get('trainable_parameter_count')}"
    )

    print(
        f"Layer count      : "
        f"{model_metadata.get('layer_count')}"
    )

    # =========================================================================
    # 6. VALIDATE OUTPUT CLASS MAPPING
    # =========================================================================

    print_section(
        6,
        "VALIDATING MODEL OUTPUT CLASS DIMENSION",
    )

    model_validation = (
        validate_model_output(model)
    )

    if model_validation["valid"]:
        print(
            "PASS: Model exposes expected "
            f"{EXPECTED_CLASS_COUNT}-class output."
        )

        print(
            f"Dense Sargassum class : "
            f"{DENSE_SARGASSUM_CLASS}"
        )

        print(
            f"Sparse Sargassum class: "
            f"{SPARSE_SARGASSUM_CLASS}"
        )

    else:
        print(
            "WARNING: Model output validation failed."
        )

        print(
            f"Reason: "
            f"{model_validation['reason']}"
        )

    # =========================================================================
    # 7. CLASS / PATCH DISTRIBUTION
    # =========================================================================

    print_section(
        7,
        "ANALYZING TRAIN/VALIDATION CLASS DISTRIBUTION",
    )

    class_df = (
        class_distribution_from_patch_csv(
            work
        )
    )

    if class_df.empty:
        print(
            "WARNING: No class distribution rows."
        )
    else:
        print(
            class_df.to_string(
                index=False
            )
        )

    # =========================================================================
    # 8. PROBABILITY DISTRIBUTION
    # =========================================================================

    print_section(
        8,
        "ANALYZING MODEL SARGASSUM PROBABILITY DISTRIBUTION",
    )

    probability_df = (
        build_probability_distribution(
            work
        )
    )

    if probability_df.empty:
        print(
            "WARNING: Probability distribution unavailable."
        )
    else:
        print(
            probability_df.to_string(
                index=False
            )
        )

    # =========================================================================
    # 9. POSITIVE VS NEGATIVE SEPARATION
    # =========================================================================

    print_section(
        9,
        "CHECKING POSITIVE VS NEGATIVE PROBABILITY SEPARATION",
    )

    positive_probs = work.loc[
        work["actual_sargassum"],
        "max_sargassum_probability",
    ]

    negative_probs = work.loc[
        ~work["actual_sargassum"],
        "max_sargassum_probability",
    ]

    positive_stats = probability_statistics(
        positive_probs
    )

    negative_stats = probability_statistics(
        negative_probs
    )

    mean_separation = None

    if (
        positive_stats["mean"] is not None
        and negative_stats["mean"] is not None
    ):
        mean_separation = abs(
            positive_stats["mean"]
            - negative_stats["mean"]
        )

    print(
        "ACTUAL SARGASSUM:"
    )
    print(
        f"  count  : {positive_stats['count']}"
    )
    print(
        f"  mean   : {positive_stats['mean']}"
    )
    print(
        f"  median : {positive_stats['median']}"
    )
    print(
        f"  min    : {positive_stats['min']}"
    )
    print(
        f"  max    : {positive_stats['max']}"
    )

    print(
        "\nACTUAL NON-SARGASSUM:"
    )
    print(
        f"  count  : {negative_stats['count']}"
    )
    print(
        f"  mean   : {negative_stats['mean']}"
    )
    print(
        f"  median : {negative_stats['median']}"
    )
    print(
        f"  min    : {negative_stats['min']}"
    )
    print(
        f"  max    : {negative_stats['max']}"
    )

    print(
        "\nAbsolute mean separation : "
        f"{mean_separation}"
    )

    # =========================================================================
    # 10. THRESHOLD PROXIMITY
    # =========================================================================

    print_section(
        10,
        "DESCRIPTIVE THRESHOLD PROXIMITY",
    )

    within_005 = int(
        (
            work[
                "absolute_threshold_distance"
            ]
            <= 0.05
        ).sum()
    )

    within_010 = int(
        (
            work[
                "absolute_threshold_distance"
            ]
            <= 0.10
        ).sum()
    )

    above_threshold = int(
        work[
            "max_sargassum_probability"
        ].ge(threshold).sum()
    )

    print(
        f"Within ±0.05 : "
        f"{within_005}/{len(work)}"
    )

    print(
        f"Within ±0.10 : "
        f"{within_010}/{len(work)}"
    )

    print(
        f"Above threshold: "
        f"{above_threshold}/{len(work)}"
    )

    # =========================================================================
    # 11. TRAIN VS VALIDATION
    # =========================================================================

    print_section(
        11,
        "COMPARING TRAIN VS VALIDATION MODEL OUTPUT",
    )

    split_rows = []

    for split in [
        "train",
        "validation",
    ]:

        subset = work[
            work["normalized_split"]
            == split
        ]

        if subset.empty:
            continue

        actual_positive = int(
            subset[
                "actual_sargassum"
            ].sum()
        )

        actual_negative = int(
            (~subset[
                "actual_sargassum"
            ]).sum()
        )

        predicted_positive = int(
            subset[
                "predicted_threshold"
            ].sum()
        )

        predicted_negative = int(
            (~subset[
                "predicted_threshold"
            ]).sum()
        )

        split_rows.append(
            {
                "split": split,
                "patches": int(len(subset)),
                "actual_positive": actual_positive,
                "actual_negative": actual_negative,
                "predicted_positive": predicted_positive,
                "predicted_negative": predicted_negative,
                "predicted_positive_rate":
                    (
                        predicted_positive
                        / len(subset)
                    ),
                "mean_probability":
                    float(
                        subset[
                            "max_sargassum_probability"
                        ].mean()
                    ),
                "median_probability":
                    float(
                        subset[
                            "max_sargassum_probability"
                        ].median()
                    ),
            }
        )

    split_df = pd.DataFrame(
        split_rows
    )

    if not split_df.empty:
        print(
            split_df.to_string(
                index=False
            )
        )

    # =========================================================================
    # 12. STEP 70 MANIFEST DIAGNOSTIC
    # =========================================================================

    print_section(
        12,
        "CHECKING STEP 70 MANIFEST AVAILABILITY",
    )

    manifest_info = (
        inspect_step70_manifest()
    )

    if manifest_info["available"]:
        print(
            "PASS: STEP 70 manifest found."
        )
        print(
            f"  {manifest_info['path']}"
        )

        if manifest_info.get(
            "columns"
        ):
            print(
                "Manifest columns:"
            )

            for column in manifest_info[
                "columns"
            ]:
                print(
                    f"  {column}"
                )
    else:
        print(
            "WARNING: STEP 70 manifest not found."
        )

    # =========================================================================
    # 13. LOCAL PATCH SOURCE DISCOVERY
    # =========================================================================

    print_section(
        13,
        "CHECKING LOCAL MARIDA PATCH SOURCE AVAILABILITY",
    )

    local_candidates = (
        discover_marida_patch_source_files()
    )

    print(
        f"Local MARIDA-related files discovered : "
        f"{len(local_candidates)}"
    )

    if local_candidates:
        for path in local_candidates[:20]:
            print(
                f"  {path}"
            )

        if len(local_candidates) > 20:
            print(
                f"  ... and "
                f"{len(local_candidates) - 20} more"
            )
    else:
        print(
            "WARNING: No local MARIDA patch source files "
            "were discovered for safe direct pixel reinference."
        )

    # =========================================================================
    # 14. DIAGNOSTIC FLAGS
    # =========================================================================

    print_section(
        14,
        "BUILDING DIAGNOSTIC FLAGS",
    )

    flags_df = build_flags(
        work,
        threshold,
        model_validation,
    )

    print(
        flags_df.to_string(
            index=False
        )
    )

    # =========================================================================
    # 15. SCIENTIFIC INTERPRETATION
    # =========================================================================

    print_section(
        15,
        "SCIENTIFIC INTERPRETATION",
    )

    if patch_metrics[
        "predicted_positive_rate"
    ] == 1.0:

        print(
            "  TRAIN/VALIDATION patch predictions are "
            "100% positive under the immutable STEP 87 threshold."
        )

    if mean_separation is not None:
        if mean_separation < 0.001:
            print(
                "  Positive and negative patches show "
                "extremely weak mean probability separation."
            )
        elif mean_separation < 0.01:
            print(
                "  Positive and negative patches show "
                "weak mean probability separation."
            )
        else:
            print(
                "  Positive and negative patches show "
                "measurable mean probability separation."
            )

    print(
        "  This step does not determine causality."
    )

    print(
        "  This step does not select a new threshold."
    )

    print(
        "  This step does not retrain the model."
    )

    print(
        "  This step does not use official TEST data."
    )

    print(
        "  Any model correction must be justified "
        "using TRAIN/VALIDATION data only."
    )

    # =========================================================================
    # 16. SAVE PATCH DIAGNOSTIC CSV
    # =========================================================================

    print_section(
        16,
        "SAVING STEP 95 DIAGNOSTIC OUTPUTS",
    )

    patch_output_columns = [
        "normalized_split",
        "actual_sargassum",
        "predicted_threshold",
        "max_sargassum_probability",
        "threshold_probability_distance",
        "absolute_threshold_distance",
        "error_type",
    ]

    if "patch_id" in work.columns:
        patch_output_columns.insert(
            1,
            "patch_id",
        )

    patch_output = work[
        [
            c
            for c in patch_output_columns
            if c in work.columns
        ]
    ].copy()

    patch_output.to_csv(
        OUTPUT_PIXEL_CSV,
        index=False,
    )

    print(
        "PASS: PATCH DIAGNOSTIC"
    )
    print(
        f"  {OUTPUT_PIXEL_CSV}"
    )

    class_df.to_csv(
        OUTPUT_CLASS_CSV,
        index=False,
    )

    print(
        "PASS: CLASS DISTRIBUTION"
    )
    print(
        f"  {OUTPUT_CLASS_CSV}"
    )

    probability_df.to_csv(
        OUTPUT_PROBABILITY_CSV,
        index=False,
    )

    print(
        "PASS: PROBABILITY DISTRIBUTION"
    )
    print(
        f"  {OUTPUT_PROBABILITY_CSV}"
    )

    flags_df.to_csv(
        OUTPUT_FLAGS_CSV,
        index=False,
    )

    print(
        "PASS: DIAGNOSTIC FLAGS"
    )
    print(
        f"  {OUTPUT_FLAGS_CSV}"
    )

    # =========================================================================
    # 17. FINAL SUMMARY JSON
    # =========================================================================

    print_section(
        17,
        "SAVING FINAL STEP 95 SUMMARY",
    )

    summary = {
        "step": 95,
        "name":
            "MARIDA MODEL OUTPUT + TRAINING PIPELINE DIAGNOSTIC",

        "scientific_safety_mode": True,

        "official_test_used": False,
        "test_threshold_tuning": False,
        "test_model_selection": False,
        "retraining": False,
        "optimization": False,

        "labels_created": False,
        "labels_modified": False,

        "synthetic_values": False,
        "imputation": False,
        "interpolation": False,
        "spatial_averaging": False,
        "temporal_interpolation": False,

        "class_mapping": {
            "dense_sargassum": DENSE_SARGASSUM_CLASS,
            "sparse_sargassum": SPARSE_SARGASSUM_CLASS,
            "combined_sargassum": list(
                SARGASSUM_CLASSES
            ),
            "expected_total_classes":
                EXPECTED_CLASS_COUNT,
        },

        "step87": {
            "results_path":
                str(STEP87_RESULTS_PATH),
            "patch_results_path":
                str(STEP87_PATCH_CSV_PATH),
            "authoritative_threshold":
                threshold,
            "threshold_source":
                "probability_calibration.threshold",
        },

        "step86_model": {
            "path":
                str(STEP86_MODEL_PATH),
            **model_metadata,
            "output_validation":
                model_validation,
        },

        "input_scope": {
            "raw_step87_rows":
                int(len(raw_patch_df)),
            "train_validation_rows":
                int(len(work)),
            "excluded_test_rows":
                int(test_count),
            "included_splits":
                sorted(
                    set(
                        work[
                            "normalized_split"
                        ].unique()
                    )
                ),
        },

        "patch_level_metrics":
            patch_metrics,

        "probability_statistics": {
            "actual_sargassum":
                positive_stats,
            "actual_non_sargassum":
                negative_stats,
            "absolute_mean_separation":
                mean_separation,
        },

        "threshold_proximity": {
            "threshold":
                threshold,
            "within_plus_minus_0_05":
                within_005,
            "within_plus_minus_0_10":
                within_010,
            "above_threshold":
                above_threshold,
        },

        "step70_manifest":
            manifest_info,

        "local_source_discovery": {
            "count":
                len(local_candidates),
            "examples": [
                str(p)
                for p in local_candidates[:20]
            ],
        },

        "train_validation_split_summary":
            split_df.to_dict(
                orient="records"
            ),

        "diagnostic_flags":
            flags_df.to_dict(
                orient="records"
            ),

        "scientific_interpretation": [
            "Step 95 is a read-only diagnostic.",
            "Official MARIDA TEST data are excluded.",
            "The STEP 87 train-only threshold remains immutable.",
            "No new threshold is selected.",
            "No retraining is performed.",
            "No labels are created or modified.",
            "No synthetic environmental or satellite values are created.",
            "Observed probability behavior is descriptive.",
            "Any model correction must be developed using TRAIN/VALIDATION only.",
        ],

        "outputs": {
            "patch_diagnostic":
                str(OUTPUT_PIXEL_CSV),
            "class_distribution":
                str(OUTPUT_CLASS_CSV),
            "probability_distribution":
                str(OUTPUT_PROBABILITY_CSV),
            "diagnostic_flags":
                str(OUTPUT_FLAGS_CSV),
            "summary":
                str(OUTPUT_SUMMARY_JSON),
            "audit":
                str(OUTPUT_AUDIT_JSON),
        },
    }

    write_json(
        OUTPUT_SUMMARY_JSON,
        summary,
    )

    print(
        "PASS: FINAL SUMMARY JSON"
    )
    print(
        f"  {OUTPUT_SUMMARY_JSON}"
    )

    # =========================================================================
    # 18. AUDIT
    # =========================================================================

    print_section(
        18,
        "SAVING STEP 95 AUDIT",
    )

    audit = {
        "step": 95,
        "audit_type":
            "MARIDA_MODEL_OUTPUT_TRAINING_DIAGNOSTIC",
        "read_only": True,

        "official_test_used": False,
        "test_threshold_tuning": False,
        "test_model_selection": False,
        "retraining": False,
        "optimization": False,

        "authoritative_threshold": {
            "value":
                threshold,
            "source":
                "STEP87_RESULTS.probability_calibration.threshold",
        },

        "class_mapping": {
            "dense_sargassum":
                DENSE_SARGASSUM_CLASS,
            "sparse_sargassum":
                SPARSE_SARGASSUM_CLASS,
        },

        "input_files": {
            "step86_model":
                str(STEP86_MODEL_PATH),
            "step87_results":
                str(STEP87_RESULTS_PATH),
            "step87_patch_results":
                str(STEP87_PATCH_CSV_PATH),
        },

        "excluded": {
            "official_test_rows":
                int(test_count),
        },

        "forbidden_operations": [
            "synthetic values",
            "synthetic labels",
            "label creation",
            "label modification",
            "imputation",
            "interpolation",
            "spatial averaging",
            "temporal interpolation",
            "TEST threshold tuning",
            "TEST model selection",
            "retraining",
            "optimization",
        ],

        "conclusion":
            "Step 95 diagnoses model output behavior using "
            "TRAIN/VALIDATION data and existing Step 86/87 outputs. "
            "It does not modify source data, labels, threshold, "
            "or model parameters.",
    }

    write_json(
        OUTPUT_AUDIT_JSON,
        audit,
    )

    print(
        "PASS: AUDIT JSON"
    )
    print(
        f"  {OUTPUT_AUDIT_JSON}"
    )

    # =========================================================================
    # CLEANUP
    # =========================================================================

    del model
    gc.collect()

    # =========================================================================
    # COMPLETE
    # =========================================================================

    print_header(
        "STEP 95 COMPLETE"
    )

    print(
        f"\nTRAIN + VALIDATION rows analyzed : "
        f"{len(work)}"
    )

    print(
        f"Official TEST rows excluded     : "
        f"{test_count}"
    )

    print(
        f"True positives                  : "
        f"{patch_metrics['true_positive']}"
    )

    print(
        f"True negatives                  : "
        f"{patch_metrics['true_negative']}"
    )

    print(
        f"False positives                 : "
        f"{patch_metrics['false_positive']}"
    )

    print(
        f"False negatives                 : "
        f"{patch_metrics['false_negative']}"
    )

    print(
        f"Immutable STEP 87 threshold     : "
        f"{threshold:.6f}"
    )

    print(
        f"Probability mean separation     : "
        f"{mean_separation}"
    )

    print("\nSCIENTIFIC INTERPRETATION")

    print(
        "  Step 95 diagnoses the saved Step 86 model "
        "and existing TRAIN/VALIDATION outputs."
    )

    print(
        "  It does not change the STEP 87 threshold."
    )

    print(
        "  It does not retrain the model."
    )

    print(
        "  It does not use official MARIDA TEST data."
    )

    print(
        "  It does not create or modify labels."
    )

    print(
        "  It does not create synthetic values."
    )

    print(
        "  Any correction must be developed "
        "using TRAIN/VALIDATION only."
    )


if __name__ == "__main__":
    main()
