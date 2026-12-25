"""
======================================================================
SARGAWATCH STEP 93
MARIDA SPATIAL + PATCH-LEVEL ERROR LOCALIZATION
======================================================================

PURPOSE
-------
Localize the official MARIDA TEST errors spatially and at patch level.

SCIENTIFIC SAFETY MODE
----------------------
READ-ONLY DIAGNOSTIC ANALYSIS.

This step:
    - does NOT modify MARIDA source data
    - does NOT create labels
    - does NOT create environmental values
    - does NOT impute missing values
    - does NOT interpolate
    - does NOT average environmental observations
    - does NOT tune the probability threshold
    - does NOT retrain the model
    - does NOT use TEST data for optimization
    - uses the immutable STEP 87 TRAIN-ONLY threshold
    - uses STEP 89-92 only as diagnostic/provenance inputs

SPATIAL BINNING
---------------
5 degree x 5 degree bins are used only to summarize where errors occur.
They are diagnostic geographic bins, NOT environmental spatial averaging.

AUTHORITATIVE THRESHOLD
-----------------------
The threshold is read ONLY from:

    step87_sargassum_learning_results.json
        -> probability_calibration
        -> threshold

The value is expected to be the STEP 87 TRAIN-ONLY threshold.
No arbitrary recursive threshold search is performed.
"""

from __future__ import annotations

import gc
import json
import math
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd


# ======================================================================
# PATHS
# ======================================================================

BASE_DIR = Path(__file__).resolve().parent
PROCESSED_DIR = BASE_DIR / "processed_data"

STEP70_DIR = PROCESSED_DIR / "step70_marida"
STEP87_DIR = PROCESSED_DIR / "step87_marida"
STEP89_DIR = PROCESSED_DIR / "step89_marida"
STEP90_DIR = PROCESSED_DIR / "step90_marida"
STEP91_DIR = PROCESSED_DIR / "step91_marida"
STEP92_DIR = PROCESSED_DIR / "step92_marida"
STEP93_DIR = PROCESSED_DIR / "step93_marida"


# STEP 87 AUTHORITATIVE FILES
STEP87_RESULTS_PATH = (
    STEP87_DIR / "step87_sargassum_learning_results.json"
)

STEP87_SUMMARY_PATH = (
    STEP87_DIR / "step87_learning_summary.json"
)

STEP87_PATCH_CSV_PATH = (
    STEP87_DIR / "step87_patch_level_results.csv"
)


# STEP 89 PATCH ERROR RESULTS
STEP89_PATCH_CSV_PATH = (
    STEP89_DIR / "step89_marida_test_error_analysis.csv"
)

# Alternate filenames accepted for robustness.
STEP89_PATCH_CSV_ALTERNATIVES = [
    STEP89_PATCH_CSV_PATH,
    STEP89_DIR / "step89_patch_error_analysis.csv",
    STEP89_DIR / "step89_patch_level_error_analysis.csv",
    STEP89_DIR / "step89_error_analysis.csv",
]


# STEP 90-92 PROVENANCE / DIAGNOSTIC JSON
STEP90_JSON_CANDIDATES = [
    STEP90_DIR / "step90_probability_distribution_analysis.json",
    STEP90_DIR / "step90_probability_distribution_results.json",
    STEP90_DIR / "step90_results.json",
]

STEP91_JSON_CANDIDATES = [
    STEP91_DIR / "step91_class_imbalance_confusion_analysis.json",
    STEP91_DIR / "step91_class_imbalance_analysis.json",
    STEP91_DIR / "step91_results.json",
]

STEP92_JSON_CANDIDATES = [
    STEP92_DIR / "step92_model_error_pattern_analysis.json",
    STEP92_DIR / "step92_error_pattern_analysis.json",
    STEP92_DIR / "step92_results.json",
]


# STEP 70 MANIFEST CANDIDATES
STEP70_MANIFEST_CANDIDATES = [
    STEP70_DIR / "step70_marida_manifest.csv",
    STEP70_DIR / "step70_official_marida_manifest.csv",
    STEP70_DIR / "marida_manifest.csv",
    STEP70_DIR / "step70_manifest.csv",
    PROCESSED_DIR / "step70_marida_manifest.csv",
    PROCESSED_DIR / "step70_official_marida_manifest.csv",
]


# STEP 93 OUTPUTS
OUTPUT_SUMMARY_JSON = (
    STEP93_DIR / "step93_marida_spatial_patch_error_localization.json"
)

OUTPUT_PATCH_SUMMARY = (
    STEP93_DIR / "step93_patch_spatial_error_summary.csv"
)

OUTPUT_LOCATION = (
    STEP93_DIR / "step93_error_by_patch_location.csv"
)

OUTPUT_SPLIT = (
    STEP93_DIR / "step93_error_by_split.csv"
)

OUTPUT_PROBABILITY = (
    STEP93_DIR / "step93_error_by_probability_range.csv"
)

OUTPUT_FLAGS = (
    STEP93_DIR / "step93_spatial_error_flags.csv"
)

OUTPUT_AUDIT = (
    STEP93_DIR / "step93_audit.json"
)


# ======================================================================
# CONSTANTS
# ======================================================================

EXPECTED_THRESHOLD = 0.020000

LAT_BIN_SIZE = 5.0
LON_BIN_SIZE = 5.0

EPS = 1e-12


# ======================================================================
# PRINT HELPERS
# ======================================================================

def header(title: str) -> None:
    print()
    print("=" * 78)
    print(title)
    print("=" * 78)


def section(title: str) -> None:
    print()
    print("-" * 78)
    print(title)
    print("-" * 78)


def pass_msg(message: str) -> None:
    print(f"PASS: {message}")


def warn_msg(message: str) -> None:
    print(f"WARNING: {message}")


def fail(message: str) -> None:
    raise RuntimeError(message)


# ======================================================================
# GENERIC HELPERS
# ======================================================================

def ensure_output_dir() -> None:
    STEP93_DIR.mkdir(parents=True, exist_ok=True)


def first_existing(paths: List[Path]) -> Optional[Path]:
    for path in paths:
        if path.exists():
            return path
    return None


def load_json(path: Path) -> Dict[str, Any]:
    if not path.exists():
        fail(f"Required JSON file not found:\n{path}")

    with path.open("r", encoding="utf-8") as f:
        obj = json.load(f)

    if not isinstance(obj, dict):
        fail(f"Expected JSON object in:\n{path}")

    return obj


def save_json(path: Path, obj: Dict[str, Any]) -> None:
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def normalize_key(value: Any) -> str:
    if value is None:
        return ""

    text = str(value).strip().lower()

    text = text.replace("\\", "/")
    text = re.sub(r"\s+", "", text)

    return text


def normalize_identifier(value: Any) -> str:
    text = normalize_key(value)

    if text.endswith(".tif"):
        text = text[:-4]

    if text.endswith(".csv"):
        text = text[:-4]

    return text


def safe_float(value: Any) -> Optional[float]:
    if value is None:
        return None

    if isinstance(value, bool):
        return None

    try:
        result = float(value)
    except (TypeError, ValueError):
        return None

    if not math.isfinite(result):
        return None

    return result


def safe_int(value: Any) -> Optional[int]:
    if value is None:
        return None

    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def bool_from_value(value: Any) -> Optional[bool]:
    if value is None:
        return None

    if isinstance(value, bool):
        return value

    if isinstance(value, (int, np.integer)):
        if value == 0:
            return False
        if value == 1:
            return True

    text = str(value).strip().lower()

    if text in {
        "true",
        "1",
        "yes",
        "y",
        "positive",
        "present",
        "sargassum",
    }:
        return True

    if text in {
        "false",
        "0",
        "no",
        "n",
        "negative",
        "absent",
        "non-sargassum",
    }:
        return False

    return None


# ======================================================================
# STEP 87 THRESHOLD
# ======================================================================

def load_authoritative_step87_threshold() -> float:
    """
    Read the STEP 87 TRAIN-ONLY threshold from the exact authoritative
    results structure.

    Allowed source:
        step87_sargassum_learning_results.json
        probability_calibration.threshold

    Optional cross-check:
        step87_learning_summary.json
        probability_threshold

    No recursive arbitrary search is used.
    """

    section("3. VERIFYING STEP 87 TRAIN-ONLY THRESHOLD")

    results = load_json(STEP87_RESULTS_PATH)

    probability_calibration = results.get("probability_calibration")

    if not isinstance(probability_calibration, dict):
        fail(
            "STEP 87 results do not contain the expected "
            "'probability_calibration' object."
        )

    threshold_value = probability_calibration.get("threshold")

    threshold = safe_float(threshold_value)

    if threshold is None:
        fail(
            "Could not locate the authoritative STEP 87 TRAIN-ONLY "
            "probability threshold at:\n"
            "  probability_calibration.threshold"
        )

    if not (0.0 <= threshold <= 1.0):
        fail(
            f"STEP 87 threshold is outside [0, 1]: {threshold}"
        )

    print(
        f"STEP 87 probability threshold : {threshold:.6f}"
    )

    # Optional summary cross-check.
    if STEP87_SUMMARY_PATH.exists():
        summary = load_json(STEP87_SUMMARY_PATH)

        summary_threshold = safe_float(
            summary.get("probability_threshold")
        )

        if summary_threshold is not None:
            if not math.isclose(
                threshold,
                summary_threshold,
                rel_tol=0.0,
                abs_tol=1e-12,
            ):
                fail(
                    "STEP 87 threshold provenance mismatch.\n"
                    f"Results threshold = {threshold}\n"
                    f"Summary threshold = {summary_threshold}"
                )

            pass_msg(
                "STEP 87 results threshold matches STEP 87 summary."
            )

    if math.isclose(
        threshold,
        EXPECTED_THRESHOLD,
        rel_tol=0.0,
        abs_tol=1e-12,
    ):
        pass_msg(
            "STEP 87 TRAIN-ONLY threshold verified."
        )
    else:
        warn_msg(
            "STEP 87 threshold differs from the expected historical "
            f"reference {EXPECTED_THRESHOLD:.6f}. "
            "The exact STEP 87 value will still be used."
        )

    return threshold


# ======================================================================
# STEP 70 MANIFEST DISCOVERY
# ======================================================================

def recursive_manifest_search() -> Optional[Path]:
    if not STEP70_DIR.exists():
        return None

    candidates: List[Path] = []

    for path in STEP70_DIR.rglob("*"):
        if not path.is_file():
            continue

        if path.suffix.lower() not in {".csv", ".json"}:
            continue

        name = path.name.lower()

        if "manifest" in name:
            candidates.append(path)

    candidates.sort(
        key=lambda p: (
            0 if p.suffix.lower() == ".csv" else 1,
            len(str(p)),
        )
    )

    return candidates[0] if candidates else None


def discover_step70_manifest() -> Optional[Path]:
    path = first_existing(STEP70_MANIFEST_CANDIDATES)

    if path is not None:
        return path

    return recursive_manifest_search()


# ======================================================================
# MANIFEST LOADING
# ======================================================================

def load_manifest(path: Path) -> pd.DataFrame:
    if path.suffix.lower() == ".csv":
        df = pd.read_csv(path)
        return df

    obj = load_json(path)

    # Common JSON forms.
    if isinstance(obj.get("manifest"), list):
        return pd.DataFrame(obj["manifest"])

    if isinstance(obj.get("patches"), list):
        return pd.DataFrame(obj["patches"])

    if isinstance(obj.get("records"), list):
        return pd.DataFrame(obj["records"])

    # Some manifests are stored directly as a list, but load_json
    # intentionally requires a dict. This branch is retained only
    # for clear diagnostics.
    fail(
        "STEP 70 manifest JSON does not contain a recognized list "
        "under 'manifest', 'patches', or 'records'."
    )


def canonical_manifest_columns(df: pd.DataFrame) -> pd.DataFrame:
    result = df.copy()

    original = list(result.columns)

    rename_map: Dict[str, str] = {}

    for col in original:
        normalized = normalize_key(col)

        if normalized in {
            "patch_id",
            "patchid",
            "id",
        }:
            rename_map[col] = "patch_id"

        elif normalized in {
            "manifest_index",
            "manifestindex",
            "index",
            "manifest_idx",
        }:
            rename_map[col] = "manifest_index"

        elif normalized in {
            "image_member",
            "imagemember",
            "image",
            "image_file",
            "imagefilename",
            "image_name",
        }:
            rename_map[col] = "image_member"

        elif normalized in {
            "classification_member",
            "classificationmember",
            "classification",
            "classification_file",
            "classificationfilename",
            "classification_name",
        }:
            rename_map[col] = "classification_member"

        elif normalized in {
            "lat",
            "latitude",
            "center_lat",
            "centerlatitude",
            "patch_lat",
            "patchlatitude",
        }:
            rename_map[col] = "latitude"

        elif normalized in {
            "lon",
            "longitude",
            "center_lon",
            "centerlongitude",
            "patch_lon",
            "patchlongitude",
        }:
            rename_map[col] = "longitude"

    result = result.rename(columns=rename_map)

    return result


# ======================================================================
# COORDINATE EXTRACTION
# ======================================================================

LAT_ALIASES = [
    "latitude",
    "lat",
    "center_lat",
    "centerlatitude",
    "patch_lat",
    "patchlatitude",
    "y",
]

LON_ALIASES = [
    "longitude",
    "lon",
    "lng",
    "center_lon",
    "centerlongitude",
    "patch_lon",
    "patchlongitude",
    "x",
]


def find_column(df: pd.DataFrame, aliases: List[str]) -> Optional[str]:
    normalized_columns = {
        normalize_key(col): col
        for col in df.columns
    }

    for alias in aliases:
        key = normalize_key(alias)

        if key in normalized_columns:
            return normalized_columns[key]

    return None


def extract_coordinates_from_row(
    row: pd.Series,
    df_columns: List[str],
) -> Tuple[Optional[float], Optional[float]]:
    lat_col = find_column(
        pd.DataFrame(columns=df_columns),
        LAT_ALIASES,
    )

    lon_col = find_column(
        pd.DataFrame(columns=df_columns),
        LON_ALIASES,
    )

    lat = safe_float(row.get(lat_col)) if lat_col else None
    lon = safe_float(row.get(lon_col)) if lon_col else None

    if lat is not None and not (-90.0 <= lat <= 90.0):
        lat = None

    if lon is not None and not (-180.0 <= lon <= 180.0):
        lon = None

    return lat, lon


# ======================================================================
# STEP 89 PATCH DATA
# ======================================================================

def discover_step89_patch_csv() -> Path:
    path = first_existing(STEP89_PATCH_CSV_ALTERNATIVES)

    if path is None:
        fail(
            "Could not locate STEP 89 patch-level error CSV.\n"
            "Checked:\n"
            + "\n".join(str(p) for p in STEP89_PATCH_CSV_ALTERNATIVES)
        )

    return path


def load_step89_patch_data(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)

    if df.empty:
        fail(f"STEP 89 patch CSV is empty:\n{path}")

    required = [
        "patch_id",
        "max_sargassum_probability",
        "actual_sargassum_present",
        "predicted_sargassum_present_probability_threshold",
    ]

    missing = [
        col for col in required
        if col not in df.columns
    ]

    if missing:
        fail(
            "STEP 89 patch CSV is missing required columns:\n"
            + "\n".join(f"  {x}" for x in missing)
        )

    return df


def canonical_patch_columns(df: pd.DataFrame) -> pd.DataFrame:
    result = df.copy()

    rename_map: Dict[str, str] = {}

    for col in result.columns:
        normalized = normalize_key(col)

        if normalized in {
            "patchid",
            "patch_id",
            "id",
        }:
            rename_map[col] = "patch_id"

        elif normalized in {
            "manifestindex",
            "manifest_index",
            "manifest_idx",
        }:
            rename_map[col] = "manifest_index"

        elif normalized in {
            "imagemember",
            "image_member",
            "image",
            "image_file",
            "imagefilename",
        }:
            rename_map[col] = "image_member"

        elif normalized in {
            "classificationmember",
            "classification_member",
            "classification",
            "classification_file",
            "classificationfilename",
        }:
            rename_map[col] = "classification_member"

        elif normalized in {
            "split",
        }:
            rename_map[col] = "split"

        elif normalized in {
            "maxsargassumprobability",
            "max_sargassum_probability",
        }:
            rename_map[col] = "max_sargassum_probability"

        elif normalized in {
            "actualsargassumpresent",
            "actual_sargassum_present",
        }:
            rename_map[col] = "actual_sargassum_present"

        elif normalized in {
            "predicted_sargassum_present_probability_threshold",
            "predictedsargassumpresentprobabilitythreshold",
        }:
            rename_map[col] = (
                "predicted_sargassum_present_probability_threshold"
            )

        elif normalized in {
            "probabilityabovethreshold",
            "probability_above_threshold",
        }:
            rename_map[col] = "probability_above_threshold"

        elif normalized in {
            "actualsargassumpresentparsed",
            "actual_sargassum_present_parsed",
        }:
            rename_map[col] = "actual_sargassum_present_parsed"

        elif normalized in {
            "combinedf1probabilitythreshold",
            "combined_f1_probability_threshold",
        }:
            rename_map[col] = (
                "combined_f1_probability_threshold"
            )

        elif normalized in {
            "combinediouprobabilitythreshold",
            "combined_iou_probability_threshold",
        }:
            rename_map[col] = (
                "combined_iou_probability_threshold"
            )

        elif normalized in {
            "combineddiceprobabilitythreshold",
            "combined_dice_probability_threshold",
        }:
            rename_map[col] = (
                "combined_dice_probability_threshold"
            )

    result = result.rename(columns=rename_map)

    return result


# ======================================================================
# IMMUTABLE THRESHOLD VALIDATION
# ======================================================================

def validate_step89_threshold_predictions(
    df: pd.DataFrame,
    authoritative_threshold: float,
) -> None:
    section(
        "4. VALIDATING STEP 89 AGAINST STEP 87 THRESHOLD"
    )

    probability = pd.to_numeric(
        df["max_sargassum_probability"],
        errors="coerce",
    )

    predicted = df[
        "predicted_sargassum_present_probability_threshold"
    ].apply(bool_from_value)

    if probability.isna().any():
        fail(
            "STEP 89 contains invalid max_sargassum_probability values."
        )

    if predicted.isna().any():
        fail(
            "STEP 89 contains invalid probability-threshold "
            "prediction values."
        )

    expected = probability >= authoritative_threshold

    actual = predicted.astype(bool).to_numpy()

    mismatch = np.count_nonzero(
        expected.to_numpy() != actual
    )

    print(
        f"Authoritative STEP 87 threshold : "
        f"{authoritative_threshold:.6f}"
    )

    print(
        f"STEP 89 threshold prediction rows : {len(df)}"
    )

    print(
        f"STEP 89 threshold mismatches      : {mismatch}"
    )

    if mismatch != 0:
        fail(
            "STEP 89 probability-threshold predictions do not match "
            "the immutable STEP 87 threshold."
        )

    pass_msg(
        "STEP 89 probability-threshold predictions match STEP 87."
    )


# ======================================================================
# PATCH-LEVEL ERROR CLASSIFICATION
# ======================================================================

def derive_error_category(row: pd.Series) -> str:
    actual = bool_from_value(
        row.get("actual_sargassum_present")
    )

    predicted = bool_from_value(
        row.get(
            "predicted_sargassum_present_probability_threshold"
        )
    )

    if actual is None or predicted is None:
        return "UNKNOWN"

    if actual and predicted:
        return "TRUE_POSITIVE"

    if not actual and predicted:
        return "FALSE_POSITIVE"

    if actual and not predicted:
        return "FALSE_NEGATIVE"

    return "TRUE_NEGATIVE"


def add_error_columns(
    df: pd.DataFrame,
    threshold: float,
) -> pd.DataFrame:
    result = df.copy()

    result["error_category"] = result.apply(
        derive_error_category,
        axis=1,
    )

    result["is_error"] = result["error_category"].isin(
        ["FALSE_POSITIVE", "FALSE_NEGATIVE"]
    )

    result["is_false_positive"] = (
        result["error_category"] == "FALSE_POSITIVE"
    )

    result["is_false_negative"] = (
        result["error_category"] == "FALSE_NEGATIVE"
    )

    result["is_true_positive"] = (
        result["error_category"] == "TRUE_POSITIVE"
    )

    result["is_true_negative"] = (
        result["error_category"] == "TRUE_NEGATIVE"
    )

    result["probability_margin_from_threshold"] = (
        pd.to_numeric(
            result["max_sargassum_probability"],
            errors="coerce",
        )
        - threshold
    )

    result["absolute_probability_margin"] = (
        result["probability_margin_from_threshold"].abs()
    )

    return result


# ======================================================================
# JOIN MANIFEST COORDINATES
# ======================================================================

def add_normalized_join_keys(
    df: pd.DataFrame,
    prefix: str,
) -> pd.DataFrame:
    result = df.copy()

    if "patch_id" in result.columns:
        result[f"{prefix}patch_id_key"] = (
            result["patch_id"].apply(normalize_identifier)
        )

    if "manifest_index" in result.columns:
        result[f"{prefix}manifest_index_key"] = (
            result["manifest_index"].apply(
                lambda x: normalize_identifier(x)
            )
        )

    if "image_member" in result.columns:
        result[f"{prefix}image_member_key"] = (
            result["image_member"].apply(normalize_identifier)
        )

    if "classification_member" in result.columns:
        result[f"{prefix}classification_member_key"] = (
            result["classification_member"].apply(
                normalize_identifier
            )
        )

    return result


def coordinate_columns_available(
    manifest: pd.DataFrame,
) -> bool:
    lat_col = find_column(manifest, LAT_ALIASES)
    lon_col = find_column(manifest, LON_ALIASES)

    return lat_col is not None and lon_col is not None


def join_coordinates(
    patch_df: pd.DataFrame,
    manifest: Optional[pd.DataFrame],
) -> Tuple[pd.DataFrame, str]:
    result = patch_df.copy()

    # First, see if STEP 89 itself already has coordinates.
    patch_lat_col = find_column(
        result,
        LAT_ALIASES,
    )

    patch_lon_col = find_column(
        result,
        LON_ALIASES,
    )

    if patch_lat_col and patch_lon_col:
        result["latitude"] = pd.to_numeric(
            result[patch_lat_col],
            errors="coerce",
        )

        result["longitude"] = pd.to_numeric(
            result[patch_lon_col],
            errors="coerce",
        )

        valid = (
            result["latitude"].between(-90, 90)
            & result["longitude"].between(-180, 180)
        )

        if valid.any():
            return result, "STEP89_DIRECT_COORDINATES"

    if manifest is None:
        result["latitude"] = np.nan
        result["longitude"] = np.nan

        return result, "UNAVAILABLE"

    manifest = canonical_manifest_columns(manifest)

    lat_col = find_column(manifest, LAT_ALIASES)
    lon_col = find_column(manifest, LON_ALIASES)

    if lat_col is None or lon_col is None:
        result["latitude"] = np.nan
        result["longitude"] = np.nan

        return result, "STEP70_MANIFEST_HAS_NO_COORDINATES"

    manifest_work = manifest.copy()

    manifest_work["latitude"] = pd.to_numeric(
        manifest_work[lat_col],
        errors="coerce",
    )

    manifest_work["longitude"] = pd.to_numeric(
        manifest_work[lon_col],
        errors="coerce",
    )

    valid = (
        manifest_work["latitude"].between(-90, 90)
        & manifest_work["longitude"].between(-180, 180)
    )

    manifest_work = manifest_work.loc[valid].copy()

    patch_work = add_normalized_join_keys(
        result,
        "patch_",
    )

    manifest_work = add_normalized_join_keys(
        manifest_work,
        "manifest_",
    )

    # --------------------------------------------------------------
    # Join 1: manifest_index
    # --------------------------------------------------------------

    if (
        "patch_manifest_index_key" in patch_work.columns
        and "manifest_manifest_index_key" in manifest_work.columns
    ):
        right = manifest_work[
            [
                "manifest_manifest_index_key",
                "latitude",
                "longitude",
            ]
        ].drop_duplicates(
            "manifest_manifest_index_key"
        )

        if not right.empty:
            merged = patch_work.merge(
                right,
                how="left",
                left_on="patch_manifest_index_key",
                right_on="manifest_manifest_index_key",
                suffixes=("", "_manifest"),
            )

            found = merged["latitude"].notna().sum()

            if found > 0:
                merged = merged.drop(
                    columns=["manifest_manifest_index_key"],
                    errors="ignore",
                )

                return (
                    merged,
                    "STEP70_MANIFEST_INDEX_JOIN",
                )

    # --------------------------------------------------------------
    # Join 2: patch_id
    # --------------------------------------------------------------

    if (
        "patch_patch_id_key" in patch_work.columns
        and "manifest_patch_id_key" in manifest_work.columns
    ):
        right = manifest_work[
            [
                "manifest_patch_id_key",
                "latitude",
                "longitude",
            ]
        ].drop_duplicates(
            "manifest_patch_id_key"
        )

        if not right.empty:
            merged = patch_work.merge(
                right,
                how="left",
                left_on="patch_patch_id_key",
                right_on="manifest_patch_id_key",
                suffixes=("", "_manifest"),
            )

            found = merged["latitude"].notna().sum()

            if found > 0:
                merged = merged.drop(
                    columns=["manifest_patch_id_key"],
                    errors="ignore",
                )

                return (
                    merged,
                    "STEP70_PATCH_ID_JOIN",
                )

    # --------------------------------------------------------------
    # Join 3: image_member
    # --------------------------------------------------------------

    if (
        "patch_image_member_key" in patch_work.columns
        and "manifest_image_member_key" in manifest_work.columns
    ):
        right = manifest_work[
            [
                "manifest_image_member_key",
                "latitude",
                "longitude",
            ]
        ].drop_duplicates(
            "manifest_image_member_key"
        )

        if not right.empty:
            merged = patch_work.merge(
                right,
                how="left",
                left_on="patch_image_member_key",
                right_on="manifest_image_member_key",
                suffixes=("", "_manifest"),
            )

            found = merged["latitude"].notna().sum()

            if found > 0:
                merged = merged.drop(
                    columns=["manifest_image_member_key"],
                    errors="ignore",
                )

                return (
                    merged,
                    "STEP70_IMAGE_MEMBER_JOIN",
                )

    # --------------------------------------------------------------
    # Join 4: classification_member
    # --------------------------------------------------------------

    if (
        "patch_classification_member_key" in patch_work.columns
        and "manifest_classification_member_key"
        in manifest_work.columns
    ):
        right = manifest_work[
            [
                "manifest_classification_member_key",
                "latitude",
                "longitude",
            ]
        ].drop_duplicates(
            "manifest_classification_member_key"
        )

        if not right.empty:
            merged = patch_work.merge(
                right,
                how="left",
                left_on="patch_classification_member_key",
                right_on="manifest_classification_member_key",
                suffixes=("", "_manifest"),
            )

            found = merged["latitude"].notna().sum()

            if found > 0:
                merged = merged.drop(
                    columns=[
                        "manifest_classification_member_key"
                    ],
                    errors="ignore",
                )

                return (
                    merged,
                    "STEP70_CLASSIFICATION_MEMBER_JOIN",
                )

    result["latitude"] = np.nan
    result["longitude"] = np.nan

    return result, "UNAVAILABLE"


# ======================================================================
# SPATIAL BINNING
# ======================================================================

def spatial_bin_start(
    value: float,
    bin_size: float,
) -> float:
    return math.floor(value / bin_size) * bin_size


def format_bin(value: float) -> str:
    if abs(value) < 1e-12:
        return "0"

    if value > 0:
        return f"{value:g}"

    return f"{value:g}"


def latitude_bin_label(lat: float) -> str:
    start = spatial_bin_start(lat, LAT_BIN_SIZE)
    end = start + LAT_BIN_SIZE

    return (
        f"{format_bin(start)} to {format_bin(end)}"
    )


def longitude_bin_label(lon: float) -> str:
    start = spatial_bin_start(lon, LON_BIN_SIZE)
    end = start + LON_BIN_SIZE

    return (
        f"{format_bin(start)} to {format_bin(end)}"
    )


def add_spatial_bins(df: pd.DataFrame) -> pd.DataFrame:
    result = df.copy()

    result["latitude_bin_start"] = (
        result["latitude"]
        .apply(
            lambda x: (
                spatial_bin_start(x, LAT_BIN_SIZE)
                if safe_float(x) is not None
                else np.nan
            )
        )
    )

    result["longitude_bin_start"] = (
        result["longitude"]
        .apply(
            lambda x: (
                spatial_bin_start(x, LON_BIN_SIZE)
                if safe_float(x) is not None
                else np.nan
            )
        )
    )

    result["latitude_bin"] = result["latitude"].apply(
        lambda x: (
            latitude_bin_label(x)
            if safe_float(x) is not None
            else "UNAVAILABLE"
        )
    )

    result["longitude_bin"] = result["longitude"].apply(
        lambda x: (
            longitude_bin_label(x)
            if safe_float(x) is not None
            else "UNAVAILABLE"
        )
    )

    result["spatial_bin"] = np.where(
        result["latitude"].notna()
        & result["longitude"].notna(),
        result["latitude_bin"]
        + " latitude | "
        + result["longitude_bin"]
        + " longitude",
        "UNAVAILABLE",
    )

    return result


# ======================================================================
# AGGREGATION HELPERS
# ======================================================================

def rate(
    numerator: int,
    denominator: int,
) -> Optional[float]:
    if denominator <= 0:
        return None

    return float(numerator) / float(denominator)


def summarize_error_rows(
    group: pd.DataFrame,
) -> Dict[str, Any]:
    total = len(group)

    tp = int(group["is_true_positive"].sum())
    tn = int(group["is_true_negative"].sum())
    fp = int(group["is_false_positive"].sum())
    fn = int(group["is_false_negative"].sum())

    errors = fp + fn

    actual_positive = tp + fn
    actual_negative = tn + fp

    predicted_positive = tp + fp
    predicted_negative = tn + fn

    return {
        "total_patches": total,
        "true_positive": tp,
        "true_negative": tn,
        "false_positive": fp,
        "false_negative": fn,
        "errors": errors,
        "error_rate": rate(errors, total),
        "false_positive_rate": rate(fp, actual_negative),
        "false_negative_rate": rate(fn, actual_positive),
        "precision": rate(tp, predicted_positive),
        "recall": rate(tp, actual_positive),
        "specificity": rate(tn, actual_negative),
        "predicted_positive_rate": rate(
            predicted_positive,
            total,
        ),
        "predicted_negative_rate": rate(
            predicted_negative,
            total,
        ),
        "mean_max_sargassum_probability": (
            safe_float(
                pd.to_numeric(
                    group["max_sargassum_probability"],
                    errors="coerce",
                ).mean()
            )
        ),
        "median_max_sargassum_probability": (
            safe_float(
                pd.to_numeric(
                    group["max_sargassum_probability"],
                    errors="coerce",
                ).median()
            )
        ),
        "mean_probability_margin": (
            safe_float(
                pd.to_numeric(
                    group[
                        "probability_margin_from_threshold"
                    ],
                    errors="coerce",
                ).mean()
            )
        ),
    }


def aggregate_by_spatial_bin(
    df: pd.DataFrame,
) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []

    for spatial_bin, group in df.groupby(
        "spatial_bin",
        dropna=False,
    ):
        summary = summarize_error_rows(group)

        summary["spatial_bin"] = spatial_bin

        if group["latitude"].notna().any():
            summary["latitude_min"] = safe_float(
                group["latitude"].min()
            )
            summary["latitude_max"] = safe_float(
                group["latitude"].max()
            )
            summary["latitude_mean"] = safe_float(
                group["latitude"].mean()
            )
        else:
            summary["latitude_min"] = None
            summary["latitude_max"] = None
            summary["latitude_mean"] = None

        if group["longitude"].notna().any():
            summary["longitude_min"] = safe_float(
                group["longitude"].min()
            )
            summary["longitude_max"] = safe_float(
                group["longitude"].max()
            )
            summary["longitude_mean"] = safe_float(
                group["longitude"].mean()
            )
        else:
            summary["longitude_min"] = None
            summary["longitude_max"] = None
            summary["longitude_mean"] = None

        rows.append(summary)

    result = pd.DataFrame(rows)

    if not result.empty:
        result = result.sort_values(
            ["errors", "total_patches"],
            ascending=[False, False],
        ).reset_index(drop=True)

    return result


# ======================================================================
# SPLIT ANALYSIS
# ======================================================================

def aggregate_by_split(
    df: pd.DataFrame,
) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []

    if "split" not in df.columns:
        return pd.DataFrame()

    for split, group in df.groupby(
        "split",
        dropna=False,
    ):
        summary = summarize_error_rows(group)

        summary["split"] = (
            str(split)
            if pd.notna(split)
            else "UNKNOWN"
        )

        rows.append(summary)

    result = pd.DataFrame(rows)

    if not result.empty:
        result = result.sort_values(
            "split"
        ).reset_index(drop=True)

    return result


# ======================================================================
# PROBABILITY RANGES
# ======================================================================

def probability_bin(
    probability: float,
    threshold: float,
) -> str:
    """
    Fixed diagnostic probability ranges.

    The bins are intentionally not optimized using TEST outcomes.
    """

    if probability < 0:
        return "INVALID"

    if probability < threshold:
        return f"< threshold ({threshold:.3f})"

    if probability < threshold + 0.01:
        return (
            f"[{threshold:.3f}, "
            f"{threshold + 0.01:.3f})"
        )

    if probability < threshold + 0.05:
        return (
            f"[{threshold + 0.01:.3f}, "
            f"{threshold + 0.05:.3f})"
        )

    if probability < threshold + 0.10:
        return (
            f"[{threshold + 0.05:.3f}, "
            f"{threshold + 0.10:.3f})"
        )

    return f">= {threshold + 0.10:.3f}"


def aggregate_by_probability_range(
    df: pd.DataFrame,
    threshold: float,
) -> pd.DataFrame:
    work = df.copy()

    work["probability_range"] = (
        work["max_sargassum_probability"]
        .apply(
            lambda x: (
                probability_bin(
                    float(x),
                    threshold,
                )
                if safe_float(x) is not None
                else "INVALID"
            )
        )
    )

    rows: List[Dict[str, Any]] = []

    for probability_range, group in work.groupby(
        "probability_range",
        dropna=False,
    ):
        summary = summarize_error_rows(group)

        summary["probability_range"] = (
            probability_range
        )

        rows.append(summary)

    result = pd.DataFrame(rows)

    if not result.empty:
        order = [
            f"< threshold ({threshold:.3f})",
            (
                f"[{threshold:.3f}, "
                f"{threshold + 0.01:.3f})"
            ),
            (
                f"[{threshold + 0.01:.3f}, "
                f"{threshold + 0.05:.3f})"
            ),
            (
                f"[{threshold + 0.05:.3f}, "
                f"{threshold + 0.10:.3f})"
            ),
            f">= {threshold + 0.10:.3f}",
            "INVALID",
        ]

        order_map = {
            value: index
            for index, value in enumerate(order)
        }

        result["_order"] = (
            result["probability_range"]
            .map(order_map)
            .fillna(999)
        )

        result = (
            result.sort_values("_order")
            .drop(columns="_order")
            .reset_index(drop=True)
        )

    return result


# ======================================================================
# PATCH SUMMARY
# ======================================================================

def create_patch_spatial_summary(
    df: pd.DataFrame,
) -> pd.DataFrame:
    columns = [
        "split",
        "patch_id",
        "manifest_index",
        "image_member",
        "classification_member",
        "latitude",
        "longitude",
        "latitude_bin",
        "longitude_bin",
        "spatial_bin",
        "error_category",
        "is_error",
        "is_false_positive",
        "is_false_negative",
        "max_sargassum_probability",
        "probability_margin_from_threshold",
        "absolute_probability_margin",
        "actual_sargassum_present",
        "predicted_sargassum_present_probability_threshold",
        "combined_f1_probability_threshold",
        "combined_iou_probability_threshold",
        "combined_dice_probability_threshold",
    ]

    available = [
        col for col in columns
        if col in df.columns
    ]

    result = df[available].copy()

    return result.sort_values(
        [
            "is_error",
            "absolute_probability_margin",
        ],
        ascending=[False, True],
    ).reset_index(drop=True)


# ======================================================================
# DIAGNOSTIC FLAGS
# ======================================================================

def make_spatial_flags(
    df: pd.DataFrame,
    spatial_summary: pd.DataFrame,
    threshold: float,
    coordinate_source: str,
) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []

    total = len(df)
    errors = int(df["is_error"].sum())
    fp = int(df["is_false_positive"].sum())
    fn = int(df["is_false_negative"].sum())

    coordinates_available = (
        df["latitude"].notna()
        & df["longitude"].notna()
    )

    coordinate_count = int(
        coordinates_available.sum()
    )

    # --------------------------------------------------------------
    # Global spatial availability
    # --------------------------------------------------------------

    rows.append(
        {
            "flag": "COORDINATES_AVAILABLE",
            "severity": (
                "PASS"
                if coordinate_count == total
                else "PARTIAL"
                if coordinate_count > 0
                else "UNAVAILABLE"
            ),
            "value": coordinate_count,
            "denominator": total,
            "interpretation": (
                "All patch records have valid geographic "
                "coordinates."
                if coordinate_count == total
                else
                "Some patch records have valid geographic "
                "coordinates; spatial conclusions are partial."
                if coordinate_count > 0
                else
                "No valid geographic coordinates were available; "
                "spatial localization cannot be interpreted."
            ),
            "coordinate_source": coordinate_source,
        }
    )

    # --------------------------------------------------------------
    # Error presence
    # --------------------------------------------------------------

    rows.append(
        {
            "flag": "TEST_ERRORS_PRESENT",
            "severity": (
                "HIGH"
                if errors > 0
                else "PASS"
            ),
            "value": errors,
            "denominator": total,
            "interpretation": (
                "Patch-level errors are present in the evaluated "
                "TEST predictions."
                if errors > 0
                else
                "No patch-level classification errors were observed."
            ),
        }
    )

    # --------------------------------------------------------------
    # False-positive dominance
    # --------------------------------------------------------------

    if errors > 0:
        fp_fraction_of_errors = fp / errors
    else:
        fp_fraction_of_errors = 0.0

    rows.append(
        {
            "flag": "FALSE_POSITIVE_DOMINANCE",
            "severity": (
                "HIGH"
                if fp_fraction_of_errors >= 0.90
                else "MEDIUM"
                if fp_fraction_of_errors >= 0.70
                else "LOW"
            ),
            "value": fp,
            "denominator": errors,
            "interpretation": (
                "Most observed classification errors are false "
                "positives under the immutable STEP 87 threshold."
                if fp_fraction_of_errors >= 0.90
                else
                "False positives constitute a substantial fraction "
                "of observed classification errors."
                if fp_fraction_of_errors >= 0.70
                else
                "False positives do not dominate the observed "
                "classification errors."
            ),
        }
    )

    # --------------------------------------------------------------
    # False negatives
    # --------------------------------------------------------------

    rows.append(
        {
            "flag": "FALSE_NEGATIVE_COUNT",
            "severity": (
                "HIGH"
                if fn > 0
                else "PASS"
            ),
            "value": fn,
            "denominator": total,
            "interpretation": (
                "False-negative patches are present."
                if fn > 0
                else
                "No false-negative patches were observed under "
                "the immutable STEP 87 threshold."
            ),
        }
    )

    # --------------------------------------------------------------
    # Spatial concentration
    # --------------------------------------------------------------

    available_spatial = spatial_summary[
        spatial_summary["spatial_bin"] != "UNAVAILABLE"
    ].copy()

    if not available_spatial.empty:
        top = available_spatial.iloc[0]

        rows.append(
            {
                "flag": "TOP_ERROR_SPATIAL_BIN",
                "severity": "INFO",
                "value": int(top["errors"]),
                "denominator": int(top["total_patches"]),
                "interpretation": (
                    "The listed spatial bin contains the largest "
                    "observed number of patch-level errors. "
                    "This is descriptive localization only and "
                    "does not establish environmental causality."
                ),
                "spatial_bin": str(
                    top["spatial_bin"]
                ),
            }
        )

        if len(available_spatial) >= 2:
            top_errors = float(
                available_spatial.iloc[0]["errors"]
            )

            total_spatial_errors = float(
                available_spatial["errors"].sum()
            )

            concentration = (
                top_errors / total_spatial_errors
                if total_spatial_errors > 0
                else 0.0
            )

            rows.append(
                {
                    "flag": "TOP_BIN_ERROR_CONCENTRATION",
                    "severity": (
                        "INFO"
                        if concentration >= 0.50
                        else "LOW"
                    ),
                    "value": concentration,
                    "denominator": 1.0,
                    "interpretation": (
                        "At least half of localized errors occur "
                        "in the top spatial bin. This indicates "
                        "descriptive concentration, not causality."
                        if concentration >= 0.50
                        else
                        "Errors are distributed across multiple "
                        "spatial bins."
                    ),
                    "spatial_bin": str(
                        available_spatial.iloc[0][
                            "spatial_bin"
                        ]
                    ),
                }
            )

    else:
        rows.append(
            {
                "flag": "SPATIAL_LOCALIZATION",
                "severity": "UNAVAILABLE",
                "value": 0,
                "denominator": 0,
                "interpretation": (
                    "No valid geographic coordinates were "
                    "available for spatial localization."
                ),
            }
        )

    # --------------------------------------------------------------
    # Threshold-aware proximity
    # --------------------------------------------------------------

    margins = pd.to_numeric(
        df["absolute_probability_margin"],
        errors="coerce",
    )

    near_threshold_005 = int(
        (margins <= 0.05).sum()
    )

    near_threshold_010 = int(
        (margins <= 0.10).sum()
    )

    rows.append(
        {
            "flag": "PATCHES_WITHIN_0_05_OF_THRESHOLD",
            "severity": "INFO",
            "value": near_threshold_005,
            "denominator": total,
            "interpretation": (
                "Descriptive count of patches whose maximum "
                "Sargassum probability lies within 0.05 of the "
                f"immutable threshold {threshold:.3f}."
            ),
        }
    )

    rows.append(
        {
            "flag": "PATCHES_WITHIN_0_10_OF_THRESHOLD",
            "severity": "INFO",
            "value": near_threshold_010,
            "denominator": total,
            "interpretation": (
                "Descriptive count of patches whose maximum "
                "Sargassum probability lies within 0.10 of the "
                f"immutable threshold {threshold:.3f}."
            ),
        }
    )

    return pd.DataFrame(rows)


# ======================================================================
# PROVENANCE
# ======================================================================

def load_optional_provenance(
    candidates: List[Path],
) -> Tuple[Optional[Path], Optional[Dict[str, Any]]]:
    path = first_existing(candidates)

    if path is None:
        return None, None

    try:
        return path, load_json(path)
    except Exception as exc:
        warn_msg(
            f"Could not read optional provenance JSON {path}: {exc}"
        )
        return path, None


def summarize_provenance(
    step90_path: Optional[Path],
    step90_obj: Optional[Dict[str, Any]],
    step91_path: Optional[Path],
    step91_obj: Optional[Dict[str, Any]],
    step92_path: Optional[Path],
    step92_obj: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    return {
        "step90_probability_diagnostics": {
            "path": str(step90_path)
            if step90_path
            else None,
            "loaded": step90_obj is not None,
        },
        "step91_class_imbalance_diagnostics": {
            "path": str(step91_path)
            if step91_path
            else None,
            "loaded": step91_obj is not None,
        },
        "step92_error_pattern_diagnostics": {
            "path": str(step92_path)
            if step92_path
            else None,
            "loaded": step92_obj is not None,
        },
        "usage_rule": (
            "STEP 90-92 outputs are provenance/diagnostic context only. "
            "They are not used for threshold tuning, retraining, "
            "model selection, or TEST optimization."
        ),
    }


# ======================================================================
# AUDIT
# ======================================================================

def build_audit(
    threshold: float,
    step70_manifest: Optional[Path],
    step89_path: Path,
    coordinate_source: str,
    patch_count: int,
    coordinate_count: int,
    spatial_bin_count: int,
) -> Dict[str, Any]:
    return {
        "step": 93,
        "title": (
            "MARIDA spatial and patch-level error localization"
        ),
        "scientific_safety_mode": True,
        "read_only": True,
        "source_modification": False,
        "synthetic_values_created": False,
        "synthetic_labels_created": False,
        "imputation": False,
        "interpolation": False,
        "spatial_averaging": False,
        "temporal_interpolation": False,
        "test_threshold_tuning": False,
        "test_retraining": False,
        "test_model_selection": False,
        "authoritative_threshold": threshold,
        "authoritative_threshold_source": (
            str(STEP87_RESULTS_PATH)
            + " -> probability_calibration.threshold"
        ),
        "step70_manifest": (
            str(step70_manifest)
            if step70_manifest
            else None
        ),
        "step89_patch_source": str(step89_path),
        "coordinate_source": coordinate_source,
        "patch_count": patch_count,
        "coordinate_count": coordinate_count,
        "spatial_bin_count": spatial_bin_count,
        "spatial_bin_definition": (
            "5 degree latitude x 5 degree longitude diagnostic bins"
        ),
        "spatial_bins_are_environmental_averages": False,
        "interpretation_rule": (
            "Spatial results describe where observed TEST "
            "patch errors occur. They do not establish causal "
            "environmental explanations."
        ),
    }


# ======================================================================
# MAIN
# ======================================================================

def main() -> None:
    header(
        "SARGAWATCH STEP 93\n"
        "MARIDA SPATIAL + PATCH-LEVEL ERROR LOCALIZATION"
    )

    print()
    print("SCIENTIFIC SAFETY MODE")
    print()
    print("  Read-only diagnostic analysis")
    print("  Existing labels preserved")
    print("  No labels created")
    print("  No environmental values created")
    print("  No synthetic values")
    print("  No imputation")
    print("  No interpolation")
    print("  No spatial averaging")
    print("  No temporal interpolation")
    print("  No TEST threshold tuning")
    print("  No retraining")
    print("  No model selection using TEST")
    print()

    ensure_output_dir()

    # --------------------------------------------------------------
    # 1. STEP 87
    # --------------------------------------------------------------

    section("1. CHECKING STEP 87 AUTHORITATIVE RESULTS")

    if not STEP87_RESULTS_PATH.exists():
        fail(
            "STEP 87 authoritative results file not found:\n"
            f"{STEP87_RESULTS_PATH}"
        )

    pass_msg(
        f"STEP87_RESULTS\n  {STEP87_RESULTS_PATH}"
    )

    if STEP87_SUMMARY_PATH.exists():
        pass_msg(
            f"STEP87_SUMMARY\n  {STEP87_SUMMARY_PATH}"
        )
    else:
        warn_msg(
            "STEP 87 summary file is unavailable. "
            "The authoritative threshold can still be read "
            "from STEP 87 results."
        )

    authoritative_threshold = (
        load_authoritative_step87_threshold()
    )

    # --------------------------------------------------------------
    # 2. STEP 89
    # --------------------------------------------------------------

    section("2. LOADING STEP 89 PATCH-LEVEL TEST ERRORS")

    step89_path = discover_step89_patch_csv()

    print(f"STEP 89 patch source:\n  {step89_path}")

    patch_df = load_step89_patch_data(
        step89_path
    )

    patch_df = canonical_patch_columns(
        patch_df
    )

    pass_msg(
        f"STEP 89 patch rows loaded: {len(patch_df)}"
    )

    # --------------------------------------------------------------
    # 3. Validate threshold
    # --------------------------------------------------------------

    validate_step89_threshold_predictions(
        patch_df,
        authoritative_threshold,
    )

    # --------------------------------------------------------------
    # 4. Add error categories
    # --------------------------------------------------------------

    section("5. DERIVING PATCH-LEVEL ERROR CATEGORIES")

    patch_df = add_error_columns(
        patch_df,
        authoritative_threshold,
    )

    counts = (
        patch_df["error_category"]
        .value_counts(dropna=False)
        .to_dict()
    )

    for key in [
        "TRUE_POSITIVE",
        "TRUE_NEGATIVE",
        "FALSE_POSITIVE",
        "FALSE_NEGATIVE",
        "UNKNOWN",
    ]:
        print(
            f"{key:18s}: {int(counts.get(key, 0))}"
        )

    # --------------------------------------------------------------
    # 5. STEP 70 manifest
    # --------------------------------------------------------------

    section("6. LOCATING STEP 70 OFFICIAL MARIDA MANIFEST")

    step70_manifest_path = (
        discover_step70_manifest()
    )

    if step70_manifest_path is None:
        warn_msg(
            "STEP 70 manifest not found. "
            "Spatial coordinates will be unavailable unless "
            "STEP 89 already contains coordinates."
        )
        manifest_df = None
    else:
        print(
            f"STEP 70 manifest:\n  {step70_manifest_path}"
        )

        try:
            manifest_df = load_manifest(
                step70_manifest_path
            )

            manifest_df = canonical_manifest_columns(
                manifest_df
            )

            pass_msg(
                f"STEP 70 manifest rows loaded: "
                f"{len(manifest_df)}"
            )
        except Exception as exc:
            warn_msg(
                f"Could not load STEP 70 manifest: {exc}"
            )
            manifest_df = None

    # --------------------------------------------------------------
    # 6. Coordinate recovery/join
    # --------------------------------------------------------------

    section(
        "7. RESOLVING PATCH GEOGRAPHIC COORDINATES"
    )

    patch_df, coordinate_source = join_coordinates(
        patch_df,
        manifest_df,
    )

    patch_df["latitude"] = pd.to_numeric(
        patch_df["latitude"],
        errors="coerce",
    )

    patch_df["longitude"] = pd.to_numeric(
        patch_df["longitude"],
        errors="coerce",
    )

    valid_coordinates = (
        patch_df["latitude"].between(-90, 90)
        & patch_df["longitude"].between(-180, 180)
    )

    coordinate_count = int(
        valid_coordinates.sum()
    )

    print(
        f"Coordinate source : {coordinate_source}"
    )

    print(
        f"Coordinates found  : "
        f"{coordinate_count}/{len(patch_df)}"
    )

    if coordinate_count == len(patch_df):
        pass_msg(
            "All patch records have valid coordinates."
        )
    elif coordinate_count > 0:
        warn_msg(
            "Only a subset of patch records has valid coordinates. "
            "Spatial results are partial."
        )
    else:
        warn_msg(
            "No patch coordinates available. "
            "Patch-level error analysis remains valid, but "
            "geographic localization is unavailable."
        )

    # --------------------------------------------------------------
    # 7. Spatial bins
    # --------------------------------------------------------------

    section(
        "8. BUILDING 5-DEGREE DIAGNOSTIC SPATIAL BINS"
    )

    patch_df = add_spatial_bins(
        patch_df
    )

    localized = patch_df[
        patch_df["spatial_bin"] != "UNAVAILABLE"
    ].copy()

    print(
        f"Localized patches : {len(localized)}/{len(patch_df)}"
    )

    # --------------------------------------------------------------
    # 8. Spatial summary
    # --------------------------------------------------------------

    section(
        "9. AGGREGATING ERROR COUNTS BY LOCATION"
    )

    spatial_summary = aggregate_by_spatial_bin(
        patch_df
    )

    if spatial_summary.empty:
        warn_msg(
            "No spatial summary could be generated."
        )
    else:
        print(
            f"Spatial diagnostic bins: "
            f"{len(spatial_summary)}"
        )

        print()

        display_columns = [
            "spatial_bin",
            "total_patches",
            "errors",
            "false_positive",
            "false_negative",
            "error_rate",
        ]

        print(
            spatial_summary[
                display_columns
            ].head(20).to_string(index=False)
        )

    # --------------------------------------------------------------
    # 9. Split
    # --------------------------------------------------------------

    section(
        "10. SPLIT-LEVEL ERROR SUMMARY"
    )

    split_summary = aggregate_by_split(
        patch_df
    )

    if split_summary.empty:
        warn_msg(
            "Split column unavailable."
        )
    else:
        print(
            split_summary.to_string(
                index=False
            )
        )

        unique_splits = (
            patch_df["split"]
            .dropna()
            .astype(str)
            .str.upper()
            .unique()
            .tolist()
        )

        if len(unique_splits) == 1:
            warn_msg(
                "Only one split is present in this STEP 89 "
                "analysis. Split-to-split comparison is not "
                "statistically/interpre­tively meaningful."
            )

    # --------------------------------------------------------------
    # 10. Probability ranges
    # --------------------------------------------------------------

    section(
        "11. ERROR SUMMARY BY PROBABILITY RANGE"
    )

    probability_summary = (
        aggregate_by_probability_range(
            patch_df,
            authoritative_threshold,
        )
    )

    print(
        probability_summary.to_string(
            index=False
        )
    )

    # --------------------------------------------------------------
    # 11. Patch summary
    # --------------------------------------------------------------

    section(
        "12. PATCH-LEVEL SPATIAL ERROR TABLE"
    )

    patch_summary = create_patch_spatial_summary(
        patch_df
    )

    print(
        f"Patch summary rows: {len(patch_summary)}"
    )

    # --------------------------------------------------------------
    # 12. Flags
    # --------------------------------------------------------------

    section(
        "13. BUILDING DESCRIPTIVE SPATIAL ERROR FLAGS"
    )

    flags = make_spatial_flags(
        patch_df,
        spatial_summary,
        authoritative_threshold,
        coordinate_source,
    )

    print(
        flags[
            [
                "flag",
                "severity",
                "value",
                "denominator",
                "interpretation",
            ]
        ].to_string(index=False)
    )

    # --------------------------------------------------------------
    # 13. Optional provenance
    # --------------------------------------------------------------

    section(
        "14. LOADING STEP 90-92 DIAGNOSTIC PROVENANCE"
    )

    step90_path, step90_obj = (
        load_optional_provenance(
            STEP90_JSON_CANDIDATES
        )
    )

    step91_path, step91_obj = (
        load_optional_provenance(
            STEP91_JSON_CANDIDATES
        )
    )

    step92_path, step92_obj = (
        load_optional_provenance(
            STEP92_JSON_CANDIDATES
        )
    )

    if step90_path:
        pass_msg(
            f"STEP90 provenance: {step90_path}"
        )
    else:
        warn_msg(
            "STEP90 provenance JSON not found."
        )

    if step91_path:
        pass_msg(
            f"STEP91 provenance: {step91_path}"
        )
    else:
        warn_msg(
            "STEP91 provenance JSON not found."
        )

    if step92_path:
        pass_msg(
            f"STEP92 provenance: {step92_path}"
        )
    else:
        warn_msg(
            "STEP92 provenance JSON not found."
        )

    provenance = summarize_provenance(
        step90_path,
        step90_obj,
        step91_path,
        step91_obj,
        step92_path,
        step92_obj,
    )

    # --------------------------------------------------------------
    # 14. Save CSV outputs
    # --------------------------------------------------------------

    section(
        "15. SAVING STEP 93 DIAGNOSTIC OUTPUTS"
    )

    patch_summary.to_csv(
        OUTPUT_PATCH_SUMMARY,
        index=False,
    )

    spatial_summary.to_csv(
        OUTPUT_LOCATION,
        index=False,
    )

    split_summary.to_csv(
        OUTPUT_SPLIT,
        index=False,
    )

    probability_summary.to_csv(
        OUTPUT_PROBABILITY,
        index=False,
    )

    flags.to_csv(
        OUTPUT_FLAGS,
        index=False,
    )

    pass_msg(
        f"PATCH SUMMARY\n  {OUTPUT_PATCH_SUMMARY}"
    )

    pass_msg(
        f"LOCATION SUMMARY\n  {OUTPUT_LOCATION}"
    )

    pass_msg(
        f"SPLIT SUMMARY\n  {OUTPUT_SPLIT}"
    )

    pass_msg(
        f"PROBABILITY SUMMARY\n  {OUTPUT_PROBABILITY}"
    )

    pass_msg(
        f"SPATIAL FLAGS\n  {OUTPUT_FLAGS}"
    )

    # --------------------------------------------------------------
    # 15. Build final summary
    # --------------------------------------------------------------

    total = len(patch_df)

    tp = int(
        patch_df["is_true_positive"].sum()
    )

    tn = int(
        patch_df["is_true_negative"].sum()
    )

    fp = int(
        patch_df["is_false_positive"].sum()
    )

    fn = int(
        patch_df["is_false_negative"].sum()
    )

    errors = fp + fn

    final_summary = {
        "step": 93,
        "title": (
            "MARIDA spatial and patch-level error localization"
        ),
        "scientific_safety_mode": True,
        "read_only": True,

        "authoritative_threshold": {
            "value": authoritative_threshold,
            "source": (
                str(STEP87_RESULTS_PATH)
                + " -> probability_calibration.threshold"
            ),
            "selection_source": "STEP87_TRAIN_ONLY",
        },

        "test_data_usage": {
            "used_for_diagnostic_localization": True,
            "used_for_threshold_tuning": False,
            "used_for_retraining": False,
            "used_for_model_selection": False,
            "used_for_optimization": False,
        },

        "patch_counts": {
            "total": total,
            "true_positive": tp,
            "true_negative": tn,
            "false_positive": fp,
            "false_negative": fn,
            "errors": errors,
            "error_rate": rate(errors, total),
        },

        "coordinates": {
            "source": coordinate_source,
            "available": coordinate_count,
            "total": total,
            "coverage": rate(
                coordinate_count,
                total,
            ),
        },

        "spatial_binning": {
            "latitude_bin_size_degrees": LAT_BIN_SIZE,
            "longitude_bin_size_degrees": LON_BIN_SIZE,
            "environmental_spatial_averaging": False,
            "purpose": (
                "Descriptive geographic localization of "
                "patch-level TEST errors."
            ),
            "number_of_bins": int(
                len(
                    spatial_summary[
                        spatial_summary[
                            "spatial_bin"
                        ] != "UNAVAILABLE"
                    ]
                )
            ),
        },

        "interpretation": {
            "scope": (
                "Descriptive localization only."
            ),
            "causal_environmental_claims": False,
            "threshold_changed": False,
            "model_changed": False,
            "labels_changed": False,
        },

        "provenance": provenance,

        "outputs": {
            "patch_summary": str(
                OUTPUT_PATCH_SUMMARY
            ),
            "location_summary": str(
                OUTPUT_LOCATION
            ),
            "split_summary": str(
                OUTPUT_SPLIT
            ),
            "probability_summary": str(
                OUTPUT_PROBABILITY
            ),
            "flags": str(
                OUTPUT_FLAGS
            ),
        },
    }

    save_json(
        OUTPUT_SUMMARY_JSON,
        final_summary,
    )

    audit = build_audit(
        authoritative_threshold,
        step70_manifest_path,
        step89_path,
        coordinate_source,
        total,
        coordinate_count,
        int(
            len(
                spatial_summary[
                    spatial_summary[
                        "spatial_bin"
                    ] != "UNAVAILABLE"
                ]
            )
        ),
    )

    save_json(
        OUTPUT_AUDIT,
        audit,
    )

    pass_msg(
        f"FINAL SUMMARY JSON\n  {OUTPUT_SUMMARY_JSON}"
    )

    pass_msg(
        f"AUDIT JSON\n  {OUTPUT_AUDIT}"
    )

    # --------------------------------------------------------------
    # 16. Final interpretation
    # --------------------------------------------------------------

    header(
        "STEP 93 COMPLETE"
    )

    print()
    print(
        f"Official TEST patch rows analyzed : {total}"
    )

    print(
        f"True positives                    : {tp}"
    )

    print(
        f"True negatives                    : {tn}"
    )

    print(
        f"False positives                   : {fp}"
    )

    print(
        f"False negatives                   : {fn}"
    )

    print(
        f"Patch errors                      : {errors}"
    )

    print(
        f"Coordinate coverage               : "
        f"{coordinate_count}/{total}"
    )

    print(
        f"Coordinate source                 : "
        f"{coordinate_source}"
    )

    print(
        f"Immutable threshold               : "
        f"{authoritative_threshold:.6f}"
    )

    print()
    print(
        "SCIENTIFIC INTERPRETATION"
    )
    print(
        "  Step 93 localizes observed patch-level TEST errors."
    )
    print(
        "  It does not change the threshold."
    )
    print(
        "  It does not retrain the model."
    )
    print(
        "  It does not create or modify labels."
    )
    print(
        "  It does not create environmental observations."
    )
    print(
        "  5-degree bins are diagnostic geographic summaries only."
    )
    print(
        "  Spatial concentration does not establish causality."
    )

    print()
    print(
        "NEXT SCIENTIFIC USE:"
    )
    print(
        "  Use Step 93 to identify where errors occur."
    )
    print(
        "  Any model correction must be developed using "
        "TRAIN/VALIDATION data only."
    )
    print(
        "  Official MARIDA TEST remains held out for final "
        "diagnostic evaluation."
    )

    gc.collect()


if __name__ == "__main__":
    main()
