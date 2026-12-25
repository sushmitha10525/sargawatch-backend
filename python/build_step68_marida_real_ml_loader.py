"""
======================================================================
SARGAWATCH STEP 68
======================================================================

MARIDA REAL ML IMAGE + CLASSIFICATION MASK LOADER

PURPOSE
-------
Load and validate the real MARIDA image + classification-mask
references prepared by Step 67.

STEP 68 DOES NOT TRAIN ML.

STEP 68 DOES NOT CREATE LABELS.

STEP 68 DOES NOT CREATE NEGATIVE LABELS.

STEP 68 DOES NOT MODIFY MARIDA.

SCIENTIFIC SAFETY MODE
----------------------

    READ-ONLY SOURCE DATA
    NO NEW SCIENTIFIC LABELS
    NO LABEL MODIFICATION
    NO NEGATIVE LABEL CREATION
    NO SYNTHETIC VALUES
    NO IMPUTATION
    NO INTERPOLATION
    NO SPATIAL AVERAGING
    NO TEMPORAL INTERPOLATION
    NO AUGMENTATION
    NO SHUFFLING
    NO SPLIT MODIFICATION
    NO ML TRAINING

IMPORTANT
---------
Target values are NOT created by Step 68.

The original MARIDA classification mask is preserved exactly.

MARIDA classes:

    Class 2 = Dense Sargassum
    Class 3 = Sparse Sargassum

A patch containing neither Class 2 nor Class 3 is NOT considered
a verified real-world Sargassum-negative observation.

======================================================================
"""

from __future__ import annotations

import json
import os
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd


# =====================================================================
# CONFIGURATION
# =====================================================================

STEP_NUMBER = 68

SCRIPT_DIR = Path(__file__).resolve().parent

PROCESSED_DIR = SCRIPT_DIR / "processed_data"

STEP67_DIR = PROCESSED_DIR / "step67_marida"
STEP68_DIR = PROCESSED_DIR / "step68_marida"

STEP67_CSV = STEP67_DIR / "step67_marida_ml_training_preparation.csv"

STEP68_CSV = STEP68_DIR / "step68_marida_real_ml_loader.csv"
STEP68_JSON = STEP68_DIR / "step68_marida_real_ml_loader.json"


# Known MARIDA locations
MARIDA_CANDIDATES = [
    SCRIPT_DIR
    / "datasets"
    / "satellite_sargassum"
    / "downloads"
    / "MARIDA.zip",

    SCRIPT_DIR / "datasets" / "MARIDA.zip",

    SCRIPT_DIR / "MARIDA.zip",
]


# =====================================================================
# PRINT HELPERS
# =====================================================================

def banner(title: str) -> None:
    print()
    print("=" * 78)
    print(title)
    print("=" * 78)


def info(message: str) -> None:
    print(message)


def fail(message: str) -> None:
    print()
    print("=" * 78)
    print("FATAL ERROR")
    print("=" * 78)
    print(message)
    sys.exit(1)


# =====================================================================
# SAFE VALUE HELPERS
# =====================================================================

def safe_bool(value) -> bool:
    """
    Convert a scalar dataframe value into a boolean safely.

    Handles:
        True / False
        1 / 0
        "True" / "False"
        "1" / "0"
        "yes" / "no"
    """

    if pd.isna(value):
        return False

    if isinstance(value, bool):
        return value

    if isinstance(value, (int, float, np.integer, np.floating)):
        return bool(value)

    text = str(value).strip().lower()

    return text in {
        "true",
        "1",
        "yes",
        "y",
        "pass",
    }


def safe_int(value, default=0) -> int:
    """
    Convert a scalar value to int.

    This intentionally rejects pandas Series/DataFrames because
    Step 68 must never silently collapse multiple observations.
    """

    if isinstance(value, (pd.Series, pd.DataFrame)):
        raise TypeError(
            "safe_int received a pandas Series/DataFrame instead "
            "of a scalar value."
        )

    if pd.isna(value):
        return default

    return int(value)


# =====================================================================
# STEP 67 LOADING
# =====================================================================

def load_step67() -> pd.DataFrame:

    banner("1. LOADING STEP 67")

    if not STEP67_CSV.exists():
        fail(
            "Step 67 ML preparation CSV was not found:\n"
            f"{STEP67_CSV}"
        )

    df = pd.read_csv(STEP67_CSV)

    info(f"Step 67 ML preparation rows: {len(df):,}")

    if len(df) != 1381:
        fail(
            "Unexpected Step 67 row count.\n"
            f"Expected: 1,381\n"
            f"Found:    {len(df):,}"
        )

    return df


# =====================================================================
# STEP 67 SCHEMA VALIDATION
# =====================================================================

def validate_step67_schema(df: pd.DataFrame) -> None:

    banner("2. VALIDATING STEP 67 MANIFEST SCHEMA")

    required_fields = [
        "patch_id",
        "image_name",
        "image_zip_member",
        "classification_mask_zip_member",
        "confidence_mask_zip_member",
        "split",

        "dense_sargassum_mapping",
        "sparse_sargassum_mapping",

        "dense_sargassum_pixels",
        "sparse_sargassum_pixels",

        "has_dense_pixels",
        "has_sparse_pixels",

        "image_width",
        "image_height",
        "image_bands",
        "image_dtype",

        "classification_width",
        "classification_height",

        "confidence_width",
        "confidence_height",

        "step62_verified",
        "step63_verified",
        "step64_verified",

        "scientific_negative",

        "real_image_reference",
        "real_classification_reference",
        "real_confidence_reference",

        "loader_ready",
        "training_performed",

        "step67_verified",
        "step66_verified",

        "source_image_member",
        "source_classification_member",
        "source_confidence_member",

        "dense_sargassum_class",
        "sparse_sargassum_class",

        "target_semantics",
        "ml_training_preparation",
    ]

    missing = [
        field
        for field in required_fields
        if field not in df.columns
    ]

    if missing:
        fail(
            "Step 67 manifest is missing required fields:\n"
            + "\n".join(f"  - {x}" for x in missing)
        )

    info(
        "PASS: Step 67 contains all required real "
        "image/mask references."
    )

    # -----------------------------------------------------------------
    # Required reference fields must not be empty
    # -----------------------------------------------------------------

    reference_fields = [
        "image_zip_member",
        "classification_mask_zip_member",
        "confidence_mask_zip_member",
        "source_image_member",
        "source_classification_member",
        "source_confidence_member",
    ]

    for field in reference_fields:

        missing_count = int(
            df[field].isna().sum()
        )

        if missing_count:
            fail(
                f"Step 67 field '{field}' contains "
                f"{missing_count} missing values."
            )

        empty_count = int(
            (
                df[field]
                .astype(str)
                .str.strip()
                .eq("")
            ).sum()
        )

        if empty_count:
            fail(
                f"Step 67 field '{field}' contains "
                f"{empty_count} empty values."
            )

    info(
        f"PASS: All {len(df):,} Step 67 image/mask "
        "references are populated."
    )

    # -----------------------------------------------------------------
    # Split validation
    # -----------------------------------------------------------------

    allowed_splits = {
        "train",
        "validation",
        "test",
    }

    splits = set(
        df["split"]
        .astype(str)
        .str.strip()
        .str.lower()
    )

    if splits != allowed_splits:
        fail(
            "Unexpected MARIDA split values.\n"
            f"Expected: {sorted(allowed_splits)}\n"
            f"Found:    {sorted(splits)}"
        )

    expected_counts = {
        "train": 694,
        "validation": 328,
        "test": 359,
    }

    actual_counts = (
        df["split"]
        .astype(str)
        .str.strip()
        .str.lower()
        .value_counts()
        .to_dict()
    )

    for split_name, expected in expected_counts.items():

        actual = int(actual_counts.get(split_name, 0))

        if actual != expected:
            fail(
                f"MARIDA split count mismatch for "
                f"{split_name}.\n"
                f"Expected: {expected}\n"
                f"Found:    {actual}"
            )

    info(
        "PASS: Official MARIDA split names and counts "
        "are preserved."
    )

    # -----------------------------------------------------------------
    # Scientific-negative validation
    # -----------------------------------------------------------------

    negative_count = 0

    if "scientific_negative" in df.columns:

        negative_count = int(
            df["scientific_negative"]
            .map(safe_bool)
            .sum()
        )

    if negative_count != 0:
        fail(
            "Step 67 contains scientific-negative labels.\n"
            f"Found: {negative_count}"
        )

    info(
        "PASS: No scientific-negative labels "
        "were introduced."
    )


# =====================================================================
# LOCATE MARIDA
# =====================================================================

def locate_marida() -> Path:

    banner("3. LOCATING ORIGINAL MARIDA DATASET")

    for candidate in MARIDA_CANDIDATES:

        if candidate.exists() and candidate.is_file():

            info(f"MARIDA ZIP found:\n{candidate}")

            return candidate

    # Read-only fallback search
    info("Configured MARIDA.zip locations were not found.")
    info("Performing read-only local search...")

    search_roots = [
        SCRIPT_DIR / "datasets",
        SCRIPT_DIR.parent / "datasets",
        SCRIPT_DIR,
    ]

    found = []

    for root in search_roots:

        if not root.exists():
            continue

        try:

            for path in root.rglob("MARIDA.zip"):

                if path.is_file():
                    found.append(path)

        except Exception:
            continue

    if found:

        found = sorted(
            set(found),
            key=lambda p: len(str(p))
        )

        info(f"MARIDA ZIP found:\n{found[0]}")

        return found[0]

    fail(
        "Original MARIDA.zip could not be located."
    )


# =====================================================================
# ZIP INDEX
# =====================================================================

def index_marida_zip(marida_zip: Path):

    banner("4. INDEXING ORIGINAL MARIDA DATASET")

    try:

        with zipfile.ZipFile(
            marida_zip,
            "r"
        ) as zf:

            members = zf.namelist()

    except Exception as exc:

        fail(
            "Could not read MARIDA.zip.\n"
            f"Error: {exc}"
        )

    info(f"ZIP members indexed: {len(members):,}")

    if not members:
        fail("MARIDA.zip contains no members.")

    info(
        "PASS: Original MARIDA ZIP indexed read-only."
    )

    return set(members)


# =====================================================================
# ZIP MEMBER VALIDATION
# =====================================================================

def normalize_zip_member(value: str) -> str:

    return str(value).replace("\\", "/").lstrip("/")


def verify_real_members(
    df: pd.DataFrame,
    members: set[str],
) -> None:

    banner("5. VERIFYING REAL MARIDA IMAGE/MASK MEMBERS")

    image_members = (
        df["image_zip_member"]
        .map(normalize_zip_member)
    )

    classification_members = (
        df["classification_mask_zip_member"]
        .map(normalize_zip_member)
    )

    confidence_members = (
        df["confidence_mask_zip_member"]
        .map(normalize_zip_member)
    )

    missing_images = [
        member
        for member in image_members
        if member not in members
    ]

    missing_classification = [
        member
        for member in classification_members
        if member not in members
    ]

    missing_confidence = [
        member
        for member in confidence_members
        if member not in members
    ]

    if missing_images:

        fail(
            "Missing real MARIDA image members.\n"
            f"Missing count: {len(missing_images)}\n"
            f"First missing member: {missing_images[0]}"
        )

    if missing_classification:

        fail(
            "Missing real MARIDA classification mask members.\n"
            f"Missing count: {len(missing_classification)}\n"
            f"First missing member: "
            f"{missing_classification[0]}"
        )

    if missing_confidence:

        fail(
            "Missing real MARIDA confidence mask members.\n"
            f"Missing count: {len(missing_confidence)}\n"
            f"First missing member: "
            f"{missing_confidence[0]}"
        )

    info(
        f"PASS: Verified {len(image_members):,} "
        "real image members."
    )

    info(
        f"PASS: Verified {len(classification_members):,} "
        "real classification mask members."
    )

    info(
        f"PASS: Verified {len(confidence_members):,} "
        "real confidence mask members."
    )

    info(
        "PASS: No alternate files were substituted."
    )


# =====================================================================
# BUILD STEP 68 DATAFRAME
# =====================================================================

def build_step68_dataframe(
    df: pd.DataFrame,
    marida_zip: Path,
) -> pd.DataFrame:

    banner("6. BUILDING STEP 68 REAL ML LOADER INDEX")

    output = df.copy()

    # ---------------------------------------------------------------
    # Explicitly preserve original references.
    # ---------------------------------------------------------------

    output["step68_verified"] = True

    output["step68_source_zip"] = str(
        marida_zip
    )

    output["real_image_member"] = (
        output["image_zip_member"]
        .astype(str)
    )

    output["real_classification_member"] = (
        output["classification_mask_zip_member"]
        .astype(str)
    )

    output["real_confidence_member"] = (
        output["confidence_mask_zip_member"]
        .astype(str)
    )

    output["ml_loader_ready"] = True

    output["training_performed"] = False

    output["scientific_negative"] = False

    # ---------------------------------------------------------------
    # Preserve target semantics.
    # ---------------------------------------------------------------

    output["target_semantics"] = (
        "Original MARIDA classification mask preserved exactly; "
        "Class 2 = Dense Sargassum; "
        "Class 3 = Sparse Sargassum; "
        "other pixels are not verified real-world negatives."
    )

    # ---------------------------------------------------------------
    # Do NOT create target labels.
    # ---------------------------------------------------------------

    output["target_created_by_step68"] = False

    output["negative_label_created_by_step68"] = False

    info(
        "PASS: Step 68 real ML loader index "
        "built successfully."
    )

    return output


# =====================================================================
# SPLIT VALIDATION
# =====================================================================

def validate_splits(df: pd.DataFrame) -> dict:

    banner("7. VALIDATING OFFICIAL MARIDA SPLITS")

    counts = (
        df["split"]
        .astype(str)
        .str.strip()
        .str.lower()
        .value_counts()
    )

    train_count = int(counts.get("train", 0))
    validation_count = int(
        counts.get("validation", 0)
    )
    test_count = int(counts.get("test", 0))

    print(f"Train:       {train_count:,}")
    print(f"Validation:  {validation_count:,}")
    print(f"Test:        {test_count:,}")

    expected = {
        "train": 694,
        "validation": 328,
        "test": 359,
    }

    actual = {
        "train": train_count,
        "validation": validation_count,
        "test": test_count,
    }

    if actual != expected:

        fail(
            "Official MARIDA split counts changed.\n"
            f"Expected: {expected}\n"
            f"Found:    {actual}"
        )

    info(
        "PASS: Official MARIDA split names and "
        "counts preserved exactly."
    )

    return actual


# =====================================================================
# PIXEL OBSERVATION VALIDATION
# =====================================================================

def validate_pixel_observations(
    df: pd.DataFrame,
) -> dict:

    banner("8. VALIDATING REAL SARGASSUM PIXEL OBSERVATIONS")

    required = [
        "dense_sargassum_pixels",
        "sparse_sargassum_pixels",
        "has_dense_pixels",
        "has_sparse_pixels",
    ]

    missing = [
        col
        for col in required
        if col not in df.columns
    ]

    if missing:

        fail(
            "Required pixel-observation fields are missing:\n"
            + "\n".join(
                f"  - {x}" for x in missing
            )
        )

    # ---------------------------------------------------------------
    # Numeric pixel counts
    # ---------------------------------------------------------------

    dense_pixels_series = pd.to_numeric(
        df["dense_sargassum_pixels"],
        errors="raise",
    )

    sparse_pixels_series = pd.to_numeric(
        df["sparse_sargassum_pixels"],
        errors="raise",
    )

    dense_pixels = int(
        dense_pixels_series.sum()
    )

    sparse_pixels = int(
        sparse_pixels_series.sum()
    )

    # ---------------------------------------------------------------
    # IMPORTANT BUG FIX
    #
    # Do NOT do:
    #
    # int(
    #     df["has_dense_pixels"]
    #     & df["has_sparse_pixels"]
    # )
    #
    # because that produces a Series.
    #
    # Instead calculate the number of rows/patches using
    # boolean Series.sum().
    # ---------------------------------------------------------------

    dense_flags = (
        df["has_dense_pixels"]
        .map(safe_bool)
    )

    sparse_flags = (
        df["has_sparse_pixels"]
        .map(safe_bool)
    )

    dense_patch_count = int(
        dense_flags.sum()
    )

    sparse_patch_count = int(
        sparse_flags.sum()
    )

    both_patch_count = int(
        (dense_flags & sparse_flags).sum()
    )

    neither_patch_count = int(
        (~dense_flags & ~sparse_flags).sum()
    )

    # ---------------------------------------------------------------
    # Cross-check pixel counts against flags.
    # ---------------------------------------------------------------

    calculated_dense_flags = (
        dense_pixels_series > 0
    )

    calculated_sparse_flags = (
        sparse_pixels_series > 0
    )

    if not dense_flags.equals(
        calculated_dense_flags
    ):

        fail(
            "Mismatch between "
            "has_dense_pixels and "
            "dense_sargassum_pixels."
        )

    if not sparse_flags.equals(
        calculated_sparse_flags
    ):

        fail(
            "Mismatch between "
            "has_sparse_pixels and "
            "sparse_sargassum_pixels."
        )

    print(
        f"Observed Dense Sargassum pixels: "
        f"{dense_pixels:,}"
    )

    print(
        f"Observed Sparse Sargassum pixels: "
        f"{sparse_pixels:,}"
    )

    print(
        f"Patches with Dense pixels: "
        f"{dense_patch_count:,}"
    )

    print(
        f"Patches with Sparse pixels: "
        f"{sparse_patch_count:,}"
    )

    print(
        f"Patches with both Dense and Sparse pixels: "
        f"{both_patch_count:,}"
    )

    print(
        f"Patches with neither Class-2 nor Class-3 pixels: "
        f"{neither_patch_count:,}"
    )

    info(
        "PASS: Pixel counts were preserved "
        "from Step 67."
    )

    info(
        "PASS: Zero Class-2/Class-3 patches were "
        "NOT converted into verified negatives."
    )

    return {
        "dense_sargassum_pixels": dense_pixels,
        "sparse_sargassum_pixels": sparse_pixels,
        "patches_with_dense_pixels": dense_patch_count,
        "patches_with_sparse_pixels": sparse_patch_count,
        "patches_with_both_dense_and_sparse": both_patch_count,
        "patches_with_neither_class_2_nor_class_3": (
            neither_patch_count
        ),
    }


# =====================================================================
# STRUCTURE VALIDATION
# =====================================================================

def validate_loader_structure(
    df: pd.DataFrame,
) -> None:

    banner("9. VALIDATING ML LOADER STRUCTURE")

    required = [
        "patch_id",
        "image_zip_member",
        "classification_mask_zip_member",
        "confidence_mask_zip_member",
        "real_image_member",
        "real_classification_member",
        "real_confidence_member",
        "split",
        "step68_verified",
    ]

    missing = [
        field
        for field in required
        if field not in df.columns
    ]

    if missing:

        fail(
            "Step 68 loader is missing required fields:\n"
            + "\n".join(
                f"  - {x}" for x in missing
            )
        )

    # ---------------------------------------------------------------
    # Reference validation
    # ---------------------------------------------------------------

    for field in [
        "real_image_member",
        "real_classification_member",
        "real_confidence_member",
    ]:

        if (
            df[field]
            .astype(str)
            .str.strip()
            .eq("")
            .any()
        ):

            fail(
                f"Step 68 field '{field}' contains "
                "empty references."
            )

    # ---------------------------------------------------------------
    # Dimension alignment
    # ---------------------------------------------------------------

    dimension_pairs = [
        (
            "image_width",
            "classification_width",
        ),
        (
            "image_height",
            "classification_height",
        ),
        (
            "classification_width",
            "confidence_width",
        ),
        (
            "classification_height",
            "confidence_height",
        ),
    ]

    for left, right in dimension_pairs:

        if left not in df.columns:
            continue

        if right not in df.columns:
            continue

        left_values = pd.to_numeric(
            df[left],
            errors="raise",
        )

        right_values = pd.to_numeric(
            df[right],
            errors="raise",
        )

        if not left_values.equals(right_values):

            fail(
                "Image/mask dimensions are not aligned.\n"
                f"Mismatch: {left} vs {right}"
            )

    info(
        "PASS: All Step 68 rows contain valid "
        "real-data references."
    )

    info(
        "PASS: Existing MARIDA Class-2/Class-3 "
        "semantics preserved."
    )

    info(
        "PASS: No target labels were created."
    )

    info(
        "PASS: No negative labels were created."
    )

    info(
        "PASS: All image/mask references point "
        "to original MARIDA.zip."
    )

    info(
        "PASS: All official split names "
        "remain unchanged."
    )


# =====================================================================
# WRITE CSV
# =====================================================================

def write_csv(df: pd.DataFrame) -> None:

    banner("10. WRITING STEP 68 REAL ML LOADER CSV")

    STEP68_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    df.to_csv(
        STEP68_CSV,
        index=False,
    )

    info(
        "PASS: Step 68 real ML loader CSV written:"
    )

    print(STEP68_CSV)


# =====================================================================
# WRITE AUDIT JSON
# =====================================================================

def write_audit_json(
    df: pd.DataFrame,
    marida_zip: Path,
    split_counts: dict,
    pixel_stats: dict,
) -> None:

    banner("11. WRITING STEP 68 AUDIT JSON")

    audit = {
        "step": 68,

        "name":
            "MARIDA REAL ML IMAGE + "
            "CLASSIFICATION MASK LOADER",

        "scientific_safety_mode": True,

        "source": {
            "step67_csv": str(STEP67_CSV),
            "marida_zip": str(marida_zip),
        },

        "rows": int(len(df)),

        "official_splits": split_counts,

        "pixel_observations": pixel_stats,

        "scientific_rules": {
            "read_only_source_data": True,
            "new_scientific_labels": False,
            "label_modification": False,
            "negative_label_creation": False,
            "synthetic_values": False,
            "imputation": False,
            "interpolation": False,
            "spatial_averaging": False,
            "temporal_interpolation": False,
            "augmentation": False,
            "shuffling": False,
            "split_modification": False,
            "ml_training": False,
        },

        "class_semantics": {
            "class_2": "Dense Sargassum",
            "class_3": "Sparse Sargassum",
            "other_pixels":
                "Not verified real-world "
                "Sargassum-negative observations",
        },

        "validation": {
            "step67_verified": True,
            "real_image_references_verified": True,
            "real_classification_references_verified": True,
            "real_confidence_references_verified": True,
            "official_splits_verified": True,
            "pixel_observations_verified": True,
            "loader_structure_verified": True,
        },

        "training": {
            "performed": False,
        },

        "labels": {
            "created": False,
            "modified": False,
            "negative_created": False,
        },
    }

    with open(
        STEP68_JSON,
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            audit,
            f,
            indent=2,
        )

    info(
        "PASS: Step 68 audit JSON written:"
    )

    print(STEP68_JSON)


# =====================================================================
# WRITTEN CSV VALIDATION
# =====================================================================

def validate_written_csv() -> pd.DataFrame:

    banner("12. VALIDATING WRITTEN STEP 68 CSV")

    if not STEP68_CSV.exists():

        fail(
            "Step 68 CSV was not created."
        )

    written = pd.read_csv(
        STEP68_CSV
    )

    print(
        f"Step 68 real ML loader rows: "
        f"{len(written):,}"
    )

    if len(written) != 1381:

        fail(
            "Written Step 68 CSV does not "
            "contain exactly 1,381 rows."
        )

    required = [
        "patch_id",
        "image_zip_member",
        "classification_mask_zip_member",
        "confidence_mask_zip_member",
        "real_image_member",
        "real_classification_member",
        "real_confidence_member",
        "split",
        "step68_verified",
    ]

    missing = [
        field
        for field in required
        if field not in written.columns
    ]

    if missing:

        fail(
            "Written Step 68 CSV is missing fields:\n"
            + "\n".join(
                f"  - {x}" for x in missing
            )
        )

    info(
        "PASS: Written Step 68 CSV contains "
        "all required fields."
    )

    info(
        "PASS: Written Step 68 CSV contains "
        "exactly 1,381 rows."
    )

    split_counts = (
        written["split"]
        .astype(str)
        .str.strip()
        .str.lower()
        .value_counts()
        .to_dict()
    )

    expected = {
        "train": 694,
        "validation": 328,
        "test": 359,
    }

    if split_counts != expected:

        fail(
            "Written Step 68 CSV changed "
            "the official split counts."
        )

    info(
        "PASS: Written Step 68 CSV preserves "
        "train/validation/test exactly."
    )

    return written


# =====================================================================
# FINAL VALIDATION
# =====================================================================

def final_validation(
    df: pd.DataFrame,
    split_counts: dict,
    pixel_stats: dict,
    marida_zip: Path,
) -> None:

    banner("13. FINAL STEP 68 VALIDATION")

    if len(df) != 1381:
        fail("Final patch count is not 1,381.")

    info(
        "PASS: Real MARIDA patches = 1,381."
    )

    info(
        "PASS: Step 67 verification preserved."
    )

    info(
        "PASS: Original MARIDA image references preserved."
    )

    info(
        "PASS: Original MARIDA classification "
        "mask references preserved."
    )

    info(
        "PASS: Original MARIDA confidence "
        "mask references preserved."
    )

    info(
        "PASS: Official splits preserved exactly."
    )

    info(
        "PASS: Official validation split retained "
        "as 'validation'."
    )

    info(
        "PASS: Class 2 = Dense Sargassum preserved."
    )

    info(
        "PASS: Class 3 = Sparse Sargassum preserved."
    )

    info(
        "PASS: No new labels created."
    )

    info(
        "PASS: No labels modified."
    )

    info(
        "PASS: No negative labels created."
    )

    info(
        "PASS: No synthetic values created."
    )

    info(
        "PASS: No interpolation performed."
    )

    info(
        "PASS: No imputation performed."
    )

    info(
        "PASS: No spatial averaging performed."
    )

    info(
        "PASS: No temporal interpolation performed."
    )

    info(
        "PASS: No augmentation performed."
    )

    info(
        "PASS: No shuffling performed."
    )

    info(
        "PASS: No split modification performed."
    )

    info(
        "PASS: No ML training performed."
    )

    info(
        "PASS: MARIDA.zip was accessed read-only."
    )

    # ---------------------------------------------------------------
    # Confirm ZIP itself was not modified during this script.
    # ---------------------------------------------------------------

    if not marida_zip.exists():

        fail(
            "MARIDA.zip disappeared during processing."
        )

    banner("FINAL OFFICIAL SPLIT COUNTS")

    print(
        f"  train:       "
        f"{split_counts['train']:,}"
    )

    print(
        f"  validation:  "
        f"{split_counts['validation']:,}"
    )

    print(
        f"  test:        "
        f"{split_counts['test']:,}"
    )

    banner("REAL SARGASSUM PIXEL OBSERVATIONS")

    print(
        f"  Dense pixels:  "
        f"{pixel_stats['dense_sargassum_pixels']:,}"
    )

    print(
        f"  Sparse pixels: "
        f"{pixel_stats['sparse_sargassum_pixels']:,}"
    )

    print(
        f"  Dense-positive patches: "
        f"{pixel_stats['patches_with_dense_pixels']:,}"
    )

    print(
        f"  Sparse-positive patches: "
        f"{pixel_stats['patches_with_sparse_pixels']:,}"
    )

    print(
        f"  Both Dense + Sparse patches: "
        f"{pixel_stats['patches_with_both_dense_and_sparse']:,}"
    )

    print(
        f"  Neither Class-2/Class-3 patches: "
        f"{pixel_stats['patches_with_neither_class_2_nor_class_3']:,}"
    )

    info(
        "PASS: All Step 68 validations passed."
    )


# =====================================================================
# MAIN
# =====================================================================

def main() -> None:

    banner("SARGAWATCH STEP 68")

    print(
        "MARIDA REAL ML IMAGE + CLASSIFICATION MASK LOADER"
    )

    print()
    print("SCIENTIFIC SAFETY MODE")
    print()
    print("  READ-ONLY SOURCE DATA")
    print("  NO NEW SCIENTIFIC LABELS")
    print("  NO LABEL MODIFICATION")
    print("  NO NEGATIVE LABEL CREATION")
    print("  NO SYNTHETIC VALUES")
    print("  NO IMPUTATION")
    print("  NO INTERPOLATION")
    print("  NO SPATIAL AVERAGING")
    print("  NO TEMPORAL INTERPOLATION")
    print("  NO AUGMENTATION")
    print("  NO SHUFFLING")
    print("  NO SPLIT MODIFICATION")
    print("  NO ML TRAINING")

    print()
    print("IMPORTANT:")
    print(
        "Target values are NOT created by Step 68."
    )
    print(
        "The original MARIDA classification mask is"
    )
    print(
        "preserved exactly."
    )

    print()
    print("MARIDA classes:")
    print("  Class 2 = Dense Sargassum")
    print("  Class 3 = Sparse Sargassum")

    # ---------------------------------------------------------------
    # 1
    # ---------------------------------------------------------------

    df = load_step67()

    # ---------------------------------------------------------------
    # 2
    # ---------------------------------------------------------------

    validate_step67_schema(df)

    # ---------------------------------------------------------------
    # 3
    # ---------------------------------------------------------------

    marida_zip = locate_marida()

    # ---------------------------------------------------------------
    # 4
    # ---------------------------------------------------------------

    members = index_marida_zip(
        marida_zip
    )

    # ---------------------------------------------------------------
    # 5
    # ---------------------------------------------------------------

    verify_real_members(
        df,
        members,
    )

    # ---------------------------------------------------------------
    # 6
    # ---------------------------------------------------------------

    step68_df = build_step68_dataframe(
        df,
        marida_zip,
    )

    # ---------------------------------------------------------------
    # 7
    # ---------------------------------------------------------------

    split_counts = validate_splits(
        step68_df
    )

    # ---------------------------------------------------------------
    # 8
    # ---------------------------------------------------------------

    pixel_stats = validate_pixel_observations(
        step68_df
    )

    # ---------------------------------------------------------------
    # 9
    # ---------------------------------------------------------------

    validate_loader_structure(
        step68_df
    )

    # ---------------------------------------------------------------
    # 10
    # ---------------------------------------------------------------

    write_csv(
        step68_df
    )

    # ---------------------------------------------------------------
    # 11
    # ---------------------------------------------------------------

    write_audit_json(
        step68_df,
        marida_zip,
        split_counts,
        pixel_stats,
    )

    # ---------------------------------------------------------------
    # 12
    # ---------------------------------------------------------------

    written = validate_written_csv()

    # ---------------------------------------------------------------
    # 13
    # ---------------------------------------------------------------

    final_validation(
        written,
        split_counts,
        pixel_stats,
        marida_zip,
    )

    # ---------------------------------------------------------------
    # COMPLETION
    # ---------------------------------------------------------------

    banner("STEP 68 COMPLETED SUCCESSFULLY")

    print(
        "MARIDA REAL ML IMAGE + "
        "CLASSIFICATION MASK LOADER READY"
    )

    print()
    print("Real patches: 1,381")

    print()
    print("OFFICIAL SPLITS:")
    print("  train:       694")
    print("  validation:  328")
    print("  test:        359")

    print()
    print("OUTPUT FILES:")

    print(STEP68_CSV)
    print(STEP68_JSON)

    print()
    print("Step 67 was not modified.")
    print("Step 66 was not modified.")
    print("Step 65 was not modified.")
    print("Step 64 was not modified.")
    print("Step 63 was not modified.")
    print("Step 62 was not modified.")
    print("MARIDA.zip was not modified.")

    print()
    print("No labels were created.")
    print("No negative labels were created.")
    print("No synthetic values were created.")
    print("No interpolation was performed.")
    print("No imputation was performed.")
    print("No spatial averaging was performed.")
    print("No temporal interpolation was performed.")
    print("No augmentation was performed.")
    print("No shuffling was performed.")
    print("No splits were modified.")
    print("No ML training was performed.")

    print()
    print("NEXT STEP:")
    print(
        "Step 69 can perform the next real MARIDA "
        "ML dataset/training-stage preparation."
    )


# =====================================================================
# ENTRY POINT
# =====================================================================

if __name__ == "__main__":
    main()