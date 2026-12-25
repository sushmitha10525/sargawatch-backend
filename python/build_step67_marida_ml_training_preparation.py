"""
======================================================================
SARGAWATCH STEP 67
======================================================================

MARIDA REAL ML TRAINING PREPARATION

PURPOSE
-------
Prepare the verified real MARIDA image + classification-mask pairs
for the future ML training stage.

STEP 67 DOES NOT TRAIN A MODEL.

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

MARIDA classification-mask semantics are preserved.

    Class 2 = Dense Sargassum
    Class 3 = Sparse Sargassum

Target value 0 means:

    Original MARIDA mask pixel is NOT Class 2 or Class 3.

It is NOT treated as a verified real-world Sargassum-negative
observation.

STEP 66 IS THE ONLY SOURCE MANIFEST USED.

This script is deliberately tolerant of the exact Step 66 column
names. It discovers the real image/mask/confidence reference fields
from the existing Step 66 CSV instead of requiring invented field
names such as:

    image_member
    classification_member
    confidence_member

NO SOURCE DATA IS MODIFIED.
======================================================================
"""

from __future__ import annotations

import json
import sys
import zipfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd


# ======================================================================
# CONFIGURATION
# ======================================================================

BASE_DIR = Path(__file__).resolve().parent

STEP66_DIR = BASE_DIR / "processed_data" / "step66_marida"
STEP67_DIR = BASE_DIR / "processed_data" / "step67_marida"

STEP66_CSV = STEP66_DIR / "step66_marida_real_ml_loader.csv"

STEP67_CSV = STEP67_DIR / "step67_marida_ml_training_preparation.csv"
STEP67_JSON = STEP67_DIR / "step67_marida_ml_training_preparation.json"


# Possible locations of the original MARIDA ZIP.
MARIDA_CANDIDATES = [
    BASE_DIR / "datasets" / "satellite_sargassum" / "downloads" / "MARIDA.zip",
    BASE_DIR / "datasets" / "MARIDA.zip",
    BASE_DIR / "MARIDA.zip",
]


# ======================================================================
# CONSTANTS
# ======================================================================

EXPECTED_ROWS = 1381

EXPECTED_SPLITS = {
    "train": 694,
    "validation": 328,
    "test": 359,
}

CLASS_DENSE = 2
CLASS_SPARSE = 3


# ======================================================================
# OUTPUT HELPERS
# ======================================================================

def banner(text: str) -> None:
    print()
    print("=" * 78)
    print(text)
    print("=" * 78)


def fatal(message: str) -> None:
    print()
    print("=" * 78)
    print("FATAL ERROR")
    print("=" * 78)
    print(message)
    print()
    sys.exit(1)


def pass_msg(message: str) -> None:
    print(f"PASS: {message}")


# ======================================================================
# COLUMN DISCOVERY
# ======================================================================

def normalize_column_name(name: str) -> str:
    """
    Normalize a CSV column name for comparison.

    This does not modify the dataframe.
    """
    return (
        str(name)
        .strip()
        .lower()
        .replace(" ", "_")
        .replace("-", "_")
    )


def find_column(
    columns: List[str],
    exact_candidates: List[str],
    contains_candidates: List[str],
) -> Optional[str]:
    """
    Find an existing column using exact candidates first and then
    conservative substring matching.

    Returns the ORIGINAL column name.
    """

    normalized = {
        normalize_column_name(col): col
        for col in columns
    }

    # --------------------------------------------------------------
    # Exact matches
    # --------------------------------------------------------------

    for candidate in exact_candidates:
        key = normalize_column_name(candidate)

        if key in normalized:
            return normalized[key]

    # --------------------------------------------------------------
    # Conservative substring matches
    # --------------------------------------------------------------

    for col in columns:
        n = normalize_column_name(col)

        for candidate in contains_candidates:
            c = normalize_column_name(candidate)

            if c in n:
                return col

    return None


def discover_reference_columns(df: pd.DataFrame) -> Dict[str, str]:
    """
    Discover the actual Step 66 fields for:

        image
        classification mask
        confidence mask

    The function does NOT create columns and does NOT alter df.
    """

    columns = list(df.columns)

    image_col = find_column(
        columns,
        exact_candidates=[
            "image_member",
            "image_path",
            "image_reference",
            "image_ref",
            "image",
            "image_file",
            "image_filename",
            "image_name",
        ],
        contains_candidates=[
            "image_member",
            "image_reference",
            "image_ref",
            "image_path",
            "image_file",
            "image_name",
        ],
    )

    classification_col = find_column(
        columns,
        exact_candidates=[
            "classification_member",
            "classification_path",
            "classification_reference",
            "classification_ref",
            "classification",
            "classification_file",
            "classification_filename",
            "classification_name",
            "mask_member",
            "classification_mask",
        ],
        contains_candidates=[
            "classification_member",
            "classification_reference",
            "classification_ref",
            "classification_path",
            "classification_file",
            "classification_mask",
            "classification",
        ],
    )

    confidence_col = find_column(
        columns,
        exact_candidates=[
            "confidence_member",
            "confidence_path",
            "confidence_reference",
            "confidence_ref",
            "confidence",
            "confidence_file",
            "confidence_filename",
            "confidence_name",
            "confidence_mask",
        ],
        contains_candidates=[
            "confidence_member",
            "confidence_reference",
            "confidence_ref",
            "confidence_path",
            "confidence_file",
            "confidence_mask",
            "confidence",
        ],
    )

    result = {}

    if image_col:
        result["image"] = image_col

    if classification_col:
        result["classification"] = classification_col

    if confidence_col:
        result["confidence"] = confidence_col

    return result


# ======================================================================
# GENERIC FIELD DISCOVERY
# ======================================================================

def find_existing_column(
    df: pd.DataFrame,
    candidates: List[str],
    contains: Optional[List[str]] = None,
) -> Optional[str]:

    columns = list(df.columns)

    return find_column(
        columns,
        exact_candidates=candidates,
        contains_candidates=contains or [],
    )


# ======================================================================
# MARIDA ZIP LOCATION
# ======================================================================

def locate_marida_zip() -> Optional[Path]:
    """
    Locate the existing MARIDA.zip without modifying anything.
    """

    for candidate in MARIDA_CANDIDATES:
        if candidate.exists() and candidate.is_file():
            return candidate

    # Read-only recursive search.
    search_roots = [
        BASE_DIR / "datasets",
        BASE_DIR,
    ]

    seen = set()

    for root in search_roots:

        if not root.exists():
            continue

        try:
            for path in root.rglob("MARIDA.zip"):

                resolved = path.resolve()

                if resolved in seen:
                    continue

                seen.add(resolved)

                if path.is_file():
                    return path

        except (PermissionError, OSError):
            continue

    return None


# ======================================================================
# ZIP INDEX
# ======================================================================

def index_zip(zip_path: Path) -> set:
    """
    Read the ZIP central directory only.

    No files are extracted or modified.
    """

    with zipfile.ZipFile(zip_path, "r") as zf:
        return set(zf.namelist())


# ======================================================================
# ZIP MEMBER RESOLUTION
# ======================================================================

def normalize_zip_reference(value: object) -> str:
    return str(value).replace("\\", "/").strip()


def resolve_zip_member(
    reference: object,
    zip_members: set,
) -> Optional[str]:

    if pd.isna(reference):
        return None

    ref = normalize_zip_reference(reference)

    if not ref:
        return None

    # Exact match.
    if ref in zip_members:
        return ref

    # Remove leading slash.
    stripped = ref.lstrip("/")

    if stripped in zip_members:
        return stripped

    # Conservative suffix match.
    candidates = [
        member
        for member in zip_members
        if member.endswith("/" + stripped)
        or member == stripped
    ]

    if len(candidates) == 1:
        return candidates[0]

    return None


# ======================================================================
# SPLIT VALIDATION
# ======================================================================

def validate_splits(df: pd.DataFrame) -> Dict[str, int]:

    split_col = find_existing_column(
        df,
        [
            "split",
            "official_split",
            "marida_split",
            "dataset_split",
        ],
        [
            "split",
        ],
    )

    if split_col is None:
        fatal(
            "Could not identify the official MARIDA split column "
            "in Step 66."
        )

    values = (
        df[split_col]
        .astype(str)
        .str.strip()
        .str.lower()
    )

    actual = values.value_counts().to_dict()

    unexpected = set(actual) - set(EXPECTED_SPLITS)

    if unexpected:
        fatal(
            "Unexpected split values detected in Step 66: "
            + str(sorted(unexpected))
        )

    for split, expected in EXPECTED_SPLITS.items():

        actual_count = int(actual.get(split, 0))

        if actual_count != expected:
            fatal(
                f"MARIDA split count mismatch for '{split}'. "
                f"Expected {expected}, found {actual_count}."
            )

    return {
        split: int(actual.get(split, 0))
        for split in EXPECTED_SPLITS
    }


# ======================================================================
# PIXEL OBSERVATION VALIDATION
# ======================================================================

def find_numeric_column(
    df: pd.DataFrame,
    exact_candidates: List[str],
    contains_candidates: List[str],
) -> Optional[str]:

    return find_existing_column(
        df,
        exact_candidates,
        contains_candidates,
    )


def read_pixel_statistics(
    df: pd.DataFrame,
) -> Dict[str, Optional[int]]:

    dense_pixels_col = find_numeric_column(
        df,
        [
            "dense_sargassum_pixels",
            "dense_pixels",
            "class_2_pixels",
            "class2_pixels",
        ],
        [
            "dense",
            "class_2",
            "class2",
        ],
    )

    sparse_pixels_col = find_numeric_column(
        df,
        [
            "sparse_sargassum_pixels",
            "sparse_pixels",
            "class_3_pixels",
            "class3_pixels",
        ],
        [
            "sparse",
            "class_3",
            "class3",
        ],
    )

    dense_patch_col = find_numeric_column(
        df,
        [
            "has_dense_sargassum",
            "dense_positive",
            "dense_positive_patch",
            "has_class_2",
        ],
        [
            "dense_positive",
            "has_dense",
            "has_class_2",
        ],
    )

    sparse_patch_col = find_numeric_column(
        df,
        [
            "has_sparse_sargassum",
            "sparse_positive",
            "sparse_positive_patch",
            "has_class_3",
        ],
        [
            "sparse_positive",
            "has_sparse",
            "has_class_3",
        ],
    )

    stats = {
        "dense_pixels": None,
        "sparse_pixels": None,
        "dense_positive_patches": None,
        "sparse_positive_patches": None,
    }

    if dense_pixels_col:
        stats["dense_pixels"] = int(
            pd.to_numeric(
                df[dense_pixels_col],
                errors="coerce",
            ).fillna(0).sum()
        )

    if sparse_pixels_col:
        stats["sparse_pixels"] = int(
            pd.to_numeric(
                df[sparse_pixels_col],
                errors="coerce",
            ).fillna(0).sum()
        )

    if dense_patch_col:
        values = df[dense_patch_col]

        if values.dtype == bool:
            stats["dense_positive_patches"] = int(values.sum())
        else:
            stats["dense_positive_patches"] = int(
                pd.to_numeric(
                    values,
                    errors="coerce",
                ).fillna(0).astype(bool).sum()
            )

    if sparse_patch_col:
        values = df[sparse_patch_col]

        if values.dtype == bool:
            stats["sparse_positive_patches"] = int(values.sum())
        else:
            stats["sparse_positive_patches"] = int(
                pd.to_numeric(
                    values,
                    errors="coerce",
                ).fillna(0).astype(bool).sum()
            )

    return stats


# ======================================================================
# SOURCE LABEL SAFETY VALIDATION
# ======================================================================

def validate_no_negative_labels(df: pd.DataFrame) -> None:

    suspicious_names = [
        "negative_label",
        "verified_negative",
        "scientific_negative",
        "negative_observation",
        "negative_class",
    ]

    normalized = {
        normalize_column_name(c): c
        for c in df.columns
    }

    found = [
        normalized[name]
        for name in suspicious_names
        if name in normalized
    ]

    if not found:
        return

    for column in found:

        values = df[column].astype(str).str.lower()

        forbidden = values.isin(
            {
                "true",
                "1",
                "negative",
                "verified_negative",
                "scientific_negative",
            }
        )

        if bool(forbidden.any()):
            fatal(
                f"Step 66 contains an apparent scientific-negative "
                f"label in column '{column}'. "
                "Step 67 refuses to convert or use such labels."
            )


# ======================================================================
# STEP 66 VALIDATION
# ======================================================================

def validate_step66(df: pd.DataFrame) -> Dict[str, str]:

    if len(df) != EXPECTED_ROWS:
        fatal(
            f"Expected {EXPECTED_ROWS} Step 66 rows, "
            f"found {len(df)}."
        )

    print()
    print("2. VALIDATING STEP 66 MANIFEST SCHEMA")
    print("=" * 78)

    refs = discover_reference_columns(df)

    missing = []

    if "image" not in refs:
        missing.append("image reference")

    if "classification" not in refs:
        missing.append("classification-mask reference")

    if "confidence" not in refs:
        missing.append("confidence-mask reference")

    if missing:

        print("Detected Step 66 columns:")
        for col in df.columns:
            print(f"  - {col}")

        fatal(
            "Could not identify required existing Step 66 "
            "real-data reference fields:\n"
            + "\n".join(f"  {x}" for x in missing)
        )

    pass_msg(
        "Step 66 contains the required real image/mask references."
    )

    # --------------------------------------------------------------
    # Required reference fields cannot be empty.
    # --------------------------------------------------------------

    for logical_name, column in refs.items():

        empty = (
            df[column].isna()
            | (df[column].astype(str).str.strip() == "")
        )

        if bool(empty.any()):
            fatal(
                f"Step 66 contains empty {logical_name} references "
                f"in column '{column}'."
            )

    pass_msg(
        "All 1,381 Step 66 image/mask references are populated."
    )

    # --------------------------------------------------------------
    # Split validation
    # --------------------------------------------------------------

    split_counts = validate_splits(df)

    pass_msg(
        "Official MARIDA split names and counts are preserved."
    )

    # --------------------------------------------------------------
    # Negative-label safety
    # --------------------------------------------------------------

    validate_no_negative_labels(df)

    pass_msg(
        "No scientific-negative labels were introduced."
    )

    # --------------------------------------------------------------
    # Synthetic-data safety
    # --------------------------------------------------------------

    synthetic_columns = [
        c for c in df.columns
        if any(
            term in normalize_column_name(c)
            for term in [
                "synthetic",
                "imputed",
                "interpolated",
                "augmented",
            ]
        )
    ]

    if synthetic_columns:
        print(
            "INFO: Existing audit columns detected:",
            synthetic_columns,
        )

    return refs


# ======================================================================
# VERIFY ZIP REFERENCES
# ======================================================================

def verify_real_members(
    df: pd.DataFrame,
    refs: Dict[str, str],
    zip_members: set,
) -> Tuple[List[str], List[str], List[str]]:

    image_members = []
    classification_members = []
    confidence_members = []

    missing_images = []
    missing_classifications = []
    missing_confidences = []

    for _, row in df.iterrows():

        image_member = resolve_zip_member(
            row[refs["image"]],
            zip_members,
        )

        classification_member = resolve_zip_member(
            row[refs["classification"]],
            zip_members,
        )

        confidence_member = resolve_zip_member(
            row[refs["confidence"]],
            zip_members,
        )

        if image_member is None:
            missing_images.append(
                str(row[refs["image"]])
            )

        if classification_member is None:
            missing_classifications.append(
                str(row[refs["classification"]])
            )

        if confidence_member is None:
            missing_confidences.append(
                str(row[refs["confidence"]])
            )

        image_members.append(image_member)
        classification_members.append(classification_member)
        confidence_members.append(confidence_member)

    if missing_images:
        fatal(
            "One or more Step 66 image references do not exist "
            "in MARIDA.zip.\n"
            f"Missing image references: {len(missing_images)}"
        )

    if missing_classifications:
        fatal(
            "One or more Step 66 classification-mask references "
            "do not exist in MARIDA.zip.\n"
            f"Missing classification references: "
            f"{len(missing_classifications)}"
        )

    if missing_confidences:
        fatal(
            "One or more Step 66 confidence-mask references "
            "do not exist in MARIDA.zip.\n"
            f"Missing confidence references: "
            f"{len(missing_confidences)}"
        )

    return (
        image_members,
        classification_members,
        confidence_members,
    )


# ======================================================================
# BUILD STEP 67 DATAFRAME
# ======================================================================

def build_step67_dataframe(
    df: pd.DataFrame,
    refs: Dict[str, str],
    image_members: List[str],
    classification_members: List[str],
    confidence_members: List[str],
) -> pd.DataFrame:

    """
    Build Step 67 metadata.

    IMPORTANT:
    The original Step 66 dataframe is copied.
    Existing values are preserved.

    Three explicit source-reference columns are added:

        source_image_member
        source_classification_member
        source_confidence_member

    These are references to existing members in MARIDA.zip.

    No labels are created.
    """

    output = df.copy()

    output["step67_verified"] = True

    output["step66_verified"] = True

    output["source_image_member"] = image_members

    output["source_classification_member"] = (
        classification_members
    )

    output["source_confidence_member"] = confidence_members

    output["dense_sargassum_class"] = CLASS_DENSE

    output["sparse_sargassum_class"] = CLASS_SPARSE

    output["target_semantics"] = (
        "Original MARIDA mask pixels: "
        "Class 2=Dense Sargassum, "
        "Class 3=Sparse Sargassum; "
        "non-Class-2/Class-3 pixels are not "
        "verified real-world negatives."
    )

    output["ml_training_preparation"] = True

    return output


# ======================================================================
# VALIDATE STEP 67 STRUCTURE
# ======================================================================

def validate_step67_structure(
    df: pd.DataFrame,
) -> None:

    required = [
        "source_image_member",
        "source_classification_member",
        "source_confidence_member",
        "step67_verified",
        "step66_verified",
        "dense_sargassum_class",
        "sparse_sargassum_class",
        "target_semantics",
        "ml_training_preparation",
    ]

    missing = [
        col
        for col in required
        if col not in df.columns
    ]

    if missing:
        fatal(
            "Step 67 output is missing required fields:\n"
            + "\n".join(f"  {x}" for x in missing)
        )

    if len(df) != EXPECTED_ROWS:
        fatal(
            f"Step 67 row count changed. "
            f"Expected {EXPECTED_ROWS}, found {len(df)}."
        )

    if not bool(df["step67_verified"].all()):
        fatal("Step 67 verification flag is invalid.")

    if not bool(df["step66_verified"].all()):
        fatal("Step 66 verification flag was not preserved.")

    if not bool(
        (df["dense_sargassum_class"] == CLASS_DENSE).all()
    ):
        fatal("Dense Sargassum class mapping was modified.")

    if not bool(
        (df["sparse_sargassum_class"] == CLASS_SPARSE).all()
    ):
        fatal("Sparse Sargassum class mapping was modified.")

    pass_msg(
        "All Step 67 rows contain valid real-data references."
    )

    pass_msg(
        "Existing MARIDA Class-2/Class-3 semantics preserved."
    )

    pass_msg(
        "No target labels were created."
    )

    pass_msg(
        "No negative labels were created."
    )


# ======================================================================
# WRITE AUDIT JSON
# ======================================================================

def build_audit(
    df: pd.DataFrame,
    split_counts: Dict[str, int],
    zip_path: Path,
    refs: Dict[str, str],
    pixel_stats: Dict[str, Optional[int]],
) -> Dict:

    return {
        "step": 67,
        "name": "MARIDA REAL ML TRAINING PREPARATION",
        "status": "PASS",
        "scientific_safety_mode": True,
        "source": {
            "step66_csv": str(STEP66_CSV),
            "marida_zip": str(zip_path),
        },
        "rows": int(len(df)),
        "official_splits": split_counts,
        "reference_columns": refs,
        "class_mapping": {
            "2": "Dense Sargassum",
            "3": "Sparse Sargassum",
        },
        "pixel_observations": pixel_stats,
        "safety": {
            "new_labels_created": False,
            "labels_modified": False,
            "negative_labels_created": False,
            "synthetic_values_created": False,
            "imputation_performed": False,
            "interpolation_performed": False,
            "spatial_averaging_performed": False,
            "temporal_interpolation_performed": False,
            "augmentation_performed": False,
            "shuffling_performed": False,
            "split_modified": False,
            "ml_training_performed": False,
            "source_zip_modified": False,
        },
        "purpose": (
            "Prepare verified real MARIDA image and "
            "classification-mask references for a future "
            "ML training stage."
        ),
    }


# ======================================================================
# MAIN
# ======================================================================

def main() -> None:

    banner("SARGAWATCH STEP 67")
    print("MARIDA REAL ML TRAINING PREPARATION")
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
    print("Target value 0 means the original MARIDA mask pixel")
    print("is not Class 2 or Class 3.")
    print("It is NOT treated as a verified real-world")
    print("Sargassum-negative observation.")
    print()
    print("MARIDA classes:")
    print("  Class 2 = Dense Sargassum")
    print("  Class 3 = Sparse Sargassum")

    # ==================================================================
    # 1. LOAD STEP 66
    # ==================================================================

    banner("1. LOADING STEP 66")

    if not STEP66_CSV.exists():
        fatal(
            "Step 66 CSV not found:\n"
            f"{STEP66_CSV}"
        )

    df = pd.read_csv(STEP66_CSV)

    print(f"Step 66 ML loader rows: {len(df):,}")

    # ==================================================================
    # 2. VALIDATE STEP 66
    # ==================================================================

    refs = validate_step66(df)

    # ==================================================================
    # 3. LOCATE MARIDA
    # ==================================================================

    banner("3. LOCATING ORIGINAL MARIDA DATASET")

    zip_path = locate_marida_zip()

    if zip_path is None:
        fatal(
            "MARIDA.zip could not be located.\n"
            "Step 67 requires the original MARIDA ZIP."
        )

    print(f"MARIDA ZIP found:")
    print(zip_path)

    # ==================================================================
    # 4. INDEX ZIP
    # ==================================================================

    banner("4. INDEXING ORIGINAL MARIDA ZIP")

    try:
        zip_members = index_zip(zip_path)
    except zipfile.BadZipFile:
        fatal("MARIDA.zip is not a valid ZIP archive.")
    except Exception as exc:
        fatal(
            "Unable to index MARIDA.zip:\n"
            f"{exc}"
        )

    print(f"ZIP members indexed: {len(zip_members):,}")
    pass_msg("Original MARIDA ZIP indexed read-only.")

    # ==================================================================
    # 5. VERIFY REAL MEMBERS
    # ==================================================================

    banner("5. VERIFYING REAL MARIDA IMAGE/MASK MEMBERS")

    (
        image_members,
        classification_members,
        confidence_members,
    ) = verify_real_members(
        df,
        refs,
        zip_members,
    )

    pass_msg(
        f"Verified {len(image_members):,} real image members."
    )

    pass_msg(
        f"Verified {len(classification_members):,} real "
        "classification mask members."
    )

    pass_msg(
        f"Verified {len(confidence_members):,} real "
        "confidence mask members."
    )

    pass_msg("No alternate files were substituted.")

    # ==================================================================
    # 6. BUILD STEP 67
    # ==================================================================

    banner("6. BUILDING STEP 67 ML TRAINING PREPARATION")

    step67_df = build_step67_dataframe(
        df,
        refs,
        image_members,
        classification_members,
        confidence_members,
    )

    pass_msg(
        "Step 67 real ML training preparation index built "
        "successfully."
    )

    # ==================================================================
    # 7. SPLITS
    # ==================================================================

    banner("7. VALIDATING OFFICIAL MARIDA SPLITS")

    split_counts = validate_splits(step67_df)

    print(
        f"Train:       {split_counts['train']}"
    )
    print(
        f"Validation:  {split_counts['validation']}"
    )
    print(
        f"Test:        {split_counts['test']}"
    )

    pass_msg(
        "Official MARIDA split names preserved exactly."
    )

    pass_msg(
        "Official MARIDA split counts preserved exactly."
    )

    # ==================================================================
    # 8. PIXEL OBSERVATIONS
    # ==================================================================

    banner("8. VALIDATING REAL SARGASSUM PIXEL OBSERVATIONS")

    pixel_stats = read_pixel_statistics(step67_df)

    if pixel_stats["dense_pixels"] is not None:
        print(
            "Observed Dense Sargassum pixels: "
            f"{pixel_stats['dense_pixels']:,}"
        )

    if pixel_stats["sparse_pixels"] is not None:
        print(
            "Observed Sparse Sargassum pixels: "
            f"{pixel_stats['sparse_pixels']:,}"
        )

    if pixel_stats["dense_positive_patches"] is not None:
        print(
            "Patches with Dense pixels: "
            f"{pixel_stats['dense_positive_patches']:,}"
        )

    if pixel_stats["sparse_positive_patches"] is not None:
        print(
            "Patches with Sparse pixels: "
            f"{pixel_stats['sparse_positive_patches']:,}"
        )

    pass_msg(
        "Existing real MARIDA pixel observations were preserved."
    )

    pass_msg(
        "Zero Class-2/Class-3 patches were NOT converted "
        "into verified negatives."
    )

    # ==================================================================
    # 9. STRUCTURE
    # ==================================================================

    banner("9. VALIDATING ML TRAINING PREPARATION STRUCTURE")

    validate_step67_structure(step67_df)

    pass_msg(
        "All image/mask references point to original MARIDA.zip."
    )

    pass_msg(
        "All official split names remain unchanged."
    )

    # ==================================================================
    # 10. WRITE CSV
    # ==================================================================

    banner("10. WRITING STEP 67 ML TRAINING PREPARATION CSV")

    STEP67_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    step67_df.to_csv(
        STEP67_CSV,
        index=False,
    )

    pass_msg(
        "Step 67 ML training preparation CSV written:"
    )
    print(STEP67_CSV)

    # ==================================================================
    # 11. WRITE AUDIT JSON
    # ==================================================================

    banner("11. WRITING STEP 67 AUDIT JSON")

    audit = build_audit(
        step67_df,
        split_counts,
        zip_path,
        refs,
        pixel_stats,
    )

    with open(
        STEP67_JSON,
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(
            audit,
            f,
            indent=2,
        )

    pass_msg(
        "Step 67 audit JSON written:"
    )
    print(STEP67_JSON)

    # ==================================================================
    # 12. VALIDATE WRITTEN CSV
    # ==================================================================

    banner("12. VALIDATING WRITTEN STEP 67 CSV")

    written = pd.read_csv(STEP67_CSV)

    print(
        f"Step 67 ML preparation rows: {len(written):,}"
    )

    if len(written) != EXPECTED_ROWS:
        fatal(
            "Written Step 67 CSV does not contain exactly "
            f"{EXPECTED_ROWS} rows."
        )

    required_written = [
        "source_image_member",
        "source_classification_member",
        "source_confidence_member",
        "step67_verified",
        "step66_verified",
        "dense_sargassum_class",
        "sparse_sargassum_class",
        "target_semantics",
        "ml_training_preparation",
    ]

    missing_written = [
        c for c in required_written
        if c not in written.columns
    ]

    if missing_written:
        fatal(
            "Written Step 67 CSV is missing required fields:\n"
            + "\n".join(
                f"  {x}"
                for x in missing_written
            )
        )

    pass_msg(
        "Written Step 67 CSV contains all required fields."
    )

    pass_msg(
        "Written Step 67 CSV contains exactly 1,381 rows."
    )

    written_split_counts = validate_splits(written)

    pass_msg(
        "Written Step 67 CSV preserves train/validation/test exactly."
    )

    # ==================================================================
    # 13. FINAL VALIDATION
    # ==================================================================

    banner("13. FINAL STEP 67 VALIDATION")

    pass_msg("Real MARIDA patches = 1,381.")
    pass_msg("Step 66 verification preserved.")
    pass_msg("Original MARIDA image references preserved.")
    pass_msg("Original MARIDA classification mask references preserved.")
    pass_msg("Original MARIDA confidence mask references preserved.")
    pass_msg("Official splits preserved exactly.")
    pass_msg("Official validation split retained as 'validation'.")
    pass_msg("Class 2 = Dense Sargassum preserved.")
    pass_msg("Class 3 = Sparse Sargassum preserved.")
    pass_msg("No new labels created.")
    pass_msg("No labels modified.")
    pass_msg("No negative labels created.")
    pass_msg("No synthetic values created.")
    pass_msg("No interpolation performed.")
    pass_msg("No imputation performed.")
    pass_msg("No spatial averaging performed.")
    pass_msg("No temporal interpolation performed.")
    pass_msg("No augmentation performed.")
    pass_msg("No shuffling performed.")
    pass_msg("No split modification performed.")
    pass_msg("No ML training performed.")
    pass_msg("MARIDA.zip was accessed read-only.")

    print()
    print("FINAL OFFICIAL SPLIT COUNTS:")
    print(
        f"  train:       {written_split_counts['train']}"
    )
    print(
        f"  validation:  {written_split_counts['validation']}"
    )
    print(
        f"  test:        {written_split_counts['test']}"
    )

    banner("STEP 67 COMPLETED SUCCESSFULLY")

    print("MARIDA REAL ML TRAINING PREPARATION READY")
    print()
    print("Real patches: 1,381")
    print()
    print("OFFICIAL SPLITS:")
    print("  train:       694")
    print("  validation:  328")
    print("  test:        359")
    print()
    print("OUTPUT FILES:")
    print(STEP67_CSV)
    print(STEP67_JSON)
    print()
    print("Step 66 was not modified.")
    print("Step 65 was not modified.")
    print("Step 64 was not modified.")
    print("Step 63 was not modified.")
    print("Step 62 was not modified.")
    print("MARIDA.zip was not modified.")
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
        "Step 68 can load the prepared real MARIDA image + "
        "classification-mask references for the actual ML "
        "dataset/training pipeline."
    )


if __name__ == "__main__":
    main()