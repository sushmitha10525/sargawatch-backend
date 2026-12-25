"""
======================================================================
SARGAWATCH STEP 83
MARIDA MASK MAPPING + DECODER FIX VALIDATION
======================================================================

PURPOSE
-------
Fix and validate the MARIDA mask/member mapping and TIFF decoder.

This step is DIAGNOSTIC ONLY.

It does NOT:
    - train
    - fine-tune
    - modify model weights
    - use official TEST patches
    - modify MARIDA.zip
    - create labels
    - create synthetic values
    - impute
    - interpolate
    - spatially average

IMPORTANT
---------
Step 82 failed because every mask decoder call received an INTEGER
instead of a filesystem/archive member path:

    TypeError:
    expected str, bytes or os.PathLike object, not int

Step 83 therefore:
    1. Reads the existing Step 70 manifest.
    2. Detects the actual split column dynamically.
    3. Uses only TRAIN + VALIDATION.
    4. Maps image references to official *_cl.tif masks.
    5. Decodes mask members directly from MARIDA.zip.
    6. Validates real class IDs.
    7. Counts real Class 2 and Class 3 pixels.
    8. Reports mapping/decoder failures.

ONLY ONE OUTPUT FILE IS CREATED:
    processed_data/step83_marida/
        step83_marida_mask_mapping_decoder_fix.json
======================================================================
"""

from __future__ import annotations

import csv
import json
import hashlib
import re
import sys
import zipfile
from collections import Counter
from pathlib import Path
from typing import Any, Optional

import numpy as np

try:
    import tifffile
except ImportError:
    print("ERROR: tifffile is required.")
    print("Install with:")
    print("    pip install tifffile")
    sys.exit(1)


# ======================================================================
# PATHS
# ======================================================================

BASE_DIR = Path(__file__).resolve().parent

MANIFEST = (
    BASE_DIR
    / "processed_data"
    / "step70_marida"
    / "step70_marida_real_ml_tensor_batch_loader.csv"
)

MARIDA_ZIP = (
    BASE_DIR
    / "datasets"
    / "satellite_sargassum"
    / "downloads"
    / "MARIDA.zip"
)

OUTPUT_DIR = (
    BASE_DIR
    / "processed_data"
    / "step83_marida"
)

OUTPUT_JSON = (
    OUTPUT_DIR
    / "step83_marida_mask_mapping_decoder_fix.json"
)


# ======================================================================
# CONSTANTS
# ======================================================================

EXPECTED_CLASSES = set(range(16))

SARGASSUM_CLASSES = {
    2: "Dense Sargassum",
    3: "Sparse Sargassum",
}

SPLIT_ALIASES = [
    "_normalized_split",
    "normalized_split",
    "split",
    "Split",
    "SPLIT",
    "subset",
    "Subset",
    "partition",
    "Partition",
    "dataset_split",
]

IMAGE_ALIASES = [
    "image_member",
    "image",
    "image_path",
    "image_file",
    "image_filename",
    "image_member_path",
    "filename",
    "file",
]

MASK_ALIASES = [
    "classification_member",
    "mask_member",
    "classification",
    "classification_file",
    "classification_filename",
    "mask",
    "mask_file",
    "mask_path",
    "label_member",
    "label_file",
]


# ======================================================================
# HELPERS
# ======================================================================

def print_header(title: str) -> None:
    print()
    print("=" * 70)
    print(title)
    print("=" * 70)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()

    with path.open("rb") as f:
        while True:
            chunk = f.read(1024 * 1024)

            if not chunk:
                break

            h.update(chunk)

    return h.hexdigest()


def normalize_name(value: Any) -> str:
    if value is None:
        return ""

    text = str(value).strip()

    text = text.replace("\\", "/")

    return text


def normalize_split(value: Any) -> str:
    text = normalize_name(value).lower()

    if text in {"train", "training"}:
        return "train"

    if text in {"val", "valid", "validation", "validate"}:
        return "validation"

    if text in {"test", "testing"}:
        return "test"

    return text


def find_column(fieldnames: list[str], aliases: list[str]) -> Optional[str]:
    lookup = {
        str(name).strip().lower(): name
        for name in fieldnames
    }

    for alias in aliases:
        key = alias.strip().lower()

        if key in lookup:
            return lookup[key]

    return None


def basename_without_extension(path_text: str) -> str:
    name = Path(path_text).name

    lower = name.lower()

    for suffix in [
        ".tif",
        ".tiff",
        ".npy",
        ".npz",
        ".png",
        ".jpg",
        ".jpeg",
    ]:
        if lower.endswith(suffix):
            return name[: -len(suffix)]

    return Path(name).stem


def canonical_stem(path_text: str) -> str:
    stem = basename_without_extension(path_text)

    stem = stem.strip()

    lower = stem.lower()

    # Remove common classification suffixes.
    for suffix in [
        "_cl",
        "_classification",
        "_mask",
        "_label",
        "_labels",
    ]:
        if lower.endswith(suffix):
            stem = stem[: -len(suffix)]
            break

    return stem.lower()


def make_candidate_mask_names(image_member: str) -> list[str]:
    """
    Generate possible OFFICIAL MARIDA classification member names.

    This does not create any file.
    """

    image_norm = normalize_name(image_member)

    candidates: list[str] = []

    base = Path(image_norm).name

    stem = Path(base).stem

    variants = [
        f"{stem}_cl.tif",
        f"{stem}_cl.tiff",
        f"{stem}_classification.tif",
        f"{stem}_classification.tiff",
        f"{stem}_mask.tif",
        f"{stem}_mask.tiff",
    ]

    for value in variants:
        candidates.append(value)

    # Preserve possible directory structure.
    parent = Path(image_norm).parent.as_posix()

    if parent not in {"", "."}:
        for value in variants:
            candidates.append(f"{parent}/{value}")

    return list(dict.fromkeys(candidates))


def choose_mask_member(
    image_member: str,
    explicit_mask_member: str,
    archive_members: set[str],
    stem_index: dict[str, list[str]],
) -> tuple[Optional[str], str]:
    """
    Resolve a real archive member.

    Priority:
        1. Explicit manifest mask member if valid.
        2. Exact candidate *_cl.tif member.
        3. Unique canonical-stem match.
    """

    explicit = normalize_name(explicit_mask_member)

    if explicit:
        if explicit in archive_members:
            return explicit, "manifest_exact"

        # Case-insensitive exact lookup.
        lower_map = {
            member.lower(): member
            for member in archive_members
        }

        found = lower_map.get(explicit.lower())

        if found is not None:
            return found, "manifest_case_insensitive"

    image_norm = normalize_name(image_member)

    # Exact candidate matching.
    for candidate in make_candidate_mask_names(image_norm):
        if candidate in archive_members:
            return candidate, "candidate_exact"

    lower_map = {
        member.lower(): member
        for member in archive_members
    }

    for candidate in make_candidate_mask_names(image_norm):
        found = lower_map.get(candidate.lower())

        if found is not None:
            return found, "candidate_case_insensitive"

    # Canonical stem matching.
    stem = canonical_stem(image_norm)

    possible = stem_index.get(stem, [])

    if len(possible) == 1:
        return possible[0], "unique_canonical_stem"

    if len(possible) > 1:
        return None, "ambiguous_canonical_stem"

    return None, "not_found"


def decode_tiff_bytes(data: bytes) -> np.ndarray:
    """
    Decode TIFF bytes directly.

    IMPORTANT:
    The decoder receives BYTES, not an integer archive member ID.
    """

    array = tifffile.imread(data)

    array = np.asarray(array)

    if array.ndim == 0:
        raise ValueError("Decoded TIFF is scalar.")

    if array.ndim > 2:
        # MARIDA classification masks should be 2-D.
        # Do not silently select a channel.
        raise ValueError(
            f"Expected 2-D classification mask, got shape {array.shape}"
        )

    return array


def validate_mask_array(mask: np.ndarray) -> tuple[bool, str, Counter]:
    if not isinstance(mask, np.ndarray):
        return False, "not_numpy_array", Counter()

    if mask.ndim != 2:
        return False, f"invalid_ndim_{mask.ndim}", Counter()

    if mask.size == 0:
        return False, "empty_mask", Counter()

    if not np.issubdtype(mask.dtype, np.integer):
        # Allow float masks only if every value is an exact integer.
        if np.issubdtype(mask.dtype, np.floating):
            finite = np.isfinite(mask)

            if not finite.all():
                return False, "non_finite_mask", Counter()

            if not np.all(mask == np.floor(mask)):
                return False, "non_integer_mask_values", Counter()

            mask = mask.astype(np.int64)
        else:
            return False, f"unsupported_dtype_{mask.dtype}", Counter()

    values = Counter(
        int(v)
        for v in np.unique(mask)
    )

    unexpected = sorted(
        value
        for value in values
        if value not in EXPECTED_CLASSES
    )

    if unexpected:
        return (
            False,
            f"unexpected_class_ids_{unexpected}",
            values,
        )

    return True, "valid", values


# ======================================================================
# MANIFEST LOADING
# ======================================================================

def load_manifest() -> tuple[list[dict[str, str]], list[str]]:
    if not MANIFEST.exists():
        raise FileNotFoundError(
            f"Step 70 manifest not found:\n{MANIFEST}"
        )

    with MANIFEST.open(
        "r",
        encoding="utf-8-sig",
        newline="",
    ) as f:
        reader = csv.DictReader(f)

        fieldnames = reader.fieldnames or []

        rows = [
            {
                str(k): "" if v is None else str(v)
                for k, v in row.items()
            }
            for row in reader
        ]

    return rows, fieldnames


# ======================================================================
# MAIN
# ======================================================================

def main() -> None:

    print_header("SARGAWATCH STEP 83")
    print("MARIDA MASK MAPPING + DECODER FIX VALIDATION")

    print_header("SCIENTIFIC SAFETY MODE")

    print("  READ-ONLY")
    print("  NO TRAINING")
    print("  NO FINE-TUNING")
    print("  NO MODEL CHANGES")
    print("  NO TEST DATA")
    print("  NO LABEL CREATION")
    print("  NO SYNTHETIC VALUES")
    print("  NO IMPUTATION")
    print("  NO INTERPOLATION")
    print("  NO SPATIAL AVERAGING")
    print("  NO MARIDA MODIFICATION")
    print()
    print("  ONLY TRAIN + VALIDATION MASKS WILL BE INSPECTED.")

    # ------------------------------------------------------------------
    # INPUT CHECK
    # ------------------------------------------------------------------

    print_header("1. CHECKING INPUTS")

    if not MANIFEST.exists():
        print("ERROR: Step 70 manifest not found:")
        print(MANIFEST)
        sys.exit(1)

    print(f"PASS: {MANIFEST}")

    if not MARIDA_ZIP.exists():
        print("ERROR: MARIDA.zip not found:")
        print(MARIDA_ZIP)
        sys.exit(1)

    print(f"PASS: {MARIDA_ZIP}")

    # ------------------------------------------------------------------
    # LOAD MANIFEST
    # ------------------------------------------------------------------

    print_header("2. LOADING STEP 70 MANIFEST")

    rows, fieldnames = load_manifest()

    print(f"Manifest rows: {len(rows)}")

    print()
    print("Manifest columns:")

    for column in fieldnames:
        print(f"  {column}")

    split_column = find_column(
        fieldnames,
        SPLIT_ALIASES,
    )

    image_column = find_column(
        fieldnames,
        IMAGE_ALIASES,
    )

    mask_column = find_column(
        fieldnames,
        MASK_ALIASES,
    )

    if split_column is None:
        print()
        print("ERROR:")
        print("Could not identify the Step 70 split column.")
        print("Expected one of:")
        for name in SPLIT_ALIASES:
            print(f"  {name}")
        sys.exit(1)

    if image_column is None:
        print()
        print("ERROR:")
        print("Could not identify the image-member column.")
        sys.exit(1)

    print()
    print(f"Detected split column : {split_column}")
    print(f"Detected image column : {image_column}")

    if mask_column:
        print(f"Detected mask column  : {mask_column}")
    else:
        print("Detected mask column  : NONE")
        print("Mask names will be resolved from archive members.")

    # ------------------------------------------------------------------
    # NORMALIZE SPLIT IN MEMORY
    # ------------------------------------------------------------------

    normalized_rows: list[dict[str, str]] = []

    split_counter = Counter()

    for row in rows:
        split = normalize_split(row.get(split_column, ""))

        row_copy = dict(row)

        # In-memory only.
        row_copy["_step83_normalized_split"] = split

        normalized_rows.append(row_copy)

        split_counter[split] += 1

    print()
    print("Split distribution:")

    for split, count in sorted(split_counter.items()):
        print(f"  {split}: {count}")

    train_rows = [
        row
        for row in normalized_rows
        if row["_step83_normalized_split"] == "train"
    ]

    validation_rows = [
        row
        for row in normalized_rows
        if row["_step83_normalized_split"] == "validation"
    ]

    test_rows = [
        row
        for row in normalized_rows
        if row["_step83_normalized_split"] == "test"
    ]

    print()
    print(f"TRAIN patches       : {len(train_rows)}")
    print(f"VALIDATION patches  : {len(validation_rows)}")
    print(f"TEST patches        : {len(test_rows)}")

    print()
    print("SAFETY:")
    print("  TEST patches will NOT be decoded.")

    # ------------------------------------------------------------------
    # OPEN ARCHIVE
    # ------------------------------------------------------------------

    print_header("3. INSPECTING MARIDA ARCHIVE")

    with zipfile.ZipFile(MARIDA_ZIP, "r") as zf:

        archive_members_list = zf.namelist()

        archive_members = set(
            archive_members_list
        )

        print(
            f"Archive members: "
            f"{len(archive_members_list)}"
        )

        classification_members = [
            member
            for member in archive_members_list
            if Path(member).suffix.lower() in {".tif", ".tiff"}
            and re.search(
                r"(?:^|/)[^/]+_cl\.(?:tif|tiff)$",
                member,
                flags=re.IGNORECASE,
            )
        ]

        print(
            "Official _cl.tif mask members: "
            f"{len(classification_members)}"
        )

        # Build canonical stem index.
        stem_index: dict[str, list[str]] = {}

        for member in classification_members:
            stem = canonical_stem(member)

            stem_index.setdefault(
                stem,
                [],
            ).append(member)

        # --------------------------------------------------------------
        # DECODER VALIDATION
        # --------------------------------------------------------------

        print_header("4. DECODING TRAIN + VALIDATION MASKS")

        results: list[dict[str, Any]] = []

        overall_class_counts = Counter()
        train_class_counts = Counter()
        validation_class_counts = Counter()

        errors = Counter()

        valid_train = 0
        valid_validation = 0

        invalid_train = 0
        invalid_validation = 0

        missing_train = 0
        missing_validation = 0

        mapping_train = Counter()
        mapping_validation = Counter()

        selected_rows = train_rows + validation_rows

        total_selected = len(selected_rows)

        for index, row in enumerate(
            selected_rows,
            start=1,
        ):

            if index == 1 or index % 50 == 0:
                print(
                    f"Progress: "
                    f"{index}/{total_selected}"
                )

            split = row["_step83_normalized_split"]

            image_member = normalize_name(
                row.get(image_column, "")
            )

            explicit_mask_member = ""

            if mask_column is not None:
                explicit_mask_member = normalize_name(
                    row.get(mask_column, "")
                )

            record: dict[str, Any] = {
                "split": split,
                "image_member": image_member,
                "manifest_mask_member": explicit_mask_member,
                "resolved_mask_member": None,
                "mapping_method": None,
                "status": None,
                "error": None,
                "shape": None,
                "dtype": None,
                "class_counts": {},
                "dense_sargassum_pixels": 0,
                "sparse_sargassum_pixels": 0,
                "combined_sargassum_pixels": 0,
            }

            # ----------------------------------------------------------
            # Resolve real archive member
            # ----------------------------------------------------------

            resolved_member, mapping_method = choose_mask_member(
                image_member=image_member,
                explicit_mask_member=explicit_mask_member,
                archive_members=archive_members,
                stem_index=stem_index,
            )

            record["resolved_mask_member"] = resolved_member
            record["mapping_method"] = mapping_method

            if split == "train":
                mapping_train[mapping_method] += 1
            else:
                mapping_validation[mapping_method] += 1

            if resolved_member is None:
                record["status"] = "MAPPING_FAILED"
                record["error"] = mapping_method

                errors[f"mapping:{mapping_method}"] += 1

                if split == "train":
                    invalid_train += 1
                else:
                    invalid_validation += 1

                results.append(record)
                continue

            # ----------------------------------------------------------
            # Decode actual TIFF BYTES
            # ----------------------------------------------------------

            try:
                with zf.open(resolved_member, "r") as member_file:
                    mask_bytes = member_file.read()

                # Critical fix:
                # tifffile receives bytes, never an integer.
                mask = decode_tiff_bytes(mask_bytes)

            except Exception as exc:
                error_text = (
                    f"{type(exc).__name__}: {exc}"
                )

                record["status"] = "DECODER_FAILED"
                record["error"] = error_text

                errors[
                    f"decoder:{type(exc).__name__}"
                ] += 1

                if split == "train":
                    invalid_train += 1
                else:
                    invalid_validation += 1

                results.append(record)
                continue

            # ----------------------------------------------------------
            # Validate decoded mask
            # ----------------------------------------------------------

            valid, reason, class_counts = (
                validate_mask_array(mask)
            )

            record["shape"] = list(mask.shape)
            record["dtype"] = str(mask.dtype)
            record["class_counts"] = {
                str(k): int(v)
                for k, v in sorted(class_counts.items())
            }

            dense_pixels = int(
                class_counts.get(2, 0)
            )

            sparse_pixels = int(
                class_counts.get(3, 0)
            )

            combined_pixels = (
                dense_pixels + sparse_pixels
            )

            record[
                "dense_sargassum_pixels"
            ] = dense_pixels

            record[
                "sparse_sargassum_pixels"
            ] = sparse_pixels

            record[
                "combined_sargassum_pixels"
            ] = combined_pixels

            if not valid:
                record["status"] = "INVALID_MASK"
                record["error"] = reason

                errors[f"validation:{reason}"] += 1

                if split == "train":
                    invalid_train += 1
                else:
                    invalid_validation += 1

                results.append(record)
                continue

            # ----------------------------------------------------------
            # VALID
            # ----------------------------------------------------------

            record["status"] = "VALID"

            if split == "train":
                valid_train += 1

                for class_id, count in class_counts.items():
                    train_class_counts[class_id] += int(count)

            else:
                valid_validation += 1

                for class_id, count in class_counts.items():
                    validation_class_counts[class_id] += int(count)

            for class_id, count in class_counts.items():
                overall_class_counts[class_id] += int(count)

            results.append(record)

        # ----------------------------------------------------------------
        # RESULTS
        # ----------------------------------------------------------------

        print_header("5. MASK MAPPING + DECODING RESULTS")

        print("TRAIN:")
        print(f"  Official masks : {len(train_rows)}")
        print(f"  Valid          : {valid_train}")
        print(f"  Invalid        : {invalid_train}")
        print(f"  Missing member : {missing_train}")

        print()
        print("VALIDATION:")
        print(f"  Official masks : {len(validation_rows)}")
        print(f"  Valid          : {valid_validation}")
        print(f"  Invalid        : {invalid_validation}")
        print(f"  Missing member : {missing_validation}")

        print()
        print("MAPPING METHODS — TRAIN:")

        for method, count in sorted(mapping_train.items()):
            print(f"  {method}: {count}")

        print()
        print("MAPPING METHODS — VALIDATION:")

        for method, count in sorted(mapping_validation.items()):
            print(f"  {method}: {count}")

        # ----------------------------------------------------------------
        # CLASS DISTRIBUTION
        # ----------------------------------------------------------------

        print_header("6. REAL TRAIN + VALIDATION CLASS DISTRIBUTION")

        print(
            "CLASS   NAME                                    "
            "TRAIN        VALIDATION"
        )
        print("-" * 70)

        class_names = {
            0: "UNDEFINED_BACKGROUND_OR_UNMAPPED",
            1: "Marine Debris",
            2: "Dense Sargassum",
            3: "Sparse Sargassum",
            4: "Natural Organic Material",
            5: "Ship",
            6: "Clouds",
            7: "Marine Water",
            8: "Sediment-Laden Water",
            9: "Foam",
            10: "Turbid Water",
            11: "Shallow Water",
            12: "Waves",
            13: "Cloud Shadows",
            14: "Wakes",
            15: "Mixed Water",
        }

        for class_id in range(16):

            train_count = int(
                train_class_counts.get(
                    class_id,
                    0,
                )
            )

            validation_count = int(
                validation_class_counts.get(
                    class_id,
                    0,
                )
            )

            name = class_names.get(
                class_id,
                "UNKNOWN",
            )

            print(
                f"{class_id:<7}"
                f"{name:<40}"
                f"{train_count:>10}"
                f"{validation_count:>15}"
            )

        # ----------------------------------------------------------------
        # SARGASSUM
        # ----------------------------------------------------------------

        print_header("7. SARGASSUM LABEL AVAILABILITY")

        train_dense = int(
            train_class_counts.get(2, 0)
        )

        train_sparse = int(
            train_class_counts.get(3, 0)
        )

        validation_dense = int(
            validation_class_counts.get(2, 0)
        )

        validation_sparse = int(
            validation_class_counts.get(3, 0)
        )

        print("TRAIN:")
        print(
            f"  Dense Sargassum (Class 2): "
            f"{train_dense}"
        )
        print(
            f"  Sparse Sargassum (Class 3): "
            f"{train_sparse}"
        )
        print(
            f"  Combined Sargassum       : "
            f"{train_dense + train_sparse}"
        )

        print()
        print("VALIDATION:")
        print(
            f"  Dense Sargassum (Class 2): "
            f"{validation_dense}"
        )
        print(
            f"  Sparse Sargassum (Class 3): "
            f"{validation_sparse}"
        )
        print(
            f"  Combined Sargassum       : "
            f"{validation_dense + validation_sparse}"
        )

        # ----------------------------------------------------------------
        # ERROR SUMMARY
        # ----------------------------------------------------------------

        print_header("8. DECODER + MAPPING ERROR SUMMARY")

        if errors:
            for error_name, count in sorted(
                errors.items()
            ):
                print(
                    f"  {count:>5} : {error_name}"
                )
        else:
            print("  No mapping or decoder errors.")

        # ----------------------------------------------------------------
        # DIAGNOSIS
        # ----------------------------------------------------------------

        print_header("9. STEP 83 DIAGNOSIS")

        all_train_valid_decoded = (
            valid_train == len(train_rows)
            and valid_validation == len(validation_rows)
        )

        sargassum_available = (
            train_dense > 0
            or train_sparse > 0
        )

        if (
            all_train_valid_decoded
            and sargassum_available
        ):
            diagnosis = (
                "MARIDA_MASK_MAPPING_AND_DECODER_VALIDATED"
            )

            print("DIAGNOSIS:")
            print(
                "  MARIDA_MASK_MAPPING_AND_DECODER_VALIDATED"
            )

            print()
            print("IMPORTANT:")
            print(
                "  Real TRAIN and VALIDATION masks decoded "
                "successfully."
            )
            print(
                "  Real Sargassum Class 2 and/or Class 3 "
                "pixels are present."
            )
            print(
                "  The previous Step 81/82 diagnosis was "
                "caused by mask availability/decoding."
            )

            next_step = (
                "STEP 84 — REBUILD MARIDA TRAINING DATA "
                "USING CORRECT MASK DECODING"
            )

        elif all_train_valid_decoded:
            diagnosis = (
                "MARIDA_MASKS_VALID_BUT_SARGASSUM_CLASSES_ABSENT"
            )

            print("DIAGNOSIS:")
            print(
                "  MARIDA_MASKS_VALID_BUT_SARGASSUM_CLASSES_ABSENT"
            )

            print()
            print(
                "All TRAIN + VALIDATION masks decoded, "
                "but no Class 2 or Class 3 pixels were found."
            )

            next_step = (
                "STOP — INVESTIGATE OFFICIAL MARIDA LABEL "
                "SEMANTICS BEFORE TRAINING"
            )

        else:
            diagnosis = (
                "MARIDA_MASK_MAPPING_OR_DECODER_STILL_FAILING"
            )

            print("DIAGNOSIS:")
            print(
                "  MARIDA_MASK_MAPPING_OR_DECODER_STILL_FAILING"
            )

            print()
            print(
                "Some or all TRAIN/VALIDATION masks still "
                "cannot be decoded."
            )

            next_step = (
                "DO NOT TRAIN — CORRECT THE REMAINING "
                "MAPPING/DECODER ISSUE"
            )

        # ----------------------------------------------------------------
        # SAVE ONLY ONE FILE
        # ----------------------------------------------------------------

        print_header("10. SAVING STEP 83 RESULT")

        OUTPUT_DIR.mkdir(
            parents=True,
            exist_ok=True,
        )

        output = {
            "step": 83,
            "name": (
                "MARIDA MASK MAPPING + "
                "DECODER FIX VALIDATION"
            ),
            "scientific_safety_mode": {
                "read_only": True,
                "training": False,
                "fine_tuning": False,
                "model_changes": False,
                "test_data_used": False,
                "label_creation": False,
                "synthetic_values": False,
                "imputation": False,
                "interpolation": False,
                "spatial_averaging": False,
                "marida_modified": False,
            },
            "inputs": {
                "manifest": str(MANIFEST),
                "marida_zip": str(MARIDA_ZIP),
                "manifest_sha256": sha256_file(MANIFEST),
                "marida_zip_sha256": sha256_file(MARIDA_ZIP),
            },
            "manifest": {
                "rows": len(rows),
                "columns": fieldnames,
                "detected_split_column": split_column,
                "detected_image_column": image_column,
                "detected_mask_column": mask_column,
                "train_patches": len(train_rows),
                "validation_patches": len(validation_rows),
                "test_patches": len(test_rows),
                "test_decoded": 0,
            },
            "archive": {
                "member_count": len(archive_members_list),
                "official_classification_mask_members": len(
                    classification_members
                ),
            },
            "results": {
                "train": {
                    "official_patches": len(train_rows),
                    "valid_masks": valid_train,
                    "invalid_masks": invalid_train,
                    "missing_members": missing_train,
                    "class_counts": {
                        str(k): int(v)
                        for k, v in sorted(
                            train_class_counts.items()
                        )
                    },
                    "class_2_dense_sargassum": train_dense,
                    "class_3_sparse_sargassum": train_sparse,
                    "combined_sargassum": (
                        train_dense + train_sparse
                    ),
                    "mapping_methods": {
                        str(k): int(v)
                        for k, v in sorted(
                            mapping_train.items()
                        )
                    },
                },
                "validation": {
                    "official_patches": len(
                        validation_rows
                    ),
                    "valid_masks": valid_validation,
                    "invalid_masks": invalid_validation,
                    "missing_members": missing_validation,
                    "class_counts": {
                        str(k): int(v)
                        for k, v in sorted(
                            validation_class_counts.items()
                        )
                    },
                    "class_2_dense_sargassum": (
                        validation_dense
                    ),
                    "class_3_sparse_sargassum": (
                        validation_sparse
                    ),
                    "combined_sargassum": (
                        validation_dense
                        + validation_sparse
                    ),
                    "mapping_methods": {
                        str(k): int(v)
                        for k, v in sorted(
                            mapping_validation.items()
                        )
                    },
                },
            },
            "errors": {
                str(k): int(v)
                for k, v in sorted(
                    errors.items()
                )
            },
            "diagnosis": diagnosis,
            "next_step": next_step,

            # Store only compact per-patch diagnostic information.
            # No image/mask data is written.
            "patch_diagnostics": results,
        }

        with OUTPUT_JSON.open(
            "w",
            encoding="utf-8",
        ) as f:
            json.dump(
                output,
                f,
                indent=2,
            )

        print(
            "PASS: One diagnostic file created:"
        )
        print(OUTPUT_JSON)

        # ----------------------------------------------------------------
        # FINAL
        # ----------------------------------------------------------------

        print_header("STEP 83 COMPLETED")

        print("FINAL DIAGNOSIS:")
        print(f"  {diagnosis}")

        print()
        print("TRAIN:")
        print(f"  Valid masks              : {valid_train}")
        print(f"  Invalid masks            : {invalid_train}")
        print(f"  Class 2 Dense Sargassum : {train_dense}")
        print(f"  Class 3 Sparse Sargassum : {train_sparse}")

        print()
        print("VALIDATION:")
        print(
            f"  Valid masks              : "
            f"{valid_validation}"
        )
        print(
            f"  Invalid masks            : "
            f"{invalid_validation}"
        )
        print(
            f"  Class 2 Dense Sargassum : "
            f"{validation_dense}"
        )
        print(
            f"  Class 3 Sparse Sargassum : "
            f"{validation_sparse}"
        )

        print()
        print("TEST DATA USED: 0")
        print("TRAINING PERFORMED: NO")
        print("MARIDA MODIFIED: NO")

        print()
        print("NEXT:")
        print(f"  {next_step}")


if __name__ == "__main__":
    main()