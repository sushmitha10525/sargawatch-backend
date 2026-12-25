"""
======================================================================
SARGAWATCH STEP 82
MARIDA MASK DECODER VALIDATION
======================================================================

PURPOSE
-------
Diagnose the Step 81 finding:

    TRAIN masks       : 694 invalid
    VALIDATION masks  : 328 invalid

Step 82 verifies the REAL MARIDA segmentation masks directly.

MARIDA segmentation masks are GeoTIFF files ending in:

    _cl.tif

Class mapping:

    1  = Marine Debris
    2  = Dense Sargassum
    3  = Sparse Sargassum
    4  = Natural Organic Material
    5  = Ship
    6  = Clouds
    7  = Marine Water
    8  = Sediment-Laden Water
    9  = Foam
    10 = Turbid Water
    11 = Shallow Water
    12 = Waves
    13 = Cloud Shadows
    14 = Wakes
    15 = Mixed Water

IMPORTANT
---------
Class 0 is NOT a MARIDA semantic class.

Step 82 is:

    READ ONLY
    DIAGNOSTIC ONLY
    NO TRAINING
    NO FINE-TUNING
    NO MODEL CHANGES
    NO TEST DATA
    NO LABEL CREATION
    NO SYNTHETIC VALUES
    NO IMPUTATION
    NO INTERPOLATION
    NO MARIDA MODIFICATION

OUTPUT
------
Only one file is created:

    processed_data/step82_marida/
        step82_marida_mask_decoder_validation.json

No CSV datasets are created.
No images are created.
No model is created.
======================================================================
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import sys
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np

try:
    import tifffile
except ImportError:
    print("ERROR: tifffile is required.")
    print("Install with:")
    print("    pip install tifffile")
    sys.exit(1)


# =====================================================================
# PATHS
# =====================================================================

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
    / "step82_marida"
)

OUTPUT_JSON = (
    OUTPUT_DIR
    / "step82_marida_mask_decoder_validation.json"
)


# =====================================================================
# MARIDA CLASS MAPPING
# =====================================================================

CLASS_NAMES = {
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


EXPECTED_CLASS_IDS = set(range(1, 16))

EXPECTED_SHAPE = (256, 256)


# =====================================================================
# UTILITY
# =====================================================================

def sha256_file(path: Path) -> str:
    h = hashlib.sha256()

    with path.open("rb") as f:
        while True:
            chunk = f.read(1024 * 1024)

            if not chunk:
                break

            h.update(chunk)

    return h.hexdigest()


def normalize_member(value) -> str:
    """
    Normalize manifest ZIP member references.

    The manifest may contain:
        patches/...
        ./patches/...
        /patches/...
        backslashes
        archive-relative names
    """

    if value is None:
        return ""

    value = str(value).strip()
    value = value.replace("\\", "/")

    while value.startswith("./"):
        value = value[2:]

    while value.startswith("/"):
        value = value[1:]

    return value


def basename(value: str) -> str:
    return Path(normalize_member(value)).name.lower()


def is_mask_member(name: str) -> bool:
    """
    Official MARIDA semantic segmentation masks end with _cl.tif.
    """

    n = normalize_member(name).lower()

    return (
        n.endswith("_cl.tif")
        or n.endswith("_cl.tiff")
    )


def find_archive_member(
    requested: str,
    archive_names: list[str],
    archive_lower: dict[str, str],
) -> str | None:

    requested = normalize_member(requested)

    if not requested:
        return None

    # -------------------------------------------------------------
    # Exact normalized match
    # -------------------------------------------------------------

    if requested.lower() in archive_lower:
        return archive_lower[requested.lower()]

    # -------------------------------------------------------------
    # Try removing leading "patches/"
    # -------------------------------------------------------------

    stripped = requested

    if stripped.lower().startswith("patches/"):
        stripped = stripped[8:]

        if stripped.lower() in archive_lower:
            return archive_lower[stripped.lower()]

    # -------------------------------------------------------------
    # Basename match
    # -------------------------------------------------------------

    target_base = basename(requested)

    candidates = [
        n
        for n in archive_names
        if basename(n) == target_base
    ]

    if len(candidates) == 1:
        return candidates[0]

    # -------------------------------------------------------------
    # If requested member itself is an image member,
    # derive its official _cl.tif mask.
    # -------------------------------------------------------------

    lower_requested = requested.lower()

    if lower_requested.endswith(".tif"):
        if lower_requested.endswith("_cl.tif"):
            mask_candidate = requested
        else:
            mask_candidate = requested[:-4] + "_cl.tif"

        if mask_candidate.lower() in archive_lower:
            return archive_lower[mask_candidate.lower()]

    return None


# =====================================================================
# MANIFEST LOADING
# =====================================================================

def load_manifest():

    if not MANIFEST.exists():
        raise FileNotFoundError(
            f"Manifest not found:\n{MANIFEST}"
        )

    rows = []

    with MANIFEST.open(
        "r",
        encoding="utf-8-sig",
        newline=""
    ) as f:

        reader = csv.DictReader(f)

        if reader.fieldnames is None:
            raise RuntimeError("Manifest has no header.")

        fieldnames = {
            str(x).strip().lower(): x
            for x in reader.fieldnames
        }

        # ---------------------------------------------------------
        # Image reference
        # ---------------------------------------------------------

        image_column = None

        for candidate in [
            "image_member",
            "image",
            "image_path",
            "image_reference",
        ]:
            if candidate in fieldnames:
                image_column = fieldnames[candidate]
                break

        if image_column is None:
            raise RuntimeError(
                "Could not find image reference column."
            )

        # ---------------------------------------------------------
        # Classification / mask reference
        # ---------------------------------------------------------

        classification_column = None

        for candidate in [
            "classification_member",
            "classification",
            "classification_path",
            "mask_member",
            "mask",
            "mask_path",
        ]:
            if candidate in fieldnames:
                classification_column = fieldnames[candidate]
                break

        # ---------------------------------------------------------
        # Split
        # ---------------------------------------------------------

        split_column = None

        for candidate in [
            "_normalized_split",
            "normalized_split",
            "split",
            "dataset_split",
        ]:
            if candidate in fieldnames:
                split_column = fieldnames[candidate]
                break

        if split_column is None:
            raise RuntimeError(
                "Could not find split column."
            )

        # ---------------------------------------------------------
        # Patch ID
        # ---------------------------------------------------------

        patch_id_column = None

        for candidate in [
            "patch_id",
            "id",
            "image_id",
        ]:
            if candidate in fieldnames:
                patch_id_column = fieldnames[candidate]
                break

        for index, row in enumerate(reader, start=1):

            split = str(
                row.get(split_column, "")
            ).strip().lower()

            image_member = normalize_member(
                row.get(image_column, "")
            )

            if classification_column:
                classification_member = normalize_member(
                    row.get(classification_column, "")
                )
            else:
                classification_member = ""

            patch_id = (
                str(row.get(patch_id_column, "")).strip()
                if patch_id_column
                else f"row_{index}"
            )

            rows.append(
                {
                    "row_number": index,
                    "patch_id": patch_id,
                    "split": split,
                    "image_member": image_member,
                    "classification_member": classification_member,
                }
            )

    return rows


# =====================================================================
# ARCHIVE INSPECTION
# =====================================================================

def load_archive_names():

    if not MARIDA_ZIP.exists():
        raise FileNotFoundError(
            f"MARIDA archive not found:\n{MARIDA_ZIP}"
        )

    with zipfile.ZipFile(MARIDA_ZIP, "r") as z:

        names = [
            normalize_member(x)
            for x in z.namelist()
            if x and not x.endswith("/")
        ]

    archive_lower = {
        name.lower(): name
        for name in names
    }

    return names, archive_lower


# =====================================================================
# MASK DECODING
# =====================================================================

def decode_tiff_mask(
    z: zipfile.ZipFile,
    member: str,
):

    raw = z.read(member)

    array = tifffile.imread(raw)

    array = np.asarray(array)

    # -------------------------------------------------------------
    # Remove singleton dimensions only.
    # -------------------------------------------------------------

    array = np.squeeze(array)

    # -------------------------------------------------------------
    # A semantic MARIDA classification mask must be 2-D.
    # -------------------------------------------------------------

    if array.ndim != 2:
        raise ValueError(
            f"Mask is not 2-D. Shape={array.shape}"
        )

    # -------------------------------------------------------------
    # Must be 256 x 256.
    # -------------------------------------------------------------

    if tuple(array.shape) != EXPECTED_SHAPE:
        raise ValueError(
            f"Unexpected mask shape {array.shape}; "
            f"expected {EXPECTED_SHAPE}"
        )

    # -------------------------------------------------------------
    # Must contain finite numeric values.
    # -------------------------------------------------------------

    if not np.issubdtype(array.dtype, np.number):
        raise ValueError(
            f"Mask dtype is not numeric: {array.dtype}"
        )

    if np.issubdtype(array.dtype, np.floating):

        if not np.all(np.isfinite(array)):
            raise ValueError(
                "Mask contains NaN or infinite values."
            )

        if not np.all(
            np.equal(array, np.floor(array))
        ):
            raise ValueError(
                "Mask contains non-integer floating values."
            )

    # -------------------------------------------------------------
    # Convert to integer IDs.
    # -------------------------------------------------------------

    array = array.astype(np.int64, copy=False)

    return array


# =====================================================================
# SINGLE MASK DIAGNOSTIC
# =====================================================================

def inspect_mask(
    z: zipfile.ZipFile,
    member: str,
):

    result = {
        "valid": False,
        "member": member,
        "shape": None,
        "dtype": None,
        "unique_values": [],
        "class_counts": {},
        "dense_sargassum_pixels": 0,
        "sparse_sargassum_pixels": 0,
        "error": None,
    }

    try:

        mask = decode_tiff_mask(
            z,
            member,
        )

        result["shape"] = list(mask.shape)
        result["dtype"] = str(mask.dtype)

        values, counts = np.unique(
            mask,
            return_counts=True,
        )

        unique_values = [
            int(x)
            for x in values.tolist()
        ]

        result["unique_values"] = unique_values

        class_counts = {
            str(int(value)): int(count)
            for value, count
            in zip(values, counts)
        }

        result["class_counts"] = class_counts

        # ---------------------------------------------------------
        # Check for unexpected values.
        # ---------------------------------------------------------

        unexpected = [
            int(value)
            for value in values
            if int(value) not in EXPECTED_CLASS_IDS
            and int(value) != 0
        ]

        if unexpected:
            result["error"] = (
                "Unexpected non-MARIDA class IDs: "
                + str(unexpected)
            )

            return result

        result["dense_sargassum_pixels"] = int(
            np.count_nonzero(mask == 2)
        )

        result["sparse_sargassum_pixels"] = int(
            np.count_nonzero(mask == 3)
        )

        result["valid"] = True

        return result

    except Exception as exc:

        result["error"] = (
            f"{type(exc).__name__}: {exc}"
        )

        return result


# =====================================================================
# MAIN
# =====================================================================

def main():

    print("=" * 70)
    print("SARGAWATCH STEP 82")
    print("MARIDA MASK DECODER VALIDATION")
    print("=" * 70)

    print()
    print("=" * 70)
    print("SCIENTIFIC SAFETY MODE")
    print("=" * 70)

    print()
    print("  READ-ONLY DIAGNOSTIC")
    print("  NO TRAINING")
    print("  NO FINE-TUNING")
    print("  NO MODEL CHANGES")
    print("  NO TEST DATA")
    print("  NO LABEL CREATION")
    print("  NO SYNTHETIC VALUES")
    print("  NO IMPUTATION")
    print("  NO INTERPOLATION")
    print("  NO MARIDA MODIFICATION")

    # ================================================================
    # INPUT CHECK
    # ================================================================

    print()
    print("=" * 70)
    print("1. CHECKING INPUTS")
    print("=" * 70)

    if not MANIFEST.exists():
        print(f"FAIL: Manifest missing:\n{MANIFEST}")
        sys.exit(1)

    print(f"PASS: {MANIFEST}")

    if not MARIDA_ZIP.exists():
        print(f"FAIL: MARIDA archive missing:\n{MARIDA_ZIP}")
        sys.exit(1)

    print(f"PASS: {MARIDA_ZIP}")

    # ================================================================
    # MANIFEST
    # ================================================================

    print()
    print("=" * 70)
    print("2. LOADING STEP 70 MANIFEST")
    print("=" * 70)

    rows = load_manifest()

    print(f"Manifest rows: {len(rows)}")

    split_counts = Counter(
        row["split"]
        for row in rows
    )

    for split in [
        "train",
        "validation",
        "test",
    ]:
        print(
            f"{split.upper():12s}: "
            f"{split_counts.get(split, 0)}"
        )

    train_rows = [
        row for row in rows
        if row["split"] == "train"
    ]

    validation_rows = [
        row for row in rows
        if row["split"] in [
            "validation",
            "val",
        ]
    ]

    test_rows = [
        row for row in rows
        if row["split"] == "test"
    ]

    print()
    print("TRAIN patches       :", len(train_rows))
    print("VALIDATION patches  :", len(validation_rows))
    print("TEST patches        :", len(test_rows))

    print()
    print("SAFETY:")
    print("  TEST patches will NOT be decoded.")

    # ================================================================
    # ARCHIVE
    # ================================================================

    print()
    print("=" * 70)
    print("3. INSPECTING MARIDA ARCHIVE")
    print("=" * 70)

    archive_names, archive_lower = load_archive_names()

    print(
        "Archive members:",
        len(archive_names),
    )

    cl_members = [
        name
        for name in archive_names
        if is_mask_member(name)
    ]

    print(
        "Official _cl.tif mask members:",
        len(cl_members),
    )

    if not cl_members:
        print()
        print("FAIL: No _cl.tif classification masks found.")
        print()
        print("Sample archive members:")

        for name in archive_names[:30]:
            print(" ", name)

        sys.exit(1)

    # ================================================================
    # DIAGNOSTIC STORAGE
    # ================================================================

    train_valid = 0
    train_invalid = 0

    validation_valid = 0
    validation_invalid = 0

    train_missing = 0
    validation_missing = 0

    train_sargassum_dense = 0
    train_sargassum_sparse = 0

    validation_sargassum_dense = 0
    validation_sargassum_sparse = 0

    train_class_counts = Counter()
    validation_class_counts = Counter()

    train_errors = Counter()
    validation_errors = Counter()

    train_examples = []
    validation_examples = []

    # ================================================================
    # DECODE TRAIN + VALIDATION ONLY
    # ================================================================

    print()
    print("=" * 70)
    print("4. DECODING TRAIN + VALIDATION MASKS")
    print("=" * 70)

    with zipfile.ZipFile(
        MARIDA_ZIP,
        "r",
    ) as z:

        total_to_process = (
            len(train_rows)
            + len(validation_rows)
        )

        processed = 0

        # ------------------------------------------------------------
        # TRAIN
        # ------------------------------------------------------------

        print()
        print("TRAIN")

        for row in train_rows:

            processed += 1

            if processed == 1 or processed % 50 == 0:
                print(
                    f"  Progress: "
                    f"{processed}/{total_to_process}"
                )

            requested = row["classification_member"]

            member = find_archive_member(
                requested,
                archive_names,
                archive_lower,
            )

            # --------------------------------------------------------
            # If manifest classification member cannot be found,
            # derive mask from image member.
            # --------------------------------------------------------

            if member is None:

                member = find_archive_member(
                    row["image_member"],
                    archive_names,
                    archive_lower,
                )

            if member is None:

                train_missing += 1
                train_invalid += 1

                train_errors[
                    "MASK_MEMBER_NOT_FOUND"
                ] += 1

                if len(train_examples) < 10:
                    train_examples.append(
                        {
                            "patch_id": row["patch_id"],
                            "requested_classification_member":
                                requested,
                            "image_member":
                                row["image_member"],
                            "resolved_member":
                                None,
                            "valid":
                                False,
                            "error":
                                "MASK_MEMBER_NOT_FOUND",
                        }
                    )

                continue

            result = inspect_mask(
                z,
                member,
            )

            if result["valid"]:

                train_valid += 1

                for class_id, count in result[
                    "class_counts"
                ].items():

                    train_class_counts[
                        int(class_id)
                    ] += int(count)

                train_sargassum_dense += result[
                    "dense_sargassum_pixels"
                ]

                train_sargassum_sparse += result[
                    "sparse_sargassum_pixels"
                ]

            else:

                train_invalid += 1

                train_errors[
                    result["error"]
                ] += 1

                if len(train_examples) < 10:
                    train_examples.append(
                        {
                            "patch_id": row["patch_id"],
                            "requested_classification_member":
                                requested,
                            "image_member":
                                row["image_member"],
                            "resolved_member":
                                member,
                            "valid":
                                False,
                            "error":
                                result["error"],
                            "shape":
                                result["shape"],
                            "dtype":
                                result["dtype"],
                            "unique_values":
                                result["unique_values"],
                        }
                    )

        # ------------------------------------------------------------
        # VALIDATION
        # ------------------------------------------------------------

        print()
        print("VALIDATION")

        for row in validation_rows:

            processed += 1

            if processed % 50 == 0:
                print(
                    f"  Progress: "
                    f"{processed}/{total_to_process}"
                )

            requested = row["classification_member"]

            member = find_archive_member(
                requested,
                archive_names,
                archive_lower,
            )

            if member is None:

                member = find_archive_member(
                    row["image_member"],
                    archive_names,
                    archive_lower,
                )

            if member is None:

                validation_missing += 1
                validation_invalid += 1

                validation_errors[
                    "MASK_MEMBER_NOT_FOUND"
                ] += 1

                if len(validation_examples) < 10:
                    validation_examples.append(
                        {
                            "patch_id": row["patch_id"],
                            "requested_classification_member":
                                requested,
                            "image_member":
                                row["image_member"],
                            "resolved_member":
                                None,
                            "valid":
                                False,
                            "error":
                                "MASK_MEMBER_NOT_FOUND",
                        }
                    )

                continue

            result = inspect_mask(
                z,
                member,
            )

            if result["valid"]:

                validation_valid += 1

                for class_id, count in result[
                    "class_counts"
                ].items():

                    validation_class_counts[
                        int(class_id)
                    ] += int(count)

                validation_sargassum_dense += result[
                    "dense_sargassum_pixels"
                ]

                validation_sargassum_sparse += result[
                    "sparse_sargassum_pixels"
                ]

            else:

                validation_invalid += 1

                validation_errors[
                    result["error"]
                ] += 1

                if len(validation_examples) < 10:
                    validation_examples.append(
                        {
                            "patch_id": row["patch_id"],
                            "requested_classification_member":
                                requested,
                            "image_member":
                                row["image_member"],
                            "resolved_member":
                                member,
                            "valid":
                                False,
                            "error":
                                result["error"],
                            "shape":
                                result["shape"],
                            "dtype":
                                result["dtype"],
                            "unique_values":
                                result["unique_values"],
                        }
                    )

    # ================================================================
    # RESULTS
    # ================================================================

    print()
    print("=" * 70)
    print("5. MASK DECODING RESULTS")
    print("=" * 70)

    print()
    print("TRAIN:")
    print("  Official masks :", len(train_rows))
    print("  Valid          :", train_valid)
    print("  Invalid        :", train_invalid)
    print("  Missing member :", train_missing)

    print()
    print("VALIDATION:")
    print("  Official masks :", len(validation_rows))
    print("  Valid          :", validation_valid)
    print("  Invalid        :", validation_invalid)
    print("  Missing member :", validation_missing)

    # ================================================================
    # CLASS DISTRIBUTION
    # ================================================================

    print()
    print("=" * 70)
    print("6. REAL TRAIN + VALIDATION CLASS DISTRIBUTION")
    print("=" * 70)

    print()
    print(
        f"{'CLASS':<8}"
        f"{'NAME':<30}"
        f"{'TRAIN':>15}"
        f"{'VALIDATION':>15}"
    )

    print("-" * 70)

    for class_id in range(0, 16):

        train_count = train_class_counts.get(
            class_id,
            0,
        )

        validation_count = validation_class_counts.get(
            class_id,
            0,
        )

        print(
            f"{class_id:<8}"
            f"{CLASS_NAMES[class_id]:<30}"
            f"{train_count:>15,}"
            f"{validation_count:>15,}"
        )

    # ================================================================
    # SARGASSUM
    # ================================================================

    combined_train = (
        train_sargassum_dense
        + train_sargassum_sparse
    )

    combined_validation = (
        validation_sargassum_dense
        + validation_sargassum_sparse
    )

    print()
    print("=" * 70)
    print("7. SARGASSUM LABEL AVAILABILITY")
    print("=" * 70)

    print()
    print("TRAIN:")
    print(
        "  Dense Sargassum (Class 2):",
        train_sargassum_dense,
    )
    print(
        "  Sparse Sargassum (Class 3):",
        train_sargassum_sparse,
    )
    print(
        "  Combined Sargassum       :",
        combined_train,
    )

    print()
    print("VALIDATION:")
    print(
        "  Dense Sargassum (Class 2):",
        validation_sargassum_dense,
    )
    print(
        "  Sparse Sargassum (Class 3):",
        validation_sargassum_sparse,
    )
    print(
        "  Combined Sargassum       :",
        combined_validation,
    )

    # ================================================================
    # ERROR SUMMARY
    # ================================================================

    print()
    print("=" * 70)
    print("8. DECODER ERROR SUMMARY")
    print("=" * 70)

    print()
    print("TRAIN errors:")

    if train_errors:

        for error, count in train_errors.most_common():
            print(
                f"  {count:>5} : {error}"
            )

    else:
        print("  None")

    print()
    print("VALIDATION errors:")

    if validation_errors:

        for error, count in validation_errors.most_common():
            print(
                f"  {count:>5} : {error}"
            )

    else:
        print("  None")

    # ================================================================
    # FINAL DIAGNOSIS
    # ================================================================

    print()
    print("=" * 70)
    print("9. STEP 82 DIAGNOSIS")
    print("=" * 70)

    if (
        train_valid > 0
        and validation_valid > 0
        and combined_train > 0
        and combined_validation > 0
    ):

        diagnosis = (
            "REAL_SARGASSUM_MASKS_CONFIRMED"
        )

        print()
        print("DIAGNOSIS:")
        print(
            "  REAL_SARGASSUM_MASKS_CONFIRMED"
        )

        print()
        print(
            "PASS: Real Class 2 and/or Class 3 "
            "pixels were decoded from MARIDA "
            "TRAIN/VALIDATION masks."
        )

        print()
        print(
            "NEXT: Correct the Step 79 training "
            "pipeline to use the verified masks."
        )

    elif (
        train_valid == 0
        and validation_valid == 0
    ):

        diagnosis = (
            "MARIDA_MASK_DECODING_STILL_FAILING"
        )

        print()
        print(
            "DIAGNOSIS:"
        )
        print(
            "  MARIDA_MASK_DECODING_STILL_FAILING"
        )

        print()
        print(
            "No TRAIN or VALIDATION mask could "
            "be decoded successfully."
        )

        print()
        print(
            "DO NOT TRAIN AGAIN."
        )

        print(
            "The decoder/member mapping must "
            "be corrected first."
        )

    elif combined_train == 0:

        diagnosis = (
            "TRAIN_MASKS_DECODED_BUT_NO_SARGASSUM"
        )

        print()
        print(
            "DIAGNOSIS:"
        )
        print(
            "  TRAIN_MASKS_DECODED_BUT_NO_SARGASSUM"
        )

        print()
        print(
            "The masks can be decoded, but no "
            "Class 2 or Class 3 pixels were found "
            "in TRAIN."
        )

        print()
        print(
            "DO NOT train another model yet."
        )

    else:

        diagnosis = (
            "PARTIAL_MASK_DECODING_OR_LABEL_PROBLEM"
        )

        print()
        print(
            "DIAGNOSIS:"
        )
        print(
            "  PARTIAL_MASK_DECODING_OR_LABEL_PROBLEM"
        )

        print()
        print(
            "The TRAIN/VALIDATION mask results "
            "are inconsistent and require correction "
            "before training."
        )

    # ================================================================
    # SAVE ONE JSON ONLY
    # ================================================================

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    result = {
        "step": 82,
        "title": (
            "MARIDA MASK DECODER VALIDATION"
        ),
        "scientific_safety_mode": {
            "read_only": True,
            "training": False,
            "fine_tuning": False,
            "model_weight_changes": False,
            "test_split_used": False,
            "label_creation": False,
            "synthetic_values": False,
            "imputation": False,
            "interpolation": False,
            "marida_modified": False,
        },
        "inputs": {
            "manifest": str(MANIFEST),
            "marida_zip": str(MARIDA_ZIP),
            "marida_sha256": sha256_file(
                MARIDA_ZIP
            ),
        },
        "manifest": {
            "rows": len(rows),
            "train": len(train_rows),
            "validation": len(validation_rows),
            "test": len(test_rows),
        },
        "archive": {
            "members": len(archive_names),
            "classification_mask_members": len(
                cl_members
            ),
        },
        "train_masks": {
            "official": len(train_rows),
            "valid": train_valid,
            "invalid": train_invalid,
            "missing_member": train_missing,
            "dense_sargassum_class_2_pixels":
                train_sargassum_dense,
            "sparse_sargassum_class_3_pixels":
                train_sargassum_sparse,
            "combined_sargassum_pixels":
                combined_train,
            "errors": dict(train_errors),
            "example_failures": train_examples,
            "class_counts": {
                str(k): int(v)
                for k, v
                in sorted(
                    train_class_counts.items()
                )
            },
        },
        "validation_masks": {
            "official": len(validation_rows),
            "valid": validation_valid,
            "invalid": validation_invalid,
            "missing_member": validation_missing,
            "dense_sargassum_class_2_pixels":
                validation_sargassum_dense,
            "sparse_sargassum_class_3_pixels":
                validation_sargassum_sparse,
            "combined_sargassum_pixels":
                combined_validation,
            "errors": dict(validation_errors),
            "example_failures":
                validation_examples,
            "class_counts": {
                str(k): int(v)
                for k, v
                in sorted(
                    validation_class_counts.items()
                )
            },
        },
        "class_mapping": {
            str(k): v
            for k, v in CLASS_NAMES.items()
        },
        "diagnosis": diagnosis,
    }

    with OUTPUT_JSON.open(
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            result,
            f,
            indent=2,
        )

    print()
    print("=" * 70)
    print("10. SAVING STEP 82 RESULT")
    print("=" * 70)

    print()
    print(
        "PASS: One diagnostic file created:"
    )

    print(
        OUTPUT_JSON
    )

    print()
    print("=" * 70)
    print("STEP 82 COMPLETED")
    print("=" * 70)

    print()
    print("FINAL DIAGNOSIS:")
    print(
        f"  {diagnosis}"
    )

    print()
    print(
        "NO TRAINING WAS PERFORMED."
    )

    print(
        "NO TEST DATA WAS USED."
    )

    print(
        "NO MARIDA DATA WAS MODIFIED."
    )


if __name__ == "__main__":
    main()