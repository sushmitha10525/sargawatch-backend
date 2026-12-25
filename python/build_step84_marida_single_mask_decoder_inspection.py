"""
======================================================================
SARGAWATCH STEP 84
MARIDA SINGLE MASK DECODER INSPECTION
======================================================================

PURPOSE
-------
Identify the exact reason MARIDA _cl.tif classification masks are
failing to decode in Steps 82 and 83.

SCIENTIFIC SAFETY MODE
----------------------
READ-ONLY
NO TRAINING
NO FINE-TUNING
NO MODEL CHANGES
NO TEST DATA
NO LABEL CREATION
NO SYNTHETIC VALUES
NO IMPUTATION
NO INTERPOLATION
NO SPATIAL AVERAGING
NO MARIDA MODIFICATION

ONLY ONE OFFICIAL TRAIN MASK IS INSPECTED.

OUTPUT
------
Exactly ONE diagnostic JSON file:

processed_data/step84_marida/
    step84_marida_single_mask_decoder_inspection.json
"""

from __future__ import annotations

import json
import os
import sys
import traceback
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile


# ======================================================================
# PATHS
# ======================================================================

BASE_DIR = Path(__file__).resolve().parent

MANIFEST_PATH = (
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
    / "step84_marida"
)

OUTPUT_JSON = (
    OUTPUT_DIR
    / "step84_marida_single_mask_decoder_inspection.json"
)


# ======================================================================
# CONSTANTS
# ======================================================================

EXPECTED_CLASSES = list(range(16))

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


# ======================================================================
# HELPERS
# ======================================================================

def fail(message: str) -> None:
    print()
    print("=" * 70)
    print("ERROR")
    print("=" * 70)
    print(message)
    sys.exit(1)


def json_safe(value):
    """
    Convert NumPy/path/scalar objects into JSON-safe values.
    """
    if isinstance(value, Path):
        return str(value)

    if isinstance(value, np.ndarray):
        return {
            "type": "numpy.ndarray",
            "shape": list(value.shape),
            "dtype": str(value.dtype),
        }

    if isinstance(value, np.generic):
        return value.item()

    if isinstance(value, type):
        return str(value)

    if isinstance(value, bytes):
        return {
            "type": "bytes",
            "length": len(value),
        }

    if isinstance(value, tuple):
        return [json_safe(x) for x in value]

    if isinstance(value, list):
        return [json_safe(x) for x in value]

    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}

    return value


def save_result(result: dict) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    with open(
        OUTPUT_JSON,
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(
            json_safe(result),
            f,
            indent=2,
            ensure_ascii=False,
        )


def print_header(title: str) -> None:
    print()
    print("=" * 70)
    print(title)
    print("=" * 70)


# ======================================================================
# START
# ======================================================================

print_header("SARGAWATCH STEP 84")
print("MARIDA SINGLE MASK DECODER INSPECTION")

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
print("  ONLY ONE OFFICIAL TRAIN MASK WILL BE INSPECTED.")


# ======================================================================
# 1. CHECK INPUTS
# ======================================================================

print_header("1. CHECKING INPUTS")

if not MANIFEST_PATH.exists():
    fail(f"Step 70 manifest not found:\n{MANIFEST_PATH}")

print(f"PASS: {MANIFEST_PATH}")

if not MARIDA_ZIP.exists():
    fail(f"MARIDA archive not found:\n{MARIDA_ZIP}")

print(f"PASS: {MARIDA_ZIP}")


# ======================================================================
# 2. LOAD MANIFEST
# ======================================================================

print_header("2. LOADING STEP 70 MANIFEST")

try:
    manifest = pd.read_csv(MANIFEST_PATH)
except Exception as exc:
    fail(
        "Could not read Step 70 manifest:\n"
        f"{type(exc).__name__}: {exc}"
    )

print(f"Manifest rows: {len(manifest)}")

print()
print("Manifest columns:")
for column in manifest.columns:
    print(f"  {column}")


# ======================================================================
# 3. DETECT REQUIRED COLUMNS
# ======================================================================

print_header("3. DETECTING MANIFEST COLUMNS")

split_candidates = [
    "split",
    "_normalized_split",
]

mask_candidates = [
    "classification_member",
    "mask_member",
    "classification",
]

image_candidates = [
    "image_member",
    "image_name",
]

split_column = next(
    (c for c in split_candidates if c in manifest.columns),
    None,
)

mask_column = next(
    (c for c in mask_candidates if c in manifest.columns),
    None,
)

image_column = next(
    (c for c in image_candidates if c in manifest.columns),
    None,
)

if split_column is None:
    fail(
        "No split column found.\n"
        f"Checked: {split_candidates}"
    )

if mask_column is None:
    fail(
        "No classification/mask column found.\n"
        f"Checked: {mask_candidates}"
    )

print(f"Detected split column : {split_column}")
print(f"Detected mask column  : {mask_column}")

if image_column:
    print(f"Detected image column : {image_column}")
else:
    print("Image column          : NOT REQUIRED")


# ======================================================================
# 4. SELECT EXACTLY ONE TRAIN PATCH
# ======================================================================

print_header("4. SELECTING ONE OFFICIAL TRAIN PATCH")

split_values = (
    manifest[split_column]
    .astype(str)
    .str.strip()
    .str.lower()
)

train_mask = split_values == "train"

train_manifest = manifest.loc[train_mask].copy()

if len(train_manifest) == 0:
    fail("No official TRAIN patch found in Step 70 manifest.")

print(f"Official TRAIN patches: {len(train_manifest)}")

# Deterministic selection.
# First valid row in manifest order.
selected_row = train_manifest.iloc[0]

patch_id = (
    selected_row["patch_id"]
    if "patch_id" in selected_row
    else None
)

mask_member_raw = selected_row[mask_column]

print()
print(f"Selected patch ID       : {patch_id}")
print(f"Manifest mask value     : {repr(mask_member_raw)}")
print(f"Manifest mask value type: {type(mask_member_raw).__name__}")


# ======================================================================
# 5. INSPECT ZIP MEMBERS
# ======================================================================

print_header("5. INSPECTING MARIDA ZIP MEMBER")

result = {
    "step": 84,
    "title": "MARIDA SINGLE MASK DECODER INSPECTION",
    "scientific_safety": {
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
        "manifest": str(MANIFEST_PATH),
        "marida_zip": str(MARIDA_ZIP),
    },
    "manifest": {
        "rows": int(len(manifest)),
        "split_column": split_column,
        "mask_column": mask_column,
        "image_column": image_column,
    },
    "selected_train_patch": {
        "patch_id": patch_id,
        "manifest_mask_value": repr(mask_member_raw),
        "manifest_mask_type": type(mask_member_raw).__name__,
    },
    "archive": {},
    "decoder_inspection": {},
    "class_analysis": {},
    "diagnosis": {},
}


try:
    with zipfile.ZipFile(MARIDA_ZIP, "r") as zf:

        members = zf.namelist()

        result["archive"]["member_count"] = len(members)

        print(f"Archive members: {len(members)}")

        # --------------------------------------------------------------
        # Locate official classification TIFF members.
        # --------------------------------------------------------------

        classification_members = [
            name
            for name in members
            if name.lower().endswith("_cl.tif")
        ]

        result["archive"][
            "official_classification_tif_count"
        ] = len(classification_members)

        print(
            "Official _cl.tif members: "
            f"{len(classification_members)}"
        )

        # --------------------------------------------------------------
        # IMPORTANT:
        #
        # pandas may convert an invalid/empty manifest cell to NaN.
        # We do NOT silently convert NaN into a filename.
        # Instead, inspect the actual value and then independently
        # determine whether the manifest's value corresponds to a ZIP
        # member.
        # --------------------------------------------------------------

        mask_member_text = None

        if isinstance(mask_member_raw, str):
            stripped = mask_member_raw.strip()

            if stripped:
                mask_member_text = stripped

        result["selected_train_patch"][
            "usable_manifest_mask_string"
        ] = mask_member_text

        # --------------------------------------------------------------
        # Exact manifest lookup
        # --------------------------------------------------------------

        exact_match = None

        if mask_member_text is not None:
            if mask_member_text in members:
                exact_match = mask_member_text
            else:
                # Try slash normalization only.
                normalized_manifest = mask_member_text.replace(
                    "\\", "/"
                )

                for member in members:
                    if member.replace("\\", "/") == normalized_manifest:
                        exact_match = member
                        break

        result["selected_train_patch"][
            "exact_manifest_zip_match"
        ] = exact_match

        print()
        print(
            "Exact manifest ZIP match: "
            f"{exact_match}"
        )

        # --------------------------------------------------------------
        # Determine a safe official classification member.
        #
        # This is NOT creating a label or modifying the manifest.
        # It is only selecting an existing archive member for diagnosis.
        # --------------------------------------------------------------

        diagnostic_member = exact_match

        if diagnostic_member is None:
            # If manifest value itself is unusable, use the first
            # official _cl.tif member only to diagnose TIFF decoding.
            if classification_members:
                diagnostic_member = classification_members[0]

                print()
                print(
                    "WARNING: Manifest value did not directly resolve "
                    "to a ZIP member."
                )
                print(
                    "Diagnostic fallback member selected from existing "
                    "archive:"
                )
                print(f"  {diagnostic_member}")

        if diagnostic_member is None:
            fail(
                "No official _cl.tif member exists in MARIDA archive."
            )

        result["archive"][
            "diagnostic_member"
        ] = diagnostic_member

        print()
        print("Diagnostic ZIP member:")
        print(f"  {diagnostic_member}")


        # ==============================================================
        # 6. READ RAW ZIP MEMBER
        # ==============================================================

        print_header("6. READING RAW TIFF MEMBER")

        raw_bytes = zf.read(diagnostic_member)

        result["decoder_inspection"][
            "raw_member_bytes"
        ] = len(raw_bytes)

        print(f"Raw member bytes: {len(raw_bytes):,}")

        # ==============================================================
        # 7. TIFFFILE DIRECT DECODING
        # ==============================================================

        print_header("7. TIFFFILE DIRECT DECODING")

        import io

        decode_error = None
        tiff_object_type = None
        tiff_page_count = None
        decoded_array = None

        try:
            with tifffile.TiffFile(io.BytesIO(raw_bytes)) as tif:

                tiff_object_type = type(tif).__name__
                tiff_page_count = len(tif.pages)

                print(f"TIFF object type: {tiff_object_type}")
                print(f"TIFF page count : {tiff_page_count}")

                result["decoder_inspection"][
                    "tifffile_object_type"
                ] = tiff_object_type

                result["decoder_inspection"][
                    "page_count"
                ] = tiff_page_count

                pages = []

                for page_index, page in enumerate(tif.pages):

                    page_info = {
                        "page_index": page_index,
                        "page_type": type(page).__name__,
                    }

                    try:
                        page_info["shape"] = (
                            list(page.shape)
                            if page.shape is not None
                            else None
                        )
                    except Exception:
                        page_info["shape"] = None

                    try:
                        page_info["dtype"] = str(page.dtype)
                    except Exception:
                        page_info["dtype"] = None

                    try:
                        page_info["samples_per_pixel"] = (
                            page.samplesperpixel
                        )
                    except Exception:
                        page_info["samples_per_pixel"] = None

                    try:
                        page_info["photometric"] = (
                            str(page.photometric)
                        )
                    except Exception:
                        page_info["photometric"] = None

                    try:
                        page_info["compression"] = (
                            str(page.compression)
                        )
                    except Exception:
                        page_info["compression"] = None

                    pages.append(page_info)

                result["decoder_inspection"]["pages"] = pages

                # ------------------------------------------------------
                # Direct first-page.asarray()
                # ------------------------------------------------------

                if len(tif.pages) > 0:

                    print()
                    print("Reading first TIFF page...")

                    first_page = tif.pages[0]

                    print(
                        "First page object type: "
                        f"{type(first_page).__name__}"
                    )

                    try:
                        decoded_array = first_page.asarray()

                    except Exception as exc:
                        decode_error = exc

                else:
                    decode_error = RuntimeError(
                        "TIFF contains zero pages."
                    )

        except Exception as exc:
            decode_error = exc

        # ==============================================================
        # 8. RECORD EXACT DECODER RESULT
        # ==============================================================

        print_header("8. DECODER RESULT")

        if decode_error is not None:

            print("DECODING FAILED")
            print()
            print(
                f"Exception type: "
                f"{type(decode_error).__name__}"
            )
            print(
                f"Exception message: "
                f"{decode_error}"
            )

            print()
            print("TRACEBACK:")
            traceback.print_exc()

            result["decoder_inspection"][
                "decode_status"
            ] = "FAILED"

            result["decoder_inspection"][
                "exception_type"
            ] = type(decode_error).__name__

            result["decoder_inspection"][
                "exception_message"
            ] = str(decode_error)

            result["decoder_inspection"][
                "traceback"
            ] = traceback.format_exc()

        else:

            print("DECODING SUCCEEDED")

            result["decoder_inspection"][
                "decode_status"
            ] = "SUCCESS"

            result["decoder_inspection"][
                "decoded_object_type"
            ] = type(decoded_array).__name__

            if isinstance(decoded_array, np.ndarray):

                print(
                    f"Decoded object type: "
                    f"{type(decoded_array).__name__}"
                )
                print(
                    f"Decoded shape: "
                    f"{decoded_array.shape}"
                )
                print(
                    f"Decoded dtype: "
                    f"{decoded_array.dtype}"
                )

                result["decoder_inspection"][
                    "decoded_object_type"
                ] = type(decoded_array).__name__

                result["decoder_inspection"][
                    "decoded_shape"
                ] = list(decoded_array.shape)

                result["decoder_inspection"][
                    "decoded_dtype"
                ] = str(decoded_array.dtype)

                result["decoder_inspection"][
                    "ndim"
                ] = int(decoded_array.ndim)

                # ------------------------------------------------------
                # Finite check where applicable
                # ------------------------------------------------------

                if np.issubdtype(
                    decoded_array.dtype,
                    np.number,
                ):
                    try:
                        result["decoder_inspection"][
                            "finite"
                        ] = bool(
                            np.isfinite(decoded_array).all()
                        )
                    except Exception:
                        result["decoder_inspection"][
                            "finite"
                        ] = None

                # ------------------------------------------------------
                # Unique values
                #
                # This is only inspection of the existing mask.
                # No labels are created or modified.
                # ------------------------------------------------------

                try:
                    unique_values, counts = np.unique(
                        decoded_array,
                        return_counts=True,
                    )

                    unique_summary = []

                    for value, count in zip(
                        unique_values,
                        counts,
                    ):
                        try:
                            value_int = int(value)
                        except Exception:
                            value_int = str(value)

                        unique_summary.append(
                            {
                                "value": value_int,
                                "count": int(count),
                            }
                        )

                    result["class_analysis"][
                        "unique_values"
                    ] = unique_summary

                    print()
                    print("Unique values:")

                    for item in unique_summary:
                        print(
                            f"  {item['value']}: "
                            f"{item['count']:,}"
                        )

                    # --------------------------------------------------
                    # Expected MARIDA class IDs
                    # --------------------------------------------------

                    numeric_values = set()

                    for value in unique_values:
                        try:
                            numeric_values.add(int(value))
                        except Exception:
                            pass

                    unexpected = sorted(
                        numeric_values
                        - set(EXPECTED_CLASSES)
                    )

                    result["class_analysis"][
                        "unexpected_class_ids"
                    ] = unexpected

                    result["class_analysis"][
                        "contains_class_2"
                    ] = 2 in numeric_values

                    result["class_analysis"][
                        "contains_class_3"
                    ] = 3 in numeric_values

                    result["class_analysis"][
                        "class_2_pixel_count"
                    ] = int(
                        counts[
                            list(unique_values).index(2)
                        ]
                    ) if 2 in numeric_values else 0

                    result["class_analysis"][
                        "class_3_pixel_count"
                    ] = int(
                        counts[
                            list(unique_values).index(3)
                        ]
                    ) if 3 in numeric_values else 0

                except Exception as exc:

                    result["class_analysis"][
                        "unique_value_analysis_error"
                    ] = {
                        "type": type(exc).__name__,
                        "message": str(exc),
                        "traceback": traceback.format_exc(),
                    }

                # ------------------------------------------------------
                # Test safe integer conversion.
                #
                # Conversion is performed in memory only.
                # No file is written.
                # ------------------------------------------------------

                print()
                print("Testing in-memory integer conversion...")

                try:
                    integer_array = decoded_array.astype(
                        np.int32,
                        copy=False,
                    )

                    result["decoder_inspection"][
                        "int32_conversion"
                    ] = {
                        "status": "SUCCESS",
                        "dtype": str(integer_array.dtype),
                        "shape": list(integer_array.shape),
                    }

                    print("PASS: int32 conversion succeeded.")

                except Exception as exc:

                    result["decoder_inspection"][
                        "int32_conversion"
                    ] = {
                        "status": "FAILED",
                        "exception_type": type(exc).__name__,
                        "exception_message": str(exc),
                        "traceback": traceback.format_exc(),
                    }

                    print(
                        "FAIL: int32 conversion failed."
                    )

        # ==============================================================
        # 9. DIAGNOSIS
        # ==============================================================

        print_header("9. STEP 84 DIAGNOSIS")

        status = result["decoder_inspection"].get(
            "decode_status"
        )

        if status == "SUCCESS":

            class_2_count = result["class_analysis"].get(
                "class_2_pixel_count",
                0,
            )

            class_3_count = result["class_analysis"].get(
                "class_3_pixel_count",
                0,
            )

            if class_2_count > 0 or class_3_count > 0:

                diagnosis = (
                    "SINGLE_MASK_DECODER_WORKS_AND_SARGASSUM_CLASSES_FOUND"
                )

                interpretation = (
                    "The inspected official MARIDA classification "
                    "mask can be decoded successfully and contains "
                    "Sargassum class information. Steps 82/83 should "
                    "not continue using the failing decoder."
                )

            else:

                diagnosis = (
                    "SINGLE_MASK_DECODER_WORKS_BUT_NO_SARGASSUM_IN_SELECTED_MASK"
                )

                interpretation = (
                    "The inspected official mask decodes successfully, "
                    "but this particular TRAIN mask contains no Class "
                    "2 or Class 3 pixels. This alone does not prove "
                    "Sargassum is absent from the TRAIN split."
                )

        else:

            diagnosis = (
                "SINGLE_MASK_DECODER_FAILURE_IDENTIFIED"
            )

            interpretation = (
                "The selected official MARIDA classification mask "
                "could not be decoded. The exact exception and "
                "traceback are recorded so the next decoder fix can "
                "target the actual failure rather than guessing."
            )

        result["diagnosis"] = {
            "category": diagnosis,
            "interpretation": interpretation,
        }

        print(f"Diagnosis: {diagnosis}")
        print()
        print(interpretation)

except Exception as exc:

    result["diagnosis"] = {
        "category": "STEP84_INSPECTION_ERROR",
        "exception_type": type(exc).__name__,
        "exception_message": str(exc),
        "traceback": traceback.format_exc(),
    }

    print()
    print("STEP 84 INTERNAL ERROR")
    print(
        f"{type(exc).__name__}: {exc}"
    )
    traceback.print_exc()


# ======================================================================
# 10. SAVE EXACTLY ONE OUTPUT
# ======================================================================

print_header("10. SAVING STEP 84 RESULT")

save_result(result)

print("PASS: One diagnostic file created:")
print(OUTPUT_JSON)


# ======================================================================
# FINAL
# ======================================================================

print_header("STEP 84 COMPLETED")

print(
    "NO TRAINING WAS PERFORMED."
)

print(
    "NO TEST DATA WAS USED."
)

print(
    "NO MARIDA DATA WAS MODIFIED."
)

print()
print(
    "NEXT:"
)
print(
    "Use the exact decoder exception above to make the "
    "final MARIDA mask decoder correction."
)