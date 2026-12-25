"""
======================================================================
SARGAWATCH STEP 85
MARIDA FULL TRAIN + VALIDATION MASK DECODER FIX
======================================================================

PURPOSE
-------
Validate the complete official MARIDA TRAIN + VALIDATION mask set
using the TIFF decoder proven to work in STEP 84.

STEP 84 PROVED:
    - Official MARIDA _cl.tif member exists.
    - ZIP member mapping works.
    - tifffile can decode the TIFF.
    - Decoded mask is a 256 x 256 ndarray.
    - Integer conversion works.

STEP 85:
    - Uses the exact manifest mask member.
    - Uses tifffile directly.
    - Validates every TRAIN mask.
    - Validates every VALIDATION mask.
    - Counts all real class IDs.
    - Specifically checks Class 2 and Class 3.
    - Does NOT inspect TEST masks.
    - Does NOT train.
    - Does NOT modify MARIDA.
    - Does NOT create labels.
    - Does NOT create synthetic data.

OUTPUT:
    processed_data/step85_marida/
        step85_marida_full_train_validation_mask_decoder_fix.json

NO EXTRA OUTPUT FILES ARE CREATED.
======================================================================
"""

import os
import sys
import json
import zipfile
from collections import Counter

import numpy as np
import pandas as pd
import tifffile


# ======================================================================
# CONFIGURATION
# ======================================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MANIFEST_PATH = os.path.join(
    BASE_DIR,
    "processed_data",
    "step70_marida",
    "step70_marida_real_ml_tensor_batch_loader.csv"
)

MARIDA_ZIP = os.path.join(
    BASE_DIR,
    "datasets",
    "satellite_sargassum",
    "downloads",
    "MARIDA.zip"
)

OUTPUT_DIR = os.path.join(
    BASE_DIR,
    "processed_data",
    "step85_marida"
)

OUTPUT_JSON = os.path.join(
    OUTPUT_DIR,
    "step85_marida_full_train_validation_mask_decoder_fix.json"
)


EXPECTED_HEIGHT = 256
EXPECTED_WIDTH = 256

EXPECTED_CLASSES = set(range(16))

DENSE_SARGASSUM_CLASS = 2
SPARSE_SARGASSUM_CLASS = 3


# ======================================================================
# PRINT HELPERS
# ======================================================================

def line():
    print("=" * 70)


def section(title):
    print()
    line()
    print(title)
    line()


# ======================================================================
# MANIFEST COLUMN DETECTION
# ======================================================================

def detect_column(df, candidates, required_name):
    for column in candidates:
        if column in df.columns:
            return column

    raise RuntimeError(
        f"Required {required_name} column not found. "
        f"Available columns: {list(df.columns)}"
    )


# ======================================================================
# NORMALIZE ZIP MEMBER
# ======================================================================

def normalize_member(value):
    """
    Convert a manifest ZIP member value into a clean string.

    IMPORTANT:
    We deliberately reject numeric values.

    Step 82 failed with:
        TypeError: expected str, bytes or os.PathLike object, not int

    Step 84 proved the correct manifest value is a string.

    Therefore this function prevents accidental conversion of
    patch IDs / numeric columns into filesystem-like paths.
    """

    if value is None:
        return None

    if isinstance(value, float) and np.isnan(value):
        return None

    if not isinstance(value, str):
        return None

    value = value.strip()

    if not value:
        return None

    return value.replace("\\", "/")


# ======================================================================
# DECODE ONE MARIDA TIFF MASK
# ======================================================================

def decode_mask_from_zip(zip_file, member):
    """
    Decode one official MARIDA classification TIFF.

    This follows the method proven successful in STEP 84:

        zip.read()
            ->
        tifffile.TiffFile(BytesIO(raw_bytes))
            ->
        first page.asarray()
            ->
        ndarray
            ->
        integer mask
    """

    import io

    member = normalize_member(member)

    if member is None:
        raise TypeError(
            "classification_member is not a valid string"
        )

    if member not in zip_file.namelist():
        raise FileNotFoundError(
            f"ZIP member not found: {member}"
        )

    raw_bytes = zip_file.read(member)

    if not raw_bytes:
        raise ValueError(
            f"ZIP member is empty: {member}"
        )

    with tifffile.TiffFile(io.BytesIO(raw_bytes)) as tif:

        if len(tif.pages) < 1:
            raise ValueError(
                f"TIFF contains no pages: {member}"
            )

        page = tif.pages[0]

        array = page.asarray()

    if not isinstance(array, np.ndarray):
        raise TypeError(
            f"Decoded object is not ndarray: {type(array)}"
        )

    if array.ndim != 2:
        raise ValueError(
            f"Expected 2D mask, got shape {array.shape}"
        )

    if array.shape != (EXPECTED_HEIGHT, EXPECTED_WIDTH):
        raise ValueError(
            f"Unexpected mask shape {array.shape}; "
            f"expected {(EXPECTED_HEIGHT, EXPECTED_WIDTH)}"
        )

    if not np.all(np.isfinite(array)):
        raise ValueError(
            "Mask contains non-finite values"
        )

    integer_mask = array.astype(np.int32)

    return integer_mask


# ======================================================================
# MAIN
# ======================================================================

def main():

    section("SARGAWATCH STEP 85")
    print("MARIDA FULL TRAIN + VALIDATION MASK DECODER FIX")

    section("SCIENTIFIC SAFETY MODE")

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
    print("  ONLY TRAIN + VALIDATION MASKS WILL BE DECODED.")

    # ------------------------------------------------------------------
    # 1. INPUT CHECK
    # ------------------------------------------------------------------

    section("1. CHECKING INPUTS")

    if not os.path.isfile(MANIFEST_PATH):
        raise FileNotFoundError(
            f"Step 70 manifest not found:\n{MANIFEST_PATH}"
        )

    print(f"PASS: {MANIFEST_PATH}")

    if not os.path.isfile(MARIDA_ZIP):
        raise FileNotFoundError(
            f"MARIDA ZIP not found:\n{MARIDA_ZIP}"
        )

    print(f"PASS: {MARIDA_ZIP}")

    # ------------------------------------------------------------------
    # 2. LOAD MANIFEST
    # ------------------------------------------------------------------

    section("2. LOADING STEP 70 MANIFEST")

    df = pd.read_csv(MANIFEST_PATH)

    print(f"Manifest rows: {len(df)}")

    split_column = detect_column(
        df,
        ["split", "_normalized_split"],
        "split"
    )

    mask_column = detect_column(
        df,
        ["classification_member"],
        "classification member"
    )

    print(f"Detected split column : {split_column}")
    print(f"Detected mask column  : {mask_column}")

    # Normalize split ONLY for inspection.
    # This does not modify the original manifest.
    df["_step85_split"] = (
        df[split_column]
        .astype(str)
        .str.strip()
        .str.lower()
    )

    train_df = df[df["_step85_split"] == "train"].copy()
    validation_df = df[
        df["_step85_split"].isin(
            ["validation", "valid", "val"]
        )
    ].copy()

    test_df = df[df["_step85_split"] == "test"].copy()

    print()
    print(f"TRAIN patches       : {len(train_df)}")
    print(f"VALIDATION patches  : {len(validation_df)}")
    print(f"TEST patches        : {len(test_df)}")

    if len(train_df) != 694:
        print(
            f"WARNING: Expected 694 TRAIN patches, "
            f"found {len(train_df)}"
        )

    if len(validation_df) != 328:
        print(
            f"WARNING: Expected 328 VALIDATION patches, "
            f"found {len(validation_df)}"
        )

    if len(test_df) != 359:
        print(
            f"WARNING: Expected 359 TEST patches, "
            f"found {len(test_df)}"
        )

    print()
    print("SAFETY:")
    print("  TEST patches will NOT be decoded.")

    # ------------------------------------------------------------------
    # 3. PATCH ID SAFETY
    # ------------------------------------------------------------------

    section("3. SPLIT SAFETY CHECK")

    if "patch_id" in df.columns:

        train_ids = set(train_df["patch_id"].astype(str))
        validation_ids = set(
            validation_df["patch_id"].astype(str)
        )
        test_ids = set(test_df["patch_id"].astype(str))

        train_validation_overlap = (
            train_ids & validation_ids
        )

        train_test_overlap = (
            train_ids & test_ids
        )

        validation_test_overlap = (
            validation_ids & test_ids
        )

        print(
            f"TRAIN/VALIDATION overlap: "
            f"{len(train_validation_overlap)}"
        )

        print(
            f"TRAIN/TEST overlap: "
            f"{len(train_test_overlap)}"
        )

        print(
            f"VALIDATION/TEST overlap: "
            f"{len(validation_test_overlap)}"
        )

        if (
            train_validation_overlap
            or train_test_overlap
            or validation_test_overlap
        ):
            raise RuntimeError(
                "Split overlap detected. "
                "STEP 85 stopped for safety."
            )

        print("PASS: TRAIN / VALIDATION / TEST are disjoint.")

    # ------------------------------------------------------------------
    # 4. OPEN MARIDA ZIP
    # ------------------------------------------------------------------

    section("4. OPENING MARIDA ARCHIVE")

    with zipfile.ZipFile(MARIDA_ZIP, "r") as z:

        members = z.namelist()
        member_set = set(members)

        official_masks = [
            m for m in members
            if m.lower().endswith("_cl.tif")
        ]

        print(f"Archive members: {len(members)}")
        print(
            f"Official _cl.tif mask members: "
            f"{len(official_masks)}"
        )

        # --------------------------------------------------------------
        # Counters
        # --------------------------------------------------------------

        results = {
            "train": {
                "official": 0,
                "valid": 0,
                "invalid": 0,
                "missing": 0,
                "errors": Counter(),
                "class_pixels": Counter(),
                "sargassum_patches": 0,
                "dense_pixels": 0,
                "sparse_pixels": 0,
                "combined_pixels": 0,
            },
            "validation": {
                "official": 0,
                "valid": 0,
                "invalid": 0,
                "missing": 0,
                "errors": Counter(),
                "class_pixels": Counter(),
                "sargassum_patches": 0,
                "dense_pixels": 0,
                "sparse_pixels": 0,
                "combined_pixels": 0,
            },
        }

        # --------------------------------------------------------------
        # Decode function
        # --------------------------------------------------------------

        def process_split(split_name, split_df):

            section(
                f"5.{1 if split_name == 'train' else 2} "
                f"DECODING {split_name.upper()} MASKS"
            )

            state = results[split_name]

            total = len(split_df)

            for index, (_, row) in enumerate(
                split_df.iterrows(),
                start=1
            ):

                state["official"] += 1

                member = normalize_member(
                    row[mask_column]
                )

                try:

                    # --------------------------------------------------
                    # IMPORTANT SAFETY CHECK
                    # --------------------------------------------------

                    if member is None:
                        raise TypeError(
                            "classification_member is not a string"
                        )

                    # We only allow official classification TIFFs.
                    if not member.lower().endswith("_cl.tif"):
                        raise ValueError(
                            "classification_member is not "
                            "an official _cl.tif mask"
                        )

                    # --------------------------------------------------
                    # Exact ZIP membership
                    # --------------------------------------------------

                    if member not in member_set:
                        state["missing"] += 1
                        state["invalid"] += 1
                        state["errors"][
                            "missing_zip_member"
                        ] += 1
                        continue

                    # --------------------------------------------------
                    # Exact decoder proven by STEP 84
                    # --------------------------------------------------

                    mask = decode_mask_from_zip(
                        z,
                        member
                    )

                    # --------------------------------------------------
                    # Class values
                    # --------------------------------------------------

                    values, counts = np.unique(
                        mask,
                        return_counts=True
                    )

                    patch_has_sargassum = False

                    for value, count in zip(
                        values,
                        counts
                    ):

                        class_id = int(value)
                        pixel_count = int(count)

                        state["class_pixels"][
                            class_id
                        ] += pixel_count

                        if class_id == DENSE_SARGASSUM_CLASS:
                            state["dense_pixels"] += pixel_count
                            patch_has_sargassum = True

                        elif class_id == SPARSE_SARGASSUM_CLASS:
                            state["sparse_pixels"] += pixel_count
                            patch_has_sargassum = True

                    if patch_has_sargassum:
                        state["sargassum_patches"] += 1

                    state["combined_pixels"] = (
                        state["dense_pixels"]
                        + state["sparse_pixels"]
                    )

                    # --------------------------------------------------
                    # Class ID validation
                    # --------------------------------------------------

                    unexpected = [
                        int(v)
                        for v in values
                        if int(v) not in EXPECTED_CLASSES
                    ]

                    if unexpected:
                        state["errors"][
                            "unexpected_class_id"
                        ] += 1

                        state["invalid"] += 1
                        continue

                    # --------------------------------------------------
                    # Successful mask
                    # --------------------------------------------------

                    state["valid"] += 1

                except Exception as exc:

                    state["invalid"] += 1

                    error_name = (
                        f"{type(exc).__name__}: "
                        f"{str(exc)}"
                    )

                    state["errors"][
                        error_name
                    ] += 1

                # ------------------------------------------------------
                # Progress
                # ------------------------------------------------------

                if (
                    index == 1
                    or index % 50 == 0
                    or index == total
                ):
                    print(
                        f"Progress: {index}/{total}"
                    )

        # --------------------------------------------------------------
        # TRAIN
        # --------------------------------------------------------------

        process_split(
            "train",
            train_df
        )

        # --------------------------------------------------------------
        # VALIDATION
        # --------------------------------------------------------------

        process_split(
            "validation",
            validation_df
        )

        # --------------------------------------------------------------
        # IMPORTANT:
        # TEST IS NEVER PASSED TO process_split()
        # --------------------------------------------------------------

    # ==================================================================
    # 6. RESULTS
    # ==================================================================

    section(
        "6. MASK MAPPING + DECODING RESULTS"
    )

    for split_name in ["train", "validation"]:

        state = results[split_name]

        print()
        print(split_name.upper() + ":")

        print(
            f"  Official masks : "
            f"{state['official']}"
        )

        print(
            f"  Valid          : "
            f"{state['valid']}"
        )

        print(
            f"  Invalid        : "
            f"{state['invalid']}"
        )

        print(
            f"  Missing member : "
            f"{state['missing']}"
        )

    # ==================================================================
    # 7. CLASS DISTRIBUTION
    # ==================================================================

    section(
        "7. REAL TRAIN + VALIDATION CLASS DISTRIBUTION"
    )

    print(
        f"{'CLASS':<8}"
        f"{'NAME':<40}"
        f"{'TRAIN':>14}"
        f"{'VALIDATION':>16}"
    )

    print("-" * 78)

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

        train_count = results[
            "train"
        ]["class_pixels"].get(
            class_id,
            0
        )

        validation_count = results[
            "validation"
        ]["class_pixels"].get(
            class_id,
            0
        )

        print(
            f"{class_id:<8}"
            f"{class_names[class_id]:<40}"
            f"{train_count:>14,}"
            f"{validation_count:>16,}"
        )

    # ==================================================================
    # 8. SARGASSUM LABEL AVAILABILITY
    # ==================================================================

    section(
        "8. SARGASSUM LABEL AVAILABILITY"
    )

    for split_name in ["train", "validation"]:

        state = results[split_name]

        print()
        print(split_name.upper() + ":")

        print(
            "  Dense Sargassum (Class 2): "
            f"{state['dense_pixels']:,}"
        )

        print(
            "  Sparse Sargassum (Class 3): "
            f"{state['sparse_pixels']:,}"
        )

        print(
            "  Combined Sargassum       : "
            f"{state['combined_pixels']:,}"
        )

        print(
            "  Patches containing "
            f"Sargassum                 : "
            f"{state['sargassum_patches']}"
        )

    # ==================================================================
    # 9. ERROR SUMMARY
    # ==================================================================

    section(
        "9. DECODER ERROR SUMMARY"
    )

    total_errors = 0

    for split_name in ["train", "validation"]:

        state = results[split_name]

        print()
        print(split_name.upper() + ":")

        if not state["errors"]:
            print("  NONE")
        else:
            for error, count in state["errors"].most_common():
                print(
                    f"  {count:>6} : {error}"
                )
                total_errors += count

    # ==================================================================
    # 10. FINAL DIAGNOSIS
    # ==================================================================

    section("10. STEP 85 DIAGNOSIS")

    train_ok = (
        results["train"]["valid"] == len(train_df)
        and results["train"]["invalid"] == 0
        and results["train"]["missing"] == 0
    )

    validation_ok = (
        results["validation"]["valid"]
        == len(validation_df)
        and results["validation"]["invalid"] == 0
        and results["validation"]["missing"] == 0
    )

    dense_available = (
        results["train"]["dense_pixels"]
        + results["validation"]["dense_pixels"]
        > 0
    )

    sparse_available = (
        results["train"]["sparse_pixels"]
        + results["validation"]["sparse_pixels"]
        > 0
    )

    decoder_valid = train_ok and validation_ok

    if decoder_valid and dense_available and sparse_available:

        diagnosis = (
            "TRAIN_VALIDATION_MASK_DECODER_VALID"
        )

        print()
        print(
            "DIAGNOSIS:"
        )

        print(
            "  TRAIN + VALIDATION MASK DECODER IS VALID."
        )

        print()
        print(
            "PASS CONDITIONS:"
        )

        print(
            "  - All TRAIN masks decoded successfully."
        )

        print(
            "  - All VALIDATION masks decoded successfully."
        )

        print(
            "  - No missing mask members."
        )

        print(
            "  - Class 2 Dense Sargassum is present."
        )

        print(
            "  - Class 3 Sparse Sargassum is present."
        )

        print()
        print(
            "NEXT:"
        )

        print(
            "  Corrected TRAINING may now be performed "
            "using the validated decoder."
        )

    else:

        diagnosis = (
            "MARIDA_MASK_DECODER_OR_LABEL_AVAILABILITY_STILL_FAILING"
        )

        print()
        print(
            "DIAGNOSIS:"
        )

        print(
            "  TRAINING MUST NOT START."
        )

        if not train_ok:
            print(
                "  - TRAIN masks are still invalid."
            )

        if not validation_ok:
            print(
                "  - VALIDATION masks are still invalid."
            )

        if not dense_available:
            print(
                "  - Class 2 Dense Sargassum "
                "is not available."
            )

        if not sparse_available:
            print(
                "  - Class 3 Sparse Sargassum "
                "is not available."
            )

        print()
        print(
            "NEXT:"
        )

        print(
            "  Correct the remaining decoder/label "
            "availability issue before training."
        )

    # ==================================================================
    # 11. BUILD ONE DIAGNOSTIC OUTPUT
    # ==================================================================

    section(
        "11. SAVING STEP 85 RESULT"
    )

    os.makedirs(
        OUTPUT_DIR,
        exist_ok=True
    )

    def counter_to_dict(counter):
        return {
            str(k): int(v)
            for k, v in counter.items()
        }

    output = {
        "step": 85,
        "name": (
            "MARIDA FULL TRAIN + VALIDATION "
            "MASK DECODER FIX"
        ),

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
            "manifest": MANIFEST_PATH,
            "marida_zip": MARIDA_ZIP,
        },

        "split_counts": {
            "train": int(len(train_df)),
            "validation": int(len(validation_df)),
            "test": int(len(test_df)),
        },

        "train": {
            "official_masks": int(
                results["train"]["official"]
            ),
            "valid_masks": int(
                results["train"]["valid"]
            ),
            "invalid_masks": int(
                results["train"]["invalid"]
            ),
            "missing_members": int(
                results["train"]["missing"]
            ),
            "class_pixels": counter_to_dict(
                results["train"]["class_pixels"]
            ),
            "dense_sargassum_pixels": int(
                results["train"]["dense_pixels"]
            ),
            "sparse_sargassum_pixels": int(
                results["train"]["sparse_pixels"]
            ),
            "combined_sargassum_pixels": int(
                results["train"]["combined_pixels"]
            ),
            "sargassum_patches": int(
                results["train"]["sargassum_patches"]
            ),
            "errors": counter_to_dict(
                results["train"]["errors"]
            ),
        },

        "validation": {
            "official_masks": int(
                results["validation"]["official"]
            ),
            "valid_masks": int(
                results["validation"]["valid"]
            ),
            "invalid_masks": int(
                results["validation"]["invalid"]
            ),
            "missing_members": int(
                results["validation"]["missing"]
            ),
            "class_pixels": counter_to_dict(
                results["validation"]["class_pixels"]
            ),
            "dense_sargassum_pixels": int(
                results["validation"]["dense_pixels"]
            ),
            "sparse_sargassum_pixels": int(
                results["validation"]["sparse_pixels"]
            ),
            "combined_sargassum_pixels": int(
                results["validation"]["combined_pixels"]
            ),
            "sargassum_patches": int(
                results["validation"]["sargassum_patches"]
            ),
            "errors": counter_to_dict(
                results["validation"]["errors"]
            ),
        },

        "test": {
            "official_patches": int(len(test_df)),
            "decoded": 0,
            "used": False,
        },

        "diagnosis": diagnosis,

        "decoder_method": {
            "archive": "MARIDA.zip",
            "member_source": (
                "classification_member from Step 70 manifest"
            ),
            "member_type_required": "string",
            "mask_type": "official _cl.tif",
            "decoder": "tifffile.TiffFile",
            "page": 0,
            "expected_shape": [
                EXPECTED_HEIGHT,
                EXPECTED_WIDTH
            ],
            "integer_conversion": "int32",
        },

        "next_action": (
            "PROCEED_TO_CORRECTED_TRAINING"
            if decoder_valid
            and dense_available
            and sparse_available
            else
            "DO_NOT_TRAIN"
        ),
    }

    with open(
        OUTPUT_JSON,
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            output,
            f,
            indent=2
        )

    print(
        f"PASS: One diagnostic file created:"
    )

    print(
        OUTPUT_JSON
    )

    # ==================================================================
    # FINAL
    # ==================================================================

    section("STEP 85 COMPLETED")

    print(
        f"FINAL DIAGNOSIS:"
    )

    print(
        f"  {diagnosis}"
    )

    print()
    print(
        "TRAIN:"
    )

    print(
        f"  Valid masks              : "
        f"{results['train']['valid']}"
    )

    print(
        f"  Invalid masks            : "
        f"{results['train']['invalid']}"
    )

    print(
        f"  Class 2 Dense Sargassum  : "
        f"{results['train']['dense_pixels']:,}"
    )

    print(
        f"  Class 3 Sparse Sargassum : "
        f"{results['train']['sparse_pixels']:,}"
    )

    print()
    print(
        "VALIDATION:"
    )

    print(
        f"  Valid masks              : "
        f"{results['validation']['valid']}"
    )

    print(
        f"  Invalid masks            : "
        f"{results['validation']['invalid']}"
    )

    print(
        f"  Class 2 Dense Sargassum  : "
        f"{results['validation']['dense_pixels']:,}"
    )

    print(
        f"  Class 3 Sparse Sargassum : "
        f"{results['validation']['sparse_pixels']:,}"
    )

    print()
    print(
        "TEST DATA USED: 0"
    )

    print(
        "TRAINING PERFORMED: NO"
    )

    print(
        "MARIDA MODIFIED: NO"
    )

    if (
        decoder_valid
        and dense_available
        and sparse_available
    ):

        print()
        print(
            "NEXT:"
        )

        print(
            "  PROCEED TO CORRECTED MARIDA TRAINING."
        )

    else:

        print()
        print(
            "NEXT:"
        )

        print(
            "  DO NOT TRAIN."
        )

        print(
            "  Correct the remaining decoder/label issue."
        )


# ======================================================================
# ENTRY POINT
# ======================================================================

if __name__ == "__main__":

    try:
        main()

    except KeyboardInterrupt:

        print()
        print("STEP 85 INTERRUPTED BY USER.")
        sys.exit(1)

    except Exception as exc:

        print()
        line()
        print("STEP 85 FAILED")
        line()

        print(
            f"{type(exc).__name__}: {exc}"
        )

        sys.exit(1)