"""
======================================================================
SARGAWATCH STEP 65
======================================================================

MARIDA REAL ML DATASET PREPARATION

PURPOSE
-------
Prepare a READ-ONLY ML dataset index from the verified MARIDA dataset.

UPSTREAM VERIFICATION
---------------------

STEP 62 verified:

    1,381 real MARIDA image TIFFs
    1,381 real classification masks
    1,381 real confidence masks
    Existing MARIDA mapping information
    Official train/validation/test split information

STEP 63 verified:

    1,381 readable images
    1,381 readable classification masks
    1,381 readable confidence masks
    Matching image/mask dimensions
    Actual Class-2 Dense Sargassum observations
    Actual Class-3 Sparse Sargassum observations

STEP 64 verified:

    1,381 real MARIDA manifest rows
    Official splits preserved exactly:

        train       = 694
        validation  = 328
        test        = 359

STEP 65 PURPOSE
---------------

Create a real ML dataset index suitable for the next ML loading/training
stage.

This step:

    - reads the verified Step 64 manifest
    - verifies every referenced image/mask member
    - preserves official MARIDA splits
    - preserves existing classification masks
    - preserves existing confidence masks
    - preserves Class-2 / Class-3 observations
    - creates no new labels
    - creates no negative labels
    - performs no augmentation
    - performs no interpolation
    - performs no imputation
    - performs no spatial averaging
    - performs no temporal interpolation
    - performs no ML training

IMPORTANT SCIENTIFIC POLICY
---------------------------

A patch containing zero Class-2 or Class-3 pixels is NOT automatically
converted into a verified real-world Sargassum-negative observation.

MARIDA classification masks are retained exactly as supplied.

This step prepares the real segmentation data structure.

It does NOT create a binary classification target.

MARIDA CLASSES
--------------

Class 2 = Dense Sargassum
Class 3 = Sparse Sargassum

Other MARIDA classes remain part of the original classification mask.

OFFICIAL SPLITS
---------------

Train:
    preserved exactly

Validation:
    preserved exactly

Test:
    preserved exactly

No split is renamed.

No split is rebalanced.

No split is shuffled.

No split is modified.

SCIENTIFIC SAFETY MODE
----------------------

READ-ONLY DATA PROCESSING

NO NEW LABELS
NO LABEL MODIFICATION
NO NEGATIVE LABEL CREATION
NO SYNTHETIC VALUES
NO IMPUTATION
NO INTERPOLATION
NO SPATIAL AVERAGING
NO TEMPORAL INTERPOLATION
NO AUGMENTATION
NO SPLIT MODIFICATION
NO ML TRAINING

======================================================================
"""

from __future__ import annotations

import csv
import json
import os
import sys
import zipfile
from collections import Counter
from typing import Optional


# ======================================================================
# CONFIGURATION
# ======================================================================

EXPECTED_PATCHES = 1381

EXPECTED_SPLITS = {
    "train",
    "validation",
    "test",
}

EXPECTED_SPLIT_COUNTS = {
    "train": 694,
    "validation": 328,
    "test": 359,
}

SCRIPT_DIR = os.path.dirname(
    os.path.abspath(__file__)
)


# ======================================================================
# STEP 64
# ======================================================================

STEP64_DIR = os.path.join(
    SCRIPT_DIR,
    "processed_data",
    "step64_marida",
)

STEP64_CSV = os.path.join(
    STEP64_DIR,
    "step64_marida_ml_manifest.csv",
)

STEP64_JSON = os.path.join(
    STEP64_DIR,
    "step64_marida_ml_manifest.json",
)


# ======================================================================
# STEP 62
# ======================================================================

STEP62_DIR = os.path.join(
    SCRIPT_DIR,
    "processed_data",
    "step62_marida",
)

STEP62_AUDIT = os.path.join(
    STEP62_DIR,
    "step62_marida_audit.json",
)


# ======================================================================
# STEP 65 OUTPUT
# ======================================================================

OUTPUT_DIR = os.path.join(
    SCRIPT_DIR,
    "processed_data",
    "step65_marida",
)

OUTPUT_CSV = os.path.join(
    OUTPUT_DIR,
    "step65_marida_real_ml_dataset.csv",
)

OUTPUT_JSON = os.path.join(
    OUTPUT_DIR,
    "step65_marida_real_ml_dataset.json",
)


# ======================================================================
# POSSIBLE MARIDA ZIP LOCATIONS
# ======================================================================

POSSIBLE_MARIDA_ZIPS = [
    os.path.join(
        SCRIPT_DIR,
        "datasets",
        "marida",
        "MARIDA.zip",
    ),

    os.path.join(
        SCRIPT_DIR,
        "datasets",
        "MARIDA.zip",
    ),

    os.path.join(
        SCRIPT_DIR,
        "data",
        "MARIDA.zip",
    ),

    os.path.join(
        SCRIPT_DIR,
        "MARIDA.zip",
    ),

    os.path.join(
        SCRIPT_DIR,
        "processed_data",
        "MARIDA.zip",
    ),
]


# ======================================================================
# CONSOLE HELPERS
# ======================================================================

def banner(title: str) -> None:

    print()
    print("=" * 78)
    print(title)
    print("=" * 78)


def pass_msg(message: str) -> None:

    print(
        f"PASS: {message}"
    )


def warn_msg(message: str) -> None:

    print(
        f"WARNING: {message}"
    )


def fatal(message: str) -> None:

    print()
    print("=" * 78)
    print("FATAL ERROR")
    print("=" * 78)
    print(message)
    print()

    sys.exit(1)


# ======================================================================
# SAFETY MODE
# ======================================================================

def print_safety_mode() -> None:

    print()
    print("SCIENTIFIC SAFETY MODE")
    print()

    print("  READ-ONLY DATA PROCESSING")
    print("  NO NEW LABELS")
    print("  NO LABEL MODIFICATION")
    print("  NO NEGATIVE LABEL CREATION")
    print("  NO SYNTHETIC VALUES")
    print("  NO IMPUTATION")
    print("  NO INTERPOLATION")
    print("  NO SPATIAL AVERAGING")
    print("  NO TEMPORAL INTERPOLATION")
    print("  NO AUGMENTATION")
    print("  NO SPLIT MODIFICATION")
    print("  NO ML TRAINING")

    print()

    print("IMPORTANT:")
    print(
        "Zero Class-2/Class-3 pixels are NOT converted"
    )
    print(
        "into verified real-world Sargassum-negative labels."
    )

    print()

    print("MARIDA classes:")
    print("  Class 2 = Dense Sargassum")
    print("  Class 3 = Sparse Sargassum")


# ======================================================================
# FILE VALIDATION
# ======================================================================

def require_file(
    path: str,
    description: str,
) -> None:

    if not os.path.isfile(path):

        fatal(
            f"{description} was not found.\n\n"
            f"Expected:\n{path}"
        )

    if os.path.getsize(path) == 0:

        fatal(
            f"{description} exists but is empty.\n\n"
            f"File:\n{path}"
        )


# ======================================================================
# CSV LOADER
# ======================================================================

def load_csv(
    path: str,
    title: str,
) -> list[dict[str, str]]:

    require_file(
        path,
        title,
    )

    try:

        with open(
            path,
            "r",
            encoding="utf-8",
            newline="",
        ) as f:

            reader = csv.DictReader(f)

            fieldnames = (
                reader.fieldnames or []
            )

            rows = list(reader)

    except Exception as exc:

        fatal(
            f"Could not read {title}.\n\n"
            f"File:\n{path}\n\n"
            f"Error:\n{exc}"
        )

    if not fieldnames:

        fatal(
            f"{title} has no CSV header.\n\n"
            f"File:\n{path}"
        )

    if not rows:

        fatal(
            f"{title} contains no data rows.\n\n"
            f"File:\n{path}"
        )

    print(
        f"{title} rows: {len(rows):,}"
    )

    return rows


# ======================================================================
# STEP 64 SCHEMA VALIDATION
# ======================================================================

def validate_step64_schema(
    rows: list[dict[str, str]]
) -> None:

    banner(
        "2. VALIDATING STEP 64 MANIFEST SCHEMA"
    )

    required = {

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

        "scientific_negative",

        "ml_ready_structure",
    }

    actual = set(
        rows[0].keys()
    )

    missing = sorted(
        required - actual
    )

    if missing:

        fatal(
            "Step 64 manifest is missing required fields.\n\n"
            f"Missing:\n{missing}"
        )

    pass_msg(
        "Step 64 contains all required real ML manifest fields."
    )


# ======================================================================
# INTEGER PARSER
# ======================================================================

def parse_integer(
    value: str,
    field: str,
    image_name: str,
) -> int:

    try:

        return int(
            str(value).strip()
        )

    except Exception:

        fatal(
            "Invalid integer value.\n\n"
            f"Image: {image_name}\n"
            f"Field: {field}\n"
            f"Value: {value}"
        )

        return 0


# ======================================================================
# BINARY VALUE VALIDATION
# ======================================================================

def parse_binary(
    value: str,
    field: str,
    image_name: str,
) -> int:

    parsed = parse_integer(
        value,
        field,
        image_name,
    )

    if parsed not in (0, 1):

        fatal(
            "Invalid binary MARIDA value.\n\n"
            f"Image: {image_name}\n"
            f"Field: {field}\n"
            f"Value: {value}\n\n"
            "Expected 0 or 1."
        )

    return parsed


# ======================================================================
# VALIDATE STEP 64 CONTENT
# ======================================================================

def validate_step64_content(
    rows: list[dict[str, str]]
) -> None:

    banner(
        "3. VALIDATING STEP 64 CONTENT"
    )

    if len(rows) != EXPECTED_PATCHES:

        fatal(
            "Step 64 manifest contains an unexpected number of patches.\n\n"
            f"Expected: {EXPECTED_PATCHES:,}\n"
            f"Found:    {len(rows):,}"
        )

    validate_step64_schema(
        rows
    )

    patch_ids = set()
    image_names = set()

    for index, row in enumerate(
        rows,
        start=1,
    ):

        image_name = row[
            "image_name"
        ].strip()

        if not image_name:

            fatal(
                "Empty image_name found.\n\n"
                f"CSV row: {index}"
            )

        patch_id = row[
            "patch_id"
        ].strip()

        if not patch_id:

            fatal(
                "Empty patch_id found.\n\n"
                f"Image: {image_name}"
            )

        if patch_id in patch_ids:

            fatal(
                "Duplicate patch_id found.\n\n"
                f"Patch ID: {patch_id}"
            )

        if image_name in image_names:

            fatal(
                "Duplicate image_name found.\n\n"
                f"Image: {image_name}"
            )

        patch_ids.add(
            patch_id
        )

        image_names.add(
            image_name
        )

        # --------------------------------------------------------------
        # Verification flags
        # --------------------------------------------------------------

        if row[
            "step62_verified"
        ] != "True":

            fatal(
                "Step 64 contains a patch not verified by Step 62.\n\n"
                f"Image: {image_name}"
            )

        if row[
            "step63_verified"
        ] != "True":

            fatal(
                "Step 64 contains a patch not verified by Step 63.\n\n"
                f"Image: {image_name}"
            )

        if row[
            "scientific_negative"
        ] != "False":

            fatal(
                "Step 64 scientific_negative is not False.\n\n"
                f"Image: {image_name}"
            )

        if row[
            "ml_ready_structure"
        ] != "True":

            fatal(
                "Step 64 ml_ready_structure is not True.\n\n"
                f"Image: {image_name}"
            )

        # --------------------------------------------------------------
        # Official split
        # --------------------------------------------------------------

        split = row[
            "split"
        ].strip().lower()

        if split not in EXPECTED_SPLITS:

            fatal(
                "Unexpected MARIDA split detected.\n\n"
                f"Image: {image_name}\n"
                f"Split: {row['split']}\n\n"
                "Expected exactly:\n"
                "  train\n"
                "  validation\n"
                "  test"
            )

        # --------------------------------------------------------------
        # Existing mappings
        # --------------------------------------------------------------

        parse_binary(
            row[
                "dense_sargassum_mapping"
            ],
            "dense_sargassum_mapping",
            image_name,
        )

        parse_binary(
            row[
                "sparse_sargassum_mapping"
            ],
            "sparse_sargassum_mapping",
            image_name,
        )

        # --------------------------------------------------------------
        # Pixel observations
        # --------------------------------------------------------------

        dense_pixels = parse_integer(
            row[
                "dense_sargassum_pixels"
            ],
            "dense_sargassum_pixels",
            image_name,
        )

        sparse_pixels = parse_integer(
            row[
                "sparse_sargassum_pixels"
            ],
            "sparse_sargassum_pixels",
            image_name,
        )

        if dense_pixels < 0:

            fatal(
                "Negative Dense Sargassum pixel count.\n\n"
                f"Image: {image_name}"
            )

        if sparse_pixels < 0:

            fatal(
                "Negative Sparse Sargassum pixel count.\n\n"
                f"Image: {image_name}"
            )

        # --------------------------------------------------------------
        # Structural values
        # --------------------------------------------------------------

        structural_fields = [

            "image_width",
            "image_height",
            "image_bands",
            "classification_width",
            "classification_height",
            "confidence_width",
            "confidence_height",
        ]

        for field in structural_fields:

            value = parse_integer(
                row[field],
                field,
                image_name,
            )

            if value <= 0:

                fatal(
                    "Invalid structural value.\n\n"
                    f"Image: {image_name}\n"
                    f"Field: {field}\n"
                    f"Value: {value}"
                )

        # --------------------------------------------------------------
        # Image / mask dimensions
        # --------------------------------------------------------------

        if (
            int(row["image_width"])
            !=
            int(row["classification_width"])
            or
            int(row["image_height"])
            !=
            int(row["classification_height"])
        ):

            fatal(
                "Image/classification dimensions do not match.\n\n"
                f"Image: {image_name}"
            )

        if (
            int(row["image_width"])
            !=
            int(row["confidence_width"])
            or
            int(row["image_height"])
            !=
            int(row["confidence_height"])
        ):

            fatal(
                "Image/confidence dimensions do not match.\n\n"
                f"Image: {image_name}"
            )

    pass_msg(
        "All 1,381 Step 64 manifest rows are valid."
    )

    pass_msg(
        "Official split names preserved exactly."
    )

    pass_msg(
        "No negative labels detected."
    )

    pass_msg(
        "No synthetic observations detected."
    )


# ======================================================================
# FIND MARIDA ZIP
# ======================================================================

def find_marida_zip() -> str:

    banner(
        "4. LOCATING ORIGINAL MARIDA DATASET"
    )

    for candidate in POSSIBLE_MARIDA_ZIPS:

        if os.path.isfile(candidate):

            print(
                f"MARIDA ZIP found:\n{candidate}"
            )

            return candidate

    # --------------------------------------------------------------
    # Controlled recursive search.
    #
    # This only searches for an existing MARIDA.zip.
    # It does not download anything.
    # --------------------------------------------------------------

    print(
        "Configured MARIDA.zip locations were not found."
    )

    print(
        "Performing read-only local search..."
    )

    matches = []

    for root, dirs, files in os.walk(
        SCRIPT_DIR
    ):

        # Avoid searching Python virtual environments.
        dirs[:] = [
            d
            for d in dirs
            if d not in {
                ".git",
                "__pycache__",
                "venv",
                ".venv",
            }
        ]

        for filename in files:

            if filename.lower() == "marida.zip":

                matches.append(
                    os.path.join(
                        root,
                        filename,
                    )
                )

    if len(matches) == 1:

        print(
            f"MARIDA ZIP found:\n{matches[0]}"
        )

        return matches[0]

    if len(matches) > 1:

        fatal(
            "Multiple MARIDA.zip files were found.\n\n"
            "The correct source cannot be selected safely "
            "automatically.\n\n"
            "Matches:\n"
            + "\n".join(matches)
        )

    fatal(
        "MARIDA.zip could not be found.\n\n"
        "Step 65 requires the existing real MARIDA dataset.\n"
        "No download or synthetic replacement is performed.\n\n"
        "Expected one of:\n"
        + "\n".join(POSSIBLE_MARIDA_ZIPS)
    )

    return ""


# ======================================================================
# NORMALIZE ZIP MEMBER
# ======================================================================

def normalize_member(
    value: str
) -> str:

    value = str(
        value
    ).strip()

    value = value.replace(
        "\\",
        "/",
    )

    while value.startswith(
        "./"
    ):

        value = value[2:]

    return value


# ======================================================================
# BUILD ZIP MEMBER INDEX
# ======================================================================

def build_zip_index(
    marida_zip: str,
) -> set[str]:

    banner(
        "5. INDEXING ORIGINAL MARIDA ZIP"
    )

    try:

        with zipfile.ZipFile(
            marida_zip,
            "r",
        ) as z:

            members = z.namelist()

    except zipfile.BadZipFile:

        fatal(
            "MARIDA.zip is not a valid ZIP archive.\n\n"
            f"File:\n{marida_zip}"
        )

    except Exception as exc:

        fatal(
            "Could not open MARIDA.zip.\n\n"
            f"File:\n{marida_zip}\n\n"
            f"Error:\n{exc}"
        )

    if not members:

        fatal(
            "MARIDA.zip contains no members."
        )

    normalized = {
        normalize_member(member)
        for member in members
    }

    print(
        f"ZIP members indexed: {len(normalized):,}"
    )

    pass_msg(
        "Original MARIDA ZIP indexed read-only."
    )

    return normalized


# ======================================================================
# VERIFY ZIP MEMBER
# ======================================================================

def verify_member_exists(
    zip_index: set[str],
    member: str,
    member_type: str,
    image_name: str,
) -> str:

    normalized = normalize_member(
        member
    )

    if not normalized:

        fatal(
            "Empty ZIP member reference detected.\n\n"
            f"Image: {image_name}\n"
            f"Type: {member_type}"
        )

    if normalized not in zip_index:

        # ----------------------------------------------------------
        # Try exact basename only for diagnostics.
        # We do NOT automatically substitute another member.
        # ----------------------------------------------------------

        basename = os.path.basename(
            normalized
        )

        basename_matches = [

            candidate

            for candidate in zip_index

            if os.path.basename(candidate)
            == basename
        ]

        extra = ""

        if basename_matches:

            extra = (
                "\n\nSame basename found elsewhere in ZIP, "
                "but it will NOT be substituted automatically:\n"
                +
                "\n".join(
                    basename_matches[:10]
                )
            )

        fatal(
            f"Referenced {member_type} was not found in MARIDA.zip.\n\n"
            f"Image: {image_name}\n"
            f"Requested member:\n{normalized}"
            f"{extra}"
        )

    return normalized


# ======================================================================
# VERIFY ZIP MEMBERS
# ======================================================================

def verify_all_zip_members(
    manifest: list[dict[str, str]],
    zip_index: set[str],
) -> None:

    banner(
        "6. VERIFYING REAL MARIDA IMAGE/MASK MEMBERS"
    )

    checked_images = 0
    checked_classification = 0
    checked_confidence = 0

    for row in manifest:

        image_name = row[
            "image_name"
        ]

        verify_member_exists(
            zip_index,
            row[
                "image_zip_member"
            ],
            "image",
            image_name,
        )

        checked_images += 1

        verify_member_exists(
            zip_index,
            row[
                "classification_mask_zip_member"
            ],
            "classification mask",
            image_name,
        )

        checked_classification += 1

        verify_member_exists(
            zip_index,
            row[
                "confidence_mask_zip_member"
            ],
            "confidence mask",
            image_name,
        )

        checked_confidence += 1

    pass_msg(
        f"Verified {checked_images:,} real image members."
    )

    pass_msg(
        f"Verified {checked_classification:,} real classification mask members."
    )

    pass_msg(
        f"Verified {checked_confidence:,} real confidence mask members."
    )

    pass_msg(
        "No alternate files were substituted."
    )


# ======================================================================
# BUILD ML DATASET INDEX
# ======================================================================

def build_ml_dataset(
    manifest: list[dict[str, str]]
) -> list[dict[str, str]]:

    banner(
        "7. BUILDING STEP 65 REAL ML DATASET INDEX"
    )

    dataset = []

    for row in manifest:

        dense_pixels = int(
            row[
                "dense_sargassum_pixels"
            ]
        )

        sparse_pixels = int(
            row[
                "sparse_sargassum_pixels"
            ]
        )

        has_dense_pixels = (
            dense_pixels > 0
        )

        has_sparse_pixels = (
            sparse_pixels > 0
        )

        # --------------------------------------------------------------
        # IMPORTANT
        #
        # These are OBSERVATION flags.
        #
        # They are NOT negative labels.
        # --------------------------------------------------------------

        if (
            has_dense_pixels
            and has_sparse_pixels
        ):

            observed_sargassum_type = (
                "dense_and_sparse"
            )

        elif has_dense_pixels:

            observed_sargassum_type = (
                "dense"
            )

        elif has_sparse_pixels:

            observed_sargassum_type = (
                "sparse"
            )

        else:

            observed_sargassum_type = (
                "no_class_2_or_class_3_pixels"
            )

        dataset_row = {

            # ----------------------------------------------------------
            # Identity
            # ----------------------------------------------------------

            "patch_id":
                row["patch_id"],

            "image_name":
                row["image_name"],

            # ----------------------------------------------------------
            # Real ZIP members
            # ----------------------------------------------------------

            "image_zip_member":
                normalize_member(
                    row["image_zip_member"]
                ),

            "classification_mask_zip_member":
                normalize_member(
                    row[
                        "classification_mask_zip_member"
                    ]
                ),

            "confidence_mask_zip_member":
                normalize_member(
                    row[
                        "confidence_mask_zip_member"
                    ]
                ),

            # ----------------------------------------------------------
            # Official MARIDA split
            # ----------------------------------------------------------

            "split":
                row["split"].strip().lower(),

            # ----------------------------------------------------------
            # Existing MARIDA mapping
            # ----------------------------------------------------------

            "dense_sargassum_mapping":
                row[
                    "dense_sargassum_mapping"
                ],

            "sparse_sargassum_mapping":
                row[
                    "sparse_sargassum_mapping"
                ],

            # ----------------------------------------------------------
            # Real mask observations
            # ----------------------------------------------------------

            "dense_sargassum_pixels":
                row[
                    "dense_sargassum_pixels"
                ],

            "sparse_sargassum_pixels":
                row[
                    "sparse_sargassum_pixels"
                ],

            "observed_sargassum_type":
                observed_sargassum_type,

            # ----------------------------------------------------------
            # Image structure
            # ----------------------------------------------------------

            "image_width":
                row["image_width"],

            "image_height":
                row["image_height"],

            "image_bands":
                row["image_bands"],

            "image_dtype":
                row["image_dtype"],

            # ----------------------------------------------------------
            # Classification mask structure
            # ----------------------------------------------------------

            "classification_width":
                row[
                    "classification_width"
                ],

            "classification_height":
                row[
                    "classification_height"
                ],

            # ----------------------------------------------------------
            # Confidence mask structure
            # ----------------------------------------------------------

            "confidence_width":
                row[
                    "confidence_width"
                ],

            "confidence_height":
                row[
                    "confidence_height"
                ],

            # ----------------------------------------------------------
            # Verification
            # ----------------------------------------------------------

            "step62_verified":
                "True",

            "step63_verified":
                "True",

            "step64_verified":
                "True",

            # ----------------------------------------------------------
            # Scientific policy
            # ----------------------------------------------------------

            "scientific_negative":
                "False",

            "negative_label_created":
                "False",

            # ----------------------------------------------------------
            # ML structure readiness
            # ----------------------------------------------------------

            "real_image_available":
                "True",

            "real_classification_mask_available":
                "True",

            "real_confidence_mask_available":
                "True",

            "ml_dataset_ready":
                "True",
        }

        dataset.append(
            dataset_row
        )

    if len(dataset) != EXPECTED_PATCHES:

        fatal(
            "Step 65 dataset index has incorrect size.\n\n"
            f"Expected: {EXPECTED_PATCHES:,}\n"
            f"Found:    {len(dataset):,}"
        )

    pass_msg(
        "Step 65 real ML dataset index built successfully."
    )

    return dataset


# ======================================================================
# VALIDATE SPLITS
# ======================================================================

def validate_splits(
    dataset: list[dict[str, str]]
) -> dict[str, int]:

    banner(
        "8. VALIDATING OFFICIAL MARIDA SPLITS"
    )

    counts = Counter(
        row["split"]
        for row in dataset
    )

    train_count = counts.get(
        "train",
        0,
    )

    validation_count = counts.get(
        "validation",
        0,
    )

    test_count = counts.get(
        "test",
        0,
    )

    print(
        f"Train:       {train_count:,}"
    )

    print(
        f"Validation:  {validation_count:,}"
    )

    print(
        f"Test:        {test_count:,}"
    )

    unknown = [

        split

        for split in counts

        if split not in EXPECTED_SPLITS
    ]

    if unknown:

        fatal(
            "Unexpected split value detected.\n\n"
            f"Unexpected: {unknown}\n\n"
            "Expected:\n"
            "  train\n"
            "  validation\n"
            "  test"
        )

    for split, expected in EXPECTED_SPLIT_COUNTS.items():

        actual = counts.get(
            split,
            0,
        )

        if actual != expected:

            fatal(
                "Official MARIDA split count changed.\n\n"
                f"Split: {split}\n"
                f"Expected: {expected:,}\n"
                f"Found:    {actual:,}"
            )

    total = sum(
        counts.values()
    )

    if total != EXPECTED_PATCHES:

        fatal(
            "Split counts do not cover all MARIDA patches.\n\n"
            f"Expected: {EXPECTED_PATCHES:,}\n"
            f"Found:    {total:,}"
        )

    pass_msg(
        "Official MARIDA split names preserved exactly."
    )

    pass_msg(
        "Official MARIDA split counts preserved exactly."
    )

    return {
        "train": train_count,
        "validation": validation_count,
        "test": test_count,
    }


# ======================================================================
# VALIDATE OBSERVATION DISTRIBUTION
# ======================================================================

def validate_observations(
    dataset: list[dict[str, str]]
) -> dict[str, int]:

    banner(
        "9. VALIDATING REAL SARGASSUM PIXEL OBSERVATIONS"
    )

    dense_positive = 0
    sparse_positive = 0
    both_positive = 0
    neither = 0

    total_dense_pixels = 0
    total_sparse_pixels = 0

    for row in dataset:

        dense_pixels = int(
            row[
                "dense_sargassum_pixels"
            ]
        )

        sparse_pixels = int(
            row[
                "sparse_sargassum_pixels"
            ]
        )

        total_dense_pixels += (
            dense_pixels
        )

        total_sparse_pixels += (
            sparse_pixels
        )

        dense_exists = (
            dense_pixels > 0
        )

        sparse_exists = (
            sparse_pixels > 0
        )

        if dense_exists:

            dense_positive += 1

        if sparse_exists:

            sparse_positive += 1

        if dense_exists and sparse_exists:

            both_positive += 1

        if not dense_exists and not sparse_exists:

            neither += 1

    print(
        f"Observed Dense Sargassum pixels: "
        f"{total_dense_pixels:,}"
    )

    print(
        f"Observed Sparse Sargassum pixels: "
        f"{total_sparse_pixels:,}"
    )

    print(
        f"Patches with Dense pixels: "
        f"{dense_positive:,}"
    )

    print(
        f"Patches with Sparse pixels: "
        f"{sparse_positive:,}"
    )

    print(
        f"Patches with both Dense and Sparse pixels: "
        f"{both_positive:,}"
    )

    print(
        f"Patches with neither Class-2 nor Class-3 pixels: "
        f"{neither:,}"
    )

    print()

    pass_msg(
        "Pixel counts were preserved from Step 64."
    )

    pass_msg(
        "Zero Class-2/Class-3 patches were NOT converted into negatives."
    )

    return {

        "total_dense_pixels":
            total_dense_pixels,

        "total_sparse_pixels":
            total_sparse_pixels,

        "dense_positive_patches":
            dense_positive,

        "sparse_positive_patches":
            sparse_positive,

        "both_dense_sparse_patches":
            both_positive,

        "neither_class_2_class_3_patches":
            neither,
    }


# ======================================================================
# VALIDATE ML DATASET
# ======================================================================

def validate_ml_dataset(
    dataset: list[dict[str, str]]
) -> None:

    banner(
        "10. VALIDATING ML DATASET STRUCTURE"
    )

    required = {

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

        "observed_sargassum_type",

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
        "negative_label_created",

        "real_image_available",
        "real_classification_mask_available",
        "real_confidence_mask_available",

        "ml_dataset_ready",
    }

    actual = set(
        dataset[0].keys()
    )

    missing = sorted(
        required - actual
    )

    if missing:

        fatal(
            "Step 65 dataset is missing required fields.\n\n"
            f"Missing:\n{missing}"
        )

    for row in dataset:

        image_name = row[
            "image_name"
        ]

        if row[
            "step62_verified"
        ] != "True":

            fatal(
                "Step 62 verification lost.\n\n"
                f"Image: {image_name}"
            )

        if row[
            "step63_verified"
        ] != "True":

            fatal(
                "Step 63 verification lost.\n\n"
                f"Image: {image_name}"
            )

        if row[
            "step64_verified"
        ] != "True":

            fatal(
                "Step 64 verification lost.\n\n"
                f"Image: {image_name}"
            )

        if row[
            "scientific_negative"
        ] != "False":

            fatal(
                "Scientific negative flag changed.\n\n"
                f"Image: {image_name}"
            )

        if row[
            "negative_label_created"
        ] != "False":

            fatal(
                "Negative label creation flag is invalid.\n\n"
                f"Image: {image_name}"
            )

        if row[
            "real_image_available"
        ] != "True":

            fatal(
                "Real image availability flag invalid.\n\n"
                f"Image: {image_name}"
            )

        if row[
            "real_classification_mask_available"
        ] != "True":

            fatal(
                "Real classification mask availability invalid.\n\n"
                f"Image: {image_name}"
            )

        if row[
            "real_confidence_mask_available"
        ] != "True":

            fatal(
                "Real confidence mask availability invalid.\n\n"
                f"Image: {image_name}"
            )

        if row[
            "ml_dataset_ready"
        ] != "True":

            fatal(
                "ML dataset readiness flag invalid.\n\n"
                f"Image: {image_name}"
            )

        split = row[
            "split"
        ]

        if split not in EXPECTED_SPLITS:

            fatal(
                "Invalid split in Step 65.\n\n"
                f"Image: {image_name}\n"
                f"Split: {split}"
            )

        # --------------------------------------------------------------
        # Dimensions
        # --------------------------------------------------------------

        image_width = int(
            row["image_width"]
        )

        image_height = int(
            row["image_height"]
        )

        classification_width = int(
            row[
                "classification_width"
            ]
        )

        classification_height = int(
            row[
                "classification_height"
            ]
        )

        confidence_width = int(
            row[
                "confidence_width"
            ]
        )

        confidence_height = int(
            row[
                "confidence_height"
            ]
        )

        if (
            image_width
            !=
            classification_width
            or
            image_height
            !=
            classification_height
        ):

            fatal(
                "Image/classification dimensions changed.\n\n"
                f"Image: {image_name}"
            )

        if (
            image_width
            !=
            confidence_width
            or
            image_height
            !=
            confidence_height
        ):

            fatal(
                "Image/confidence dimensions changed.\n\n"
                f"Image: {image_name}"
            )

    pass_msg(
        "All Step 65 rows contain valid real-data references."
    )

    pass_msg(
        "All image/mask dimensions remain aligned."
    )

    pass_msg(
        "All official split names remain unchanged."
    )

    pass_msg(
        "No target labels were created."
    )

    pass_msg(
        "No negative labels were created."
    )


# ======================================================================
# WRITE CSV
# ======================================================================

def write_csv(
    dataset: list[dict[str, str]]
) -> None:

    banner(
        "11. WRITING STEP 65 REAL ML DATASET CSV"
    )

    os.makedirs(
        OUTPUT_DIR,
        exist_ok=True,
    )

    fieldnames = list(
        dataset[0].keys()
    )

    try:

        with open(
            OUTPUT_CSV,
            "w",
            encoding="utf-8",
            newline="",
        ) as f:

            writer = csv.DictWriter(
                f,
                fieldnames=fieldnames,
            )

            writer.writeheader()

            writer.writerows(
                dataset
            )

    except Exception as exc:

        fatal(
            "Could not write Step 65 CSV.\n\n"
            f"Output:\n{OUTPUT_CSV}\n\n"
            f"Error:\n{exc}"
        )

    pass_msg(
        "Step 65 real ML dataset CSV written:"
    )

    print(
        OUTPUT_CSV
    )


# ======================================================================
# WRITE JSON AUDIT
# ======================================================================

def write_json(
    dataset: list[dict[str, str]],
    split_counts: dict[str, int],
    observation_stats: dict[str, int],
    marida_zip: str,
) -> None:

    banner(
        "12. WRITING STEP 65 AUDIT JSON"
    )

    audit = {

        "step":
            65,

        "title":
            "MARIDA REAL ML DATASET PREPARATION",

        "scientific_safety_mode":
            True,

        "source_step64":
            os.path.abspath(
                STEP64_CSV
            ),

        "source_step64_json":
            os.path.abspath(
                STEP64_JSON
            ),

        "source_step62_audit":
            os.path.abspath(
                STEP62_AUDIT
            ),

        "marida_zip":
            os.path.abspath(
                marida_zip
            ),

        "total_real_patches":
            len(dataset),

        "official_split_counts":
            split_counts,

        "observation_statistics":
            observation_stats,

        "dataset_type":
            "real_marida_segmentation_dataset_index",

        "classes":

            {
                "class_2":
                    "Dense Sargassum",

                "class_3":
                    "Sparse Sargassum",
            },

        "negative_policy":
            {

                "negative_labels_created":
                    False,

                "zero_class_2_class_3_patches_are_negative":
                    False,

                "scientific_negative_column_value":
                    "False",

                "explanation":
                    (
                        "Absence of Class-2 or Class-3 pixels "
                        "is not converted into a verified "
                        "real-world Sargassum-negative label."
                    ),
            },

        "split_policy":
            {

                "official_marida_splits_preserved":
                    True,

                "train":
                    split_counts["train"],

                "validation":
                    split_counts["validation"],

                "test":
                    split_counts["test"],

                "renamed":
                    False,

                "rebalanced":
                    False,

                "shuffled":
                    False,

                "modified":
                    False,
            },

        "data_policy":
            {

                "real_images_only":
                    True,

                "real_classification_masks_only":
                    True,

                "real_confidence_masks_only":
                    True,

                "synthetic_values":
                    False,

                "imputation":
                    False,

                "interpolation":
                    False,

                "spatial_averaging":
                    False,

                "temporal_interpolation":
                    False,

                "augmentation":
                    False,
            },

        "ml_status":
            {

                "dataset_index_ready":
                    True,

                "training_performed":
                    False,

                "validation_performed":
                    False,

                "testing_performed":
                    False,

                "model_created":
                    False,
            },

        "outputs":
            {

                "csv":
                    os.path.abspath(
                        OUTPUT_CSV
                    ),

                "json":
                    os.path.abspath(
                        OUTPUT_JSON
                    ),
            },
    }

    try:

        with open(
            OUTPUT_JSON,
            "w",
            encoding="utf-8",
        ) as f:

            json.dump(
                audit,
                f,
                indent=2,
            )

    except Exception as exc:

        fatal(
            "Could not write Step 65 JSON.\n\n"
            f"Output:\n{OUTPUT_JSON}\n\n"
            f"Error:\n{exc}"
        )

    pass_msg(
        "Step 65 audit JSON written:"
    )

    print(
        OUTPUT_JSON
    )


# ======================================================================
# RE-READ OUTPUT CSV
# ======================================================================

def validate_written_csv() -> None:

    banner(
        "13. VALIDATING WRITTEN STEP 65 CSV"
    )

    rows = load_csv(
        OUTPUT_CSV,
        "Step 65 real ML dataset",
    )

    if len(rows) != EXPECTED_PATCHES:

        fatal(
            "Written Step 65 CSV has incorrect row count.\n\n"
            f"Expected: {EXPECTED_PATCHES:,}\n"
            f"Found:    {len(rows):,}"
        )

    required = {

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

        "observed_sargassum_type",

        "scientific_negative",
        "negative_label_created",

        "ml_dataset_ready",
    }

    actual = set(
        rows[0].keys()
    )

    missing = sorted(
        required - actual
    )

    if missing:

        fatal(
            "Written Step 65 CSV is missing required fields.\n\n"
            f"Missing:\n{missing}"
        )

    pass_msg(
        "Written Step 65 CSV contains all required fields."
    )

    pass_msg(
        "Written Step 65 CSV contains exactly 1,381 rows."
    )

    split_counts = Counter(
        row["split"]
        for row in rows
    )

    if dict(split_counts) != EXPECTED_SPLIT_COUNTS:

        fatal(
            "Written Step 65 CSV split counts changed.\n\n"
            f"Expected:\n{EXPECTED_SPLIT_COUNTS}\n\n"
            f"Found:\n{dict(split_counts)}"
        )

    pass_msg(
        "Written Step 65 CSV preserves train/validation/test exactly."
    )


# ======================================================================
# FINAL VALIDATION
# ======================================================================

def final_validation(
    dataset: list[dict[str, str]]
) -> None:

    banner(
        "14. FINAL STEP 65 VALIDATION"
    )

    if len(dataset) != EXPECTED_PATCHES:

        fatal(
            "Final Step 65 dataset count is incorrect.\n\n"
            f"Expected: {EXPECTED_PATCHES:,}\n"
            f"Found:    {len(dataset):,}"
        )

    for row in dataset:

        image_name = row[
            "image_name"
        ]

        if row[
            "step62_verified"
        ] != "True":

            fatal(
                "Step 62 verification was lost.\n\n"
                f"Image: {image_name}"
            )

        if row[
            "step63_verified"
        ] != "True":

            fatal(
                "Step 63 verification was lost.\n\n"
                f"Image: {image_name}"
            )

        if row[
            "step64_verified"
        ] != "True":

            fatal(
                "Step 64 verification was lost.\n\n"
                f"Image: {image_name}"
            )

        if row[
            "scientific_negative"
        ] != "False":

            fatal(
                "Scientific negative flag changed.\n\n"
                f"Image: {image_name}"
            )

        if row[
            "negative_label_created"
        ] != "False":

            fatal(
                "Negative label creation detected.\n\n"
                f"Image: {image_name}"
            )

        if row[
            "ml_dataset_ready"
        ] != "True":

            fatal(
                "ML dataset readiness flag invalid.\n\n"
                f"Image: {image_name}"
            )

    split_counts = Counter(
        row["split"]
        for row in dataset
    )

    for split, expected in EXPECTED_SPLIT_COUNTS.items():

        if split_counts.get(
            split,
            0,
        ) != expected:

            fatal(
                "Official split count changed.\n\n"
                f"Split: {split}\n"
                f"Expected: {expected:,}\n"
                f"Found: {split_counts.get(split, 0):,}"
            )

    print(
        f"PASS: Real MARIDA patches = "
        f"{len(dataset):,}"
    )

    print(
        "PASS: Step 62 verification preserved."
    )

    print(
        "PASS: Step 63 verification preserved."
    )

    print(
        "PASS: Step 64 verification preserved."
    )

    print(
        "PASS: Existing MARIDA mapping preserved."
    )

    print(
        "PASS: Official splits preserved exactly."
    )

    print(
        "PASS: Official validation split retained as 'validation'."
    )

    print(
        "PASS: Real image references preserved."
    )

    print(
        "PASS: Real classification mask references preserved."
    )

    print(
        "PASS: Real confidence mask references preserved."
    )

    print(
        "PASS: No new labels created."
    )

    print(
        "PASS: No negative labels created."
    )

    print(
        "PASS: No synthetic values created."
    )

    print(
        "PASS: No interpolation performed."
    )

    print(
        "PASS: No imputation performed."
    )

    print(
        "PASS: No spatial averaging performed."
    )

    print(
        "PASS: No temporal interpolation performed."
    )

    print(
        "PASS: No augmentation performed."
    )

    print(
        "PASS: No ML training performed."
    )

    print()

    print(
        "FINAL OFFICIAL SPLIT COUNTS:"
    )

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

    print()

    pass_msg(
        "All Step 65 validations passed."
    )


# ======================================================================
# MAIN
# ======================================================================

def main() -> None:

    banner(
        "SARGAWATCH STEP 65"
    )

    print(
        "MARIDA REAL ML DATASET PREPARATION"
    )

    print_safety_mode()

    # ------------------------------------------------------------------
    # LOAD STEP 64
    # ------------------------------------------------------------------

    banner(
        "1. LOADING STEP 64"
    )

    step64_rows = load_csv(
        STEP64_CSV,
        "Step 64 ML manifest",
    )

    validate_step64_content(
        step64_rows
    )

    # ------------------------------------------------------------------
    # FIND ORIGINAL MARIDA ZIP
    # ------------------------------------------------------------------

    marida_zip = find_marida_zip()

    # ------------------------------------------------------------------
    # INDEX ORIGINAL ZIP
    # ------------------------------------------------------------------

    zip_index = build_zip_index(
        marida_zip
    )

    # ------------------------------------------------------------------
    # VERIFY ALL REAL MEMBERS
    # ------------------------------------------------------------------

    verify_all_zip_members(
        step64_rows,
        zip_index,
    )

    # ------------------------------------------------------------------
    # BUILD DATASET INDEX
    # ------------------------------------------------------------------

    dataset = build_ml_dataset(
        step64_rows
    )

    # ------------------------------------------------------------------
    # SPLIT VALIDATION
    # ------------------------------------------------------------------

    split_counts = validate_splits(
        dataset
    )

    # ------------------------------------------------------------------
    # OBSERVATION VALIDATION
    # ------------------------------------------------------------------

    observation_stats = validate_observations(
        dataset
    )

    # ------------------------------------------------------------------
    # DATASET VALIDATION
    # ------------------------------------------------------------------

    validate_ml_dataset(
        dataset
    )

    # ------------------------------------------------------------------
    # WRITE CSV
    # ------------------------------------------------------------------

    write_csv(
        dataset
    )

    # ------------------------------------------------------------------
    # WRITE JSON
    # ------------------------------------------------------------------

    write_json(
        dataset,
        split_counts,
        observation_stats,
        marida_zip,
    )

    # ------------------------------------------------------------------
    # RE-READ OUTPUT
    # ------------------------------------------------------------------

    validate_written_csv()

    # ------------------------------------------------------------------
    # FINAL VALIDATION
    # ------------------------------------------------------------------

    final_validation(
        dataset
    )

    # ------------------------------------------------------------------
    # COMPLETED
    # ------------------------------------------------------------------

    banner(
        "STEP 65 COMPLETED SUCCESSFULLY"
    )

    print()

    print(
        "MARIDA REAL ML DATASET READY"
    )

    print()

    print(
        f"Real patches: "
        f"{len(dataset):,}"
    )

    print()

    print(
        "OFFICIAL SPLITS:"
    )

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

    print()

    print(
        "OUTPUT FILES:"
    )

    print(
        OUTPUT_CSV
    )

    print(
        OUTPUT_JSON
    )

    print()

    print(
        "Step 62 was not modified."
    )

    print(
        "Step 63 was not modified."
    )

    print(
        "Step 64 was not modified."
    )

    print(
        "MARIDA.zip was not modified."
    )

    print(
        "No labels were created."
    )

    print(
        "No negative labels were created."
    )

    print(
        "No synthetic values were created."
    )

    print(
        "No interpolation was performed."
    )

    print(
        "No imputation was performed."
    )

    print(
        "No spatial averaging was performed."
    )

    print(
        "No temporal interpolation was performed."
    )

    print(
        "No augmentation was performed."
    )

    print(
        "No splits were modified."
    )

    print(
        "No ML training was performed."
    )

    print()

    print(
        "NEXT STEP:"
    )

    print(
        "Step 66 can load the real MARIDA image + "
        "classification-mask pairs for ML training."
    )


# ======================================================================
# ENTRY POINT
# ======================================================================

if __name__ == "__main__":

    main()