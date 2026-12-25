
"""
======================================================================
SARGAWATCH STEP 64
======================================================================

MARIDA REAL ML PATCH MANIFEST

PURPOSE
-------
Build a READ-ONLY ML manifest from the already verified MARIDA
dataset.

UPSTREAM VERIFICATION
---------------------

STEP 62 verified:

    1,381 real image TIFFs
    1,381 real classification masks
    1,381 real confidence masks
    Existing MARIDA mapping information
    Official train/validation/test split preserved

STEP 63 verified:

    1,381 readable images
    1,381 readable classification masks
    1,381 readable confidence masks
    1,381 matching dimensions

    Actual Class-2 Dense Sargassum pixel observations
    Actual Class-3 Sparse Sargassum pixel observations

    Existing Class-2 mapping information
    Existing Class-3 mapping information

STEP 64 PURPOSE
---------------

Create one ML manifest row per real MARIDA image patch.

The manifest contains:

    patch ID
    image name
    image ZIP member
    classification mask ZIP member
    confidence mask ZIP member
    official split

    existing Dense Sargassum mapping
    existing Sparse Sargassum mapping

    actual Dense Sargassum pixel count
    actual Sparse Sargassum pixel count

    image dimensions
    image band count
    image dtype

    classification dimensions
    confidence dimensions

    verification flags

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
NO SPLIT MODIFICATION
NO ML TRAINING

IMPORTANT
---------

A patch without Class-2 or Class-3 pixels is NOT considered a
verified real-world Sargassum-negative observation.

This step does NOT convert absence of annotation into a negative.

MARIDA mapping information remains existing dataset information.

OFFICIAL SPLITS
---------------

MARIDA official split values are preserved EXACTLY as supplied.

Expected official values:

    train
    validation
    test

IMPORTANT:

    "validation" is the official MARIDA split name.

    Step 64 must NOT rename it to "val".

    Step 64 must NOT modify, rebalance, shuffle, or recreate
    the official split.

======================================================================
"""

from __future__ import annotations

import csv
import json
import os
import sys
from collections import Counter


# ======================================================================
# CONFIGURATION
# ======================================================================

EXPECTED_PATCHES = 1381

SCRIPT_DIR = os.path.dirname(
    os.path.abspath(__file__)
)


# ======================================================================
# OFFICIAL MARIDA SPLIT VALUES
# ======================================================================
#
# IMPORTANT:
#
# The source data contains:
#
#     train
#     validation
#     test
#
# "validation" must NOT be changed to "val".
#
# These are validation values only. The original source values are
# preserved exactly in the final manifest.
#
# ======================================================================

OFFICIAL_SPLITS = {
    "train",
    "validation",
    "test",
}


# ======================================================================
# STEP 62
# ======================================================================

STEP62_DIR = os.path.join(
    SCRIPT_DIR,
    "processed_data",
    "step62_marida",
)

STEP62_INDEX = os.path.join(
    STEP62_DIR,
    "step62_marida_patch_index.csv",
)

STEP62_AUDIT = os.path.join(
    STEP62_DIR,
    "step62_marida_audit.json",
)


# ======================================================================
# STEP 63
# ======================================================================

STEP63_DIR = os.path.join(
    SCRIPT_DIR,
    "processed_data",
    "step63_marida",
)

STEP63_CSV = os.path.join(
    STEP63_DIR,
    "step63_marida_patch_content_audit.csv",
)

STEP63_JSON = os.path.join(
    STEP63_DIR,
    "step63_marida_patch_content_audit.json",
)


# ======================================================================
# STEP 64 OUTPUT
# ======================================================================

OUTPUT_DIR = os.path.join(
    SCRIPT_DIR,
    "processed_data",
    "step64_marida",
)

OUTPUT_CSV = os.path.join(
    OUTPUT_DIR,
    "step64_marida_ml_manifest.csv",
)

OUTPUT_JSON = os.path.join(
    OUTPUT_DIR,
    "step64_marida_ml_manifest.json",
)


# ======================================================================
# ACTUAL STEP 63 FIELD NAMES
# ======================================================================

STEP63_DENSE_PIXEL_FIELD = (
    "class_2_dense_sargassum_pixels"
)

STEP63_SPARSE_PIXEL_FIELD = (
    "class_3_sparse_sargassum_pixels"
)

STEP63_DENSE_MAPPING_FIELD = (
    "mapping_dense_sargassum"
)

STEP63_SPARSE_MAPPING_FIELD = (
    "mapping_sparse_sargassum"
)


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
    print("  NO SPLIT MODIFICATION")
    print("  NO ML TRAINING")

    print()
    print("IMPORTANT:")
    print(
        "Absence of Sargassum annotation is NOT treated"
    )
    print(
        "as a verified real-world Sargassum-negative observation."
    )

    print()
    print("MARIDA classes:")
    print("  Class 2 = Dense Sargassum")
    print("  Class 3 = Sparse Sargassum")

    print()
    print("OFFICIAL MARIDA SPLITS:")
    print("  train")
    print("  validation")
    print("  test")

    print()
    print(
        "Official split values will be preserved exactly."
    )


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
# STEP 62 VALIDATION
# ======================================================================

def validate_step62(
    rows: list[dict[str, str]]
) -> None:

    banner(
        "2. VALIDATING STEP 62 INDEX"
    )

    if len(rows) != EXPECTED_PATCHES:

        fatal(
            "Step 62 patch count is incorrect.\n\n"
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

        "class_1",

        "class_2_dense_sargassum",

        "class_3_sparse_sargassum",

        "class_4",

        "class_5",

        "class_6",

        "class_7",

        "class_8",

        "class_9",

        "class_10",

        "class_11",

        "class_12",

        "class_13",

        "class_14",

        "class_15",
    }

    actual = set(
        rows[0].keys()
    )

    missing = sorted(
        required - actual
    )

    if missing:

        fatal(
            "Step 62 index is missing required columns.\n\n"
            f"Missing:\n{missing}"
        )

    # --------------------------------------------------------------
    # Validate all required values.
    # --------------------------------------------------------------

    for index, row in enumerate(
        rows,
        start=1,
    ):

        for field in required:

            value = row.get(field)

            if (
                value is None
                or
                str(value).strip() == ""
            ):

                fatal(
                    "Step 62 contains a missing value.\n\n"
                    f"CSV row: {index}\n"
                    f"Field: {field}"
                )

    pass_msg(
        "Step 62 index contains the required real MARIDA fields."
    )


# ======================================================================
# INTEGER VALIDATION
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
# BINARY MAPPING VALIDATION
# ======================================================================

def parse_binary_mapping(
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
            "Invalid MARIDA mapping value.\n\n"
            f"Image: {image_name}\n"
            f"Field: {field}\n"
            f"Value: {value}\n\n"
            "Expected 0 or 1."
        )

    return parsed


# ======================================================================
# SPLIT VALIDATION
# ======================================================================

def validate_official_split(
    split_value: str,
    source: str,
    image_name: str,
) -> str:

    split = str(
        split_value
    ).strip()

    if not split:

        fatal(
            "Empty official MARIDA split detected.\n\n"
            f"Source: {source}\n"
            f"Image: {image_name}"
        )

    if split not in OFFICIAL_SPLITS:

        fatal(
            "Unexpected MARIDA split value detected.\n\n"
            f"Source: {source}\n"
            f"Image: {image_name}\n"
            f"Unexpected split: {split}\n\n"
            "Expected official MARIDA values:\n"
            "  train\n"
            "  validation\n"
            "  test\n\n"
            "The source split has NOT been modified."
        )

    return split


# ======================================================================
# STEP 63 FIELD VALIDATION
# ======================================================================

def validate_step63_fields(
    rows: list[dict[str, str]]
) -> None:

    banner(
        "3A. VALIDATING STEP 63 FIELD SCHEMA"
    )

    actual = set(
        rows[0].keys()
    )

    required = {

        "image_name",

        "split",

        "status",

        "image_readable",

        "classification_readable",

        "confidence_readable",

        "image_width",

        "image_height",

        "image_bands",

        "image_dtype",

        "classification_width",

        "classification_height",

        "confidence_width",

        "confidence_height",

        STEP63_DENSE_PIXEL_FIELD,

        STEP63_SPARSE_PIXEL_FIELD,

        STEP63_DENSE_MAPPING_FIELD,

        STEP63_SPARSE_MAPPING_FIELD,
    }

    missing = sorted(
        required - actual
    )

    if missing:

        fatal(
            "Step 63 audit is missing required fields.\n\n"
            f"Missing:\n{missing}\n\n"
            "The actual Step 63 field names expected by "
            "Step 64 are:\n\n"
            f"  {STEP63_DENSE_PIXEL_FIELD}\n"
            f"  {STEP63_SPARSE_PIXEL_FIELD}\n"
            f"  {STEP63_DENSE_MAPPING_FIELD}\n"
            f"  {STEP63_SPARSE_MAPPING_FIELD}"
        )

    pass_msg(
        "Step 63 contains the expected real Class-2/Class-3 fields."
    )


# ======================================================================
# STEP 63 VALIDATION
# ======================================================================

def validate_step63(
    rows: list[dict[str, str]]
) -> None:

    banner(
        "3. VALIDATING STEP 63 CONTENT AUDIT"
    )

    if len(rows) != EXPECTED_PATCHES:

        fatal(
            "Step 63 audit does not contain 1,381 rows.\n\n"
            f"Expected: {EXPECTED_PATCHES:,}\n"
            f"Found:    {len(rows):,}"
        )

    validate_step63_fields(
        rows
    )

    failed_rows = []

    for index, row in enumerate(
        rows,
        start=1,
    ):

        image_name = row.get(
            "image_name",
            "",
        )

        if not image_name:

            fatal(
                "Step 63 contains an empty image_name.\n\n"
                f"CSV row: {index}"
            )

        # --------------------------------------------------------------
        # Official split validation
        # --------------------------------------------------------------

        validate_official_split(
            row["split"],
            "Step 63",
            image_name,
        )

        # --------------------------------------------------------------
        # Status validation
        # --------------------------------------------------------------

        if row["status"] != "PASS":

            failed_rows.append(
                image_name
            )

        if row["image_readable"] != "True":

            failed_rows.append(
                image_name
            )

        if row["classification_readable"] != "True":

            failed_rows.append(
                image_name
            )

        if row["confidence_readable"] != "True":

            failed_rows.append(
                image_name
            )

        # --------------------------------------------------------------
        # Actual Class-2 pixel observations
        # --------------------------------------------------------------

        dense_pixels = parse_integer(
            row[
                STEP63_DENSE_PIXEL_FIELD
            ],
            STEP63_DENSE_PIXEL_FIELD,
            image_name,
        )

        # --------------------------------------------------------------
        # Actual Class-3 pixel observations
        # --------------------------------------------------------------

        sparse_pixels = parse_integer(
            row[
                STEP63_SPARSE_PIXEL_FIELD
            ],
            STEP63_SPARSE_PIXEL_FIELD,
            image_name,
        )

        if dense_pixels < 0:

            fatal(
                "Negative Class-2 pixel count detected.\n\n"
                f"Image: {image_name}\n"
                f"Value: {dense_pixels}"
            )

        if sparse_pixels < 0:

            fatal(
                "Negative Class-3 pixel count detected.\n\n"
                f"Image: {image_name}\n"
                f"Value: {sparse_pixels}"
            )

        # --------------------------------------------------------------
        # Existing mapping information
        # --------------------------------------------------------------

        parse_binary_mapping(
            row[
                STEP63_DENSE_MAPPING_FIELD
            ],
            STEP63_DENSE_MAPPING_FIELD,
            image_name,
        )

        parse_binary_mapping(
            row[
                STEP63_SPARSE_MAPPING_FIELD
            ],
            STEP63_SPARSE_MAPPING_FIELD,
            image_name,
        )

        # --------------------------------------------------------------
        # Dimensions
        # --------------------------------------------------------------

        image_width = parse_integer(
            row["image_width"],
            "image_width",
            image_name,
        )

        image_height = parse_integer(
            row["image_height"],
            "image_height",
            image_name,
        )

        image_bands = parse_integer(
            row["image_bands"],
            "image_bands",
            image_name,
        )

        classification_width = parse_integer(
            row["classification_width"],
            "classification_width",
            image_name,
        )

        classification_height = parse_integer(
            row["classification_height"],
            "classification_height",
            image_name,
        )

        confidence_width = parse_integer(
            row["confidence_width"],
            "confidence_width",
            image_name,
        )

        confidence_height = parse_integer(
            row["confidence_height"],
            "confidence_height",
            image_name,
        )

        if image_width <= 0:

            fatal(
                "Invalid image width.\n\n"
                f"Image: {image_name}\n"
                f"Width: {image_width}"
            )

        if image_height <= 0:

            fatal(
                "Invalid image height.\n\n"
                f"Image: {image_name}\n"
                f"Height: {image_height}"
            )

        if image_bands <= 0:

            fatal(
                "Invalid image band count.\n\n"
                f"Image: {image_name}\n"
                f"Bands: {image_bands}"
            )

        if classification_width <= 0:

            fatal(
                "Invalid classification width.\n\n"
                f"Image: {image_name}"
            )

        if classification_height <= 0:

            fatal(
                "Invalid classification height.\n\n"
                f"Image: {image_name}"
            )

        if confidence_width <= 0:

            fatal(
                "Invalid confidence width.\n\n"
                f"Image: {image_name}"
            )

        if confidence_height <= 0:

            fatal(
                "Invalid confidence height.\n\n"
                f"Image: {image_name}"
            )

        # --------------------------------------------------------------
        # Image/classification dimensions
        # --------------------------------------------------------------

        if (
            image_width != classification_width
            or
            image_height != classification_height
        ):

            fatal(
                "Image and classification dimensions do not match.\n\n"
                f"Image: {image_name}\n"
                f"Image: {image_width} x {image_height}\n"
                f"Classification: "
                f"{classification_width} x "
                f"{classification_height}"
            )

        # --------------------------------------------------------------
        # Image/confidence dimensions
        # --------------------------------------------------------------

        if (
            image_width != confidence_width
            or
            image_height != confidence_height
        ):

            fatal(
                "Image and confidence dimensions do not match.\n\n"
                f"Image: {image_name}\n"
                f"Image: {image_width} x {image_height}\n"
                f"Confidence: "
                f"{confidence_width} x "
                f"{confidence_height}"
            )

    if failed_rows:

        unique_failures = list(
            dict.fromkeys(
                failed_rows
            )
        )

        fatal(
            "Step 63 contains failed or unreadable patches.\n\n"
            f"Failure count: "
            f"{len(unique_failures):,}\n"
            f"Examples: "
            f"{unique_failures[:10]}"
        )

    pass_msg(
        "All 1,381 Step 63 content audits are PASS."
    )

    print(
        "PASS: Required Class-2 and Class-3 observations are present."
    )

    print(
        "PASS: Existing mapping fields are present."
    )

    print(
        "PASS: Image/mask dimensions are valid."
    )

    print(
        "PASS: Official MARIDA split values are valid."
    )


# ======================================================================
# BUILD MANIFEST
# ======================================================================

def build_manifest(
    step62_rows: list[dict[str, str]],
    step63_rows: list[dict[str, str]],
) -> list[dict[str, str]]:

    banner(
        "4. BUILDING REAL MARIDA ML MANIFEST"
    )

    # ------------------------------------------------------------------
    # Build Step 63 lookup
    # ------------------------------------------------------------------

    step63_by_image: dict[
        str,
        dict[str, str]
    ] = {}

    for row in step63_rows:

        image_name = row["image_name"]

        if image_name in step63_by_image:

            fatal(
                "Duplicate image name detected in Step 63.\n\n"
                f"Image: {image_name}"
            )

        step63_by_image[
            image_name
        ] = row

    # ------------------------------------------------------------------
    # Build manifest
    # ------------------------------------------------------------------

    manifest: list[
        dict[str, str]
    ] = []

    for row62 in step62_rows:

        image_name = row62["image_name"]

        if image_name not in step63_by_image:

            fatal(
                "Step 62 patch is missing from Step 63 audit.\n\n"
                f"Image: {image_name}"
            )

        row63 = step63_by_image[
            image_name
        ]

        # --------------------------------------------------------------
        # Official split preservation
        # --------------------------------------------------------------

        step62_split = validate_official_split(
            row62["split"],
            "Step 62",
            image_name,
        )

        step63_split = validate_official_split(
            row63["split"],
            "Step 63",
            image_name,
        )

        if step62_split != step63_split:

            fatal(
                "Official split mismatch between "
                "Step 62 and Step 63.\n\n"
                f"Image: {image_name}\n"
                f"Step 62: {step62_split}\n"
                f"Step 63: {step63_split}"
            )

        # --------------------------------------------------------------
        # Existing Step 62 MARIDA mappings
        #
        # These are existing dataset information.
        # They are NOT newly generated labels.
        # --------------------------------------------------------------

        dense_mapping = parse_binary_mapping(
            row62[
                "class_2_dense_sargassum"
            ],
            "class_2_dense_sargassum",
            image_name,
        )

        sparse_mapping = parse_binary_mapping(
            row62[
                "class_3_sparse_sargassum"
            ],
            "class_3_sparse_sargassum",
            image_name,
        )

        # --------------------------------------------------------------
        # Cross-check Step 63 mapping values.
        # --------------------------------------------------------------

        step63_dense_mapping = parse_binary_mapping(
            row63[
                STEP63_DENSE_MAPPING_FIELD
            ],
            STEP63_DENSE_MAPPING_FIELD,
            image_name,
        )

        step63_sparse_mapping = parse_binary_mapping(
            row63[
                STEP63_SPARSE_MAPPING_FIELD
            ],
            STEP63_SPARSE_MAPPING_FIELD,
            image_name,
        )

        if dense_mapping != step63_dense_mapping:

            fatal(
                "Dense Sargassum mapping mismatch between "
                "Step 62 and Step 63.\n\n"
                f"Image: {image_name}\n"
                f"Step 62: {dense_mapping}\n"
                f"Step 63: {step63_dense_mapping}"
            )

        if sparse_mapping != step63_sparse_mapping:

            fatal(
                "Sparse Sargassum mapping mismatch between "
                "Step 62 and Step 63.\n\n"
                f"Image: {image_name}\n"
                f"Step 62: {sparse_mapping}\n"
                f"Step 63: {step63_sparse_mapping}"
            )

        # --------------------------------------------------------------
        # Actual Class-2 mask observation
        # --------------------------------------------------------------

        dense_pixels = parse_integer(
            row63[
                STEP63_DENSE_PIXEL_FIELD
            ],
            STEP63_DENSE_PIXEL_FIELD,
            image_name,
        )

        # --------------------------------------------------------------
        # Actual Class-3 mask observation
        # --------------------------------------------------------------

        sparse_pixels = parse_integer(
            row63[
                STEP63_SPARSE_PIXEL_FIELD
            ],
            STEP63_SPARSE_PIXEL_FIELD,
            image_name,
        )

        if dense_pixels < 0:

            fatal(
                "Negative Dense Sargassum pixel count detected.\n\n"
                f"Image: {image_name}"
            )

        if sparse_pixels < 0:

            fatal(
                "Negative Sparse Sargassum pixel count detected.\n\n"
                f"Image: {image_name}"
            )

        # --------------------------------------------------------------
        # IMPORTANT:
        #
        # We do NOT create a binary ML target.
        #
        # Existing MARIDA mapping is retained as supplied.
        #
        # Pixel counts are observations from the real classification
        # mask.
        #
        # Zero pixel count does NOT become a negative label.
        # --------------------------------------------------------------

        manifest_row = {

            "patch_id":
                row62["patch_id"],

            "image_name":
                image_name,

            "image_zip_member":
                row62[
                    "image_zip_member"
                ],

            "classification_mask_zip_member":
                row62[
                    "classification_mask_zip_member"
                ],

            "confidence_mask_zip_member":
                row62[
                    "confidence_mask_zip_member"
                ],

            # IMPORTANT:
            # Preserve "validation" exactly.
            "split":
                step62_split,

            # ----------------------------------------------------------
            # Existing MARIDA mapping
            # ----------------------------------------------------------

            "dense_sargassum_mapping":
                str(dense_mapping),

            "sparse_sargassum_mapping":
                str(sparse_mapping),

            # ----------------------------------------------------------
            # Real mask observations
            # ----------------------------------------------------------

            "dense_sargassum_pixels":
                str(dense_pixels),

            "sparse_sargassum_pixels":
                str(sparse_pixels),

            # ----------------------------------------------------------
            # Image structure
            # ----------------------------------------------------------

            "image_width":
                row63["image_width"],

            "image_height":
                row63["image_height"],

            "image_bands":
                row63["image_bands"],

            "image_dtype":
                row63["image_dtype"],

            # ----------------------------------------------------------
            # Classification structure
            # ----------------------------------------------------------

            "classification_width":
                row63[
                    "classification_width"
                ],

            "classification_height":
                row63[
                    "classification_height"
                ],

            # ----------------------------------------------------------
            # Confidence structure
            # ----------------------------------------------------------

            "confidence_width":
                row63[
                    "confidence_width"
                ],

            "confidence_height":
                row63[
                    "confidence_height"
                ],

            # ----------------------------------------------------------
            # Verification flags
            # ----------------------------------------------------------

            "step62_verified":
                "True",

            "step63_verified":
                "True",

            # ----------------------------------------------------------
            # Scientific negative policy
            # ----------------------------------------------------------

            "scientific_negative":
                "False",

            # ----------------------------------------------------------
            # Structure readiness
            # ----------------------------------------------------------

            "ml_ready_structure":
                "True",
        }

        manifest.append(
            manifest_row
        )

    # ------------------------------------------------------------------
    # Final count
    # ------------------------------------------------------------------

    if len(manifest) != EXPECTED_PATCHES:

        fatal(
            "Incorrect ML manifest size.\n\n"
            f"Expected: {EXPECTED_PATCHES:,}\n"
            f"Found:    {len(manifest):,}"
        )

    pass_msg(
        "Real MARIDA ML manifest built successfully."
    )

    return manifest


# ======================================================================
# VALIDATE OFFICIAL SPLITS
# ======================================================================

def validate_splits(
    manifest: list[dict[str, str]]
) -> dict[str, int]:

    banner(
        "5. VALIDATING OFFICIAL MARIDA SPLITS"
    )

    counts = Counter(
        row["split"]
        for row in manifest
    )

    # --------------------------------------------------------------
    # Expected official MARIDA split names
    # --------------------------------------------------------------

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

    # --------------------------------------------------------------
    # Detect unexpected values
    # --------------------------------------------------------------

    unknown = sorted(
        split
        for split in counts
        if split not in OFFICIAL_SPLITS
    )

    if unknown:

        fatal(
            "Unexpected split value detected.\n\n"
            f"Unexpected: {unknown}\n\n"
            "Expected official MARIDA split values:\n"
            "  train\n"
            "  validation\n"
            "  test"
        )

    # --------------------------------------------------------------
    # Count coverage
    # --------------------------------------------------------------

    total = sum(
        counts.values()
    )

    if total != EXPECTED_PATCHES:

        fatal(
            "Official split counts do not cover all patches.\n\n"
            f"Expected: {EXPECTED_PATCHES:,}\n"
            f"Found:    {total:,}"
        )

    # --------------------------------------------------------------
    # Every official split must exist
    # --------------------------------------------------------------

    if train_count == 0:

        fatal(
            "No MARIDA train patches were found."
        )

    if validation_count == 0:

        fatal(
            "No MARIDA validation patches were found."
        )

    if test_count == 0:

        fatal(
            "No MARIDA test patches were found."
        )

    # --------------------------------------------------------------
    # Expected result from current verified data
    #
    # The exact counts are not hard-coded because Step 62 is the
    # authoritative source.
    # --------------------------------------------------------------

    pass_msg(
        "All 1,381 patches belong to an official MARIDA split."
    )

    pass_msg(
        "Official split names preserved exactly: "
        "train / validation / test."
    )

    return dict(counts)


# ======================================================================
# VALIDATE UNIQUENESS
# ======================================================================

def validate_uniqueness(
    manifest: list[dict[str, str]]
) -> None:

    banner(
        "6. VALIDATING PATCH UNIQUENESS"
    )

    patch_ids = [
        row["patch_id"]
        for row in manifest
    ]

    image_names = [
        row["image_name"]
        for row in manifest
    ]

    image_members = [
        row["image_zip_member"]
        for row in manifest
    ]

    classification_members = [
        row["classification_mask_zip_member"]
        for row in manifest
    ]

    confidence_members = [
        row["confidence_mask_zip_member"]
        for row in manifest
    ]

    if len(set(patch_ids)) != len(
        patch_ids
    ):

        fatal(
            "Duplicate patch_id values detected."
        )

    if len(set(image_names)) != len(
        image_names
    ):

        fatal(
            "Duplicate image_name values detected."
        )

    if len(set(image_members)) != len(
        image_members
    ):

        fatal(
            "Duplicate image ZIP members detected."
        )

    if len(
        set(classification_members)
    ) != len(
        classification_members
    ):

        fatal(
            "Duplicate classification mask ZIP members detected."
        )

    if len(
        set(confidence_members)
    ) != len(
        confidence_members
    ):

        fatal(
            "Duplicate confidence mask ZIP members detected."
        )

    pass_msg(
        "Patch IDs, image names, image members, "
        "classification members, and confidence members "
        "are unique."
    )


# ======================================================================
# VALIDATE MANIFEST CONTENT
# ======================================================================

def validate_manifest_content(
    manifest: list[dict[str, str]]
) -> None:

    banner(
        "7. VALIDATING MANIFEST CONTENT"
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

    if not manifest:

        fatal(
            "Manifest is empty."
        )

    actual = set(
        manifest[0].keys()
    )

    missing = sorted(
        required - actual
    )

    if missing:

        fatal(
            "Final manifest is missing required fields.\n\n"
            f"Missing:\n{missing}"
        )

    for index, row in enumerate(
        manifest,
        start=1,
    ):

        image_name = row[
            "image_name"
        ]

        # --------------------------------------------------------------
        # Official split
        # --------------------------------------------------------------

        validate_official_split(
            row["split"],
            "Step 64 manifest",
            image_name,
        )

        # --------------------------------------------------------------
        # Verification flags
        # --------------------------------------------------------------

        if row[
            "step62_verified"
        ] != "True":

            fatal(
                "Patch is not verified by Step 62.\n\n"
                f"Image: {image_name}"
            )

        if row[
            "step63_verified"
        ] != "True":

            fatal(
                "Patch is not verified by Step 63.\n\n"
                f"Image: {image_name}"
            )

        if row[
            "scientific_negative"
        ] != "False":

            fatal(
                "Scientific negative flag is not False.\n\n"
                f"Image: {image_name}"
            )

        if row[
            "ml_ready_structure"
        ] != "True":

            fatal(
                "ML-ready structure flag is not True.\n\n"
                f"Image: {image_name}"
            )

        # --------------------------------------------------------------
        # Mapping
        # --------------------------------------------------------------

        parse_binary_mapping(
            row[
                "dense_sargassum_mapping"
            ],
            "dense_sargassum_mapping",
            image_name,
        )

        parse_binary_mapping(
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
                "Negative dense pixel count detected.\n\n"
                f"Image: {image_name}"
            )

        if sparse_pixels < 0:

            fatal(
                "Negative sparse pixel count detected.\n\n"
                f"Image: {image_name}"
            )

        # --------------------------------------------------------------
        # Structural dimensions
        # --------------------------------------------------------------

        fields_to_validate = [

            "image_width",

            "image_height",

            "image_bands",

            "classification_width",

            "classification_height",

            "confidence_width",

            "confidence_height",
        ]

        for field in fields_to_validate:

            value = parse_integer(
                row[field],
                field,
                image_name,
            )

            if value <= 0:

                fatal(
                    "Invalid non-positive structural value.\n\n"
                    f"Image: {image_name}\n"
                    f"Field: {field}\n"
                    f"Value: {value}"
                )

        # --------------------------------------------------------------
        # Dimensions must remain aligned
        # --------------------------------------------------------------

        if (
            int(row["image_width"])
            != int(row["classification_width"])
            or
            int(row["image_height"])
            != int(row["classification_height"])
        ):

            fatal(
                "Image/classification dimensions do not match.\n\n"
                f"Image: {image_name}"
            )

        if (
            int(row["image_width"])
            != int(row["confidence_width"])
            or
            int(row["image_height"])
            != int(row["confidence_height"])
        ):

            fatal(
                "Image/confidence dimensions do not match.\n\n"
                f"Image: {image_name}"
            )

    pass_msg(
        "All manifest rows contain valid real-data observations."
    )

    print(
        "PASS: No negative labels were generated."
    )

    print(
        "PASS: No synthetic values were generated."
    )

    print(
        "PASS: Official split names were preserved."
    )


# ======================================================================
# WRITE CSV
# ======================================================================

def write_csv(
    manifest: list[dict[str, str]]
) -> None:

    banner(
        "8. WRITING STEP 64 ML MANIFEST CSV"
    )

    os.makedirs(
        OUTPUT_DIR,
        exist_ok=True,
    )

    fieldnames = list(
        manifest[0].keys()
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
                manifest
            )

    except Exception as exc:

        fatal(
            "Could not write Step 64 CSV.\n\n"
            f"Output:\n{OUTPUT_CSV}\n\n"
            f"Error:\n{exc}"
        )

    pass_msg(
        "Step 64 ML manifest CSV written:"
    )

    print(
        OUTPUT_CSV
    )


# ======================================================================
# WRITE JSON
# ======================================================================

def write_json(
    manifest: list[dict[str, str]],
    split_counts: dict[str, int],
) -> None:

    banner(
        "9. WRITING STEP 64 AUDIT JSON"
    )

    dense_mapping_positive = sum(
        row[
            "dense_sargassum_mapping"
        ] == "1"
        for row in manifest
    )

    sparse_mapping_positive = sum(
        row[
            "sparse_sargassum_mapping"
        ] == "1"
        for row in manifest
    )

    dense_pixel_positive = sum(
        int(
            row[
                "dense_sargassum_pixels"
            ]
        ) > 0
        for row in manifest
    )

    sparse_pixel_positive = sum(
        int(
            row[
                "sparse_sargassum_pixels"
            ]
        ) > 0
        for row in manifest
    )

    total_dense_pixels = sum(
        int(
            row[
                "dense_sargassum_pixels"
            ]
        )
        for row in manifest
    )

    total_sparse_pixels = sum(
        int(
            row[
                "sparse_sargassum_pixels"
            ]
        )
        for row in manifest
    )

    dense_only = sum(
        (
            int(
                row[
                    "dense_sargassum_pixels"
                ]
            ) > 0
        )
        and
        (
            int(
                row[
                    "sparse_sargassum_pixels"
                ]
            ) == 0
        )
        for row in manifest
    )

    sparse_only = sum(
        (
            int(
                row[
                    "dense_sargassum_pixels"
                ]
            ) == 0
        )
        and
        (
            int(
                row[
                    "sparse_sargassum_pixels"
                ]
            ) > 0
        )
        for row in manifest
    )

    both_classes = sum(
        (
            int(
                row[
                    "dense_sargassum_pixels"
                ]
            ) > 0
        )
        and
        (
            int(
                row[
                    "sparse_sargassum_pixels"
                ]
            ) > 0
        )
        for row in manifest
    )

    neither_class = sum(
        (
            int(
                row[
                    "dense_sargassum_pixels"
                ]
            ) == 0
        )
        and
        (
            int(
                row[
                    "sparse_sargassum_pixels"
                ]
            ) == 0
        )
        for row in manifest
    )

    audit = {

        "step":
            64,

        "title":
            "MARIDA REAL ML PATCH MANIFEST",

        "scientific_safety_mode":
            True,

        "source_step62":
            os.path.abspath(
                STEP62_INDEX
            ),

        "source_step63":
            os.path.abspath(
                STEP63_CSV
            ),

        "step63_source_fields": {

            "dense_pixels":
                STEP63_DENSE_PIXEL_FIELD,

            "sparse_pixels":
                STEP63_SPARSE_PIXEL_FIELD,

            "dense_mapping":
                STEP63_DENSE_MAPPING_FIELD,

            "sparse_mapping":
                STEP63_SPARSE_MAPPING_FIELD,
        },

        "total_real_patches":
            len(manifest),

        "official_split_counts":
            split_counts,

        "official_split_names":
            [
                "train",
                "validation",
                "test",
            ],

        "split_preservation_note":
            (
                "Official MARIDA split values are preserved "
                "exactly as supplied by the upstream dataset. "
                "The validation split is stored as 'validation', "
                "not renamed to 'val'."
            ),

        "dense_sargassum": {

            "mapping_positive_patches":
                dense_mapping_positive,

            "pixel_positive_patches":
                dense_pixel_positive,

            "total_observed_pixels":
                total_dense_pixels,
        },

        "sparse_sargassum": {

            "mapping_positive_patches":
                sparse_mapping_positive,

            "pixel_positive_patches":
                sparse_pixel_positive,

            "total_observed_pixels":
                total_sparse_pixels,
        },

        "pixel_observation_distribution": {

            "dense_only_patches":
                dense_only,

            "sparse_only_patches":
                sparse_only,

            "both_dense_and_sparse_patches":
                both_classes,

            "patches_with_neither_class_2_nor_class_3":
                neither_class,
        },

        "negative_policy": {

            "negative_labels_created":
                False,

            "scientific_negative_column_value":
                "False",

            "zero_sargassum_pixel_patches_are_negative":
                False,

            "explanation":
                (
                    "Absence of Class-2 or Class-3 annotation "
                    "is not treated as a verified real-world "
                    "Sargassum-negative observation."
                ),
        },

        "ml_status": {

            "manifest_ready":
                True,

            "training_performed":
                False,

            "validation_performed":
                False,

            "testing_performed":
                False,
        },

        "split_policy": {

            "official_marida_splits_preserved":
                True,

            "rebalanced":
                False,

            "shuffled":
                False,

            "modified":
                False,
        },

        "safety_rules": [

            "NO NEW LABELS",

            "NO LABEL MODIFICATION",

            "NO NEGATIVE LABEL CREATION",

            "NO SYNTHETIC VALUES",

            "NO IMPUTATION",

            "NO INTERPOLATION",

            "NO SPATIAL AVERAGING",

            "NO TEMPORAL INTERPOLATION",

            "NO SPLIT MODIFICATION",

            "NO ML TRAINING",
        ],

        "outputs": {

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
            "Could not write Step 64 JSON.\n\n"
            f"Output:\n{OUTPUT_JSON}\n\n"
            f"Error:\n{exc}"
        )

    pass_msg(
        "Step 64 audit JSON written:"
    )

    print(
        OUTPUT_JSON
    )


# ======================================================================
# RE-READ OUTPUT CSV
# ======================================================================

def validate_written_csv() -> None:

    banner(
        "10. VALIDATING WRITTEN STEP 64 CSV"
    )

    rows = load_csv(
        OUTPUT_CSV,
        "Step 64 ML manifest CSV",
    )

    if len(rows) != EXPECTED_PATCHES:

        fatal(
            "Written Step 64 CSV has incorrect row count.\n\n"
            f"Expected: {EXPECTED_PATCHES:,}\n"
            f"Found:    {len(rows):,}"
        )

    required = {

        "patch_id",

        "image_name",

        "split",

        "dense_sargassum_mapping",

        "sparse_sargassum_mapping",

        "dense_sargassum_pixels",

        "sparse_sargassum_pixels",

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
            "Written Step 64 CSV is missing required fields.\n\n"
            f"Missing:\n{missing}"
        )

    # --------------------------------------------------------------
    # Validate every written split again.
    # --------------------------------------------------------------

    for row in rows:

        validate_official_split(
            row["split"],
            "Written Step 64 CSV",
            row["image_name"],
        )

    pass_msg(
        "Written Step 64 CSV contains all required manifest fields."
    )

    pass_msg(
        "Written Step 64 CSV contains exactly 1,381 rows."
    )

    pass_msg(
        "Written Step 64 CSV preserves train/validation/test."
    )


# ======================================================================
# FINAL VALIDATION
# ======================================================================

def final_validation(
    manifest: list[dict[str, str]]
) -> None:

    banner(
        "11. FINAL STEP 64 VALIDATION"
    )

    if len(manifest) != EXPECTED_PATCHES:

        fatal(
            "Final manifest count is incorrect.\n\n"
            f"Expected: {EXPECTED_PATCHES:,}\n"
            f"Found:    {len(manifest):,}"
        )

    dense_pixels_total = 0
    sparse_pixels_total = 0

    dense_positive_patches = 0
    sparse_positive_patches = 0

    for row in manifest:

        image_name = row[
            "image_name"
        ]

        # --------------------------------------------------------------
        # Split
        # --------------------------------------------------------------

        validate_official_split(
            row["split"],
            "Final Step 64 manifest",
            image_name,
        )

        # --------------------------------------------------------------
        # Pixels
        # --------------------------------------------------------------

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

        dense_pixels_total += (
            dense_pixels
        )

        sparse_pixels_total += (
            sparse_pixels
        )

        if dense_pixels > 0:

            dense_positive_patches += 1

        if sparse_pixels > 0:

            sparse_positive_patches += 1

        # --------------------------------------------------------------
        # Verification flags
        # --------------------------------------------------------------

        if row[
            "step62_verified"
        ] != "True":

            fatal(
                "Patch is not verified by Step 62.\n\n"
                f"{image_name}"
            )

        if row[
            "step63_verified"
        ] != "True":

            fatal(
                "Patch is not verified by Step 63.\n\n"
                f"{image_name}"
            )

        if row[
            "scientific_negative"
        ] != "False":

            fatal(
                "Scientific negative flag is not False.\n\n"
                f"{image_name}"
            )

        if row[
            "ml_ready_structure"
        ] != "True":

            fatal(
                "ML-ready structure flag is not True.\n\n"
                f"{image_name}"
            )

    # --------------------------------------------------------------
    # Final split counts
    # --------------------------------------------------------------

    final_counts = Counter(
        row["split"]
        for row in manifest
    )

    if set(final_counts.keys()) != OFFICIAL_SPLITS:

        fatal(
            "Final manifest does not contain exactly the "
            "official MARIDA split values.\n\n"
            f"Found: {dict(final_counts)}"
        )

    print(
        f"PASS: real patches = "
        f"{len(manifest):,}"
    )

    print(
        "PASS: Step 62 verification preserved."
    )

    print(
        "PASS: Step 63 verification preserved."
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
        "PASS: No scientific-negative labels created."
    )

    print(
        "PASS: No synthetic values created."
    )

    print(
        "PASS: No interpolation or imputation performed."
    )

    print(
        "PASS: No spatial averaging performed."
    )

    print(
        "PASS: No ML training performed."
    )

    print()

    print(
        f"Observed Dense Sargassum pixels: "
        f"{dense_pixels_total:,}"
    )

    print(
        f"Observed Sparse Sargassum pixels: "
        f"{sparse_pixels_total:,}"
    )

    print(
        f"Patches with Dense pixels: "
        f"{dense_positive_patches:,}"
    )

    print(
        f"Patches with Sparse pixels: "
        f"{sparse_positive_patches:,}"
    )

    print()

    print(
        "FINAL OFFICIAL SPLIT COUNTS:"
    )

    print(
        f"  train:       "
        f"{final_counts['train']:,}"
    )

    print(
        f"  validation:  "
        f"{final_counts['validation']:,}"
    )

    print(
        f"  test:        "
        f"{final_counts['test']:,}"
    )

    print()

    pass_msg(
        "All Step 64 validations passed."
    )


# ======================================================================
# MAIN
# ======================================================================

def main() -> None:

    banner(
        "SARGAWATCH STEP 64"
    )

    print(
        "MARIDA REAL ML PATCH MANIFEST"
    )

    print_safety_mode()

    # ------------------------------------------------------------------
    # STEP 62
    # ------------------------------------------------------------------

    banner(
        "1. LOADING STEP 62"
    )

    step62_rows = load_csv(
        STEP62_INDEX,
        "Step 62 index",
    )

    validate_step62(
        step62_rows
    )

    # ------------------------------------------------------------------
    # STEP 63
    # ------------------------------------------------------------------

    banner(
        "LOADING STEP 63"
    )

    step63_rows = load_csv(
        STEP63_CSV,
        "Step 63 content audit",
    )

    validate_step63(
        step63_rows
    )

    # ------------------------------------------------------------------
    # BUILD MANIFEST
    # ------------------------------------------------------------------

    manifest = build_manifest(
        step62_rows,
        step63_rows,
    )

    # ------------------------------------------------------------------
    # SPLITS
    # ------------------------------------------------------------------

    split_counts = validate_splits(
        manifest
    )

    # ------------------------------------------------------------------
    # UNIQUENESS
    # ------------------------------------------------------------------

    validate_uniqueness(
        manifest
    )

    # ------------------------------------------------------------------
    # MANIFEST CONTENT
    # ------------------------------------------------------------------

    validate_manifest_content(
        manifest
    )

    # ------------------------------------------------------------------
    # OUTPUT
    # ------------------------------------------------------------------

    write_csv(
        manifest
    )

    write_json(
        manifest,
        split_counts,
    )

    # ------------------------------------------------------------------
    # VERIFY WRITTEN CSV
    # ------------------------------------------------------------------

    validate_written_csv()

    # ------------------------------------------------------------------
    # FINAL
    # ------------------------------------------------------------------

    final_validation(
        manifest
    )

    # ------------------------------------------------------------------
    # COMPLETED
    # ------------------------------------------------------------------

    banner(
        "STEP 64 COMPLETED SUCCESSFULLY"
    )

    print()

    print(
        "MARIDA REAL ML PATCH MANIFEST READY"
    )

    print()

    print(
        f"Real patches: "
        f"{len(manifest):,}"
    )

    print()

    print(
        "OFFICIAL SPLITS:"
    )

    print(
        f"  train:       "
        f"{split_counts.get('train', 0):,}"
    )

    print(
        f"  validation:  "
        f"{split_counts.get('validation', 0):,}"
    )

    print(
        f"  test:        "
        f"{split_counts.get('test', 0):,}"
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
        "No splits were modified."
    )

    print(
        "No ML training was performed."
    )


# ======================================================================
# ENTRY POINT
# ======================================================================

if __name__ == "__main__":

    main()
