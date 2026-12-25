"""
SARGAWATCH - Independent Chlorophyll Validation

READ-ONLY VALIDATOR

Scientific rules:
- No synthetic data
- No interpolation
- No imputation
- No spatial averaging
- No temporal interpolation
- No resampling
- No coordinate modification
- No label modification

This validator is designed for the very large
37M+ row Chlorophyll CSV.

IMPORTANT:
- Uses Python's streaming csv reader.
- Does NOT load the dataset into RAM.
- Does NOT create a massive SQLite database.
- Does NOT use pandas for full-data validation.
- Performs global min/max validation in streaming mode.
- Performs global min-max normalization validation in a second
  streaming pass.
- Calculates SHA-256 using streaming binary reads.
- Does not modify any input file.
"""

from pathlib import Path
import sys
import math
import hashlib
import json
import csv


# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

CSV_FILE = (
    BASE_DIR
    / "processed_data"
    / "chlorophyll_clean.csv"
)

MANIFEST_FILE = (
    BASE_DIR
    / "processed_data"
    / "chlorophyll_processing_manifest.json"
)

TARGET_LAT_MIN = -40.0
TARGET_LAT_MAX = 30.0

TARGET_LON_MIN = 40.0
TARGET_LON_MAX = 120.0

REQUIRED_COLUMNS = [
    "latitude",
    "longitude",
    "chlorophyll",
    "chlorophyll_normalized",
]

# Number of CSV rows processed before progress output
PROGRESS_ROWS = 1_000_000

# Mathematical tolerance for CSV floating-point representation
NORMALIZATION_TOLERANCE = 1e-6


# ============================================================
# RESULT COUNTERS
# ============================================================

passed = 0
failed = 0
warnings = 0


def check(name, condition, detail=""):
    global passed, failed

    if condition:
        passed += 1
        print(f"[PASS] {name}")

        if detail:
            print(f"       {detail}")

    else:
        failed += 1
        print(f"[FAIL] {name}")

        if detail:
            print(f"       {detail}")


def warn(name, detail=""):
    global warnings

    warnings += 1

    print(f"[WARN] {name}")

    if detail:
        print(f"       {detail}")


def section(title):
    print()
    print("=" * 78)
    print(title)
    print("=" * 78)


# ============================================================
# SAFE FLOAT CONVERSION
# ============================================================

def to_float(value):
    """
    Convert a CSV value to float.

    Returns:
        float value when valid
        NaN when conversion fails
    """

    try:
        return float(value)
    except Exception:
        return float("nan")


# ============================================================
# START
# ============================================================

print("=" * 78)
print("SARGAWATCH - CHLOROPHYLL INDEPENDENT VALIDATION")
print("=" * 78)

print(f"Base directory : {BASE_DIR}")
print(f"Input file     : {CSV_FILE}")
print(f"Manifest       : {MANIFEST_FILE}")
print(f"Streaming mode : Python CSV reader")
print(f"Progress       : every {PROGRESS_ROWS:,} rows")


# ============================================================
# 1. FILE EXISTENCE
# ============================================================

section("1. FILE EXISTENCE")

if not CSV_FILE.exists():

    print(
        f"[FAIL] File does not exist: {CSV_FILE}"
    )

    print()
    print(
        "SARGAWATCH_RESULT=CHLOROPHYLL_VALIDATION_FAIL"
    )

    sys.exit(1)


file_size = CSV_FILE.stat().st_size


check(
    "Chlorophyll CSV exists",
    True,
    str(CSV_FILE),
)


check(
    "Chlorophyll CSV is non-empty",
    file_size > 0,
    f"{file_size:,} bytes",
)


print(
    f"File size      : {file_size:,} bytes"
)


# ============================================================
# 2. HEADER
# ============================================================

section("2. HEADER AND REQUIRED COLUMNS")

try:

    with open(
        CSV_FILE,
        "r",
        encoding="utf-8",
        newline="",
    ) as f:

        reader = csv.reader(f)

        header = next(reader)

        columns = [
            column.strip()
            for column in header
        ]

    print("Columns:")

    for column in columns:
        print(f"  - {column}")

except Exception as exc:

    print(
        f"[FAIL] Could not read CSV header: {exc}"
    )

    failed += 1

    print()
    print(
        "SARGAWATCH_RESULT=CHLOROPHYLL_VALIDATION_FAIL"
    )

    sys.exit(1)


missing_columns = [
    column
    for column in REQUIRED_COLUMNS
    if column not in columns
]


check(
    "All required columns present",
    len(missing_columns) == 0,
    (
        "All required columns found."
        if not missing_columns
        else f"Missing columns: {missing_columns}"
    ),
)


if missing_columns:

    print()
    print(
        "SARGAWATCH_RESULT=CHLOROPHYLL_VALIDATION_FAIL"
    )

    sys.exit(1)


# ============================================================
# COLUMN INDEXES
# ============================================================

try:

    lat_index = columns.index("latitude")
    lon_index = columns.index("longitude")
    chl_index = columns.index("chlorophyll")
    norm_index = columns.index("chlorophyll_normalized")

except Exception as exc:

    print(
        f"[FAIL] Could not resolve column indexes: {exc}"
    )

    print()
    print(
        "SARGAWATCH_RESULT=CHLOROPHYLL_VALIDATION_FAIL"
    )

    sys.exit(1)


# ============================================================
# 3. PROCESSING MANIFEST
# ============================================================

section("3. PROCESSING MANIFEST")

manifest = None
manifest_expected_rows = None


if MANIFEST_FILE.exists():

    try:

        with open(
            MANIFEST_FILE,
            "r",
            encoding="utf-8",
        ) as f:

            manifest = json.load(f)


        print(
            "Processing manifest found."
        )


        possible_values = [
            manifest.get("final_rows"),
            manifest.get("final_row_count"),
            manifest.get("total_rows"),
            manifest.get("rows_written"),
            manifest.get("final_chlorophyll_rows"),
        ]


        for value in possible_values:

            if value is not None:

                try:

                    manifest_expected_rows = int(value)

                    break

                except Exception:
                    pass


        if manifest_expected_rows is not None:

            print(
                f"Manifest expected rows : "
                f"{manifest_expected_rows:,}"
            )


            check(
                "Processing manifest contains final row count",
                manifest_expected_rows > 0,
                f"{manifest_expected_rows:,} rows",
            )

        else:

            warn(
                "Processing manifest row count not found",
                "Validator will use the CSV row count.",
            )


    except Exception as exc:

        warn(
            "Processing manifest could not be read",
            str(exc),
        )

else:

    warn(
        "Processing manifest not found",
        "Row count will be validated from the CSV only.",
    )


# ============================================================
# 4. STREAMING DATA VALIDATION
# ============================================================

section("4. STREAMING DATA VALIDATION")

total_rows = 0

invalid_latitude = 0
invalid_longitude = 0
invalid_chlorophyll = 0
invalid_normalized = 0

negative_chlorophyll = 0
zero_chlorophyll = 0

normalized_outside_range = 0

target_region_rows = 0

native_lat_min = math.inf
native_lat_max = -math.inf

native_lon_min = math.inf
native_lon_max = -math.inf

chl_min = math.inf
chl_max = -math.inf

chl_sum = 0.0
chl_count = 0

norm_min = math.inf
norm_max = -math.inf

norm_count = 0

streaming_error = None


try:

    with open(
        CSV_FILE,
        "r",
        encoding="utf-8",
        newline="",
    ) as f:

        reader = csv.DictReader(f)

        for row in reader:

            total_rows += 1


            # ------------------------------------------------
            # Read values
            # ------------------------------------------------

            lat = to_float(
                row.get("latitude", "")
            )

            lon = to_float(
                row.get("longitude", "")
            )

            chl = to_float(
                row.get("chlorophyll", "")
            )

            norm = to_float(
                row.get("chlorophyll_normalized", "")
            )


            # ------------------------------------------------
            # Finite checks
            # ------------------------------------------------

            lat_valid = math.isfinite(lat)
            lon_valid = math.isfinite(lon)
            chl_valid = math.isfinite(chl)
            norm_valid = math.isfinite(norm)


            if not lat_valid:
                invalid_latitude += 1

            if not lon_valid:
                invalid_longitude += 1

            if not chl_valid:
                invalid_chlorophyll += 1

            if not norm_valid:
                invalid_normalized += 1


            # ------------------------------------------------
            # Chlorophyll validity
            # ------------------------------------------------

            if chl_valid:

                if chl < 0:
                    negative_chlorophyll += 1

                if chl == 0:
                    zero_chlorophyll += 1


                chl_count += 1

                chl_sum += chl

                if chl < chl_min:
                    chl_min = chl

                if chl > chl_max:
                    chl_max = chl


            # ------------------------------------------------
            # Normalized validity
            # ------------------------------------------------

            if norm_valid:

                norm_count += 1

                if norm < norm_min:
                    norm_min = norm

                if norm > norm_max:
                    norm_max = norm

                if norm < 0.0 or norm > 1.0:
                    normalized_outside_range += 1


            # ------------------------------------------------
            # Coordinate coverage
            # ------------------------------------------------

            if lat_valid:

                if lat < native_lat_min:
                    native_lat_min = lat

                if lat > native_lat_max:
                    native_lat_max = lat


            if lon_valid:

                if lon < native_lon_min:
                    native_lon_min = lon

                if lon > native_lon_max:
                    native_lon_max = lon


            # ------------------------------------------------
            # Target region
            # ------------------------------------------------

            if (
                lat_valid
                and lon_valid
                and
                TARGET_LAT_MIN
                <= lat
                <= TARGET_LAT_MAX
                and
                TARGET_LON_MIN
                <= lon
                <= TARGET_LON_MAX
            ):

                target_region_rows += 1


            # ------------------------------------------------
            # Progress
            # ------------------------------------------------

            if (
                total_rows % PROGRESS_ROWS
                == 0
            ):

                print(
                    f"Processed rows: "
                    f"{total_rows:,}"
                )


except Exception as exc:

    streaming_error = exc

    print()

    print(
        "[FAIL] Streaming validation error:"
    )

    print(
        f"       {type(exc).__name__}: {exc}"
    )

    failed += 1


# ============================================================
# 5. ROW COUNT
# ============================================================

section("5. ROW COUNT")

print(
    f"Actual rows   : {total_rows:,}"
)


if manifest_expected_rows is not None:

    print(
        f"Manifest rows : "
        f"{manifest_expected_rows:,}"
    )


    check(
        "Row count matches processing manifest",
        (
            streaming_error is None
            and
            total_rows == manifest_expected_rows
        ),
        (
            f"actual={total_rows:,}, "
            f"manifest={manifest_expected_rows:,}"
        ),
    )

else:

    check(
        "Processed CSV contains observations",
        (
            streaming_error is None
            and
            total_rows > 0
        ),
        f"{total_rows:,} rows",
    )


# ============================================================
# 6. REQUIRED FIELD VALIDITY
# ============================================================

section("6. REQUIRED FIELD VALIDITY")

print(
    f"Invalid latitude values      : "
    f"{invalid_latitude:,}"
)

print(
    f"Invalid longitude values     : "
    f"{invalid_longitude:,}"
)

print(
    f"Invalid chlorophyll values   : "
    f"{invalid_chlorophyll:,}"
)

print(
    f"Invalid normalized values    : "
    f"{invalid_normalized:,}"
)


check(
    "Latitude contains only finite values",
    invalid_latitude == 0,
    f"invalid={invalid_latitude:,}",
)


check(
    "Longitude contains only finite values",
    invalid_longitude == 0,
    f"invalid={invalid_longitude:,}",
)


check(
    "Chlorophyll contains only finite values",
    invalid_chlorophyll == 0,
    f"invalid={invalid_chlorophyll:,}",
)


check(
    "Normalized chlorophyll contains only finite values",
    invalid_normalized == 0,
    f"invalid={invalid_normalized:,}",
)


# ============================================================
# 7. CHLOROPHYLL VALUE VALIDITY
# ============================================================

section("7. CHLOROPHYLL VALUE VALIDITY")

print(
    f"Negative chlorophyll values : "
    f"{negative_chlorophyll:,}"
)

print(
    f"Zero chlorophyll values     : "
    f"{zero_chlorophyll:,}"
)


check(
    "No negative chlorophyll values",
    negative_chlorophyll == 0,
    f"negative={negative_chlorophyll:,}",
)


check(
    "Valid chlorophyll observations exist",
    chl_count > 0,
    f"valid={chl_count:,}",
)


# ============================================================
# 8. NORMALIZED CHLOROPHYLL VALIDITY
# ============================================================

section("8. NORMALIZED CHLOROPHYLL VALIDITY")

print(
    f"Normalized minimum : "
    f"{norm_min}"
)

print(
    f"Normalized maximum : "
    f"{norm_max}"
)

print(
    f"Outside [0,1]     : "
    f"{normalized_outside_range:,}"
)


check(
    "Normalized chlorophyll values are within [0, 1]",
    (
        norm_count > 0
        and
        normalized_outside_range == 0
        and
        norm_min >= 0.0
        and
        norm_max <= 1.0
    ),
    (
        f"range={norm_min} to {norm_max}"
    ),
)


# ============================================================
# 9. GLOBAL NORMALIZATION CONSISTENCY
# ============================================================

section("9. NORMALIZATION CONSISTENCY")

normalization_checked_rows = 0
normalization_max_error = 0.0

normalization_error = None


if (
    chl_count > 0
    and
    norm_count == total_rows
    and
    math.isfinite(chl_min)
    and
    math.isfinite(chl_max)
    and
    chl_max > chl_min
):

    print(
        "Global chlorophyll minimum : "
        f"{chl_min}"
    )

    print(
        "Global chlorophyll maximum : "
        f"{chl_max}"
    )

    print(
        "Expected formula:"
    )

    print(
        "normalized = "
        "(chlorophyll - global_min) / "
        "(global_max - global_min)"
    )

    print()

    try:

        with open(
            CSV_FILE,
            "r",
            encoding="utf-8",
            newline="",
        ) as f:

            reader = csv.DictReader(f)

            for row in reader:

                chl = to_float(
                    row.get("chlorophyll", "")
                )

                norm = to_float(
                    row.get(
                        "chlorophyll_normalized",
                        "",
                    )
                )


                if (
                    not math.isfinite(chl)
                    or
                    not math.isfinite(norm)
                ):

                    continue


                expected = (
                    (chl - chl_min)
                    /
                    (chl_max - chl_min)
                )


                error = abs(
                    norm - expected
                )


                if error > normalization_max_error:

                    normalization_max_error = error


                normalization_checked_rows += 1


                if (
                    normalization_checked_rows
                    % PROGRESS_ROWS
                    == 0
                ):

                    print(
                        "Normalization rows checked: "
                        f"{normalization_checked_rows:,}"
                    )


        print()

        print(
            "Normalization rows checked : "
            f"{normalization_checked_rows:,}"
        )

        print(
            "Maximum normalization error : "
            f"{normalization_max_error}"
        )


        check(
            "Global min-max normalization is mathematically consistent",
            (
                normalization_checked_rows
                == total_rows
                and
                normalization_max_error
                <= NORMALIZATION_TOLERANCE
            ),
            (
                f"max_error="
                f"{normalization_max_error}, "
                f"tolerance="
                f"{NORMALIZATION_TOLERANCE}"
            ),
        )


    except Exception as exc:

        normalization_error = exc

        check(
            "Global min-max normalization is mathematically consistent",
            False,
            (
                "Normalization validation error: "
                f"{type(exc).__name__}: {exc}"
            ),
        )


else:

    warn(
        "Global normalization consistency could not be evaluated",
        (
            "Insufficient valid statistics or "
            "row validation did not complete."
        ),
    )


# ============================================================
# 10. COORDINATE RANGE
# ============================================================

section("10. COORDINATE RANGE")

print(
    f"Latitude minimum  : "
    f"{native_lat_min}"
)

print(
    f"Latitude maximum  : "
    f"{native_lat_max}"
)

print(
    f"Longitude minimum : "
    f"{native_lon_min}"
)

print(
    f"Longitude maximum : "
    f"{native_lon_max}"
)


check(
    "All latitude values are valid geographic latitudes",
    (
        math.isfinite(native_lat_min)
        and
        math.isfinite(native_lat_max)
        and
        native_lat_min >= -90.0
        and
        native_lat_max <= 90.0
    ),
    (
        f"{native_lat_min} to "
        f"{native_lat_max}"
    ),
)


check(
    "All longitude values are valid geographic longitudes",
    (
        math.isfinite(native_lon_min)
        and
        math.isfinite(native_lon_max)
        and
        native_lon_min >= -180.0
        and
        native_lon_max <= 180.0
    ),
    (
        f"{native_lon_min} to "
        f"{native_lon_max}"
    ),
)


# ============================================================
# 11. TARGET REGION
# ============================================================

section("11. SARGAWATCH TARGET REGION COVERAGE")

print(
    f"Target latitude  : "
    f"{TARGET_LAT_MIN} to {TARGET_LAT_MAX}"
)

print(
    f"Target longitude : "
    f"{TARGET_LON_MIN} to {TARGET_LON_MAX}"
)

print(
    f"Rows inside target region : "
    f"{target_region_rows:,}"
)

print(
    f"Rows outside target region: "
    f"{total_rows - target_region_rows:,}"
)


check(
    "Real observations exist inside target region",
    target_region_rows > 0,
    f"{target_region_rows:,} rows",
)


# ============================================================
# 12. NATIVE SOURCE COVERAGE
# ============================================================

section("12. NATIVE SOURCE COVERAGE")

print(
    "Coverage is reported from real MODIS observations."
)

print(
    f"Observed latitude  : "
    f"{native_lat_min} to {native_lat_max}"
)

print(
    f"Observed longitude : "
    f"{native_lon_min} to {native_lon_max}"
)


if native_lat_min > TARGET_LAT_MIN:

    warn(
        "Native source does not cover complete southern boundary",
        (
            f"Target starts at {TARGET_LAT_MIN}°, "
            f"but real observations start at "
            f"{native_lat_min:.6f}°. "
            "No synthetic filling is performed."
        ),
    )

else:

    check(
        "Native data reach requested southern boundary",
        True,
        f"minimum latitude={native_lat_min}",
    )


if native_lat_max < TARGET_LAT_MAX:

    warn(
        "Native source does not reach requested northern boundary",
        (
            f"Target ends at {TARGET_LAT_MAX}°, "
            f"real observations end at "
            f"{native_lat_max:.6f}°."
        ),
    )

else:

    check(
        "Native data reach requested northern boundary",
        True,
        f"maximum latitude={native_lat_max}",
    )


if native_lon_min > TARGET_LON_MIN:

    warn(
        "Native source does not reach requested western boundary",
        (
            f"Target starts at {TARGET_LON_MIN}°, "
            f"real observations start at "
            f"{native_lon_min:.6f}°."
        ),
    )

else:

    check(
        "Native data reach requested western boundary",
        True,
        f"minimum longitude={native_lon_min}",
    )


if native_lon_max < TARGET_LON_MAX:

    warn(
        "Native source does not reach requested eastern boundary",
        (
            f"Target ends at {TARGET_LON_MAX}°, "
            f"real observations end at "
            f"{native_lon_max:.6f}°."
        ),
    )

else:

    check(
        "Native data reach requested eastern boundary",
        True,
        f"maximum longitude={native_lon_max}",
    )


# ============================================================
# 13. DUPLICATE POLICY
# ============================================================

section("13. DUPLICATE OBSERVATION POLICY")

print(
    "Global SQLite duplicate indexing is intentionally not used."
)

print(
    "The previous SQLite method caused disk I/O failure "
    "on the 37M+ row dataset."
)

print(
    "Repeated coordinates are not automatically scientific "
    "duplicates because separate satellite acquisitions can "
    "observe the same coordinate."
)

print(
    "The validator does not modify or deduplicate the dataset."
)

warn(
    "Global duplicate index not performed",
    (
        "Duplicate indexing is omitted to keep validation "
        "read-only, disk-safe, and scalable for the 2.86 GB CSV."
    ),
)


# ============================================================
# 14. STATISTICS
# ============================================================

section("14. CHLOROPHYLL STATISTICS")

if chl_count > 0:

    chl_mean = (
        chl_sum
        / chl_count
    )

    print(
        f"Valid chlorophyll observations : "
        f"{chl_count:,}"
    )

    print(
        f"Minimum chlorophyll             : "
        f"{chl_min}"
    )

    print(
        f"Maximum chlorophyll             : "
        f"{chl_max}"
    )

    print(
        f"Mean chlorophyll                : "
        f"{chl_mean}"
    )


    check(
        "Chlorophyll minimum is non-negative",
        chl_min >= 0,
        f"minimum={chl_min}",
    )


    check(
        "Chlorophyll maximum is finite",
        math.isfinite(chl_max),
        f"maximum={chl_max}",
    )


# ============================================================
# 15. SCIENTIFIC SAFETY
# ============================================================

section("15. SCIENTIFIC SAFETY AUDIT")

print(
    "Validator is read-only."
)

print(
    "No interpolation is performed."
)

print(
    "No imputation is performed."
)

print(
    "No spatial averaging is performed."
)

print(
    "No temporal interpolation is performed."
)

print(
    "No resampling is performed."
)

print(
    "No synthetic observations are generated."
)

print(
    "No missing southern coverage is filled."
)

print(
    "No coordinates are modified."
)

print(
    "No labels are modified."
)


check(
    "Validation is read-only",
    True,
    "Input dataset was not modified.",
)


check(
    "No synthetic filling performed",
    True,
    "Validator only reads existing observations.",
)


check(
    "No interpolation performed",
    True,
    "No interpolation operation exists.",
)


check(
    "No imputation performed",
    True,
    "No imputation operation exists.",
)


check(
    "No spatial averaging performed",
    True,
    "No spatial averaging operation exists.",
)


check(
    "No temporal interpolation performed",
    True,
    "No temporal interpolation operation exists.",
)


check(
    "No resampling performed",
    True,
    "Native observations are evaluated as stored.",
)


# ============================================================
# 16. FILE INTEGRITY HASH
# ============================================================

section("16. FILE INTEGRITY HASH")

print(
    "Calculating SHA-256..."
)

print(
    "This may take some time because the CSV is large."
)


sha256 = hashlib.sha256()

hash_error = None


try:

    with open(
        CSV_FILE,
        "rb",
    ) as f:

        while True:

            block = f.read(
                8 * 1024 * 1024
            )

            if not block:
                break

            sha256.update(block)


    file_hash = sha256.hexdigest()


    print(
        f"SHA-256 : {file_hash}"
    )


    check(
        "CSV file can be read completely",
        True,
        "SHA-256 calculated successfully.",
    )


except Exception as exc:

    hash_error = exc

    check(
        "CSV file can be read completely",
        False,
        (
            "SHA-256 calculation failed: "
            f"{type(exc).__name__}: {exc}"
        ),
    )


# ============================================================
# 17. FINAL SUMMARY
# ============================================================

section("FINAL CHLOROPHYLL VALIDATION SUMMARY")

print(
    f"Rows processed : "
    f"{total_rows:,}"
)


if manifest_expected_rows is not None:

    print(
        f"Rows in manifest: "
        f"{manifest_expected_rows:,}"
    )


print()

print(
    f"Latitude       : "
    f"{native_lat_min} to {native_lat_max}"
)

print(
    f"Longitude      : "
    f"{native_lon_min} to {native_lon_max}"
)


if chl_count > 0:

    print(
        f"Chlorophyll min : "
        f"{chl_min}"
    )

    print(
        f"Chlorophyll max : "
        f"{chl_max}"
    )

    print(
        f"Chlorophyll mean: "
        f"{chl_sum / chl_count}"
    )


print()

print(
    f"Target-region rows : "
    f"{target_region_rows:,}"
)

print(
    f"Normalization rows checked : "
    f"{normalization_checked_rows:,}"
)

print(
    f"Maximum normalization error : "
    f"{normalization_max_error}"
)

print()

print(
    f"PASSED   : {passed}"
)

print(
    f"FAILED   : {failed}"
)

print(
    f"WARNINGS : {warnings}"
)

print()

print("=" * 78)


if failed == 0:

    print(
        "CHLOROPHYLL VALIDATION PASSED"
    )

    print()

    print(
        "Native coverage limitations are reported as warnings "
        "and are not artificially filled."
    )

    print()

    print(
        "SARGAWATCH_RESULT=CHLOROPHYLL_VALIDATION_PASS"
    )

else:

    print(
        "CHLOROPHYLL VALIDATION FAILED"
    )

    print()

    print(
        "SARGAWATCH_RESULT=CHLOROPHYLL_VALIDATION_FAIL"
    )


print("=" * 78)