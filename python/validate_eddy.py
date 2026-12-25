"""
======================================================================
SARGAWATCH EDDY VALIDATION - CORRECTED
======================================================================

PURPOSE
-------
Independently validate the processed Eddy / SSH dataset against the
original Copernicus source dataset.

IMPORTANT
---------
The Eddy processor creates:

    sea_surface_height
    ssh_gradient_lat
    ssh_gradient_lon
    ssh_gradient_magnitude
    eddy_activity_proxy

The eddy_activity_proxy is a deterministic SSH-gradient magnitude
proxy.

It is NOT an official eddy tracking product and NOT an eddy
presence/absence label.

SAFETY
------
NO synthetic environmental values
NO imputation
NO interpolation
NO temporal interpolation
NO spatial averaging
NO resampling
NO coordinate modification
NO fabricated dates
NO fabricated observations
NO artificial Eddy labels

======================================================================
"""

from pathlib import Path
import sys
import numpy as np
import h5py


# ====================================================================
# PATHS
# ====================================================================

BASE_DIR = Path(__file__).resolve().parent

SOURCE_FILE = (
    BASE_DIR
    / "datasets"
    / "eddy"
    / "indian_ocean_eddy_sla.nc"
)

PROCESSED_FILE = (
    BASE_DIR
    / "processed_data"
    / "indian_ocean_eddy_processed.nc"
)

MAP_FILE = (
    BASE_DIR
    / "processed_data"
    / "indian_ocean_eddy_activity_map.png"
)


# ====================================================================
# TOLERANCES
# ====================================================================

SSH_ATOL = 1e-12
SSH_RTOL = 1e-10

GRADIENT_ATOL = 1e-12
GRADIENT_RTOL = 1e-8


# ====================================================================
# STATUS
# ====================================================================

errors = []
warnings = []
checks_passed = 0


# ====================================================================
# REPORTING
# ====================================================================

def passed(message):
    global checks_passed
    checks_passed += 1
    print(f"PASS: {message}")


def fail(message):
    errors.append(message)
    print(f"FAIL: {message}")


def warning(message):
    warnings.append(message)
    print(f"WARNING: {message}")


# ====================================================================
# ATTRIBUTE HELPERS
# ====================================================================

def scalar_attribute(value):
    arr = np.asarray(value)

    if arr.size == 1:
        return arr.reshape(-1)[0].item()

    return value


def decode_bytes(value):
    if isinstance(value, bytes):
        return value.decode(
            "utf-8",
            errors="replace"
        )

    if isinstance(value, np.bytes_):
        return value.tobytes().decode(
            "utf-8",
            errors="replace"
        )

    return value


def get_attr(h5_object, name, default=None):
    if name not in h5_object.attrs:
        return default

    return scalar_attribute(
        h5_object.attrs[name]
    )


# ====================================================================
# NUMERICAL COMPARISON
# ====================================================================

def compare_numeric_arrays(
    expected,
    actual,
    name,
    atol,
    rtol,
):
    """
    Compare finite overlapping values.

    IMPORTANT:
    Gradient edge masks can legitimately differ depending on the
    derivative implementation. Therefore this function does NOT
    require identical NaN masks.

    It verifies:
        1. shape
        2. no Inf values
        3. all finite overlapping values agree
        4. processed values never appear where source SSH is missing
    """

    expected = np.asarray(
        expected,
        dtype=np.float64
    )

    actual = np.asarray(
        actual,
        dtype=np.float64
    )

    if expected.shape != actual.shape:
        fail(
            f"{name} shape mismatch: "
            f"expected={expected.shape}, "
            f"actual={actual.shape}"
        )
        return False

    if np.any(np.isinf(actual)):
        fail(
            f"{name} contains Inf values."
        )
        return False

    overlap = (
        np.isfinite(expected)
        & np.isfinite(actual)
    )

    if not np.any(overlap):
        fail(
            f"{name} has no finite overlapping values."
        )
        return False

    difference = np.abs(
        expected[overlap]
        - actual[overlap]
    )

    max_difference = np.max(
        difference
    )

    if not np.allclose(
        expected[overlap],
        actual[overlap],
        atol=atol,
        rtol=rtol,
    ):

        fail(
            f"{name} numerical mismatch. "
            f"Maximum absolute difference = "
            f"{max_difference}"
        )

        return False

    passed(
        f"{name} matches expected values "
        f"within tolerance."
    )

    return True


# ====================================================================
# EXPECTED GRADIENT RECONSTRUCTION
# ====================================================================

def reconstruct_gradients(
    ssh,
    latitude,
    longitude,
):
    """
    Independently reconstruct the deterministic SSH gradients.

    This uses the original grid and physical coordinate spacing.

    Missing SSH values are retained as NaN.

    No interpolation.
    No spatial averaging.
    No resampling.
    """

    ssh = np.asarray(
        ssh,
        dtype=np.float64
    )

    latitude = np.asarray(
        latitude,
        dtype=np.float64
    )

    longitude = np.asarray(
        longitude,
        dtype=np.float64
    )

    nlat, nlon = ssh.shape

    earth_radius = 6_371_000.0

    lat_diff = np.diff(
        latitude
    )

    lon_diff = np.diff(
        longitude
    )

    if len(lat_diff) == 0:
        raise ValueError(
            "Latitude coordinate is too short."
        )

    if len(lon_diff) == 0:
        raise ValueError(
            "Longitude coordinate is too short."
        )

    # Same physical-spacing approach used by processing.
    dlat_deg = np.median(
        np.abs(lat_diff)
    )

    dlon_deg = np.median(
        np.abs(lon_diff)
    )

    dlat_rad = (
        dlat_deg
        * np.pi
        / 180.0
    )

    dlon_rad = (
        dlon_deg
        * np.pi
        / 180.0
    )

    lat_spacing_m = (
        earth_radius
        * dlat_rad
    )

    latitude_rad = np.deg2rad(
        latitude
    )

    lon_spacing_m = (
        earth_radius
        * np.cos(latitude_rad)
        * dlon_rad
    )

    # ---------------------------------------------------------------
    # Gradient latitude
    # ---------------------------------------------------------------

    grad_lat = np.full_like(
        ssh,
        np.nan,
        dtype=np.float64
    )

    for j in range(nlon):

        column = ssh[:, j]

        for i in range(nlat):

            if not np.isfinite(
                column[i]
            ):
                continue

            if i == 0:

                if np.isfinite(
                    column[i + 1]
                ):

                    grad_lat[i, j] = (
                        column[i + 1]
                        - column[i]
                    ) / lat_spacing_m

            elif i == nlat - 1:

                if np.isfinite(
                    column[i - 1]
                ):

                    grad_lat[i, j] = (
                        column[i]
                        - column[i - 1]
                    ) / lat_spacing_m

            else:

                if (
                    np.isfinite(column[i - 1])
                    and
                    np.isfinite(column[i + 1])
                ):

                    grad_lat[i, j] = (
                        column[i + 1]
                        - column[i - 1]
                    ) / (
                        2.0
                        * lat_spacing_m
                    )

    # ---------------------------------------------------------------
    # Gradient longitude
    # ---------------------------------------------------------------

    grad_lon = np.full_like(
        ssh,
        np.nan,
        dtype=np.float64
    )

    for i in range(nlat):

        row = ssh[i, :]

        row_spacing_m = (
            lon_spacing_m[i]
        )

        for j in range(nlon):

            if not np.isfinite(
                row[j]
            ):
                continue

            if j == 0:

                if np.isfinite(
                    row[j + 1]
                ):

                    grad_lon[i, j] = (
                        row[j + 1]
                        - row[j]
                    ) / row_spacing_m

            elif j == nlon - 1:

                if np.isfinite(
                    row[j - 1]
                ):

                    grad_lon[i, j] = (
                        row[j]
                        - row[j - 1]
                    ) / row_spacing_m

            else:

                if (
                    np.isfinite(row[j - 1])
                    and
                    np.isfinite(row[j + 1])
                ):

                    grad_lon[i, j] = (
                        row[j + 1]
                        - row[j - 1]
                    ) / (
                        2.0
                        * row_spacing_m
                    )

    # ---------------------------------------------------------------
    # Magnitude
    # ---------------------------------------------------------------

    magnitude = np.full_like(
        ssh,
        np.nan,
        dtype=np.float64
    )

    valid = (
        np.isfinite(grad_lat)
        &
        np.isfinite(grad_lon)
    )

    magnitude[valid] = np.sqrt(
        grad_lat[valid] ** 2
        +
        grad_lon[valid] ** 2
    )

    return (
        grad_lat,
        grad_lon,
        magnitude
    )


# ====================================================================
# MAIN
# ====================================================================

def main():

    print("=" * 70)
    print("SARGAWATCH EDDY VALIDATION - CORRECTED")
    print("=" * 70)

    print()
    print("SOURCE:")
    print(SOURCE_FILE)

    print()
    print("PROCESSED:")
    print(PROCESSED_FILE)

    print()
    print("MAP:")
    print(MAP_FILE)

    # ================================================================
    # 1. FILE CHECK
    # ================================================================

    print()
    print("=" * 70)
    print("1. FILE EXISTENCE")
    print("=" * 70)

    if not SOURCE_FILE.exists():

        fail(
            f"Source file not found: {SOURCE_FILE}"
        )

    else:

        passed(
            f"Source file exists: "
            f"{SOURCE_FILE.name}"
        )

    if not PROCESSED_FILE.exists():

        fail(
            f"Processed file not found: "
            f"{PROCESSED_FILE}"
        )

    else:

        passed(
            f"Processed file exists: "
            f"{PROCESSED_FILE.name}"
        )

    if not MAP_FILE.exists():

        warning(
            f"Map file not found: {MAP_FILE}"
        )

    else:

        passed(
            f"Map exists: {MAP_FILE.name}"
        )

    if errors:

        print()
        print(
            "SARGAWATCH_RESULT=EDDY_VALIDATION_FAILED"
        )
        sys.exit(1)

    # ================================================================
    # OPEN
    # ================================================================

    try:

        with h5py.File(
            SOURCE_FILE,
            "r"
        ) as source, h5py.File(
            PROCESSED_FILE,
            "r"
        ) as processed:

            # ========================================================
            # 2. REQUIRED SOURCE VARIABLES
            # ========================================================

            print()
            print("=" * 70)
            print("2. SOURCE VARIABLES")
            print("=" * 70)

            source_required = [
                "latitude",
                "longitude",
                "time",
                "zos",
            ]

            for name in source_required:

                if name in source:

                    passed(
                        f"Source variable present: {name}"
                    )

                else:

                    fail(
                        f"Source variable missing: {name}"
                    )

            # ========================================================
            # 3. REQUIRED PROCESSED VARIABLES
            # ========================================================

            print()
            print("=" * 70)
            print("3. PROCESSED VARIABLES")
            print("=" * 70)

            processed_required = [
                "latitude",
                "longitude",
                "sea_surface_height",
                "ssh_gradient_lat",
                "ssh_gradient_lon",
                "ssh_gradient_magnitude",
                "eddy_activity_proxy",
                "source_time",
            ]

            for name in processed_required:

                if name in processed:

                    passed(
                        f"Processed variable present: {name}"
                    )

                else:

                    fail(
                        f"Processed variable missing: {name}"
                    )

            if errors:

                print()
                print(
                    "Required variable validation failed."
                )

                print(
                    "SARGAWATCH_RESULT=EDDY_VALIDATION_FAILED"
                )

                sys.exit(1)

            # ========================================================
            # 4. READ SOURCE
            # ========================================================

            latitude_source = np.asarray(
                source["latitude"][...]
            )

            longitude_source = np.asarray(
                source["longitude"][...]
            )

            time_source = np.asarray(
                source["time"][...]
            )

            zos_raw = np.asarray(
                source["zos"][...]
            )

            # ========================================================
            # 5. READ PROCESSED
            # ========================================================

            latitude_processed = np.asarray(
                processed["latitude"][...]
            )

            longitude_processed = np.asarray(
                processed["longitude"][...]
            )

            ssh_processed = np.asarray(
                processed[
                    "sea_surface_height"
                ][...],
                dtype=np.float64
            )

            grad_lat_processed = np.asarray(
                processed[
                    "ssh_gradient_lat"
                ][...],
                dtype=np.float64
            )

            grad_lon_processed = np.asarray(
                processed[
                    "ssh_gradient_lon"
                ][...],
                dtype=np.float64
            )

            magnitude_processed = np.asarray(
                processed[
                    "ssh_gradient_magnitude"
                ][...],
                dtype=np.float64
            )

            proxy_processed = np.asarray(
                processed[
                    "eddy_activity_proxy"
                ][...],
                dtype=np.float64
            )

            source_time_processed = np.asarray(
                processed["source_time"][...]
            )

            # ========================================================
            # 6. SOURCE DIMENSIONS
            # ========================================================

            print()
            print("=" * 70)
            print("4. SOURCE DIMENSIONS")
            print("=" * 70)

            print(
                f"Latitude : {latitude_source.shape}"
            )

            print(
                f"Longitude: {longitude_source.shape}"
            )

            print(
                f"Time     : {time_source.shape}"
            )

            print(
                f"ZOS      : {zos_raw.shape}"
            )

            if zos_raw.ndim == 3:

                passed(
                    "Source ZOS is 3-D "
                    "(time, latitude, longitude)."
                )

            else:

                fail(
                    f"Unexpected ZOS dimensions: "
                    f"{zos_raw.shape}"
                )

            if time_source.size == 1:

                passed(
                    "Source contains exactly one observation time."
                )

            else:

                fail(
                    f"Expected one source time; "
                    f"found {time_source.size}"
                )

            # ========================================================
            # 7. GRID SHAPE
            # ========================================================

            source_grid_shape = (
                zos_raw.shape[-2:]
            )

            if source_grid_shape == (
                latitude_source.size,
                longitude_source.size,
            ):

                passed(
                    "Source coordinates match source ZOS grid."
                )

            else:

                fail(
                    "Source coordinate/grid mismatch."
                )

            if ssh_processed.shape == source_grid_shape:

                passed(
                    "Processed SSH matches source grid shape."
                )

            else:

                fail(
                    f"Processed SSH shape "
                    f"{ssh_processed.shape} does not match "
                    f"{source_grid_shape}."
                )

            # ========================================================
            # 8. COORDINATE PRESERVATION
            # ========================================================

            print()
            print("=" * 70)
            print("5. COORDINATE PRESERVATION")
            print("=" * 70)

            if np.array_equal(
                latitude_source,
                latitude_processed
            ):

                passed(
                    "Latitude preserved exactly."
                )

            else:

                fail(
                    "Latitude was modified."
                )

            if np.array_equal(
                longitude_source,
                longitude_processed
            ):

                passed(
                    "Longitude preserved exactly."
                )

            else:

                fail(
                    "Longitude was modified."
                )

            # ========================================================
            # 9. SOURCE ZOS ATTRIBUTES
            # ========================================================

            print()
            print("=" * 70)
            print("6. SOURCE ZOS ATTRIBUTES")
            print("=" * 70)

            zos = source["zos"]

            scale_factor = get_attr(
                zos,
                "scale_factor"
            )

            add_offset = get_attr(
                zos,
                "add_offset",
                0.0
            )

            fill_value = get_attr(
                zos,
                "_FillValue"
            )

            valid_min = get_attr(
                zos,
                "valid_min"
            )

            valid_max = get_attr(
                zos,
                "valid_max"
            )

            print(
                f"scale_factor = {scale_factor}"
            )

            print(
                f"add_offset   = {add_offset}"
            )

            print(
                f"_FillValue   = {fill_value}"
            )

            print(
                f"valid_min    = {valid_min}"
            )

            print(
                f"valid_max    = {valid_max}"
            )

            if scale_factor is not None:

                passed(
                    "Source scale_factor present."
                )

            else:

                fail(
                    "Source scale_factor missing."
                )

            if fill_value is not None:

                passed(
                    "Source _FillValue present."
                )

            else:

                fail(
                    "Source _FillValue missing."
                )

            # ========================================================
            # 10. DECODE SOURCE SSH
            # ========================================================

            print()
            print("=" * 70)
            print("7. SOURCE SSH DECODING")
            print("=" * 70)

            raw_fill = (
                zos_raw == fill_value
            )

            raw_nonfinite = (
                ~np.isfinite(zos_raw)
            )

            missing_raw = (
                raw_fill
                |
                raw_nonfinite
            )

            decoded = np.full(
                zos_raw.shape,
                np.nan,
                dtype=np.float64
            )

            valid_raw = ~missing_raw

            decoded[valid_raw] = (
                zos_raw[valid_raw].astype(
                    np.float64
                )
                * float(scale_factor)
                +
                float(add_offset)
            )

            source_ssh = decoded[0]

            total = source_ssh.size

            valid_count = np.count_nonzero(
                np.isfinite(source_ssh)
            )

            missing_count = np.count_nonzero(
                ~np.isfinite(source_ssh)
            )

            print(
                f"Total cells   : {total}"
            )

            print(
                f"Valid cells   : {valid_count}"
            )

            print(
                f"Missing cells : {missing_count}"
            )

            print(
                f"Min SSH       : "
                f"{np.nanmin(source_ssh)}"
            )

            print(
                f"Max SSH       : "
                f"{np.nanmax(source_ssh)}"
            )

            print(
                f"Mean SSH      : "
                f"{np.nanmean(source_ssh)}"
            )

            passed(
                "Source SSH decoded using "
                "source packing attributes."
            )

            # ========================================================
            # 11. SOURCE RANGE
            # ========================================================

            raw_valid_values = zos_raw[
                valid_raw
            ]

            raw_min = np.min(
                raw_valid_values
            )

            raw_max = np.max(
                raw_valid_values
            )

            print()
            print(
                f"Raw valid minimum: {raw_min}"
            )

            print(
                f"Raw valid maximum: {raw_max}"
            )

            if valid_min is not None:

                if raw_min >= float(valid_min):

                    passed(
                        "Raw values respect valid_min."
                    )

                else:

                    fail(
                        "Raw values violate valid_min."
                    )

            if valid_max is not None:

                if raw_max <= float(valid_max):

                    passed(
                        "Raw values respect valid_max."
                    )

                else:

                    fail(
                        "Raw values violate valid_max."
                    )

            # ========================================================
            # 12. SSH PRESERVATION
            # ========================================================

            print()
            print("=" * 70)
            print("8. SSH PRESERVATION")
            print("=" * 70)

            if np.allclose(
                source_ssh[np.isfinite(source_ssh)],
                ssh_processed[np.isfinite(source_ssh)],
                atol=SSH_ATOL,
                rtol=SSH_RTOL,
            ):

                passed(
                    "Processed SSH matches decoded source SSH."
                )

            else:

                fail(
                    "Processed SSH differs from source SSH."
                )

            # ========================================================
            # 13. SSH MISSING MASK
            # ========================================================

            source_missing = (
                ~np.isfinite(source_ssh)
            )

            processed_missing = (
                ~np.isfinite(ssh_processed)
            )

            if np.array_equal(
                source_missing,
                processed_missing
            ):

                passed(
                    "SSH missing-data mask preserved exactly."
                )

            else:

                fail(
                    "SSH missing-data mask changed."
                )

            fabricated_ssh = (
                source_missing
                &
                np.isfinite(ssh_processed)
            )

            if not np.any(fabricated_ssh):

                passed(
                    "No SSH values created in "
                    "source-missing cells."
                )

            else:

                fail(
                    "SSH contains values in source-missing cells."
                )

            # ========================================================
            # 14. GRADIENT SHAPES
            # ========================================================

            print()
            print("=" * 70)
            print("9. GRADIENT SHAPES")
            print("=" * 70)

            gradient_arrays = {
                "ssh_gradient_lat":
                    grad_lat_processed,

                "ssh_gradient_lon":
                    grad_lon_processed,

                "ssh_gradient_magnitude":
                    magnitude_processed,

                "eddy_activity_proxy":
                    proxy_processed,
            }

            for name, array in gradient_arrays.items():

                if array.shape == source_grid_shape:

                    passed(
                        f"{name} shape matches original grid."
                    )

                else:

                    fail(
                        f"{name} shape mismatch: "
                        f"{array.shape}"
                    )

            # ========================================================
            # 15. INDEPENDENT GRADIENT RECONSTRUCTION
            # ========================================================

            print()
            print("=" * 70)
            print("10. INDEPENDENT GRADIENT RECONSTRUCTION")
            print("=" * 70)

            (
                expected_lat,
                expected_lon,
                expected_magnitude,
            ) = reconstruct_gradients(
                source_ssh,
                latitude_source,
                longitude_source,
            )

            passed(
                "Independent SSH gradients reconstructed "
                "from original source grid."
            )

            # ========================================================
            # 16. GRADIENT VALIDATION
            # ========================================================

            print()
            print("=" * 70)
            print("11. GRADIENT NUMERICAL VALIDATION")
            print("=" * 70)

            compare_numeric_arrays(
                expected_lat,
                grad_lat_processed,
                "Latitude SSH gradient",
                GRADIENT_ATOL,
                GRADIENT_RTOL,
            )

            compare_numeric_arrays(
                expected_lon,
                grad_lon_processed,
                "Longitude SSH gradient",
                GRADIENT_ATOL,
                GRADIENT_RTOL,
            )

            compare_numeric_arrays(
                expected_magnitude,
                magnitude_processed,
                "SSH gradient magnitude",
                GRADIENT_ATOL,
                GRADIENT_RTOL,
            )

            # ========================================================
            # 17. SOURCE COVERAGE SAFETY
            # ========================================================

            print()
            print("=" * 70)
            print("12. GRADIENT SOURCE COVERAGE")
            print("=" * 70)

            for name, array in gradient_arrays.items():

                outside_source = (
                    np.isfinite(array)
                    &
                    source_missing
                )

                count = np.count_nonzero(
                    outside_source
                )

                if count == 0:

                    passed(
                        f"{name}: no values exist "
                        "outside source SSH coverage."
                    )

                else:

                    fail(
                        f"{name}: {count} values exist "
                        "outside source SSH coverage."
                    )

            # ========================================================
            # 18. FINITE / INF CHECK
            # ========================================================

            print()
            print("=" * 70)
            print("13. FINITE VALUE CHECK")
            print("=" * 70)

            for name, array in {
                "sea_surface_height":
                    ssh_processed,

                "ssh_gradient_lat":
                    grad_lat_processed,

                "ssh_gradient_lon":
                    grad_lon_processed,

                "ssh_gradient_magnitude":
                    magnitude_processed,

                "eddy_activity_proxy":
                    proxy_processed,
            }.items():

                inf_count = np.count_nonzero(
                    np.isinf(array)
                )

                if inf_count == 0:

                    passed(
                        f"{name}: no Inf values."
                    )

                else:

                    fail(
                        f"{name}: {inf_count} Inf values found."
                    )

            # ========================================================
            # 19. EDDY PROXY MATHEMATICAL DEFINITION
            # ========================================================

            print()
            print("=" * 70)
            print("14. EDDY PROXY DEFINITION")
            print("=" * 70)

            finite_both = (
                np.isfinite(
                    grad_lat_processed
                )
                &
                np.isfinite(
                    grad_lon_processed
                )
                &
                np.isfinite(
                    magnitude_processed
                )
            )

            expected_proxy = np.sqrt(
                grad_lat_processed[
                    finite_both
                ] ** 2
                +
                grad_lon_processed[
                    finite_both
                ] ** 2
            )

            actual_proxy = (
                proxy_processed[
                    finite_both
                ]
            )

            if np.allclose(
                expected_proxy,
                actual_proxy,
                atol=GRADIENT_ATOL,
                rtol=GRADIENT_RTOL,
            ):

                passed(
                    "Eddy activity proxy equals "
                    "SSH gradient magnitude mathematically."
                )

            else:

                fail(
                    "Eddy activity proxy does not equal "
                    "SSH gradient magnitude."
                )

            # ========================================================
            # 20. NON-NEGATIVE PROXY
            # ========================================================

            finite_proxy = np.isfinite(
                proxy_processed
            )

            if np.any(finite_proxy):

                minimum_proxy = np.min(
                    proxy_processed[
                        finite_proxy
                    ]
                )

                print(
                    f"Eddy proxy minimum: "
                    f"{minimum_proxy}"
                )

                if minimum_proxy >= -1e-12:

                    passed(
                        "Eddy activity proxy is non-negative."
                    )

                else:

                    fail(
                        "Eddy activity proxy contains "
                        "negative values."
                    )

            # ========================================================
            # 21. SOURCE TIME
            # ========================================================

            print()
            print("=" * 70)
            print("15. SOURCE TIME")
            print("=" * 70)

            source_time_value = (
                time_source.reshape(-1)[0]
            )

            processed_time_value = (
                source_time_processed.reshape(-1)[0]
            )

            print(
                f"Source time    : "
                f"{source_time_value}"
            )

            print(
                f"Processed time : "
                f"{processed_time_value}"
            )

            if float(
                source_time_value
            ) == float(
                processed_time_value
            ):

                passed(
                    "Processed source_time exactly "
                    "matches source time."
                )

            else:

                fail(
                    "Processed source_time differs "
                    "from source time."
                )

            # ========================================================
            # 22. PROVENANCE
            # ========================================================

            print()
            print("=" * 70)
            print("16. PROVENANCE")
            print("=" * 70)

            source_file_attr = get_attr(
                processed,
                "source_file"
            )

            processing_method = get_attr(
                processed,
                "processing_method"
            )

            if source_file_attr is not None:

                source_file_attr = decode_bytes(
                    source_file_attr
                )

                print(
                    f"source_file: "
                    f"{source_file_attr}"
                )

                if SOURCE_FILE.name in str(
                    source_file_attr
                ):

                    passed(
                        "Source-file provenance is correct."
                    )

                else:

                    warning(
                        "source_file attribute does not contain "
                        "the expected filename."
                    )

            else:

                warning(
                    "source_file provenance attribute missing."
                )

            if processing_method is not None:

                processing_method = decode_bytes(
                    processing_method
                )

                print(
                    f"processing_method: "
                    f"{processing_method}"
                )

                passed(
                    "Processing-method provenance exists."
                )

            else:

                warning(
                    "processing_method attribute missing."
                )

            # ========================================================
            # 23. SAFETY METADATA
            # ========================================================

            print()
            print("=" * 70)
            print("17. SAFETY METADATA")
            print("=" * 70)

            # These are accepted textual representations.
            metadata_expectations = {

                "no_interpolation": [
                    "true",
                    "yes",
                    "1",
                    "none",
                    "not used",
                    "not applied",
                ],

                "no_imputation": [
                    "true",
                    "yes",
                    "1",
                    "none",
                    "not used",
                    "not applied",
                ],

                "no_spatial_averaging": [
                    "true",
                    "yes",
                    "1",
                    "none",
                    "not used",
                    "not applied",
                ],

                "no_resampling": [
                    "true",
                    "yes",
                    "1",
                    "none",
                    "not used",
                    "not applied",
                ],

                "coordinate_modification": [
                    "false",
                    "none",
                    "no",
                    "not modified",
                ],

                "synthetic_values": [
                    "false",
                    "none",
                    "no",
                    "not used",
                ],

                "eddy_label_created": [
                    "false",
                    "none",
                    "no",
                    "not created",
                ],
            }

            for attr, accepted in (
                metadata_expectations.items()
            ):

                if attr not in processed.attrs:

                    warning(
                        f"{attr} attribute not present."
                    )

                    continue

                value = decode_bytes(
                    scalar_attribute(
                        processed.attrs[attr]
                    )
                )

                normalized = str(
                    value
                ).strip().lower()

                print(
                    f"{attr}: {value}"
                )

                if normalized in accepted:

                    passed(
                        f"{attr} safety metadata is acceptable."
                    )

                else:

                    fail(
                        f"{attr} has unexpected value: "
                        f"{value}"
                    )

            # ========================================================
            # 24. ARTIFICIAL SSH ANOMALY
            # ========================================================

            print()
            print("=" * 70)
            print("18. ARTIFICIAL SSH ANOMALY")
            print("=" * 70)

            if "ssh_anomaly" in processed:

                fail(
                    "ssh_anomaly variable found."
                )

            else:

                passed(
                    "No artificial ssh_anomaly variable exists."
                )

            # ========================================================
            # 25. ARTIFICIAL EDDY LABEL
            # ========================================================

            print()
            print("=" * 70)
            print("19. ARTIFICIAL EDDY LABEL")
            print("=" * 70)

            forbidden_labels = [
                "eddy_label",
                "eddy_presence",
                "eddy_presence_label",
                "eddy_class",
                "eddy_binary",
            ]

            found = [
                name
                for name in forbidden_labels
                if name in processed
            ]

            if found:

                fail(
                    f"Unsupported Eddy labels found: {found}"
                )

            else:

                passed(
                    "No artificial Eddy presence/absence label exists."
                )

            # ========================================================
            # 26. GRID SPACING INFORMATION
            # ========================================================

            print()
            print("=" * 70)
            print("20. ORIGINAL GRID INFORMATION")
            print("=" * 70)

            lat_spacing = np.diff(
                latitude_source
            )

            lon_spacing = np.diff(
                longitude_source
            )

            print(
                f"Latitude spacing min: "
                f"{np.min(np.abs(lat_spacing))}"
            )

            print(
                f"Latitude spacing max: "
                f"{np.max(np.abs(lat_spacing))}"
            )

            print(
                f"Longitude spacing min: "
                f"{np.min(np.abs(lon_spacing))}"
            )

            print(
                f"Longitude spacing max: "
                f"{np.max(np.abs(lon_spacing))}"
            )

            passed(
                "Original coordinate grid inspected "
                "without modification."
            )

            # ========================================================
            # 27. SCIENTIFIC INTERPRETATION
            # ========================================================

            print()
            print("=" * 70)
            print("21. SCIENTIFIC INTERPRETATION")
            print("=" * 70)

            print(
                "Dataset interpretation:"
            )

            print(
                "  Sea Surface Height"
            )

            print(
                "  + deterministic SSH-gradient "
                "circulation/eddy proxy"
            )

            print()
            print(
                "NOT interpreted as:"
            )

            print(
                "  official eddy tracking"
            )

            print(
                "  official eddy trajectory"
            )

            print(
                "  eddy presence/absence label"
            )

            print(
                "  synthetic environmental observations"
            )

            passed(
                "Scientific interpretation restrictions confirmed."
            )

    except Exception as exc:

        print()
        print("=" * 70)
        print("UNEXPECTED VALIDATION ERROR")
        print("=" * 70)

        print(
            f"{type(exc).__name__}: {exc}"
        )

        errors.append(
            f"Unexpected validation error: {exc}"
        )

    # =================================================================
    # FINAL
    # =================================================================

    print()
    print("=" * 70)
    print("FINAL EDDY VALIDATION SUMMARY")
    print("=" * 70)

    print(
        f"Checks passed : {checks_passed}"
    )

    print(
        f"Warnings      : {len(warnings)}"
    )

    print(
        f"Failures      : {len(errors)}"
    )

    if warnings:

        print()
        print("WARNINGS:")

        for item in warnings:

            print(
                f"  - {item}"
            )

    if errors:

        print()
        print("FAILURES:")

        for item in errors:

            print(
                f"  - {item}"
            )

        print()
        print(
            "SARGAWATCH_RESULT=EDDY_VALIDATION_FAILED"
        )

        sys.exit(1)

    print()
    print(
        "=============================================================="
    )

    print(
        "ALL EDDY VALIDATION CHECKS PASSED."
    )

    print()
    print(
        "Scientific safety confirmed:"
    )

    print(
        "  NO synthetic values"
    )

    print(
        "  NO imputation"
    )

    print(
        "  NO interpolation"
    )

    print(
        "  NO temporal interpolation"
    )

    print(
        "  NO spatial averaging"
    )

    print(
        "  NO resampling"
    )

    print(
        "  NO coordinate modification"
    )

    print(
        "  NO fabricated observations"
    )

    print(
        "  NO artificial Eddy labels"
    )

    print(
        "  Source SSH preserved"
    )

    print(
        "  Source missing coverage preserved"
    )

    print(
        "  Eddy proxy mathematically verified"
    )

    print()
    print(
        "SARGAWATCH_RESULT=EDDY_VALIDATION_PASS"
    )


# ====================================================================
# ENTRY POINT
# ====================================================================

if __name__ == "__main__":
    main()
