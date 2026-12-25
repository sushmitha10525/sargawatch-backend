"""
======================================================================
SARGAWATCH - NUTRIENTS VALIDATION
STRICT HDF5 / NETCDF4 RAW-DATA VALIDATION
======================================================================

PURPOSE
-------
Validate the already-downloaded Sargassum environmental nutrient
NetCDF4 file without importing netCDF4 or xarray.

DATASET
-------
cmems_mod_glo_bgc-nut_anfc_0.25deg_P1D-m

REQUIRED VARIABLES
------------------
    no3
    po4
    si

SCIENTIFIC SAFETY RULES
-----------------------
NO synthetic values
NO imputation
NO interpolation
NO spatial averaging
NO temporal interpolation
NO resampling
NO coordinate modification
NO fabricated dates
NO fabricated depth
NO fabricated environmental observations

IMPORTANT
---------
This validator READS the raw file only.
It DOES NOT modify the source file.

It verifies the actual contents of the downloaded NetCDF/HDF5 file.

======================================================================
"""

import os
import sys
import numpy as np
import h5py


# ======================================================================
# CONFIGURATION
# ======================================================================

FILE = os.path.join(
    "datasets",
    "nutrients",
    "indian_ocean_nutrients.nc"
)

DATASET_ID = "cmems_mod_glo_bgc-nut_anfc_0.25deg_P1D-m"

REQUIRED_VARIABLES = [
    "no3",
    "po4",
    "si"
]

# Expected Indian Ocean acquisition region used by SARGAWATCH.
EXPECTED_MIN_LON = 40.0
EXPECTED_MAX_LON = 120.0
EXPECTED_MIN_LAT = -30.0
EXPECTED_MAX_LAT = 30.0

# Small numerical tolerance for coordinate boundary checks.
COORD_TOLERANCE = 1e-6


# ======================================================================
# COUNTERS
# ======================================================================

failures = 0
warnings = 0


def fail(message):
    global failures
    failures += 1
    print(f"FAIL: {message}")


def warn(message):
    global warnings
    warnings += 1
    print(f"WARNING: {message}")


def passed(message):
    print(f"PASS: {message}")


# ======================================================================
# HEADER
# ======================================================================

print("=" * 78)
print("SARGAWATCH - NUTRIENTS VALIDATION")
print("STRICT HDF5 / NETCDF4 RAW-DATA VALIDATION")
print("=" * 78)
print()

print("FILE:")
print(os.path.abspath(FILE))
print()

print("DATASET:")
print(DATASET_ID)
print()

print("REQUIRED VARIABLES:")
print(", ".join(REQUIRED_VARIABLES))
print()


# ======================================================================
# CHECK 1 - FILE EXISTS
# ======================================================================

print("=" * 78)
print("1. CHECKING RAW NUTRIENT FILE")
print("=" * 78)

if not os.path.exists(FILE):

    fail("Nutrient file does not exist.")

    print("Expected path:")
    print(os.path.abspath(FILE))

    print()
    print("SARGAWATCH_RESULT=NUTRIENT_VALIDATION_FAIL")
    sys.exit(1)

file_size = os.path.getsize(FILE)

if file_size == 0:

    fail("Nutrient file is empty.")

    print()
    print("SARGAWATCH_RESULT=NUTRIENT_VALIDATION_FAIL")
    sys.exit(1)

passed("Nutrient file exists.")
print(f"File size: {file_size:,} bytes")
print(f"File size: {file_size / (1024 * 1024):.2f} MB")
print()


# ======================================================================
# CHECK 2 - OPEN WITH H5PY
# ======================================================================

print("=" * 78)
print("2. OPENING RAW FILE USING H5PY")
print("=" * 78)

try:

    h5 = h5py.File(FILE, "r")

except Exception as e:

    fail("Could not open file as HDF5/NetCDF4.")

    print("Error:")
    print(repr(e))

    print()
    print("SARGAWATCH_RESULT=NUTRIENT_VALIDATION_FAIL")
    sys.exit(1)

passed("File opened successfully using h5py.")
print()


# ======================================================================
# CHECK 3 - ROOT FILE STRUCTURE
# ======================================================================

print("=" * 78)
print("3. INSPECTING HDF5 DATASET STRUCTURE")
print("=" * 78)

datasets_found = {}


def visit_item(name, obj):

    if isinstance(obj, h5py.Dataset):
        datasets_found[name] = obj


h5.visititems(visit_item)

if not datasets_found:

    fail("No HDF5 datasets found inside the file.")

    h5.close()

    print()
    print("SARGAWATCH_RESULT=NUTRIENT_VALIDATION_FAIL")
    sys.exit(1)

passed(
    f"Found {len(datasets_found)} HDF5 dataset(s)."
)

print()

for name, ds in datasets_found.items():

    print(
        f"{name}"
        f" | shape={ds.shape}"
        f" | dtype={ds.dtype}"
    )

print()


# ======================================================================
# HELPER - EXACT BASENAME MATCH
# ======================================================================

def find_dataset(variable_name):

    matches = []

    for path, ds in datasets_found.items():

        basename = path.split("/")[-1]

        if basename == variable_name:

            matches.append((path, ds))

    if len(matches) == 0:
        return None

    if len(matches) > 1:

        warn(
            f"Multiple datasets found with basename "
            f"'{variable_name}'. Using first exact match."
        )

    return matches[0]


def find_by_basename(candidates):

    for candidate in candidates:

        result = find_dataset(candidate)

        if result is not None:
            return result

    return None


# ======================================================================
# CHECK 4 - REQUIRED NUTRIENT VARIABLES
# ======================================================================

print("=" * 78)
print("4. CHECKING REQUIRED NUTRIENT VARIABLES")
print("=" * 78)

nutrient_datasets = {}

for variable in REQUIRED_VARIABLES:

    result = find_dataset(variable)

    if result is None:

        fail(
            f"Required nutrient variable '{variable}' "
            f"was not found."
        )

    else:

        path, ds = result

        nutrient_datasets[variable] = ds

        passed(f"{variable} found.")

        print(f"      Path  : {path}")
        print(f"      Shape : {ds.shape}")
        print(f"      Dtype : {ds.dtype}")

print()

if failures > 0:

    h5.close()

    print("=" * 78)
    print("FINAL RESULT")
    print("=" * 78)
    print("SARGAWATCH_RESULT=NUTRIENT_VALIDATION_FAIL")
    sys.exit(1)


# ======================================================================
# FIND COORDINATES
# ======================================================================

LAT_RESULT = find_by_basename(
    [
        "latitude",
        "lat",
        "nav_lat",
        "y"
    ]
)

LON_RESULT = find_by_basename(
    [
        "longitude",
        "lon",
        "nav_lon",
        "x"
    ]
)

TIME_RESULT = find_by_basename(
    [
        "time",
        "TIME",
        "datetime",
        "date"
    ]
)

DEPTH_RESULT = find_by_basename(
    [
        "depth",
        "deptht",
        "depthu",
        "depthv",
        "lev",
        "level"
    ]
)


# ======================================================================
# CHECK 5 - LATITUDE
# ======================================================================

print("=" * 78)
print("5. LATITUDE COORDINATE VALIDATION")
print("=" * 78)

lat_numeric = None

if LAT_RESULT is None:

    fail("Latitude coordinate dataset was not found.")

else:

    lat_path, lat_ds = LAT_RESULT

    try:

        lat_raw = lat_ds[()]
        lat_numeric = np.asarray(
            lat_raw,
            dtype=np.float64
        )

        finite = np.isfinite(lat_numeric)

        if not np.any(finite):

            fail("Latitude contains no finite values.")

        else:

            lat_min = float(np.nanmin(lat_numeric))
            lat_max = float(np.nanmax(lat_numeric))

            passed(
                f"Latitude coordinate found: {lat_path}"
            )

            print(f"Shape: {lat_numeric.shape}")
            print(f"Minimum: {lat_min}")
            print(f"Maximum: {lat_max}")
            print(
                "Finite values: "
                f"{np.count_nonzero(finite):,}"
            )

            if lat_min < -90.0 or lat_max > 90.0:

                fail(
                    "Latitude contains values outside "
                    "the physical range -90 to +90 degrees."
                )

            else:

                passed(
                    "Latitude values are within "
                    "the physical range."
                )

            if (
                lat_min < EXPECTED_MIN_LAT - COORD_TOLERANCE
                or
                lat_max > EXPECTED_MAX_LAT + COORD_TOLERANCE
            ):

                warn(
                    "Latitude extends outside the configured "
                    "SARGAWATCH Indian Ocean region."
                )

            else:

                passed(
                    "Latitude lies within the configured "
                    "SARGAWATCH acquisition region."
                )

    except Exception as e:

        fail("Could not read latitude.")
        print(repr(e))

print()


# ======================================================================
# CHECK 6 - LONGITUDE
# ======================================================================

print("=" * 78)
print("6. LONGITUDE COORDINATE VALIDATION")
print("=" * 78)

lon_numeric = None

if LON_RESULT is None:

    fail("Longitude coordinate dataset was not found.")

else:

    lon_path, lon_ds = LON_RESULT

    try:

        lon_raw = lon_ds[()]

        lon_numeric = np.asarray(
            lon_raw,
            dtype=np.float64
        )

        finite = np.isfinite(lon_numeric)

        if not np.any(finite):

            fail("Longitude contains no finite values.")

        else:

            lon_min = float(np.nanmin(lon_numeric))
            lon_max = float(np.nanmax(lon_numeric))

            passed(
                f"Longitude coordinate found: {lon_path}"
            )

            print(f"Shape: {lon_numeric.shape}")
            print(f"Minimum: {lon_min}")
            print(f"Maximum: {lon_max}")
            print(
                "Finite values: "
                f"{np.count_nonzero(finite):,}"
            )

            if lon_min < -180.0 or lon_max > 360.0:

                fail(
                    "Longitude contains values outside "
                    "the accepted physical coordinate range."
                )

            else:

                passed(
                    "Longitude values are within "
                    "the accepted physical range."
                )

            if (
                lon_min < EXPECTED_MIN_LON - COORD_TOLERANCE
                or
                lon_max > EXPECTED_MAX_LON + COORD_TOLERANCE
            ):

                warn(
                    "Longitude extends outside the configured "
                    "SARGAWATCH Indian Ocean region."
                )

            else:

                passed(
                    "Longitude lies within the configured "
                    "SARGAWATCH acquisition region."
                )

    except Exception as e:

        fail("Could not read longitude.")
        print(repr(e))

print()


# ======================================================================
# CHECK 7 - TIME
# ======================================================================

print("=" * 78)
print("7. ACTUAL SOURCE TIME VALIDATION")
print("=" * 78)

actual_time_found = False

if TIME_RESULT is None:

    fail("Time coordinate dataset was not found.")

else:

    time_path, time_ds = TIME_RESULT

    try:

        time_raw = time_ds[()]

        time_numeric = np.asarray(
            time_raw,
            dtype=np.float64
        )

        finite_time = np.isfinite(time_numeric)

        print(f"Path: {time_path}")
        print(f"Shape: {np.shape(time_raw)}")
        print(f"Dtype: {time_ds.dtype}")
        print()
        print("RAW TIME VALUE(S):")
        print(time_raw)

        if not np.any(finite_time):

            fail("Time coordinate contains no finite values.")

        else:

            passed("Actual source time values are present.")

            actual_time_found = True

        print()
        print("TIME ATTRIBUTES:")

        if len(time_ds.attrs) == 0:

            warn("Time dataset has no attributes.")

        else:

            for key, value in time_ds.attrs.items():

                print(f"{key}: {value}")

            units = time_ds.attrs.get("units", None)
            calendar = time_ds.attrs.get("calendar", None)

            if units is not None:

                passed("Time units metadata is present.")

            else:

                warn(
                    "Time units metadata is not present."
                )

            if calendar is not None:

                passed(
                    "Time calendar metadata is present."
                )

            else:

                warn(
                    "Time calendar metadata is not present."
                )

    except Exception as e:

        fail("Could not read actual source time.")
        print(repr(e))

print()


# ======================================================================
# CHECK 8 - DEPTH
# ======================================================================

print("=" * 78)
print("8. ACTUAL SOURCE DEPTH VALIDATION")
print("=" * 78)

actual_depth_found = False

depth_numeric = None

if DEPTH_RESULT is None:

    fail("Depth coordinate dataset was not found.")

else:

    depth_path, depth_ds = DEPTH_RESULT

    try:

        depth_raw = depth_ds[()]

        depth_numeric = np.asarray(
            depth_raw,
            dtype=np.float64
        )

        finite_depth = np.isfinite(depth_numeric)

        print(f"Path: {depth_path}")
        print(f"Shape: {np.shape(depth_raw)}")
        print(f"Dtype: {depth_ds.dtype}")

        print()
        print("RAW DEPTH VALUE(S):")
        print(depth_raw)

        if not np.any(finite_depth):

            fail(
                "Depth coordinate contains no finite values."
            )

        else:

            actual_depth_found = True

            passed(
                "Actual source depth values are present."
            )

            print()
            print("DEPTH NUMERIC SUMMARY:")

            print(
                f"Minimum depth: "
                f"{np.nanmin(depth_numeric)}"
            )

            print(
                f"Maximum depth: "
                f"{np.nanmax(depth_numeric)}"
            )

            print(
                "Finite depth values: "
                f"{np.count_nonzero(finite_depth):,}"
            )

            if np.nanmin(depth_numeric) < 0:

                fail(
                    "Depth contains negative values."
                )

            else:

                passed(
                    "Depth values are non-negative."
                )

        print()
        print("DEPTH ATTRIBUTES:")

        if len(depth_ds.attrs) == 0:

            warn("Depth dataset has no attributes.")

        else:

            for key, value in depth_ds.attrs.items():

                print(f"{key}: {value}")

    except Exception as e:

        fail("Could not read actual source depth.")
        print(repr(e))

print()


# ======================================================================
# CHECK 9 - DIMENSION / SHAPE CONSISTENCY
# ======================================================================

print("=" * 78)
print("9. DIMENSION / SHAPE CONSISTENCY")
print("=" * 78)

shapes = {}

for variable, ds in nutrient_datasets.items():

    shapes[variable] = ds.shape

    print(
        f"{variable.upper()} shape: "
        f"{ds.shape}"
    )

unique_shapes = set(shapes.values())

if len(unique_shapes) == 1:

    passed(
        "NO3, PO4 and SI have identical source array shapes."
    )

else:

    fail(
        "NO3, PO4 and SI do not have identical source shapes."
    )

print()

if lat_numeric is not None:

    print(
        f"Latitude shape: {lat_numeric.shape}"
    )

if lon_numeric is not None:

    print(
        f"Longitude shape: {lon_numeric.shape}"
    )

if depth_numeric is not None:

    print(
        f"Depth shape: {depth_numeric.shape}"
    )

print()


# ======================================================================
# CHECK 10 - NUTRIENT VALUES
# ======================================================================

print("=" * 78)
print("10. NUTRIENT VALUE VALIDATION")
print("=" * 78)

for variable in REQUIRED_VARIABLES:

    ds = nutrient_datasets[variable]

    print()
    print(f"VARIABLE: {variable.upper()}")
    print("-" * 60)

    print(f"Shape: {ds.shape}")
    print(f"Dtype: {ds.dtype}")

    try:

        data = np.asarray(ds[()])

        numeric = np.asarray(
            data,
            dtype=np.float64
        )

        total_count = numeric.size

        finite = np.isfinite(numeric)

        finite_count = np.count_nonzero(finite)

        missing_count = total_count - finite_count

        print(
            f"Total values      : "
            f"{total_count:,}"
        )

        print(
            f"Finite values     : "
            f"{finite_count:,}"
        )

        print(
            f"Missing/nonfinite : "
            f"{missing_count:,}"
        )

        if finite_count == 0:

            fail(
                f"{variable} contains no finite observations."
            )

        else:

            minimum = float(np.nanmin(numeric))
            maximum = float(np.nanmax(numeric))
            mean = float(np.nanmean(numeric))

            print(f"Minimum: {minimum}")
            print(f"Maximum: {maximum}")
            print(f"Mean   : {mean}")

            passed(
                f"{variable} contains finite real source observations."
            )

        # ----------------------------------------------------------
        # Fill-value metadata
        # ----------------------------------------------------------

        fill_value = ds.attrs.get(
            "_FillValue",
            None
        )

        missing_value = ds.attrs.get(
            "missing_value",
            None
        )

        print()
        print("MISSING-VALUE METADATA:")

        if fill_value is not None:

            print(f"_FillValue: {fill_value}")
            passed(
                f"{variable} contains _FillValue metadata."
            )

        else:

            warn(
                f"{variable} has no _FillValue attribute."
            )

        if missing_value is not None:

            print(
                f"missing_value: "
                f"{missing_value}"
            )

        # ----------------------------------------------------------
        # Packing metadata
        # ----------------------------------------------------------

        print()
        print("PACKING METADATA:")

        scale_factor = ds.attrs.get(
            "scale_factor",
            None
        )

        add_offset = ds.attrs.get(
            "add_offset",
            None
        )

        if scale_factor is not None:

            print(
                f"scale_factor: "
                f"{scale_factor}"
            )

            passed(
                f"{variable} scale_factor metadata preserved."
            )

        if add_offset is not None:

            print(
                f"add_offset: "
                f"{add_offset}"
            )

            passed(
                f"{variable} add_offset metadata preserved."
            )

        if (
            scale_factor is None
            and
            add_offset is None
        ):

            print(
                "No packing metadata present."
            )

    except Exception as e:

        fail(
            f"Could not independently read "
            f"{variable} values."
        )

        print(repr(e))

print()


# ======================================================================
# CHECK 11 - NUTRIENT VARIABLE ATTRIBUTES
# ======================================================================

print("=" * 78)
print("11. NUTRIENT VARIABLE ATTRIBUTES")
print("=" * 78)

for variable in REQUIRED_VARIABLES:

    ds = nutrient_datasets[variable]

    print()
    print(f"{variable.upper()} ATTRIBUTES")
    print("-" * 60)

    if len(ds.attrs) == 0:

        warn(
            f"{variable} has no variable attributes."
        )

    else:

        for key, value in ds.attrs.items():

            try:
                print(f"{key}: {value}")

            except Exception:
                print(
                    f"{key}: <unprintable>"
                )

print()


# ======================================================================
# CHECK 12 - ROOT / GLOBAL ATTRIBUTES
# ======================================================================

print("=" * 78)
print("12. ROOT / GLOBAL ATTRIBUTES")
print("=" * 78)

if len(h5.attrs) == 0:

    warn(
        "No root/global attributes found."
    )

else:

    passed(
        "Root/global attributes are present."
    )

    for key, value in h5.attrs.items():

        try:

            print(
                f"{key}: {value}"
            )

        except Exception:

            print(
                f"{key}: <unprintable>"
            )

print()


# ======================================================================
# CHECK 13 - PROVENANCE SEARCH
# ======================================================================

print("=" * 78)
print("13. SOURCE / PROVENANCE METADATA")
print("=" * 78)

provenance_keywords = [
    "source",
    "dataset",
    "institution",
    "title",
    "product",
    "provider",
    "copernicus",
    "doi",
    "history",
    "reference",
    "license",
    "creator"
]

provenance_found = False


def inspect_provenance(name, attrs):

    global provenance_found

    for key, value in attrs.items():

        key_text = str(key).lower()

        if any(
            keyword in key_text
            for keyword in provenance_keywords
        ):

            provenance_found = True

            try:

                print(
                    f"{name} | "
                    f"{key}: {value}"
                )

            except Exception:

                print(
                    f"{name} | "
                    f"{key}: <unprintable>"
                )


inspect_provenance(
    "ROOT",
    h5.attrs
)

for path, ds in datasets_found.items():

    inspect_provenance(
        path,
        ds.attrs
    )


if provenance_found:

    passed(
        "Provenance/source-related metadata was found."
    )

else:

    warn(
        "No obvious provenance-related attributes were found."
    )

print()


# ======================================================================
# CHECK 14 - RAW FILE SAFETY / PROCESSING INDICATORS
# ======================================================================

print("=" * 78)
print("14. RAW-FILE PROCESSING / SYNTHETIC-VALUE SAFETY CHECK")
print("=" * 78)

processing_keywords = [
    "interpolation",
    "interpolated",
    "imputation",
    "imputed",
    "synthetic",
    "spatial_average",
    "spatial averaging",
    "resampling",
    "resampled",
    "temporal_interpolation",
    "temporal interpolation",
    "fabricated"
]

processing_metadata_found = []

for name, attrs in [
    ("ROOT", h5.attrs)
]:

    for key, value in attrs.items():

        key_text = str(key).lower()
        value_text = str(value).lower()

        combined = (
            key_text + " " + value_text
        )

        for keyword in processing_keywords:

            if keyword in combined:

                processing_metadata_found.append(
                    (
                        name,
                        key,
                        value
                    )
                )

                break


for variable, ds in nutrient_datasets.items():

    for key, value in ds.attrs.items():

        key_text = str(key).lower()
        value_text = str(value).lower()

        combined = (
            key_text + " " + value_text
        )

        for keyword in processing_keywords:

            if keyword in combined:

                processing_metadata_found.append(
                    (
                        variable,
                        key,
                        value
                    )
                )

                break


if processing_metadata_found:

    warn(
        "Processing-related metadata keywords were found "
        "in the raw file. Review the entries below."
    )

    for item in processing_metadata_found:

        print(
            f"{item[0]} | "
            f"{item[1]}: "
            f"{item[2]}"
        )

else:

    passed(
        "No obvious synthetic/interpolation/imputation/"
        "resampling metadata indicators found in raw file."
    )

print()


# ======================================================================
# CHECK 15 - EXPECTED DATASET ID IN METADATA
# ======================================================================

print("=" * 78)
print("15. DATASET IDENTIFICATION CHECK")
print("=" * 78)

dataset_id_found = False

dataset_id_strings = []


def collect_text(value):

    if isinstance(value, bytes):

        try:
            return value.decode(
                "utf-8",
                errors="replace"
            )

        except Exception:

            return str(value)

    return str(value)


for key, value in h5.attrs.items():

    dataset_id_strings.append(
        collect_text(value)
    )

for variable, ds in nutrient_datasets.items():

    for key, value in ds.attrs.items():

        dataset_id_strings.append(
            collect_text(value)
        )


combined_metadata = " ".join(
    dataset_id_strings
).lower()

if "cmems" in combined_metadata:

    dataset_id_found = True

    passed(
        "CMEMS-related metadata was found."
    )

else:

    warn(
        "CMEMS identifier was not explicitly found "
        "in the metadata."
    )

if (
    "bgc" in combined_metadata
    or
    "nut" in combined_metadata
    or
    "nutrient" in combined_metadata
):

    passed(
        "Nutrient/BGC-related metadata was found."
    )

else:

    warn(
        "Nutrient/BGC identifier was not explicitly "
        "found in metadata."
    )

print()


# ======================================================================
# CHECK 16 - ACTUAL OBSERVATION SUMMARY
# ======================================================================

print("=" * 78)
print("16. ACTUAL SOURCE OBSERVATION SUMMARY")
print("=" * 78)

print()

if actual_time_found:

    print("ACTUAL TIME VALUE(S) FROM FILE:")

    try:

        print(time_raw)

    except Exception:

        print("<unavailable>")

else:

    print(
        "WARNING: Actual time could not be confirmed."
    )

print()

if actual_depth_found:

    print("ACTUAL DEPTH VALUE(S) FROM FILE:")

    try:

        print(depth_raw)

    except Exception:

        print("<unavailable>")

else:

    print(
        "WARNING: Actual depth could not be confirmed."
    )

print()

if lat_numeric is not None:

    print(
        "ACTUAL LATITUDE RANGE:"
    )

    print(
        f"{np.nanmin(lat_numeric)} "
        f"to "
        f"{np.nanmax(lat_numeric)}"
    )

print()

if lon_numeric is not None:

    print(
        "ACTUAL LONGITUDE RANGE:"
    )

    print(
        f"{np.nanmin(lon_numeric)} "
        f"to "
        f"{np.nanmax(lon_numeric)}"
    )

print()


# ======================================================================
# CLOSE FILE
# ======================================================================

h5.close()


# ======================================================================
# FINAL VALIDATION DECISION
# ======================================================================

print("=" * 78)
print("17. FINAL NUTRIENTS VALIDATION RESULT")
print("=" * 78)

print()
print(f"Failures : {failures}")
print(f"Warnings : {warnings}")
print()

if failures > 0:

    print(
        "RESULT: Nutrient validation FAILED."
    )

    print()
    print(
        "The raw nutrient dataset must NOT be marked "
        "as scientifically validated."
    )

    print(
        "SARGAWATCH_RESULT=NUTRIENT_VALIDATION_FAIL"
    )

    sys.exit(1)


# ----------------------------------------------------------------------
# PASS CONDITIONS
# ----------------------------------------------------------------------

print(
    "PASS: Required nutrient variables are readable."
)

print(
    "PASS: NO3, PO4 and SI contain real finite observations."
)

if actual_time_found:

    print(
        "PASS: Actual source time coordinate was inspected."
    )

if actual_depth_found:

    print(
        "PASS: Actual source depth coordinate was inspected."
    )

print()
print("SCIENTIFIC SAFETY:")
print("    No values were generated by this validator.")
print("    No values were interpolated.")
print("    No values were imputed.")
print("    No spatial averaging was performed.")
print("    No temporal interpolation was performed.")
print("    No coordinates were modified.")
print("    No dates were fabricated.")
print("    No depths were fabricated.")
print()

print("IMPORTANT:")
print(
    "The observation time and depth reported above "
    "come directly from the raw file."
)

print(
    "They must not be replaced with assumed values."
)

print()

if warnings > 0:

    print(
        "VALIDATION STATUS: PASS WITH WARNINGS"
    )

    print(
        "Warnings are metadata/structural cautions and "
        "did not cause a scientific data failure."
    )

else:

    print(
        "VALIDATION STATUS: COMPLETE PASS"
    )

print()

print(
    "SARGAWATCH_RESULT=NUTRIENT_VALIDATION_PASS"
)

print("=" * 78)
print("END OF NUTRIENTS VALIDATION")
print("=" * 78)