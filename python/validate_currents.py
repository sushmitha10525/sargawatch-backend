from pathlib import Path
import csv
import math
import statistics
import xarray as xr

BASE_DIR = Path(__file__).resolve().parent.parent
PROCESSED_DIR = BASE_DIR / "processed_data"

NC_FILE = PROCESSED_DIR / "indian_ocean_currents_processed.nc"
CSV_FILE = PROCESSED_DIR / "sargawatch_grid_currents.csv"

print("=" * 70)
print("SARGAWATCH STEP 42.6")
print("INDEPENDENT OCEAN CURRENTS VALIDATION")
print("=" * 70)

errors = 0
warnings = 0

def passed(msg):
    print(f"PASS: {msg}")

def failed(msg):
    global errors
    errors += 1
    print(f"FAIL: {msg}")

def warning(msg):
    global warnings
    warnings += 1
    print(f"WARNING: {msg}")

# ------------------------------------------------------------------
# 1. File existence
# ------------------------------------------------------------------
print("\n[1] FILE EXISTENCE")

if NC_FILE.exists():
    passed(f"Processed NetCDF exists: {NC_FILE}")
else:
    failed(f"Processed NetCDF missing: {NC_FILE}")

if CSV_FILE.exists():
    passed(f"Processed CSV exists: {CSV_FILE}")
else:
    failed(f"Processed CSV missing: {CSV_FILE}")

if errors:
    print(f"\nSARGAWATCH_RESULT=CURRENT_VALIDATION_FAILED")
    raise SystemExit(1)

# ------------------------------------------------------------------
# 2. NetCDF structure
# ------------------------------------------------------------------
print("\n[2] NETCDF STRUCTURE")

try:
    ds = xr.open_dataset(NC_FILE, decode_times=False)

    required_vars = [
        "uo",
        "vo",
        "current_speed",
        "current_direction",
        "latitude",
        "longitude",
    ]

    for var in required_vars:
        if var in ds:
            passed(f"Variable present: {var}")
        else:
            failed(f"Required variable missing: {var}")

    for dim in ["latitude", "longitude"]:
        if dim in ds.dims:
            passed(f"Dimension present: {dim}")
        else:
            failed(f"Required dimension missing: {dim}")

except Exception as exc:
    failed(f"Unable to open processed NetCDF: {exc}")
    print("\nSARGAWATCH_RESULT=CURRENT_VALIDATION_FAILED")
    raise SystemExit(1)

# ------------------------------------------------------------------
# 3. Grid and coordinate checks
# ------------------------------------------------------------------
print("\n[3] GRID AND COORDINATES")

try:
    lat = ds["latitude"].values
    lon = ds["longitude"].values

    if len(lat) == 721:
        passed(f"Latitude count = {len(lat)}")
    else:
        failed(f"Unexpected latitude count: {len(lat)}")

    if len(lon) == 961:
        passed(f"Longitude count = {len(lon)}")
    else:
        failed(f"Unexpected longitude count: {len(lon)}")

    if float(lat.min()) >= -30.001 and float(lat.max()) <= 30.001:
        passed(f"Latitude coverage preserved: {float(lat.min())} to {float(lat.max())}")
    else:
        failed("Latitude coverage outside expected Indian Ocean region")

    if float(lon.min()) >= 39.999 and float(lon.max()) <= 120.001:
        passed(f"Longitude coverage preserved: {float(lon.min())} to {float(lon.max())}")
    else:
        failed("Longitude coverage outside expected Indian Ocean region")

    if len(lat) > 1:
        lat_diff = abs(float(statistics.mean(
            [abs(float(lat[i + 1]) - float(lat[i])) for i in range(len(lat) - 1)]
        )))
        if abs(lat_diff - (1 / 12)) < 1e-4:
            passed(f"Native latitude spacing retained: {lat_diff}")
        else:
            failed(f"Unexpected latitude spacing: {lat_diff}")

    if len(lon) > 1:
        lon_diff = abs(float(statistics.mean(
            [abs(float(lon[i + 1]) - float(lon[i])) for i in range(len(lon) - 1)]
        )))
        if abs(lon_diff - (1 / 12)) < 1e-4:
            passed(f"Native longitude spacing retained: {lon_diff}")
        else:
            failed(f"Unexpected longitude spacing: {lon_diff}")

except Exception as exc:
    failed(f"Grid validation error: {exc}")

# ------------------------------------------------------------------
# 4. Current variables
# ------------------------------------------------------------------
print("\n[4] CURRENT VARIABLES")

for var in ["uo", "vo", "current_speed", "current_direction"]:
    if var not in ds:
        continue

    values = ds[var].values
    finite = values[__import__("numpy").isfinite(values)]

    if finite.size == 0:
        failed(f"{var}: no finite observations")
        continue

    passed(f"{var}: {finite.size:,} finite observations")

    if not __import__("numpy").isfinite(values).all():
        missing = values.size - finite.size
        passed(f"{var}: {missing:,} missing/non-finite cells preserved")
    else:
        passed(f"{var}: no non-finite values")

# ------------------------------------------------------------------
# 5. Deterministic speed validation
# ------------------------------------------------------------------
print("\n[5] DETERMINISTIC SPEED VALIDATION")

import numpy as np

try:
    uo = ds["uo"].values
    vo = ds["vo"].values
    speed = ds["current_speed"].values

    expected_speed = np.sqrt(uo ** 2 + vo ** 2)

    valid = (
        np.isfinite(uo)
        & np.isfinite(vo)
        & np.isfinite(speed)
    )

    if valid.any():
        max_diff = float(np.max(np.abs(speed[valid] - expected_speed[valid])))

        if max_diff < 1e-6:
            passed(f"Current speed = sqrt(uo² + vo²), max difference {max_diff}")
        else:
            failed(f"Current speed mismatch, max difference {max_diff}")
    else:
        failed("No valid uo/vo/speed cells for deterministic check")

except Exception as exc:
    failed(f"Speed calculation validation error: {exc}")

# ------------------------------------------------------------------
# 6. Direction validation
# ------------------------------------------------------------------
print("\n[6] CURRENT DIRECTION VALIDATION")

try:
    direction = ds["current_direction"].values

    valid_direction = direction[np.isfinite(direction)]

    if valid_direction.size:
        if float(valid_direction.min()) >= 0 and float(valid_direction.max()) <= 360:
            passed(
                f"Current direction range valid: "
                f"{float(valid_direction.min())} to {float(valid_direction.max())}"
            )
        else:
            failed("Current direction contains values outside 0–360 degrees")
    else:
        failed("No valid current direction values")

except Exception as exc:
    failed(f"Direction validation error: {exc}")

# ------------------------------------------------------------------
# 7. Missing-value preservation
# ------------------------------------------------------------------
print("\n[7] MISSING-VALUE PRESERVATION")

try:
    for var in ["uo", "vo"]:
        values = ds[var].values
        missing = int(np.count_nonzero(~np.isfinite(values)))

        if missing == 184459:
            passed(f"{var}: expected missing count preserved = {missing:,}")
        else:
            warning(
                f"{var}: missing count = {missing:,}; "
                f"expected previous validated count 184,459"
            )

except Exception as exc:
    failed(f"Missing-value validation error: {exc}")

# ------------------------------------------------------------------
# 8. Scientific safety audit
# ------------------------------------------------------------------
print("\n[8] SCIENTIFIC SAFETY AUDIT")

attrs = ds.attrs

safety_fields = {
    "interpolation_used": "no",
    "imputation_used": "no",
    "spatial_averaging_used": "no",
    "resampling_used": "no",
    "synthetic_data_used": "no",
    "coordinate_modification": "no",
    "label_modification": "no",
}

for key, expected in safety_fields.items():
    actual = str(attrs.get(key, "")).strip().lower()

    if actual == expected:
        passed(f"{key} = {expected}")
    else:
        failed(f"{key} expected '{expected}', found '{actual}'")

# ------------------------------------------------------------------
# 9. Provenance
# ------------------------------------------------------------------
print("\n[9] PROVENANCE")

provenance = {
    "source_dataset_id": "cmems_mod_glo_phy-cur_anfc_0.083deg_P1D-m",
    "source_variable": None,
    "source_file": "indian_ocean_currents_latest.nc",
}

for key, expected in provenance.items():
    actual = attrs.get(key)

    if key == "source_variable":
        if actual:
            passed(f"{key} = {actual}")
        else:
            warning(f"{key} metadata not available")
    elif str(actual) == expected:
        passed(f"{key} = {actual}")
    else:
        failed(f"{key}: expected {expected}, found {actual}")

# ------------------------------------------------------------------
# 10. Source observation time
# ------------------------------------------------------------------
print("\n[10] SOURCE OBSERVATION TIME")

if "source_time" in ds:
    source_time = ds["source_time"].values

    if np.size(source_time) == 1:
        raw_time = float(np.ravel(source_time)[0])
        units = ds["source_time"].attrs.get("units")
        calendar = ds["source_time"].attrs.get("calendar", "gregorian")

        if units:
            passed(
                f"source_time retained as CF numeric metadata: "
                f"{raw_time} ({units}, {calendar})"
            )
        else:
            warning("source_time exists but CF units metadata is missing")
    else:
        failed("source_time does not contain exactly one observation")
else:
    warning("source_time variable not present")

# ------------------------------------------------------------------
# 11. CSV validation
# ------------------------------------------------------------------
print("\n[11] CSV VALIDATION")

try:
    with open(CSV_FILE, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        rows = list(reader)

    expected_columns = [
        "latitude",
        "longitude",
        "uo",
        "vo",
        "current_speed",
        "current_direction",
    ]

    for col in expected_columns:
        if col in reader.fieldnames:
            passed(f"CSV column present: {col}")
        else:
            failed(f"CSV column missing: {col}")

    if len(rows) == 508422:
        passed(f"CSV row count = {len(rows):,}")
    else:
        warning(f"CSV row count = {len(rows):,}; expected 508,422")

    duplicate_keys = set()
    duplicates = 0

    for row in rows:
        key = (row.get("latitude"), row.get("longitude"))

        if key in duplicate_keys:
            duplicates += 1
        else:
            duplicate_keys.add(key)

    if duplicates == 0:
        passed("CSV contains no duplicate latitude/longitude observations")
    else:
        failed(f"CSV contains {duplicates:,} duplicate coordinate observations")

except Exception as exc:
    failed(f"CSV validation error: {exc}")

# ------------------------------------------------------------------
# 12. Final result
# ------------------------------------------------------------------
print("\n" + "=" * 70)
print("CURRENT VALIDATION SUMMARY")
print("=" * 70)
print(f"Failures : {errors}")
print(f"Warnings : {warnings}")

if errors == 0:
    print("\nSARGAWATCH_RESULT=CURRENT_VALIDATION_PASS")
else:
    print("\nSARGAWATCH_RESULT=CURRENT_VALIDATION_FAILED")

ds.close()

if errors:
    raise SystemExit(1)
