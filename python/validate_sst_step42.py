from pathlib import Path
import sys
import json
import math
import numpy as np
import pandas as pd
import xarray as xr

PYTHON_DIR = Path(__file__).resolve().parent
DEFAULT_STAGING = PYTHON_DIR / "processed_data" / "_step42_sst_test"

EXPECTED_SOURCE = "NOAA OISST v2.1"
EXPECTED_VARIABLE = "sst"

def fail(message):
    print(f"FAIL: {message}")
    raise RuntimeError(message)

def check(condition, message):
    if not condition:
        fail(message)
    print(f"PASS: {message}")

def validate(staging_dir):
    staging_dir = Path(staging_dir)

    print("=" * 70)
    print("SARGAWATCH STEP 42.6 — SST STAGING VALIDATION")
    print("=" * 70)
    print(f"Staging folder: {staging_dir}")

    nc_path = staging_dir / "indian_ocean_sst_processed.nc"
    csv_path = staging_dir / "sargawatch_grid_sst.csv"

    check(staging_dir.exists(), "Staging folder exists")
    check(nc_path.exists(), "Processed SST NetCDF exists")
    check(csv_path.exists(), "Processed SST CSV exists")

    print("\n--- NETCDF VALIDATION ---")

    with xr.open_dataset(nc_path, decode_times=False) as ds:
        check(EXPECTED_VARIABLE in ds.data_vars,
              "SST variable exists in NetCDF")

        da = ds[EXPECTED_VARIABLE]

        check(da.ndim == 2,
              "SST is a 2-dimensional spatial field")

        check("latitude" in da.dims and "longitude" in da.dims,
              "SST uses latitude/longitude dimensions")

        values = np.asarray(da.values, dtype=np.float64)

        finite = np.isfinite(values)

        check(np.any(finite),
              "NetCDF contains real finite SST observations")

        finite_values = values[finite]

        check(np.isfinite(finite_values).all(),
              "All retained SST values are finite")

        check(float(np.nanmin(finite_values)) >= -5.0,
              "SST minimum is physically valid")

        check(float(np.nanmax(finite_values)) <= 50.0,
              "SST maximum is physically valid")

        lat = np.asarray(ds["latitude"].values)
        lon = np.asarray(ds["longitude"].values)

        check(len(np.unique(lat)) == len(lat),
              "Latitude coordinates contain no duplicates")

        check(len(np.unique(lon)) == len(lon),
              "Longitude coordinates contain no duplicates")

        lat_min = float(np.min(lat))
        lat_max = float(np.max(lat))
        lon_min = float(np.min(lon))
        lon_max = float(np.max(lon))

        print(f"Latitude coverage : {lat_min} to {lat_max}")
        print(f"Longitude coverage: {lon_min} to {lon_max}")

        check(lat_min >= -30.0 and lat_max <= 30.0,
              "Latitude coverage remains inside SargaWatch region")

        check(lon_min >= 40.0 and lon_max <= 120.0,
              "Longitude coverage remains inside SargaWatch region")

        attrs = dict(da.attrs)

        source = str(attrs.get("source", ""))
        observation_time = attrs.get("observation_time")

        check(EXPECTED_SOURCE.lower() in source.lower(),
              "NOAA OISST v2.1 provenance is present")

        check(observation_time is not None,
              "Observation timestamp is present")

        check("interpolation" in str(attrs.get("processing", "")).lower(),
              "Processing metadata records interpolation policy")

        processing_text = str(attrs.get("processing", "")).lower()

        check("no interpolation" in processing_text,
              "Processing metadata confirms no interpolation")

        check("no imputation" in processing_text,
              "Processing metadata confirms no imputation")

        check("no spatial averaging" in processing_text,
              "Processing metadata confirms no spatial averaging")

        check("no resampling" in processing_text,
              "Processing metadata confirms no resampling")

        print(f"Observation time: {observation_time}")
        print(f"Finite SST values: {int(finite.sum())}")
        print(f"SST minimum: {float(np.min(finite_values))}")
        print(f"SST maximum: {float(np.max(finite_values))}")
        print(f"SST mean: {float(np.mean(finite_values))}")

    print("\n--- CSV VALIDATION ---")

    df = pd.read_csv(csv_path)

    required_columns = {
        "latitude",
        "longitude",
        "sst"
    }

    check(required_columns.issubset(df.columns),
          "CSV contains latitude, longitude and SST columns")

    check(len(df) > 0,
          "CSV contains observations")

    check(df["latitude"].notna().all(),
          "CSV latitude values contain no missing values")

    check(df["longitude"].notna().all(),
          "CSV longitude values contain no missing values")

    check(df["sst"].notna().all(),
          "CSV SST values contain no missing values")

    check(np.isfinite(df["sst"].to_numpy(dtype=float)).all(),
          "CSV SST values are finite")

    duplicate_count = int(
        df.duplicated(subset=["latitude", "longitude"]).sum()
    )

    print(f"Duplicate coordinate rows: {duplicate_count}")

    check(duplicate_count == 0,
          "CSV contains no duplicate latitude/longitude observations")

    print("\n--- NETCDF / CSV CONSISTENCY ---")

    nc_count = int(np.isfinite(values).sum())

    check(
        nc_count == len(df),
        f"NetCDF finite observation count matches CSV ({nc_count})"
    )

    nc_min = float(np.min(finite_values))
    nc_max = float(np.max(finite_values))

    csv_min = float(df["sst"].min())
    csv_max = float(df["sst"].max())

    check(
        math.isclose(nc_min, csv_min, rel_tol=0, abs_tol=1e-5),
        "NetCDF and CSV SST minimum values match"
    )

    check(
        math.isclose(nc_max, csv_max, rel_tol=0, abs_tol=1e-5),
        "NetCDF and CSV SST maximum values match"
    )

    print("\n--- SCIENTIFIC SAFETY AUDIT ---")

    processing_text = str(attrs.get("processing", "")).lower()

    safety_requirements = {
        "no synthetic values": "direct noaa observation filtering only",
        "no imputation": "no imputation",
        "no interpolation": "no interpolation",
        "no spatial averaging": "no spatial averaging",
        "no resampling": "no resampling",
    }

    for label, phrase in safety_requirements.items():
        check(
            phrase in processing_text,
            f"Scientific safety policy confirms {label}"
        )
    print("\n" + "=" * 70)
    print("SARGAWATCH_RESULT=SST_STAGING_VALIDATION_PASS")
    print("=" * 70)

if __name__ == "__main__":
    staging = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_STAGING
    try:
        validate(staging)
    except Exception as exc:
        print("\n" + "=" * 70)
        print("SARGAWATCH_RESULT=SST_STAGING_VALIDATION_FAIL")
        print(f"Reason: {exc}")
        print("=" * 70)
        sys.exit(1)
