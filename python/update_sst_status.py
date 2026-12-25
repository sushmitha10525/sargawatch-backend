import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import xarray as xr

BASE = Path(__file__).resolve().parent
SST_FILE = BASE / "processed_data" / "indian_ocean_sst_processed.nc"
STATUS_FILE = BASE / "dataset_status.json"
SOURCE_STATUS_FILE = BASE / "processed_data" / "sst_source_status.json"

def fail(message):
    print(f"ERROR: {message}")
    print("SARGAWATCH_RESULT=FAILED")
    raise SystemExit(1)

print("SARGAWATCH SST STATUS UPDATER")

if not SST_FILE.is_file():
    fail(f"Processed SST file not found: {SST_FILE}")

try:
    with xr.open_dataset(SST_FILE) as ds:
        if "sst" not in ds:
            fail("NetCDF does not contain an 'sst' variable.")

        attrs = dict(ds["sst"].attrs)
        observation_date = attrs.get("observation_time")
        source = attrs.get("source", "NOAA OISST v2.1")

        import numpy as np
        values = ds["sst"].values
        finite_count = int(np.isfinite(values).sum())

        if finite_count == 0:
            fail("Processed SST contains no finite observations.")

        if not observation_date:
            observation_date = ds.attrs.get("observation_time")
        if not observation_date:
            observation_date = ds.attrs.get("observation_date")

        if not observation_date:
            fail("Actual observation timestamp is missing from NetCDF metadata.")

    with SOURCE_STATUS_FILE.open("r", encoding="utf-8") as f:
        source_status = json.load(f)

    source_timestamp = source_status.get("actual_observation_timestamp")
    if source_timestamp:
        try:
            source_dt = datetime.fromisoformat(str(source_timestamp).replace("Z", "+00:00"))
            observation_dt = datetime.fromisoformat(str(observation_date).replace("Z", "+00:00"))
        except ValueError as exc:
            fail(f"Could not parse observation timestamp: {exc}")

        if source_dt.tzinfo is None:
            source_dt = source_dt.replace(tzinfo=timezone.utc)
        if observation_dt.tzinfo is None:
            observation_dt = observation_dt.replace(tzinfo=timezone.utc)

        if source_dt != observation_dt:
            fail("Source status timestamp does not match NetCDF observation metadata.")

    if not STATUS_FILE.is_file():
        fail("Existing dataset_status.json is missing; refusing to recreate and lose other dataset entries.")

    with STATUS_FILE.open("r", encoding="utf-8") as f:
        status_data = json.load(f)

    if not isinstance(status_data, dict):
        fail("dataset_status.json must contain a JSON object.")

    previous_sst = status_data.get("sst", {})
    if not isinstance(previous_sst, dict):
        previous_sst = {}

    checked_at = datetime.now(timezone.utc).isoformat(timespec="seconds")

    previous_sst.update({
        "name": "Sea Surface Temperature",
        "local_file": str(SST_FILE),
        "local_status": "available",
        "local_observation_date": str(observation_date),
        "source_status": source_status.get("status", "UNKNOWN"),
        "latest_source_observation_date": source_timestamp,
        "update_status": "UPDATED" if source_status.get("download_performed") else "UP_TO_DATE",
        "checked_at": checked_at,
        "source": source,
        "valid_observation_count": finite_count,
        "synthetic_values": False,
        "imputation": False,
        "interpolation": False,
        "spatial_averaging": False,
        "resampling": False
    })

    status_data["sst"] = previous_sst

    with STATUS_FILE.open("w", encoding="utf-8") as f:
        json.dump(status_data, f, indent=4, ensure_ascii=False)
        f.write("\n")

    print(f"Observation timestamp: {observation_date}")
    print(f"Status checked at UTC: {checked_at}")
    print(f"Finite SST grid points: {finite_count}")
    print("Other dataset entries preserved.")
    print("SARGAWATCH_RESULT=STATUS_UPDATED")

except SystemExit:
    raise
except Exception as exc:
    fail(f"{type(exc).__name__}: {exc}")

