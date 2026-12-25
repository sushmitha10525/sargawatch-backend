import os
import json
import re
import numpy as np
import xarray as xr
from datetime import datetime, timezone


print("==================================================")
print(" SARGAWATCH LATEST DATASET CHECKER")
print("==================================================")


# ==========================================================
# BASE DIRECTORY
# ==========================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

STATUS_FILE = os.path.join(
    BASE_DIR,
    "dataset_status.json"
)


# ==========================================================
# DATASET FILES
# ==========================================================

DATASETS = {

    "sst": {
        "name": "Sea Surface Temperature",
        "file": os.path.join(
            BASE_DIR,
            "processed_data",
            "indian_ocean_sst_processed.nc"
        )
    },

    "currents": {
        "name": "Ocean Currents",
        "file": os.path.join(
            BASE_DIR,
            "processed_data",
            "indian_ocean_currents_processed.nc"
        )
    },

    "ssh": {
        "name": "Sea Surface Height",
        "file": os.path.join(
            BASE_DIR,
            "processed_data",
            "indian_ocean_ssh_processed.nc"
        )
    },

    "salinity": {
        "name": "Salinity",
        "file": os.path.join(
            BASE_DIR,
            "processed_data",
            "indian_ocean_salinity_processed.nc"
        )
    },

    "wind": {
        "name": "Wind",
        "file": os.path.join(
            BASE_DIR,
            "processed_data",
            "indian_ocean_wind_processed.nc"
        )
    },

    "waves": {
        "name": "Wave Height",
        "file": os.path.join(
            BASE_DIR,
            "processed_data",
            "indian_ocean_wave_height_processed.nc"
        )
    },

    "nutrients": {
        "name": "Nutrients",
        "file": os.path.join(
            BASE_DIR,
            "processed_data",
            "indian_ocean_nutrients_processed.nc"
        )
    },

    "eddy": {
        "name": "Eddy / Circulation Information",
        "file": os.path.join(
            BASE_DIR,
            "processed_data",
            "indian_ocean_eddy_processed.nc"
        )
    }
}


# ==========================================================
# DATE PATTERN
# ==========================================================

DATE_PATTERN = re.compile(
    r"20\d{2}-\d{2}-\d{2}"
)


# ==========================================================
# EXTRACT DATE
# ==========================================================

def extract_date(value):

    if value is None:
        return None

    # ------------------------------------------------------
    # numpy datetime64
    # ------------------------------------------------------

    try:

        if isinstance(value, np.datetime64):

            if np.isnat(value):
                return None

            value = np.datetime_as_string(
                value,
                unit="s"
            )

    except Exception:
        pass


    # ------------------------------------------------------
    # Convert to string
    # ------------------------------------------------------

    try:
        text = str(value)

    except Exception:
        return None


    # ------------------------------------------------------
    # Find YYYY-MM-DD
    # ------------------------------------------------------

    match = DATE_PATTERN.search(text)

    if match:
        return match.group(0)

    return None


# ==========================================================
# EXTRACT DATE FROM ARRAY
# ==========================================================

def extract_from_array(values):

    try:

        array = np.asarray(values)

        # Convert scalar to one-element array
        if array.ndim == 0:
            array = array.reshape(1)

        # Flatten
        array = array.reshape(-1)

        if len(array) == 0:
            return None

        # --------------------------------------------------
        # Search from last value backwards
        # --------------------------------------------------

        for value in reversed(array):

            date = extract_date(value)

            if date:
                return date

    except Exception as error:

        print(
            f"Array date extraction warning: {error}"
        )

    return None


# ==========================================================
# READ LOCAL OBSERVATION DATE
# ==========================================================

def get_observation_date(file_path):
    """Read a source-backed observation date without trusting arbitrary metadata."""
    print()
    print("Checking file:")
    print(file_path)

    try:
        with xr.open_dataset(file_path, decode_times=False) as ds:
            dataset_id = next(
                (key for key, item in DATASETS.items()
                 if item["file"] == file_path),
                None
            )

            # Prefer explicit observation metadata.
            for name in (
                "observation_date",
                "observation_time",
                "source_observation_date",
                "source_observation_time",
                "actual_observation_date",
                "actual_observation_time",
                "time_coverage_end",
                "time_coverage_start",
            ):
                value = ds.attrs.get(name)
                date = extract_date(value)
                if date:
                    print(f"Observation date from {name}: {date}")
                    return date

            # Decode actual CF time coordinates. Do not trust the malformed
            # source_time field in the currents dataset.
            # Read observation timestamps stored on data variables (e.g. SST).
            for variable_name in ds.data_vars:
                variable_attrs = ds[variable_name].attrs
                for attr_name in (
                    "observation_date", "observation_time",
                    "source_observation_date", "source_observation_time",
                    "actual_observation_date", "actual_observation_time",
                ):
                    date = extract_date(variable_attrs.get(attr_name))
                    if date:
                        print(f"Observation date from {variable_name}.{attr_name}: {date}")
                        return date

            names = ["time", "TIME", "date", "datetime"]
            if dataset_id != "currents":
                names.append("source_time")

            for name in names:
                if name not in ds.variables:
                    continue

                variable = ds[name]
                values = np.asarray(variable.values).reshape(-1)
                if values.size == 0:
                    continue

                units = variable.attrs.get("units")
                calendar = variable.attrs.get("calendar", "standard")

                if np.issubdtype(values.dtype, np.datetime64):
                    dates = [
                        extract_date(value)
                        for value in values
                        if not np.isnat(value)
                    ]
                elif units and " since " in str(units):
                    try:
                        decoded = xr.coding.times.decode_cf_datetime(
                            values,
                            units=units,
                            calendar=calendar,
                            use_cftime=True,
                        )
                        dates = [extract_date(value) for value in decoded]
                    except Exception as error:
                        print(f"Time decoding warning for {name}: {error}")
                        continue
                else:
                    continue

                valid_dates = [date for date in dates if date]
                if valid_dates:
                    date = max(valid_dates)
                    print(f"Observation date from time variable {name}: {date}")
                    return date

            print("WARNING: No reliable observation date found.")
            return None

    except Exception as error:
        print(f"ERROR while reading dataset: {error}")
        return None


# ==========================================================
# CREATE STATUS
# ==========================================================

status = {}


# ==========================================================
# CHECK ALL DATASETS
# ==========================================================

for dataset_id, dataset in DATASETS.items():

    print()
    print("==================================================")
    print(
        f" DATASET: {dataset['name']}"
    )
    print("==================================================")


    file_path = dataset["file"]


    # ------------------------------------------------------
    # Check file
    # ------------------------------------------------------

    if not os.path.exists(file_path):

        print(
            "STATUS: LOCAL_DATASET_MISSING"
        )

        status[dataset_id] = {

            "name": dataset["name"],

            "local_file": file_path,

            "local_status": "missing",

            "local_observation_date": None,

            "source_status": "NOT_CHECKED",

            "latest_source_observation_date": None,

            "update_status": "LOCAL_DATASET_MISSING",

            "checked_at": datetime.now(
                timezone.utc
            ).isoformat()
        }

        continue


    print(
        "STATUS: LOCAL_DATASET_EXISTS"
    )


    # ------------------------------------------------------
    # Extract actual observation date
    # ------------------------------------------------------

    observation_date = get_observation_date(
        file_path
    )


    if observation_date is None:

        print(
            "STATUS: DATE_NOT_STORED"
        )

        status[dataset_id] = {

            "name": dataset["name"],

            "local_file": file_path,

            "local_status": "available",

            "local_observation_date": None,

            "source_status": "NOT_CHECKED",

            "latest_source_observation_date": None,

            "update_status": "DATE_NOT_STORED",

            "checked_at": datetime.now(
                timezone.utc
            ).isoformat()
        }

        continue


    print(
        f"REAL LOCAL OBSERVATION DATE: "
        f"{observation_date}"
    )


    status[dataset_id] = {

        "name": dataset["name"],

        "local_file": file_path,

        "local_status": "available",

        "local_observation_date": observation_date,

        "source_status": "NOT_CONNECTED_YET",

        "latest_source_observation_date": None,

        "update_status": "SOURCE_CHECK_PENDING",

        "checked_at": datetime.now(
            timezone.utc
        ).isoformat()
    }


# ==========================================================
# SAVE STATUS JSON
# ==========================================================

with open(
    STATUS_FILE,
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        status,
        file,
        indent=4
    )


# ==========================================================
# DISPLAY SUMMARY
# ==========================================================

print()
print("==================================================")
print(" LOCAL DATASET DATE CHECK COMPLETE")
print("==================================================")

print()
print(
    "Status file:"
)

print(
    os.path.abspath(
        STATUS_FILE
    )
)


print()
print(
    "Current dataset status:"
)


for dataset_id, dataset in status.items():

    print()
    print(
        "----------------------------------------------"
    )

    print(
        f"Dataset: "
        f"{dataset['name']}"
    )

    print(
        f"Local status: "
        f"{dataset['local_status']}"
    )

    print(
        f"Observation date: "
        f"{dataset['local_observation_date']}"
    )

    print(
        f"Source status: "
        f"{dataset['source_status']}"
    )

    print(
        f"Latest source observation: "
        f"{dataset['latest_source_observation_date']}"
    )

    print(
        f"Update status: "
        f"{dataset['update_status']}"
    )


# ==========================================================
# SCIENTIFIC SAFETY
# ==========================================================

print()
print("==================================================")
print(" STEP 1A COMPLETE")
print("==================================================")

print(
    "No downloading was performed."
)

print(
    "No processing was performed."
)

print(
    "No interpolation/imputation was performed."
)

print(
    "No synthetic data was created."
)

print(
    "No coordinates were changed."
)

print(
    "No existing environmental dataset was modified."
)


print()
print(
    "SARGAWATCH_RESULT="
    "LOCAL_DATASET_DATE_CHECK_COMPLETE"
)
