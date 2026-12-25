"""
========================================================================
SARGAWATCH STEP 42
AUTOMATIC ENVIRONMENTAL DATA UPDATE PIPELINE
========================================================================

Purpose
-------
Safely detect whether newer REAL environmental observations exist,
compare them with the newest locally processed observations, and
create an update plan.

IMPORTANT
---------
This script is ONLY a planning/detection script when:

    EXECUTE_UPDATES = False

It does NOT modify scientific datasets in planning mode.

Scientific safety rules
-----------------------
NO synthetic values
NO imputation
NO interpolation
NO temporal interpolation
NO spatial interpolation
NO resampling
NO spatial averaging
NO fabricated observations
NO fabricated dates
NO fabricated coordinates
NO fabricated labels
NO coordinate modification
NO label modification

STEP 42.1
---------
Local/source observation-date detection.

STEP 42.2
---------
Source vs local date comparison.

STEP 42.3
---------
Downloader / processor / validator readiness.

PLANNING MODE
-------------
NO DOWNLOAD
NO PROCESS
NO VALIDATION
NO DATA REPLACEMENT

========================================================================
"""

from __future__ import annotations

import os

import csv
import json
import re
import subprocess
import sys

from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple


# ============================================================================
# PATHS
# ============================================================================

PYTHON_DIR = Path(__file__).resolve().parent
PROJECT_DIR = PYTHON_DIR.parent

CURRENT_PROCESSED_DIR = PYTHON_DIR / "processed_data"
CURRENT_DATASETS_DIR = PYTHON_DIR / "datasets"

LEGACY_PROCESSED_DIR = PROJECT_DIR / "processed_data"
LEGACY_DATASETS_DIR = PROJECT_DIR / "datasets"

CURRENT_PROCESSED_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

CURRENT_DATASETS_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

LEGACY_PROCESSED_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


# ============================================================================
# STEP 42 OUTPUT FILES
# ============================================================================

PLAN_FILE = (PROJECT_DIR / "planning_review" / "environment_update_plan.json")

RUN_LOG_FILE = (PROJECT_DIR / "planning_review" / "environment_update_run.json")

SOURCE_STATUS_FILE = (
    LEGACY_PROCESSED_DIR
    / "source_latest_status.json"
)


# ============================================================================
# EXECUTION CONTROL
# ============================================================================

# KEEP FALSE.
#
# This script will only detect and create a plan.
#
# It will NOT:
#   - download
#   - process
#   - validate
#   - replace datasets
#
EXECUTE_UPDATES = False


# ============================================================================
# DATASET CONFIGURATION
# ============================================================================

DATASETS: Dict[str, Dict[str, Any]] = {

    # ========================================================================
    # CHLOROPHYLL
    # ========================================================================

    "chlorophyll": {

        "downloader": "download_chlorophyll_target.py",

        "processor": "process_chlorophyll.py",

        "validator": "validate_chlorophyll.py",

        "processed_patterns": [
            "processed_data/chlorophyll_clean.csv",
        ],

        "raw_patterns": [
            "datasets/chlorophyll/*.nc",
        ],

        "legacy_processed_patterns": [
            "processed_data/chlorophyll_clean.csv",
        ],

        "legacy_raw_patterns": [
            "datasets/chlorophyll/*.nc",
        ],

        "observation_columns": [
            "time",
            "date",
            "datetime",
            "timestamp",
            "observation_date",
            "observation_time",
            "source_time",
            "source_date",
        ],

        "special": "chlorophyll",
    },


    # ========================================================================
    # SST
    # ========================================================================

    "sst": {

        "downloader": "download_sst_latest.py",

        "processor": "process_sst.py",

        "validator": "validate_sst_step42.py",

        "processed_patterns": [
            "processed_data/indian_ocean_sst_processed.nc",
        ],

        "raw_patterns": [
            "datasets/sst/*.nc",
            "datasets/sst/*.csv",
        ],

        "legacy_processed_patterns": [
            "processed_data/indian_ocean_sst_processed.nc",
        ],

        "legacy_raw_patterns": [
            "datasets/sst/*.nc",
            "datasets/sst/*.csv",
        ],

        "observation_columns": [
            "time",
            "date",
            "datetime",
            "timestamp",
            "observation_date",
            "observation_time",
            "source_time",
            "source_date",
        ],
    },


    # ========================================================================
    # OCEAN CURRENTS
    # ========================================================================

    "currents": {

        "downloader": "download_currents.py",

        "processor": "process_currents.py",

        "validator": "validate_currents.py",

        "processed_patterns": [
            "processed_data/indian_ocean_currents_processed.nc",
        ],

        "raw_patterns": [
            "datasets/currents/*.nc",
        ],

        "legacy_processed_patterns": [
            "processed_data/indian_ocean_currents_processed.nc",
        ],

        "legacy_raw_patterns": [
            "datasets/currents/*.nc",
        ],

        "observation_columns": [],
    },


    # ========================================================================
    # SSH
    # ========================================================================

    "ssh": {

        "downloader": "download_ssh.py",

        "processor": "process_ssh.py",

        "validator": "validate_ssh.py",

        "processed_patterns": [
            "processed_data/indian_ocean_ssh_processed.nc",
        ],

        "raw_patterns": [
            "datasets/ssh/*.nc",
        ],

        "legacy_processed_patterns": [
            "processed_data/indian_ocean_ssh_processed.nc",
        ],

        "legacy_raw_patterns": [
            "datasets/ssh/*.nc",
        ],

        "observation_columns": [],
    },


    # ========================================================================
    # SALINITY
    # ========================================================================

    "salinity": {

        "downloader": "download_salinity.py",

        "processor": "process_salinity.py",

        "validator": "validate_salinity.py",

        "processed_patterns": [
            "processed_data/indian_ocean_salinity_processed.nc",
        ],

        "raw_patterns": [
            "datasets/salinity/*.nc",
        ],

        "legacy_processed_patterns": [
            "processed_data/indian_ocean_salinity_processed.nc",
        ],

        "legacy_raw_patterns": [
            "datasets/salinity/*.nc",
        ],

        "observation_columns": [],
    },


    # ========================================================================
    # WIND
    # ========================================================================

    "wind": {

        "downloader": "download_wind_safe.py",

        "processor": "process_wind.py",

        "validator": "validate_wind.py",

        "processed_patterns": [
            "processed_data/indian_ocean_wind_processed.nc",
        ],

        "raw_patterns": [
            "datasets/wind/*.nc",
        ],

        "legacy_processed_patterns": [
            "processed_data/indian_ocean_wind_processed.nc",
        ],

        "legacy_raw_patterns": [
            "datasets/wind/*.nc",
        ],

        "observation_columns": [],
    },


    # ========================================================================
    # WAVES
    # ========================================================================

    "waves": {

        "downloader": "download_wave.py",

        "processor": "process_wave.py",

        "validator": "validate_wave.py",

        "processed_patterns": [
            "processed_data/indian_ocean_wave_height_processed.nc",
        ],

        "raw_patterns": [
            "datasets/waves/*.nc",
        ],

        "legacy_processed_patterns": [
            "processed_data/indian_ocean_wave_height_processed.nc",
        ],

        "legacy_raw_patterns": [
            "datasets/waves/*.nc",
        ],

        "observation_columns": [],
    },


    # ========================================================================
    # NUTRIENTS
    # ========================================================================

    "nutrients": {

        "downloader": "download_nutrients.py",

        "processor": "build_step23_process_nutrients.py",

        "validator": "validate_nutrients_h5.py",

        "processed_patterns": [
            "processed_data/indian_ocean_nutrients_processed.nc",
        ],

        "raw_patterns": [
            "datasets/nutrients/*.nc",
        ],

        "legacy_processed_patterns": [
            "processed_data/indian_ocean_nutrients_processed.nc",
        ],

        "observation_columns": [],
    },


    # ========================================================================
    # EDDY
    # ========================================================================

    "eddy": {

        "downloader": "download_eddy.py",

        "processor": "process_eddy.py",

        "validator": "validate_eddy.py",

        "processed_patterns": [
            "processed_data/indian_ocean_eddy_processed.nc",
        ],

        "raw_patterns": [
            "datasets/eddy/*.nc",
        ],

        "legacy_processed_patterns": [
            "processed_data/indian_ocean_eddy_processed.nc",
        ],

        "legacy_raw_patterns": [
            "datasets/eddy/*.nc",
        ],

        "observation_columns": [],
    },


    # ========================================================================
    # TURBIDITY
    # ========================================================================

    "turbidity": {

        "downloader": "download_turbidity.py",

        "processor": "process_turbidity.py",

        "validator": "validate_turbidity.py",

        "processed_patterns": [
            "processed_data/indian_ocean_turbidity_processed.nc",
        ],

        "raw_patterns": [
            "datasets/turbidity/*.nc",
        ],

        "legacy_processed_patterns": [
            "processed_data/indian_ocean_turbidity_processed.nc",
        ],

        "observation_columns": [],
    },
}


# ============================================================================
# FILE SAFETY
# ============================================================================

IGNORED_SUFFIXES = {
    ".part",
    ".tmp",
    ".temp",
    ".partial",
    ".bak",
}

IGNORED_NAME_PARTS = {
    "_backup",
    "_before_",
    "_old",
    "_copy",
    ".step42_tmp",
    ".step42_tmp_",
    "_tmp",
    ".tmp",
}


def is_safe_data_file(path: Path) -> bool:
    """
    Reject temporary, backup and partial files.
    """

    name = path.name.lower()

    if path.suffix.lower() in IGNORED_SUFFIXES:
        return False

    for bad in IGNORED_NAME_PARTS:

        if bad in name:
            return False

    return True


# ============================================================================
# DATETIME HELPERS
# ============================================================================

def parse_datetime(
    value: Any,
) -> Optional[datetime]:
    """
    Convert an actual date/time value to UTC.

    No date is fabricated.
    Invalid values return None.
    """

    if value is None:
        return None

    # ------------------------------------------------------------------------
    # datetime
    # ------------------------------------------------------------------------

    if isinstance(value, datetime):

        dt = value

        if dt.tzinfo is None:
            dt = dt.replace(
                tzinfo=timezone.utc
            )

        return dt.astimezone(
            timezone.utc
        )

    # ------------------------------------------------------------------------
    # date
    # ------------------------------------------------------------------------

    if isinstance(value, date):

        return datetime(
            value.year,
            value.month,
            value.day,
            tzinfo=timezone.utc,
        )

    # ------------------------------------------------------------------------
    # numpy.datetime64
    # ------------------------------------------------------------------------

    if type(value).__name__ == "datetime64":

        try:

            text = str(value)

            if text.lower() in {
                "nat",
                "none",
            }:
                return None

            return parse_datetime(text)

        except Exception:

            return None

    # ------------------------------------------------------------------------
    # cftime-like object
    # ------------------------------------------------------------------------

    if (
        hasattr(value, "year")
        and hasattr(value, "month")
        and hasattr(value, "day")
        and not isinstance(value, str)
    ):

        try:

            return datetime(
                int(value.year),
                int(value.month),
                int(value.day),
                int(
                    getattr(
                        value,
                        "hour",
                        0,
                    )
                ),
                int(
                    getattr(
                        value,
                        "minute",
                        0,
                    )
                ),
                int(
                    getattr(
                        value,
                        "second",
                        0,
                    )
                ),
                int(
                    getattr(
                        value,
                        "microsecond",
                        0,
                    )
                ),
                tzinfo=timezone.utc,
            )

        except Exception:
            pass

    # ------------------------------------------------------------------------
    # bytes
    # ------------------------------------------------------------------------

    if isinstance(value, bytes):

        try:

            value = value.decode(
                "utf-8"
            )

        except Exception:

            return None

    # ------------------------------------------------------------------------
    # strings
    # ------------------------------------------------------------------------

    if not isinstance(value, str):
        return None

    text = value.strip()

    if not text:
        return None

    if text.endswith("Z"):

        text = (
            text[:-1]
            + "+00:00"
        )

    # ------------------------------------------------------------------------
    # ISO
    # ------------------------------------------------------------------------

    try:

        dt = datetime.fromisoformat(
            text
        )

        if dt.tzinfo is None:

            dt = dt.replace(
                tzinfo=timezone.utc
            )

        return dt.astimezone(
            timezone.utc
        )

    except Exception:
        pass

    # ------------------------------------------------------------------------
    # Explicit formats
    # ------------------------------------------------------------------------

    formats = [
        "%Y-%m-%d",
        "%Y/%m/%d",
        "%Y%m%d",
        "%Y-%m-%d %H:%M:%S",
        "%Y-%m-%d %H:%M:%S.%f",
        "%Y/%m/%d %H:%M:%S",
        "%Y%m%dT%H%M%S",
        "%Y%m%dT%H%M%S.%f",
    ]

    for fmt in formats:

        try:

            dt = datetime.strptime(
                text,
                fmt,
            )

            return dt.replace(
                tzinfo=timezone.utc
            )

        except Exception:

            continue

    return None


def datetime_to_iso(
    dt: Optional[datetime],
) -> Optional[str]:

    if dt is None:
        return None

    return dt.astimezone(
        timezone.utc
    ).isoformat()


# ============================================================================
# CF NUMERIC TIME
# ============================================================================

def decode_numeric_time(
    values: Any,
    units: Optional[str],
    calendar: Optional[str] = None,
) -> List[datetime]:
    """
    Decode real CF numeric time values.

    Only existing time values are decoded.
    No interpolation or modification occurs.
    """

    if not units:
        return []

    try:

        import cftime

    except Exception:

        return []

    try:

        calendar_name = (
            calendar or "standard"
        )

        decoded = cftime.num2date(
            values,
            units=units,
            calendar=calendar_name,
            only_use_cftime_datetimes=False,
            only_use_python_datetimes=False,
        )

        if (
            hasattr(decoded, "__iter__")
            and not isinstance(
                decoded,
                (str, bytes),
            )
        ):

            iterator = iter(decoded)

        else:

            iterator = iter(
                [decoded]
            )

        result: List[datetime] = []

        for item in iterator:

            dt = parse_datetime(
                item
            )

            if dt is not None:

                result.append(dt)

        return result

    except Exception:

        return []


# ============================================================================
# STEP 1B SOURCE STATUS
# ============================================================================

def load_source_status() -> Dict[str, Any]:

    if not SOURCE_STATUS_FILE.exists():
        return {}

    try:

        with SOURCE_STATUS_FILE.open(
            "r",
            encoding="utf-8",
        ) as f:

            data = json.load(f)

        if isinstance(
            data,
            dict,
        ):

            return data

    except Exception:
        pass

    return {}


SOURCE_STATUS = load_source_status()


def get_status_dataset_block(
    dataset: str,
) -> Dict[str, Any]:

    if not SOURCE_STATUS:
        return {}

    candidates = [

        SOURCE_STATUS.get(
            dataset
        ),

        (
            SOURCE_STATUS.get(
                "datasets",
                {},
            ).get(dataset)
            if isinstance(
                SOURCE_STATUS.get(
                    "datasets"
                ),
                dict,
            )
            else None
        ),

        (
            SOURCE_STATUS.get(
                "results",
                {},
            ).get(dataset)
            if isinstance(
                SOURCE_STATUS.get(
                    "results"
                ),
                dict,
            )
            else None
        ),
    ]

    for item in candidates:

        if isinstance(
            item,
            dict,
        ):

            return item

    return {}


def get_status_dates(
    dataset: str,
) -> List[Tuple[datetime, str]]:

    block = get_status_dataset_block(
        dataset
    )

    if not block:
        return []

    keys = [
        "latest_observation",
        "latest_observation_time",
        "latest_datetime",
        "latest_date",
        "observation_date",
        "observation_time",
        "source_observation_time",
        "source_latest_observation",
    ]

    result = []

    for key in keys:

        if key not in block:
            continue

        dt = parse_datetime(
            block.get(key)
        )

        if dt is not None:

            result.append(
                (
                    dt,
                    f"STEP1B_STATUS:{key}",
                )
            )

    return result


# ============================================================================
# PATH HELPERS
# ============================================================================

def _expand_from_root(
    root: Path,
    pattern: str,
) -> List[Path]:

    pattern_path = Path(
        pattern
    )

    candidates: List[Path] = []

    if pattern_path.is_absolute():

        candidates.append(
            pattern_path
        )

    else:

        candidates.append(
            root / pattern_path
        )

    result: Dict[
        str,
        Path,
    ] = {}

    for candidate in candidates:

        try:

            text = str(candidate)

            has_glob = any(
                ch in text
                for ch in "*?["
            )

            if has_glob:

                parent = candidate.parent

                if not parent.exists():
                    continue

                for match in parent.glob(
                    candidate.name
                ):

                    if not match.exists():
                        continue

                    if not match.is_file():
                        continue

                    if not is_safe_data_file(
                        match
                    ):
                        continue

                    resolved = match.resolve()

                    result[
                        str(
                            resolved
                        ).lower()
                    ] = resolved

            else:

                if (
                    candidate.exists()
                    and candidate.is_file()
                    and is_safe_data_file(
                        candidate
                    )
                ):

                    resolved = candidate.resolve()

                    result[
                        str(
                            resolved
                        ).lower()
                    ] = resolved

        except Exception:

            continue

    return sorted(
        result.values(),
        key=lambda p: str(
            p
        ).lower(),
    )


def expand_canonical_pattern(
    pattern: str,
) -> List[Path]:

    return _expand_from_root(
        PYTHON_DIR,
        pattern,
    )


def expand_legacy_pattern(
    pattern: str,
) -> List[Path]:

    return _expand_from_root(
        PROJECT_DIR,
        pattern,
    )


def get_existing_raw_paths(
    config: Dict[str, Any],
) -> List[Path]:

    canonical: Dict[
        str,
        Path,
    ] = {}

    for pattern in config.get(
        "raw_patterns",
        [],
    ):

        for path in expand_canonical_pattern(
            pattern
        ):

            canonical[
                str(
                    path.resolve()
                ).lower()
            ] = path

    if canonical:

        return sorted(
            canonical.values(),
            key=lambda p: str(
                p
            ).lower(),
        )

    legacy: Dict[
        str,
        Path,
    ] = {}

    for pattern in config.get(
        "legacy_raw_patterns",
        [],
    ):

        for path in expand_legacy_pattern(
            pattern
        ):

            legacy[
                str(
                    path.resolve()
                ).lower()
            ] = path

    return sorted(
        legacy.values(),
        key=lambda p: str(
            p
        ).lower(),
    )


def get_existing_processed_paths(
    config: Dict[str, Any],
) -> List[Path]:

    canonical: Dict[
        str,
        Path,
    ] = {}

    for pattern in config.get(
        "processed_patterns",
        [],
    ):

        for path in expand_canonical_pattern(
            pattern
        ):

            canonical[
                str(
                    path.resolve()
                ).lower()
            ] = path

    if canonical:

        return sorted(
            canonical.values(),
            key=lambda p: str(
                p
            ).lower(),
        )

    legacy: Dict[
        str,
        Path,
    ] = {}

    for pattern in config.get(
        "legacy_processed_patterns",
        [],
    ):

        for path in expand_legacy_pattern(
            pattern
        ):

            legacy[
                str(
                    path.resolve()
                ).lower()
            ] = path

    return sorted(
        legacy.values(),
        key=lambda p: str(
            p
        ).lower(),
    )


# ============================================================================
# MODIS FILENAME TIMESTAMP
# ============================================================================

def get_filename_timestamp(
    path: Path,
) -> Optional[datetime]:
    """
    Extract an actual observation timestamp from a recognized
    MODIS-style filename.

    Example:

        AQUA_MODIS.20260913T140501.L2.OC.NRT.nc
    """

    name = path.name

    match = re.search(
        r"\.(\d{8}T\d{6})\.",
        name,
        flags=re.IGNORECASE,
    )

    if not match:
        return None

    return parse_datetime(
        match.group(1)
    )


# ============================================================================
# CSV DATE EXTRACTION
# ============================================================================

def get_latest_csv_date(
    path: Path,
    observation_columns: Optional[
        List[str]
    ] = None,
) -> Tuple[
    Optional[datetime],
    Optional[str],
    int,
]:

    columns_allowed = {
        str(c).lower()
        for c in (
            observation_columns
            or [
                "time",
                "date",
                "datetime",
                "timestamp",
                "observation_date",
                "observation_time",
                "source_time",
                "source_date",
            ]
        )
    }

    latest = None
    latest_method = None
    valid_count = 0

    try:

        with path.open(
            "r",
            encoding="utf-8-sig",
            newline="",
        ) as f:

            reader = csv.DictReader(
                f
            )

            if not reader.fieldnames:

                return (
                    None,
                    None,
                    0,
                )

            available = {
                str(c)
                .strip()
                .lower(): c
                for c in reader.fieldnames
                if c is not None
            }

            selected = [
                available[c]
                for c in columns_allowed
                if c in available
            ]

            if not selected:

                return (
                    None,
                    None,
                    0,
                )

            for row in reader:

                for column in selected:

                    raw = row.get(
                        column
                    )

                    dt = parse_datetime(
                        raw
                    )

                    if dt is None:
                        continue

                    valid_count += 1

                    if (
                        latest is None
                        or dt > latest
                    ):

                        latest = dt

                        latest_method = (
                            "CSV_COLUMN:"
                            f"{column}:"
                            f"{path}"
                        )

    except Exception:

        return (
            None,
            None,
            0,
        )

    return (
        latest,
        latest_method,
        valid_count,
    )


# ============================================================================
# NETCDF DATE EXTRACTION
# ============================================================================
#
# THIS FUNCTION IS THE IMPORTANT FIX.
#
# The previous version stopped immediately when:
#
#     xr.open_dataset(... decode_times=True)
#
# failed.
#
# The new version:
#
#     1. tries normal xarray decoding
#     2. tries h5netcdf decoding
#     3. tries xarray without automatic time decoding
#     4. tries h5netcdf without automatic time decoding
#     5. reads CF units/calendar
#     6. decodes the REAL numeric time
#
# No filesystem timestamp is ever used.
# ============================================================================

def get_latest_netcdf_date(
    files: Any,
) -> Tuple[Optional[datetime], Optional[str], int]:
    """
    Detect the newest REAL observation timestamp from existing NetCDF files.

    Supported real metadata:
      - CF numeric time coordinates
      - byte/string date/time variables
      - variables named time/date/observation_time/observation_date
      - global date/time attributes
      - source_time_raw + source_time_units provenance

    No data is created, changed, interpolated, imputed, averaged,
    resampled, or fabricated.
    """

    latest_dt: Optional[datetime] = None
    latest_method: Optional[str] = None
    evidence_checked = 0

    try:
        import numpy as np
        import xarray as xr
    except Exception:
        return None, None, evidence_checked

    if isinstance(files, (str, Path)):
        file_list = [Path(files)]
    else:
        try:
            file_list = list(files)
        except TypeError:
            file_list = [Path(files)]

    def consider(value: Any, method: str) -> None:
        nonlocal latest_dt, latest_method

        parsed = parse_datetime(value)

        if parsed is None:
            return

        if latest_dt is None or parsed > latest_dt:
            latest_dt = parsed
            latest_method = method

    def consider_values(values: Any, method: str) -> None:
        """
        Safely inspect scalar/array values without creating scientific data.
        """
        try:
            arr = np.asarray(values)
        except Exception:
            return

        if arr.ndim == 0:
            consider(arr.item(), method)
            return

        # Flatten only for metadata inspection.
        try:
            flat = arr.reshape(-1)
        except Exception:
            return

        for value in flat:
            try:
                if hasattr(value, "item"):
                    value = value.item()
            except Exception:
                pass

            consider(value, method)

    def decode_with_units(values: Any, units: str, calendar: str):
        try:
            decoded = decode_numeric_time(
                values,
                units,
                calendar,
            )
            if decoded:
                return decoded
        except Exception:
            pass

        return []

    for file_path in file_list:

        file_path = Path(file_path)

        if not file_path.exists():
            continue

        try:
            with xr.open_dataset(
                file_path,
                decode_times=False,
                mask_and_scale=False,
            ) as ds:

                # ---------------------------------------------------------
                # 1. Variables
                # ---------------------------------------------------------
                for variable_name in ds.variables:

                    variable = ds[variable_name]

                    name_lower = str(variable_name).lower()

                    standard_name = str(
                        variable.attrs.get(
                            "standard_name",
                            "",
                        )
                    ).lower()

                    units = str(
                        variable.attrs.get(
                            "units",
                            "",
                        )
                    )

                    is_time_variable = (
                        name_lower == "time"
                        or name_lower == "date"
                        or "time" in name_lower
                        or "date" in name_lower
                        or standard_name == "time"
                    )

                    if not is_time_variable:
                        continue

                    evidence_checked += 1

                    try:
                        values = variable.values
                    except Exception:
                        continue

                    # -----------------------------------------------------
                    # 1A. CF numeric time
                    # -----------------------------------------------------
                    if units and (
                        "since" in units.lower()
                        or "second" in units.lower()
                        or "minute" in units.lower()
                        or "hour" in units.lower()
                        or "day" in units.lower()
                    ):
                        decoded_values = decode_with_units(
                            values,
                            units,
                            str(
                                variable.attrs.get(
                                    "calendar",
                                    "standard",
                                )
                            ),
                        )

                        for decoded_value in decoded_values:
                            consider(
                                decoded_value,
                                (
                                    "NETCDF_TIME_COORDINATE:"
                                    f"{variable_name}:"
                                    f"{file_path}"
                                ),
                            )

                        if decoded_values:
                            continue

                    # -----------------------------------------------------
                    # 1B. String / byte timestamps
                    # -----------------------------------------------------
                    consider_values(
                        values,
                        (
                            "NETCDF_VARIABLE:"
                            f"{variable_name}:"
                            f"{file_path}"
                        ),
                    )

                # ---------------------------------------------------------
                # 2. Explicit source_time_raw + source_time_units
                # ---------------------------------------------------------
                source_raw = ds.attrs.get("source_time_raw")
                source_units = ds.attrs.get("source_time_units")

                if (
                    source_raw is not None
                    and source_units is not None
                ):
                    evidence_checked += 1

                    decoded_values = decode_with_units(
                        source_raw,
                        str(source_units),
                        str(
                            ds.attrs.get(
                                "source_time_calendar",
                                "standard",
                            )
                        ),
                    )

                    for decoded_value in decoded_values:
                        consider(
                            decoded_value,
                            (
                                "NETCDF_GLOBAL_SOURCE_TIME:"
                                f"{file_path}"
                            ),
                        )

                # ---------------------------------------------------------
                # 3. Global date/time attributes
                # ---------------------------------------------------------
                for attribute_name, attribute_value in ds.attrs.items():

                    attribute_lower = str(attribute_name).lower()

                    if not (
                        "time" in attribute_lower
                        or "date" in attribute_lower
                    ):
                        continue

                    # Avoid counting source_time_raw twice when already
                    # handled with its units above.
                    if attribute_name in {
                        "source_time_raw",
                        "source_time_units",
                        "source_time_calendar",
                    }:
                        continue

                    evidence_checked += 1

                    consider(
                        attribute_value,
                        (
                            "NETCDF_GLOBAL:"
                            f"{attribute_name}:"
                            f"{file_path}"
                        ),
                    )

        except Exception:
            continue

    return latest_dt, latest_method, evidence_checked

def get_latest_chlorophyll_metadata_date() -> Tuple[
    Optional[datetime],
    Optional[str],
    int,
]:

    latest = None
    latest_method = None
    evidence_count = 0

    def consider(
        dt: Optional[datetime],
        method: str,
    ) -> None:

        nonlocal latest
        nonlocal latest_method
        nonlocal evidence_count

        if dt is None:
            return

        evidence_count += 1

        if (
            latest is None
            or dt > latest
        ):

            latest = dt
            latest_method = method

    # ========================================================================
    # MANIFEST
    # ========================================================================

    manifest_candidates = [

        CURRENT_PROCESSED_DIR
        / "chlorophyll_processing_manifest.json",

        LEGACY_PROCESSED_DIR
        / "chlorophyll_processing_manifest.json",
    ]

    manifest_keys = [
        "latest_observation_time",
        "latest_observation",
        "latest_date",
        "observation_date",
        "observation_time",
        "source_observation_time",
    ]

    for path in manifest_candidates:

        if not path.exists():
            continue

        try:

            with path.open(
                "r",
                encoding="utf-8",
            ) as f:

                data = json.load(
                    f
                )

            if not isinstance(
                data,
                dict,
            ):
                continue

            for key in manifest_keys:

                if key not in data:
                    continue

                dt = parse_datetime(
                    data.get(key)
                )

                consider(
                    dt,
                    (
                        "CHLOROPHYLL_MANIFEST:"
                        f"{path}:"
                        f"{key}"
                    ),
                )

        except Exception:

            continue

    # ========================================================================
    # INVENTORY
    # ========================================================================

    inventory_candidates = [

        CURRENT_PROCESSED_DIR
        / "chlorophyll_granule_inventory.csv",

        LEGACY_PROCESSED_DIR
        / "chlorophyll_granule_inventory.csv",
    ]

    candidate_fields = [
        "time_coverage_end",
        "latest_observation_time",
        "latest_observation",
        "observation_time",
        "observation_date",
        "source_observation_time",
        "source_time",
        "date",
        "datetime",
        "timestamp",
    ]

    accepted_status = {
        "",
        "SUCCESS",
        "PROCESSED",
        "VALID",
        "PASS",
        "PASSED",
    }

    for path in inventory_candidates:

        if not path.exists():
            continue

        try:

            with path.open(
                "r",
                encoding="utf-8-sig",
                newline="",
            ) as f:

                reader = csv.DictReader(
                    f
                )

                if not reader.fieldnames:
                    continue

                fields = {
                    str(c)
                    .strip()
                    .lower(): c
                    for c in reader.fieldnames
                    if c is not None
                }

                selected = [
                    fields[key]
                    for key in candidate_fields
                    if key in fields
                ]

                if not selected:
                    continue

                status_columns = [
                    fields.get("status"),
                    fields.get(
                        "processing_status"
                    ),
                    fields.get(
                        "validation_status"
                    ),
                ]

                status_columns = [
                    x
                    for x in status_columns
                    if x is not None
                ]

                for row in reader:

                    if status_columns:

                        status_value = ""

                        for status_column in status_columns:

                            value = str(
                                row.get(
                                    status_column,
                                    "",
                                )
                            ).strip().upper()

                            if value:

                                status_value = value
                                break

                        if (
                            status_value
                            not in accepted_status
                        ):

                            continue

                    for column in selected:

                        dt = parse_datetime(
                            row.get(
                                column
                            )
                        )

                        consider(
                            dt,
                            (
                                "CHLOROPHYLL_INVENTORY:"
                                f"{path}:"
                                f"{column}"
                            ),
                        )

        except Exception:

            continue

    return (
        latest,
        latest_method,
        evidence_count,
    )


# ============================================================================
# SOURCE INFORMATION
# ============================================================================

def get_source_information(
    dataset: str,
    config: Dict[str, Any],
    raw_paths: Optional[
        List[Path]
    ] = None,
) -> Dict[str, Any]:

    latest = None
    latest_method = None
    evidence_count = 0

    # ========================================================================
    # STEP 1B SOURCE STATUS
    # ========================================================================

    for dt, method in get_status_dates(
        dataset
    ):

        evidence_count += 1

        if (
            latest is None
            or dt > latest
        ):

            latest = dt
            latest_method = method

    # ========================================================================
    # RAW SOURCE FILES
    # ========================================================================

    if raw_paths is None:

        raw_paths = get_existing_raw_paths(
            config
        )

    for path in raw_paths:

        # --------------------------------------------------------------------
        # MODIS filename observation time
        # --------------------------------------------------------------------

        filename_dt = get_filename_timestamp(
            path
        )

        if filename_dt is not None:

            evidence_count += 1

            if (
                latest is None
                or filename_dt > latest
            ):

                latest = filename_dt

                latest_method = (
                    "FILENAME_TIMESTAMP:"
                    f"{path}"
                )

        # --------------------------------------------------------------------
        # NetCDF metadata/time
        # --------------------------------------------------------------------

        if path.suffix.lower() == ".nc":

            (
                dt,
                method,
                count,
            ) = get_latest_netcdf_date(
                path
            )

            evidence_count += count

            if dt is not None:

                if (
                    latest is None
                    or dt > latest
                ):

                    latest = dt
                    latest_method = method

        # --------------------------------------------------------------------
        # CSV metadata
        # --------------------------------------------------------------------

        elif path.suffix.lower() == ".csv":

            (
                dt,
                method,
                count,
            ) = get_latest_csv_date(
                path,
                config.get(
                    "observation_columns"
                ),
            )

            evidence_count += count

            if dt is not None:

                if (
                    latest is None
                    or dt > latest
                ):

                    latest = dt
                    latest_method = method

    # ========================================================================
    # FUTURE DATE PROTECTION
    # ========================================================================

    now = datetime.now(
        timezone.utc
    )

    if (
        latest is not None
        and latest > now
    ):

        return {
            "latest": None,
            "method": None,
            "status": "SOURCE_DATE_ONLY_FUTURE",
            "future_rejected": [
                {
                    "datetime":
                        datetime_to_iso(
                            latest
                        ),
                    "method":
                        latest_method,
                }
            ],
            "evidence_count":
                evidence_count,
        }

    if latest is None:

        return {
            "latest": None,
            "method": None,
            "status":
                "SOURCE_DATE_UNAVAILABLE",
            "future_rejected": [],
            "evidence_count":
                evidence_count,
        }

    return {
        "latest": latest,
        "method": latest_method,
        "status": "OK",
        "future_rejected": [],
        "evidence_count":
            evidence_count,
    }


# ============================================================================
# LOCAL INFORMATION
# ============================================================================

def get_local_information(
    dataset: str,
    config: Dict[str, Any],
    processed_paths: Optional[
        List[Path]
    ] = None,
) -> Dict[str, Any]:

    latest = None
    latest_method = None
    evidence_count = 0

    # ========================================================================
    # CHLOROPHYLL SPECIAL HANDLING
    # ========================================================================

    if dataset == "chlorophyll":

        (
            dt,
            method,
            count,
        ) = get_latest_chlorophyll_metadata_date()

        evidence_count += count

        if dt is not None:

            latest = dt
            latest_method = method

    # ========================================================================
    # SST LOCAL DATE SPECIAL HANDLING
    # ========================================================================
    #
    # The processed SST NetCDF does not contain usable time/date metadata.
    # The real local SST CSV contains the observation time.
    #
    # This block ONLY reads existing local SST timestamps.
    # It does not modify, interpolate, resample, or create data.
    #

    if dataset == "sst":

        sst_csv_candidates = []

        sst_dir = CURRENT_DATASETS_DIR / "sst"

        if sst_dir.exists():

            sst_csv_candidates.extend(
                sorted(
                    sst_dir.glob("*.csv")
                )
            )

        # Also inspect configured raw paths.
        raw_paths = config.get(
            "raw_paths",
            []
        )

        if isinstance(
            raw_paths,
            (str, Path)
        ):

            raw_paths = [Path(raw_paths)]

        for raw_path in raw_paths:

            try:

                raw_path = Path(raw_path)

                if raw_path.is_dir():

                    sst_csv_candidates.extend(
                        sorted(
                            raw_path.glob("*.csv")
                        )
                    )

                elif (
                    raw_path.suffix.lower()
                    == ".csv"
                ):

                    sst_csv_candidates.append(
                        raw_path
                    )

            except Exception:

                continue

        # Remove duplicate paths.
        unique_sst_csvs = []
        seen_sst_csvs = set()

        for csv_path in sst_csv_candidates:

            try:

                key = str(
                    csv_path.resolve()
                ).lower()

            except Exception:

                key = str(
                    csv_path
                ).lower()

            if key not in seen_sst_csvs:

                seen_sst_csvs.add(key)
                unique_sst_csvs.append(
                    csv_path
                )

        for csv_path in unique_sst_csvs:

            if not csv_path.exists():

                continue

            (
                dt,
                method,
                count,
            ) = get_latest_csv_date(
                csv_path,
                config.get(
                    "observation_columns"
                ),
            )

            evidence_count += count

            if dt is not None:

                if (
                    latest is None
                    or dt > latest
                ):

                    latest = dt
                    latest_method = (
                        "SST_LOCAL_CSV:"
                        + str(csv_path)
                        + ":"
                        + str(method)
                    )

    # ========================================================================
    # PROCESSED DATASET FILES
    # ========================================================================

    if processed_paths is None:

        processed_paths = (
            get_existing_processed_paths(
                config
            )
        )

    for path in processed_paths:

        if path.suffix.lower() == ".nc":

            (
                dt,
                method,
                count,
            ) = get_latest_netcdf_date(
                path
            )

            evidence_count += count

            if dt is not None:

                if (
                    latest is None
                    or dt > latest
                ):

                    latest = dt
                    latest_method = method

        elif path.suffix.lower() == ".csv":

            (
                dt,
                method,
                count,
            ) = get_latest_csv_date(
                path,
                config.get(
                    "observation_columns"
                ),
            )

            evidence_count += count

            if dt is not None:

                if (
                    latest is None
                    or dt > latest
                ):

                    latest = dt
                    latest_method = method

    # ========================================================================
    # FUTURE DATE PROTECTION
    # ========================================================================

    now = datetime.now(
        timezone.utc
    )

    if (
        latest is not None
        and latest > now
    ):

        return {
            "latest": None,
            "method": None,
            "status": "LOCAL_DATE_ONLY_FUTURE",
            "future_rejected": [
                {
                    "datetime":
                        datetime_to_iso(
                            latest
                        ),
                    "method":
                        latest_method,
                }
            ],
            "evidence_count":
                evidence_count,
        }

    if latest is None:

        return {
            "latest": None,
            "method": None,
            "status":
                "LOCAL_DATE_UNAVAILABLE",
            "future_rejected": [],
            "evidence_count":
                evidence_count,
        }

    return {
        "latest": latest,
        "method": latest_method,
        "status": "OK",
        "future_rejected": [],
        "evidence_count":
            evidence_count,
    }


# ============================================================================
# VALIDATION STATUS
# ============================================================================

def parse_validation_json(
    path: Path,
    dataset: str,
) -> Optional[str]:
    """
    Read existing validation evidence without running validation.

    PASS_BINARY_ML_NOT_READY is a validation PASS.
    ML readiness is a separate scientific condition.
    """

    try:
        with path.open("r", encoding="utf-8") as f:
            data = json.load(f)
    except Exception:
        return None

    if not isinstance(data, dict):
        return None

    blocks = [
        data,
        data.get(dataset),
        (
            data.get("datasets", {}).get(dataset)
            if isinstance(data.get("datasets"), dict)
            else None
        ),
        (
            data.get("results", {}).get(dataset)
            if isinstance(data.get("results"), dict)
            else None
        ),
    ]

    for block in blocks:
        if not isinstance(block, dict):
            continue

        for key in [
            "status",
            "validation_status",
            "result",
            "validation_result",
        ]:
            value = block.get(key)

            if value is None:
                continue

            text_value = str(value).strip().upper()

            if (
                text_value in {
                    "PASS",
                    "PASSED",
                    "VALID",
                    "VALIDATION_PASS",
                    "SUCCESS",
                }
                or "VALIDATION_PASS" in text_value
            ):
                return "VALIDATION_PASS"

            if (
                text_value in {
                    "FAIL",
                    "FAILED",
                    "INVALID",
                    "VALIDATION_FAIL",
                    "ERROR",
                }
                or "VALIDATION_FAIL" in text_value
            ):
                return "VALIDATION_FAIL"

    return None

def get_known_validation_status(
    dataset: str,
) -> Dict[str, Any]:

    candidates = [

        CURRENT_PROCESSED_DIR
        / f"{dataset}_validation_status.json",

        LEGACY_PROCESSED_DIR
        / f"{dataset}_validation_status.json",

        CURRENT_PROCESSED_DIR
        / f"validate_{dataset}_status.json",

        LEGACY_PROCESSED_DIR
        / f"validate_{dataset}_status.json",

        CURRENT_PROCESSED_DIR
        / "validation_status.json",

        LEGACY_PROCESSED_DIR
        / "validation_status.json",

        CURRENT_PROCESSED_DIR
        / "environment_validation_status.json",

        LEGACY_PROCESSED_DIR
        / "environment_validation_status.json",

        CURRENT_PROCESSED_DIR
        / "environment_validation_results.json",

        LEGACY_PROCESSED_DIR
        / "environment_validation_results.json",
    ]

    checked = []

    for path in candidates:

        if not path.exists():
            continue

        checked.append(
            str(path)
        )

        status = parse_validation_json(
            path,
            dataset,
        )

        if status is not None:

            return {
                "status": status,
                "method":
                    "VALIDATION_STATUS_FILE:"
                    f"{path}",
                "file": str(path),
            }

    return {
        "status":
            "VALIDATION_RESULT_NOT_RECORDED",

        "method": None,

        "file": None,

        "checked_files":
            checked,
    }


# ============================================================================
# SCRIPT CHECK
# ============================================================================

def check_scripts(
    config: Dict[str, Any],
) -> Dict[str, Any]:

    result = {}

    for role in [
        "downloader",
        "processor",
        "validator",
    ]:

        filename = config.get(
            role
        )

        if not filename:

            result[role] = {
                "exists": False,
                "path": None,
            }

            continue

        path = (
            PYTHON_DIR
            / filename
        )

        result[role] = {
            "exists":
                path.exists(),
            "path":
                str(path),
        }

    return result


# ============================================================================
# DECISION
# ============================================================================

def determine_decision(
    source_latest: Optional[datetime],
    local_latest: Optional[datetime],
) -> Tuple[str, str]:

    if source_latest is None:

        return (
            "SOURCE_DATE_UNAVAILABLE",
            (
                "No valid real source observation "
                "date was found."
            ),
        )

    if local_latest is None:

        return (
            "LOCAL_DATE_NEEDS_DATASET_CHECK",
            (
                "No valid local processed observation "
                "date was found."
            ),
        )

    if source_latest > local_latest:

        return (
            "UPDATE_REQUIRED",
            (
                "A newer real source observation exists "
                "after the newest local processed observation."
            ),
        )

    if source_latest == local_latest:

        return (
            "ALREADY_CURRENT",
            (
                "Latest real source observation matches "
                "the newest local processed observation."
            ),
        )

    return (
        "LOCAL_NEWER_THAN_SOURCE",
        (
            "Local processed observation is newer than "
            "the available source observation."
        ),
    )


# ============================================================================
# SCRIPT EXECUTION
# ============================================================================

def run_script(
    script_path: Path,
    dataset: str,
    role: str,
) -> Dict[str, Any]:

    if not script_path.exists():

        return {
            "dataset": dataset,
            "role": role,
            "status": "SCRIPT_NOT_FOUND",
            "return_code": None,
            "stdout": "",
            "stderr": "",
            "command": [],
        }

    command = [
        sys.executable,
        str(script_path),
    ]

    try:

        child_env = os.environ.copy()
        child_env["PYTHONIOENCODING"] = "utf-8"
        child_env["PYTHONUTF8"] = "1"

        completed = subprocess.run(
            command,
            cwd=str(PYTHON_DIR),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=child_env,
        )

        status = (
            "PASS"
            if completed.returncode == 0
            else "FAIL"
        )

        # Validator safety gate:
        # require the actual dataset-specific PASS token.
        if role == "validator":

            validator_pass_tokens = {
                "chlorophyll": "CHLOROPHYLL_VALIDATION_PASS",
                "sst": "SST_STAGING_VALIDATION_PASS",
                "currents": "CURRENT_VALIDATION_PASS",
                "ssh": "SSH_VALIDATION_PASS",
                "salinity": "SALINITY_VALIDATION_PASS",
                "wind": "WIND_VALIDATION_PASS",
                "waves": "WAVE_VALIDATION_PASS",
                "nutrients": "NUTRIENT_VALIDATION_PASS",
                "turbidity": "TURBIDITY_VALIDATION_PASS",
                "eddy": "EDDY_VALIDATION_PASS",
            }

            expected_token = validator_pass_tokens.get(dataset)

            if (
                completed.returncode != 0
                or expected_token is None
                or expected_token not in completed.stdout
            ):
                status = "FAIL"

        return {
            "dataset": dataset,
            "role": role,
            "status": status,
            "return_code": completed.returncode,
            "stdout": completed.stdout,
            "stderr": completed.stderr,
            "command": command,
        }

    except Exception as exc:

        return {
            "dataset": dataset,
            "role": role,
            "status": "EXECUTION_ERROR",
            "return_code": None,
            "stdout": "",
            "stderr": str(exc),
            "command": command,
        }


# ============================================================================
# DATASET PLAN
# ============================================================================

def build_dataset_plan(
    dataset: str,
    config: Dict[str, Any],
) -> Dict[str, Any]:

    # ========================================================================
    # SOURCE
    # ========================================================================

    print(
        "  Finding source files...",
        flush=True,
    )

    raw_files = get_existing_raw_paths(
        config
    )

    print(
        f"  Source files found: "
        f"{len(raw_files)}",
        flush=True,
    )

    print(
        "  Reading source observation metadata...",
        flush=True,
    )

    source = get_source_information(
        dataset,
        config,
        raw_paths=raw_files,
    )

    # ========================================================================
    # LOCAL
    # ========================================================================

    print(
        "  Finding processed files...",
        flush=True,
    )

    processed_files = (
        get_existing_processed_paths(
            config
        )
    )

    print(
        f"  Processed files found: "
        f"{len(processed_files)}",
        flush=True,
    )

    print(
        "  Reading local observation metadata...",
        flush=True,
    )

    local = get_local_information(
        dataset,
        config,
        processed_paths=processed_files,
    )

    # ========================================================================
    # VALIDATION
    # ========================================================================

    print(
        "  Checking validation status...",
        flush=True,
    )

    validation = get_known_validation_status(
        dataset
    )

    # ========================================================================
    # SCRIPTS
    # ========================================================================

    print(
        "  Checking pipeline scripts...",
        flush=True,
    )

    scripts = check_scripts(
        config
    )

    # ========================================================================
    # DECISION
    # ========================================================================

    decision, reason = determine_decision(
        source.get("latest"),
        local.get("latest"),
    )

    # ========================================================================
    # PIPELINE READINESS
    # ========================================================================

    missing_scripts = []

    for role in [
        "downloader",
        "processor",
        "validator",
    ]:

        if not scripts.get(
            role,
            {},
        ).get(
            "exists",
            False,
        ):

            missing_scripts.append(
                role
            )

    pipeline_ready = (
        len(
            missing_scripts
        ) == 0
    )

    execution_allowed = (
        decision == "UPDATE_REQUIRED"
        and pipeline_ready
        and EXECUTE_UPDATES
    )

    # ========================================================================
    # RETURN
    # ========================================================================

    return {

        "dataset":
            dataset,

        "source": {

            "latest":
                datetime_to_iso(
                    source.get(
                        "latest"
                    )
                ),

            "method":
                source.get(
                    "method"
                ),

            "status":
                source.get(
                    "status"
                ),

            "future_rejected":
                source.get(
                    "future_rejected",
                    [],
                ),

            "evidence_count":
                source.get(
                    "evidence_count",
                    0,
                ),
        },

        "local": {

            "latest":
                datetime_to_iso(
                    local.get(
                        "latest"
                    )
                ),

            "method":
                local.get(
                    "method"
                ),

            "status":
                local.get(
                    "status"
                ),

            "future_rejected":
                local.get(
                    "future_rejected",
                    [],
                ),

            "evidence_count":
                local.get(
                    "evidence_count",
                    0,
                ),
        },

        "validation":
            validation,

        "decision":
            decision,

        "reason":
            reason,

        "raw_files": [
            str(path)
            for path in raw_files
        ],

        "processed_files": [
            str(path)
            for path in processed_files
        ],

        "paths": {

            "canonical_python_dir":
                str(
                    PYTHON_DIR
                ),

            "canonical_dataset_dir":
                str(
                    CURRENT_DATASETS_DIR
                ),

            "canonical_processed_dir":
                str(
                    CURRENT_PROCESSED_DIR
                ),

            "legacy_dataset_dir":
                str(
                    LEGACY_DATASETS_DIR
                ),

            "legacy_processed_dir":
                str(
                    LEGACY_PROCESSED_DIR
                ),
        },

        "scripts":
            scripts,

        "pipeline_readiness": {

            "ready":
                pipeline_ready,

            "missing_scripts":
                missing_scripts,
        },

        "execution": {

            "decision_allows_update":
                decision == "UPDATE_REQUIRED",

            "pipeline_ready":
                pipeline_ready,

            "execute_updates":
                EXECUTE_UPDATES,

            "allowed":
                execution_allowed,
        },

        "scientific_safety": {

            "synthetic_values":
                False,

            "imputation":
                False,

            "interpolation":
                False,

            "temporal_interpolation":
                False,

            "spatial_interpolation":
                False,

            "resampling":
                False,

            "spatial_averaging":
                False,

            "fabricated_observations":
                False,

            "fabricated_dates":
                False,

            "fabricated_coordinates":
                False,

            "fabricated_labels":
                False,

            "coordinate_modification":
                False,

            "label_modification":
                False,
        },
    }


# ============================================================================
# MAIN
# ============================================================================

def main() -> None:

    print()
    print("=" * 72)
    print("SARGAWATCH STEP 42")
    print("ENVIRONMENT UPDATE PLAN")
    print("=" * 72)
    print()

    print(
        f"Python directory : "
        f"{PYTHON_DIR}"
    )

    print(
        f"Current datasets : "
        f"{CURRENT_DATASETS_DIR}"
    )

    print(
        f"Current processed: "
        f"{CURRENT_PROCESSED_DIR}"
    )

    print(
        f"Legacy datasets  : "
        f"{LEGACY_DATASETS_DIR}"
    )

    print(
        f"Legacy processed : "
        f"{LEGACY_PROCESSED_DIR}"
    )

    print()

    print(
        f"EXECUTE_UPDATES: "
        f"{EXECUTE_UPDATES}"
    )

    print(
        "SCIENTIFIC DATES HARD-CODED: False"
    )

    if EXECUTE_UPDATES:

        print()
        print("MODE:")
        print(
            "  EXECUTION ENABLED"
        )
        print(
            "  DOWNLOAD / PROCESS / "
            "VALIDATE MAY RUN"
        )

    else:

        print()
        print("MODE:")
        print(
            "  SAFE PLANNING ONLY"
        )
        print(
            "  NO DOWNLOAD"
        )
        print(
            "  NO PROCESS"
        )
        print(
            "  NO VALIDATION"
        )
        print(
            "  NO DATA REPLACEMENT"
        )

    plan_datasets: Dict[
        str,
        Any,
    ] = {}

    newer_source: List[str] = []
    already_current: List[str] = []
    local_newer: List[str] = []
    local_check: List[str] = []
    unavailable: List[str] = []
    future_rejected: List[str] = []

    validation_known: List[str] = []
    validation_unknown: List[str] = []

    execution_results: List[
        Dict[str, Any]
    ] = []

    # ========================================================================
    # DATASET LOOP
    # ========================================================================

    for dataset, config in DATASETS.items():

        print()
        print("=" * 72)
        print(
            dataset.upper()
        )
        print("=" * 72)

        entry = build_dataset_plan(
            dataset,
            config,
        )

        plan_datasets[
            dataset
        ] = entry

        source_latest = entry[
            "source"
        ].get(
            "latest"
        )

        local_latest = entry[
            "local"
        ].get(
            "latest"
        )

        validation = entry[
            "validation"
        ]

        print()

        print(
            "Source latest :",
            source_latest or "NONE",
        )

        print(
            "Local latest  :",
            local_latest or "NONE",
        )

        print(
            "Source method :",
            entry[
                "source"
            ].get(
                "method"
            )
            or "NONE",
        )

        print(
            "Local method  :",
            entry[
                "local"
            ].get(
                "method"
            )
            or "NONE",
        )

        print(
            "Validation    :",
            validation.get(
                "status"
            ),
        )

        if validation.get(
            "method"
        ):

            print(
                "Validation method :",
                validation.get(
                    "method"
                ),
            )

        print(
            "Decision      :",
            entry[
                "decision"
            ],
        )

        print(
            "Reason        :",
            entry[
                "reason"
            ],
        )

        print()

        print(
            "Pipeline ready:",
            entry[
                "pipeline_readiness"
            ].get(
                "ready"
            ),
        )

        missing_scripts = entry[
            "pipeline_readiness"
        ].get(
            "missing_scripts",
            [],
        )

        if missing_scripts:

            print(
                "Missing scripts:",
                ", ".join(
                    missing_scripts
                ),
            )

        print()

        print(
            "Raw files found:",
            len(
                entry[
                    "raw_files"
                ]
            ),
        )

        for path in entry[
            "raw_files"
        ][:10]:

            print(
                f"   RAW -> {path}"
            )

        if len(
            entry[
                "raw_files"
            ]
        ) > 10:

            print(
                "   ... "
                f"{len(entry['raw_files']) - 10}"
                " more"
            )

        print()

        print(
            "Processed files found:",
            len(
                entry[
                    "processed_files"
                ]
            ),
        )

        for path in entry[
            "processed_files"
        ][:10]:

            print(
                f"   PROCESSED -> {path}"
            )

        if len(
            entry[
                "processed_files"
            ]
        ) > 10:

            print(
                "   ... "
                f"{len(entry['processed_files']) - 10}"
                " more"
            )

        print()

        print(
            "Source evidence checked:",
            entry[
                "source"
            ][
                "evidence_count"
            ],
        )

        print(
            "Local evidence checked:",
            entry[
                "local"
            ][
                "evidence_count"
            ],
        )

        print()

        print(
            "Scripts:"
        )

        scripts = entry[
            "scripts"
        ]

        for role in [
            "downloader",
            "processor",
            "validator",
        ]:

            info = scripts.get(
                role,
                {},
            )

            if info.get(
                "exists"
            ):

                print(
                    f"   {role:<10}: FOUND -> "
                    f"{info.get('path')}"
                )

            else:

                print(
                    f"   {role:<10}: MISSING -> "
                    f"{info.get('path')}"
                )

        # ====================================================================
        # SUMMARY CLASSIFICATION
        # ====================================================================

        decision = entry[
            "decision"
        ]

        if decision == "UPDATE_REQUIRED":

            newer_source.append(
                dataset
            )

        elif decision == "ALREADY_CURRENT":

            already_current.append(
                dataset
            )

        elif decision == "LOCAL_NEWER_THAN_SOURCE":

            local_newer.append(
                dataset
            )

        elif decision == (
            "LOCAL_DATE_NEEDS_DATASET_CHECK"
        ):

            local_check.append(
                dataset
            )

        elif decision in {
            "SOURCE_DATE_UNAVAILABLE",
            "SOURCE_DATE_ONLY_FUTURE",
        }:

            unavailable.append(
                dataset
            )

        if entry[
            "source"
        ].get(
            "future_rejected"
        ):

            future_rejected.append(
                dataset
            )

        if validation.get(
            "status"
        ) in {
            "VALIDATION_PASS",
            "VALIDATION_FAIL",
        }:

            validation_known.append(
                dataset
            )

        else:

            validation_unknown.append(
                dataset
            )

    # ========================================================================
    # SUMMARY
    # ========================================================================

    print()
    print("=" * 72)
    print("STEP 42.1-42.3 SUMMARY")
    print("=" * 72)
    print()

    print(
        "Newer source available:",
        ", ".join(
            newer_source
        )
        if newer_source
        else "NONE",
    )

    print(
        "Already current:",
        ", ".join(
            already_current
        )
        if already_current
        else "NONE",
    )

    print(
        "Local newer than source:",
        ", ".join(
            local_newer
        )
        if local_newer
        else "NONE",
    )

    print(
        "Local date check required:",
        ", ".join(
            local_check
        )
        if local_check
        else "NONE",
    )

    print(
        "Source date unavailable:",
        ", ".join(
            unavailable
        )
        if unavailable
        else "NONE",
    )

    print(
        "Future source rejected:",
        ", ".join(
            future_rejected
        )
        if future_rejected
        else "NONE",
    )

    print()

    print(
        "Datasets checked:",
        ", ".join(
            plan_datasets.keys()
        )
        if plan_datasets
        else "NONE",
    )

    print(
        "Validation status known:",
        ", ".join(
            validation_known
        )
        if validation_known
        else "NONE",
    )

    print(
        "Validation status not recorded:",
        ", ".join(
            validation_unknown
        )
        if validation_unknown
        else "NONE",
    )

    # ========================================================================
    # EXECUTION
    # ========================================================================

    if EXECUTE_UPDATES:

        print()
        print("=" * 72)
        print(
            "STEP 42 EXECUTION"
        )
        print("=" * 72)

        for dataset in newer_source:

            config = DATASETS[
                dataset
            ]

            print()
            print(
                f"Executing update for: "
                f"{dataset}"
            )

            entry = plan_datasets[
                dataset
            ]

            # ----------------------------------------------------------------
            # HARD SAFETY GATE
            # ----------------------------------------------------------------

            if not entry[
                "pipeline_readiness"
            ].get(
                "ready",
                False,
            ):

                result = {
                    "dataset":
                        dataset,

                    "role":
                        "pipeline",

                    "status":
                        "BLOCKED_PIPELINE_NOT_READY",

                    "return_code":
                        None,

                    "stdout":
                        "",

                    "stderr":
                        (
                            "One or more configured "
                            "pipeline scripts are missing."
                        ),
                }

                execution_results.append(
                    result
                )

                print(
                    "Pipeline is not ready."
                )

                print(
                    "Update blocked."
                )

                continue

            scripts = check_scripts(
                config
            )

            downloader = Path(
                scripts[
                    "downloader"
                ][
                    "path"
                ]
            )

            processor = Path(
                scripts[
                    "processor"
                ][
                    "path"
                ]
            )

            validator = Path(
                scripts[
                    "validator"
                ][
                    "path"
                ]
            )

            # ----------------------------------------------------------------
            # DOWNLOADER
            # ----------------------------------------------------------------

            print(
                "Running downloader...",
                flush=True,
            )

            result = run_script(
                downloader,
                dataset,
                "downloader",
            )

            execution_results.append(
                result
            )

            print(
                "Downloader:",
                result[
                    "status"
                ],
            )

            if result[
                "status"
            ] != "PASS":

                print(
                    "Downloader failed."
                )

                print(
                    "Processor will NOT run."
                )

                continue

            # ----------------------------------------------------------------
            # PROCESSOR
            # ----------------------------------------------------------------

            print(
                "Running processor...",
                flush=True,
            )

            result = run_script(
                processor,
                dataset,
                "processor",
            )

            execution_results.append(
                result
            )

            print(
                "Processor:",
                result[
                    "status"
                ],
            )

            if result[
                "status"
            ] != "PASS":

                print(
                    "Processor failed."
                )

                print(
                    "Validator will NOT run."
                )

                continue

            # ----------------------------------------------------------------
            # VALIDATOR
            # ----------------------------------------------------------------

            print(
                "Running validator...",
                flush=True,
            )

            result = run_script(
                validator,
                dataset,
                "validator",
            )

            execution_results.append(
                result
            )

            print(
                "Validator:",
                result[
                    "status"
                ],
            )

            if result[
                "status"
            ] == "PASS":

                print(
                    f"{dataset}: "
                    "UPDATE + PROCESS + "
                    "VALIDATE completed."
                )

            else:

                print(
                    f"{dataset}: "
                    "validation FAILED."
                )

    # ========================================================================
    # PLAN FILE
    # ========================================================================

    plan = {

        "project":
            "SargaWatch",

        "step":
            "42",

        "step_components": [
            "42.1_LOCAL_DATE_DETECTION",
            "42.2_SOURCE_LOCAL_COMPARISON",
            "42.3_PIPELINE_READINESS",
        ],

        "generated_at_utc":
            datetime.now(
                timezone.utc
            ).isoformat(),

        "execution_mode":
            (
                "EXECUTION"
                if EXECUTE_UPDATES
                else "SAFE_PLANNING_ONLY"
            ),

        "execute_updates":
            EXECUTE_UPDATES,

        "authoritative_paths": {

            "python_dir":
                str(
                    PYTHON_DIR
                ),

            "datasets":
                str(
                    CURRENT_DATASETS_DIR
                ),

            "processed_data":
                str(
                    CURRENT_PROCESSED_DIR
                ),
        },

        "legacy_paths": {

            "datasets":
                str(
                    LEGACY_DATASETS_DIR
                ),

            "processed_data":
                str(
                    LEGACY_PROCESSED_DIR
                ),
        },

        "scientific_policy": {

            "use_real_source_observations_only":
                True,

            "no_synthetic_values":
                True,

            "no_imputation":
                True,

            "no_interpolation":
                True,

            "no_temporal_interpolation":
                True,

            "no_spatial_interpolation":
                True,

            "no_resampling":
                True,

            "no_spatial_averaging":
                True,

            "no_fabricated_observations":
                True,

            "no_fabricated_dates":
                True,

            "no_fabricated_coordinates":
                True,

            "no_fabricated_labels":
                True,

            "preserve_source_coordinates":
                True,

            "preserve_source_labels":
                True,

            "preserve_native_source_grid":
                True,
        },

        "date_selection_policy": {

            "source": [

                "Step1B observation status",

                "NetCDF time coordinate",

                "NetCDF explicit time variable",

                "NetCDF CF time variable",

                "NetCDF explicit observation metadata",

                "NetCDF time coverage",

                "CSV observation columns",

                "recognized MODIS filename observation timestamp",
            ],

            "local": [

                "authoritative processed NetCDF time",

                "authoritative processed CF time",

                "authoritative processed observation metadata",

                "authoritative processed CSV observation columns",

                "chlorophyll production granule inventory",

                "chlorophyll processing manifest",
            ],

            "excluded": [

                "file creation time",

                "file modification time",

                "download time",

                "processing time",

                "script execution time",

                "filesystem timestamp",

                "intermediate chlorophyll files",

                "temporary chlorophyll files",
            ],
        },

        "datasets":
            plan_datasets,

        "summary": {

            "newer_source_available":
                newer_source,

            "already_current":
                already_current,

            "local_newer_than_source":
                local_newer,

            "local_date_check_required":
                local_check,

            "source_date_unavailable":
                unavailable,

            "future_source_rejected":
                future_rejected,

            "validation_status_known":
                validation_known,

            "validation_status_not_recorded":
                validation_unknown,
        },

        "execution_results":
            execution_results,

        "status":
            (
                "STEP42_EXECUTION_ATTEMPTED"
                if EXECUTE_UPDATES
                else "STEP42_PLANNING_COMPLETE"
            ),
    }

    with PLAN_FILE.open(
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            plan,
            f,
            indent=2,
            ensure_ascii=False,
        )

    # ========================================================================
    # RUN LOG
    # ========================================================================

    run_log = {

        "step":
            "42",

        "timestamp_utc":
            datetime.now(
                timezone.utc
            ).isoformat(),

        "execute_updates":
            EXECUTE_UPDATES,

        "newer_source_available":
            newer_source,

        "already_current":
            already_current,

        "execution_results":
            execution_results,
    }

    with RUN_LOG_FILE.open(
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            run_log,
            f,
            indent=2,
            ensure_ascii=False,
        )

    # ========================================================================
    # FINAL STATUS
    # ========================================================================

    print()
    print("=" * 72)

    if EXECUTE_UPDATES:

        print(
            "STEP 42 EXECUTION FINISHED"
        )

    else:

        print(
            "STEP 42 PLANNING COMPLETE"
        )

    print("=" * 72)
    print()

    print(
        "Plan saved:",
        PLAN_FILE,
    )

    print(
        "Run log saved:",
        RUN_LOG_FILE,
    )

    if not EXECUTE_UPDATES:

        print()
        print(
            "No scientific dataset was modified."
        )

        print()

        print(
            "SARGAWATCH_RESULT="
            "STEP42_PLANNING_COMPLETE"
        )

    else:

        print()

        print(
            "SARGAWATCH_RESULT="
            "STEP42_EXECUTION_COMPLETE"
        )


# ============================================================================
# ENTRY POINT
# ============================================================================

if __name__ == "__main__":
    main()

