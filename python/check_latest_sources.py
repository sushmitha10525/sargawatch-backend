
# ============================================================
# SARGAWATCH - STEP 1B
# MASTER LATEST REAL SOURCE OBSERVATION CHECK
# ============================================================
#
# CHECK-ONLY MODE
#
# Sources:
#   1. Chlorophyll - NASA Earthdata
#   2. SST         - NOAA CoastWatch
#   3. Currents    - Copernicus Marine
#   4. SSH         - Copernicus Marine
#   5. Salinity    - Copernicus Marine
#   6. Wind        - Copernicus Marine
#   7. Waves       - Copernicus Marine
#   8. Nutrients   - Copernicus Marine
#   9. Eddy        - Copernicus Marine
#
# SCIENTIFIC SAFETY:
#   NO download
#   NO processing
#   NO interpolation
#   NO imputation
#   NO averaging
#   NO resampling
#   NO synthetic values
#   NO fabricated dates
#   NO coordinate modification
#   NO label modification
#
# ============================================================

import sys
import json
import math
import re
import subprocess

from pathlib import Path
from datetime import datetime, timezone, timedelta

import numpy as np


# ============================================================
# PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent
PYTHON_DIR = BASE_DIR / "python"
PROCESSED_DIR = BASE_DIR / "processed_data"

PROCESSED_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# CURRENT UTC
# ============================================================

NOW_UTC = datetime.now(timezone.utc)

print("\n" + "=" * 70)
print("SARGAWATCH STEP 1B")
print("LATEST SOURCE OBSERVATION CHECK")
print("CHECK-ONLY MODE")
print("=" * 70)

print(
    f"\nCurrent UTC: {NOW_UTC.isoformat()}"
)


# ============================================================
# DATASET IDS
# ============================================================

DATASET_IDS = {

    "currents":
        "cmems_mod_glo_phy-cur_anfc_0.083deg_P1D-m",

    "ssh":
        "cmems_mod_glo_phy_my_0.083deg_P1D-m",

    "salinity":
        "cmems_mod_glo_phy_my_0.083deg_P1D-m",

    "wind":
        "cmems_obs-wind_glo_phy_nrt_l3-metopb-ascat-asc-0.125deg_P1D-i",

    "waves":
        "cmems_mod_glo_wav_my_0.2deg_PT3H-i",

    "nutrients":
        "cmems_mod_glo_bgc-nut_anfc_0.25deg_P1D-m",

    "eddy":
        "cmems_mod_glo_phy_my_0.083deg_P1D-m",
}


# ============================================================
# LOCAL FILES
# ============================================================

LOCAL_FILES = {

    "currents": [
        BASE_DIR / "datasets" / "currents" /
        "indian_ocean_currents_latest.nc",

        BASE_DIR / "processed_data" /
        "indian_ocean_currents_processed.nc",
    ],

    "ssh": [
        BASE_DIR / "datasets" / "ssh" /
        "indian_ocean_ssh_download.nc",

        BASE_DIR / "datasets" / "ssh" /
        "indian_ocean_ssh_latest.nc",

        BASE_DIR / "processed_data" /
        "indian_ocean_ssh_processed.nc",
    ],

    "salinity": [
        BASE_DIR / "datasets" / "salinity" /
        "indian_ocean_salinity.nc",

        BASE_DIR / "processed_data" /
        "indian_ocean_salinity_processed.nc",
    ],

    "wind": [
        BASE_DIR / "datasets" / "wind" /
        "indian_ocean_wind.nc",

        BASE_DIR / "processed_data" /
        "indian_ocean_wind_processed.nc",
    ],

    "waves": [
        BASE_DIR / "datasets" / "waves" /
        "indian_ocean_wave_height.nc",

        BASE_DIR / "processed_data" /
        "indian_ocean_wave_height_processed.nc",
    ],

    "nutrients": [
        BASE_DIR / "datasets" / "nutrients" /
        "indian_ocean_nutrients.nc",

        BASE_DIR / "processed_data" /
        "indian_ocean_nutrients_processed.nc",
    ],

    "eddy": [
        BASE_DIR / "datasets" / "eddy" /
        "indian_ocean_eddy_sla.nc",

        BASE_DIR / "processed_data" /
        "indian_ocean_eddy_processed.nc",
    ],
}


# ============================================================
# DATETIME HELPERS
# ============================================================

def ensure_utc(dt):

    if dt is None:
        return None

    if dt.tzinfo is None:
        return dt.replace(
            tzinfo=timezone.utc
        )

    return dt.astimezone(
        timezone.utc
    )


def parse_datetime(value):

    if value is None:
        return None

    if isinstance(value, datetime):
        return ensure_utc(value)

    text = str(value).strip()

    if not text:
        return None

    text = text.strip("\"'")

    if text.endswith("Z"):
        text = (
            text[:-1]
            + "+00:00"
        )

    try:
        dt = datetime.fromisoformat(
            text
        )

        return ensure_utc(dt)

    except Exception:
        pass

    formats = [
        "%Y-%m-%d",
        "%Y/%m/%d",
        "%Y-%m-%d %H:%M:%S",
        "%Y-%m-%dT%H:%M:%S",
    ]

    for fmt in formats:

        try:

            dt = datetime.strptime(
                text,
                fmt
            )

            return dt.replace(
                tzinfo=timezone.utc
            )

        except Exception:
            continue

    return None


# ============================================================
# COPERNICUS TIME CONVERSION
# ============================================================

def milliseconds_to_datetime(value):

    try:

        value = float(value)

        if not math.isfinite(value):
            return None

        return datetime.fromtimestamp(
            value / 1000.0,
            tz=timezone.utc
        )

    except Exception:
        return None


def seconds_to_datetime(value):

    try:

        value = float(value)

        if not math.isfinite(value):
            return None

        return datetime.fromtimestamp(
            value,
            tz=timezone.utc
        )

    except Exception:
        return None


def decode_numeric_time(
    value,
    units,
    calendar="gregorian"
):

    try:

        value = float(value)

    except Exception:

        return None

    if not math.isfinite(value):
        return None

    unit_text = str(
        units or ""
    ).strip().lower()

    # --------------------------------------------------------
    # Explicit CF decoding using cftime.
    #
    # This is preferred whenever the source actually supplies
    # CF-style units such as:
    #
    # hours since 1950-01-01
    # days since 1950-01-01
    # seconds since 1970-01-01
    # --------------------------------------------------------

    if " since " in unit_text:

        try:

            import cftime

            decoded = cftime.num2date(
                value,
                units=str(units),
                calendar=str(
                    calendar or "gregorian"
                ),
                only_use_cftime_datetimes=False,
                only_use_python_datetimes=True
            )

            if isinstance(
                decoded,
                datetime
            ):
                return ensure_utc(
                    decoded
                )

            # cftime object fallback
            if hasattr(decoded, "year"):

                return datetime(
                    decoded.year,
                    decoded.month,
                    decoded.day,
                    decoded.hour,
                    decoded.minute,
                    decoded.second,
                    getattr(
                        decoded,
                        "microsecond",
                        0
                    ),
                    tzinfo=timezone.utc
                )

        except Exception:
            pass

    # --------------------------------------------------------
    # Explicit epoch milliseconds
    # --------------------------------------------------------

    if (
        "millisecond" in unit_text
        and "1970" in unit_text
    ):

        return milliseconds_to_datetime(
            value
        )

    # --------------------------------------------------------
    # Explicit epoch seconds
    # --------------------------------------------------------

    if (
        "second" in unit_text
        and "1970" in unit_text
        and "millisecond" not in unit_text
    ):

        return seconds_to_datetime(
            value
        )

    # --------------------------------------------------------
    # No usable units.
    #
    # IMPORTANT:
    # We do NOT guess arbitrary dates.
    #
    # Only a clearly epoch-sized numeric value is accepted.
    # --------------------------------------------------------

    if value >= 1e12:

        return milliseconds_to_datetime(
            value
        )

    if value >= 1e9:

        return seconds_to_datetime(
            value
        )

    return None


# ============================================================
# DATASET DISCOVERY
# ============================================================

def find_dataset(
    catalogue,
    dataset_id
):

    products = getattr(
        catalogue,
        "products",
        None
    )

    if products is None:
        return None

    for product in products:

        datasets = getattr(
            product,
            "datasets",
            None
        )

        if datasets is None:
            continue

        for dataset in datasets:

            current_id = getattr(
                dataset,
                "dataset_id",
                None
            )

            if current_id == dataset_id:
                return dataset

    return None


# ============================================================
# ITERATE ALL DATASET VERSIONS
# ============================================================

def iter_dataset_versions(
    dataset
):

    versions = getattr(
        dataset,
        "versions",
        None
    )

    if not versions:
        return []

    return list(versions)


# ============================================================
# READ TIME COORDINATE FROM ONE PART
# ============================================================

def inspect_part_time_coordinate(
    part,
    version_index,
    part_name
):

    if part is None:
        return None

    try:

        coordinates = (
            part.get_coordinates()
        )

    except Exception as error:

        print(
            f"    Part '{part_name}' "
            f"coordinate read failed: {error}"
        )

        return None

    if not coordinates:
        return None

    time_entries = coordinates.get(
        "time"
    )

    if not time_entries:
        return None

    candidates = []

    for time_entry in time_entries:

        minimum_value = getattr(
            time_entry,
            "minimum_value",
            None
        )

        maximum_value = getattr(
            time_entry,
            "maximum_value",
            None
        )

        step = getattr(
            time_entry,
            "step",
            None
        )

        coordinate_unit = getattr(
            time_entry,
            "coordinate_unit",
            None
        )

        coordinate_id = getattr(
            time_entry,
            "coordinate_id",
            None
        )

        if (
            minimum_value is None
            or maximum_value is None
        ):
            continue

        try:

            minimum_value = float(
                minimum_value
            )

            maximum_value = float(
                maximum_value
            )

        except Exception:

            continue

        if (
            not math.isfinite(
                minimum_value
            )
            or
            not math.isfinite(
                maximum_value
            )
        ):
            continue

        if step is not None:

            try:

                step = float(step)

            except Exception:

                step = None

        minimum_dt = decode_numeric_time(
            minimum_value,
            coordinate_unit
        )

        maximum_dt = decode_numeric_time(
            maximum_value,
            coordinate_unit
        )

        # ----------------------------------------------------
        # Exact Copernicus coordinate metadata candidate.
        # ----------------------------------------------------

        candidate = {

            "version_index":
                version_index,

            "part_name":
                str(part_name),

            "coordinate_id":
                coordinate_id,

            "coordinate_unit":
                str(
                    coordinate_unit
                    if coordinate_unit is not None
                    else ""
                ),

            "minimum_value":
                minimum_value,

            "maximum_value":
                maximum_value,

            "step":
                step,

            "minimum_datetime":
                (
                    minimum_dt.isoformat()
                    if minimum_dt
                    else None
                ),

            "maximum_datetime":
                (
                    maximum_dt.isoformat()
                    if maximum_dt
                    else None
                ),
        }

        candidates.append(
            candidate
        )

    if not candidates:
        return None

    # Prefer a candidate with a successfully decoded
    # maximum datetime.
    candidates.sort(
        key=lambda item: (
            item["maximum_datetime"]
            is not None
        ),
        reverse=True
    )

    return candidates[0]


# ============================================================
# FIND ALL COPERNICUS TIME COORDINATES
# ============================================================

def get_copernicus_time_candidates(
    dataset_id
):

    print(
        f"\nDataset: {dataset_id}"
    )

    try:

        import copernicusmarine

    except Exception as error:

        print(
            "ERROR importing "
            f"copernicusmarine: {error}"
        )

        return []

    try:

        catalogue = (
            copernicusmarine.describe(
                dataset_id=dataset_id,
                show_all_versions=True
            )
        )

    except Exception as error:

        print(
            "ERROR accessing catalogue: "
            f"{error}"
        )

        return []

    dataset = find_dataset(
        catalogue,
        dataset_id
    )

    if dataset is None:

        print(
            "ERROR: Exact dataset "
            "not found."
        )

        return []

    versions = iter_dataset_versions(
        dataset
    )

    if not versions:

        print(
            "ERROR: Dataset versions "
            "not found."
        )

        return []

    print(
        f"Catalogue versions found: "
        f"{len(versions)}"
    )

    candidates = []

    # --------------------------------------------------------
    # IMPORTANT:
    #
    # Inspect EVERY version instead of blindly using versions[0].
    #
    # This prevents an older/default version from hiding the
    # current real observation.
    # --------------------------------------------------------

    for version_index, version in enumerate(
        versions
    ):

        print(
            f"\n  Inspecting version "
            f"{version_index + 1}/{len(versions)}"
        )

        # ----------------------------------------------------
        # First try the exact default part.
        # ----------------------------------------------------

        try:

            part = version.get_part(
                "default"
            )

        except Exception as error:

            print(
                f"    Default part unavailable: "
                f"{error}"
            )

            part = None

        candidate = inspect_part_time_coordinate(
            part,
            version_index,
            "default"
        )

        if candidate is not None:

            candidates.append(
                candidate
            )

        # ----------------------------------------------------
        # Some catalogue versions expose additional parts.
        #
        # Inspect them if the object provides a parts
        # collection.
        # ----------------------------------------------------

        parts = getattr(
            version,
            "parts",
            None
        )

        if parts:

            try:

                if isinstance(
                    parts,
                    dict
                ):

                    part_items = parts.items()

                else:

                    part_items = []

                    for item in parts:

                        name = getattr(
                            item,
                            "part_id",
                            None
                        )

                        if name is None:

                            name = getattr(
                                item,
                                "name",
                                None
                            )

                        if name is None:
                            continue

                        part_items.append(
                            (
                                str(name),
                                item
                            )
                        )

                for part_name, part_object in part_items:

                    if part_name == "default":
                        continue

                    candidate = (
                        inspect_part_time_coordinate(
                            part_object,
                            version_index,
                            part_name
                        )
                    )

                    if candidate is not None:

                        candidates.append(
                            candidate
                        )

            except Exception as error:

                print(
                    f"    Additional part inspection "
                    f"skipped: {error}"
                )

    # --------------------------------------------------------
    # Remove exact duplicate metadata candidates.
    # --------------------------------------------------------

    unique = {}

    for candidate in candidates:

        key = (
            candidate["version_index"],
            candidate["part_name"],
            candidate["coordinate_id"],
            candidate["coordinate_unit"],
            candidate["minimum_value"],
            candidate["maximum_value"],
            candidate["step"]
        )

        unique[key] = candidate

    candidates = list(
        unique.values()
    )

    print(
        f"\nUsable time-coordinate "
        f"candidates: {len(candidates)}"
    )

    for candidate in candidates:

        print(
            "\n  Candidate:"
        )

        print(
            f"    version index     : "
            f"{candidate['version_index']}"
        )

        print(
            f"    part              : "
            f"{candidate['part_name']}"
        )

        print(
            f"    coordinate id     : "
            f"{candidate['coordinate_id']}"
        )

        print(
            f"    coordinate unit   : "
            f"{candidate['coordinate_unit']}"
        )

        print(
            f"    minimum value     : "
            f"{candidate['minimum_value']}"
        )

        print(
            f"    maximum value     : "
            f"{candidate['maximum_value']}"
        )

        print(
            f"    step              : "
            f"{candidate['step']}"
        )

        print(
            f"    minimum datetime  : "
            f"{candidate['minimum_datetime']}"
        )

        print(
            f"    maximum datetime  : "
            f"{candidate['maximum_datetime']}"
        )

    return candidates


# ============================================================
# FIND LATEST REAL NON-FUTURE DATE
# ============================================================

def find_latest_non_future_date(
    candidates
):

    if not candidates:
        return None

    now = NOW_UTC

    valid_candidates = []

    # --------------------------------------------------------
    # Evaluate every real source candidate.
    # --------------------------------------------------------

    for metadata in candidates:

        maximum_value = metadata[
            "maximum_value"
        ]

        coordinate_unit = metadata[
            "coordinate_unit"
        ]

        step = metadata[
            "step"
        ]

        maximum_datetime = decode_numeric_time(
            maximum_value,
            coordinate_unit
        )

        if maximum_datetime is None:

            continue

        # ----------------------------------------------------
        # Case 1:
        # Catalogue maximum is already a real non-future
        # observation coordinate.
        # ----------------------------------------------------

        if maximum_datetime <= now:

            valid_candidates.append(
                {
                    "datetime":
                        maximum_datetime,

                    "source":
                        metadata,

                    "selection_method":
                        "CATALOGUE_MAXIMUM_NON_FUTURE",
                }
            )

            continue

        # ----------------------------------------------------
        # Case 2:
        # Catalogue maximum is future.
        #
        # We must NOT use it.
        #
        # If a valid positive source step exists, walk backwards
        # using ONLY the source coordinate step until the latest
        # real non-future coordinate is reached.
        # ----------------------------------------------------

        minimum_value = metadata[
            "minimum_value"
        ]

        minimum_datetime = decode_numeric_time(
            minimum_value,
            coordinate_unit
        )

        if (
            minimum_datetime is None
            or step is None
            or step <= 0
        ):

            continue

        next_value = (
            minimum_value
            + step
        )

        next_datetime = decode_numeric_time(
            next_value,
            coordinate_unit
        )

        if next_datetime is None:

            continue

        step_seconds = (
            next_datetime
            - minimum_datetime
        ).total_seconds()

        if step_seconds <= 0:

            continue

        elapsed_seconds = (
            now
            - minimum_datetime
        ).total_seconds()

        if elapsed_seconds < 0:

            continue

        number_of_steps = int(
            math.floor(
                elapsed_seconds
                /
                step_seconds
            )
        )

        latest_value = (
            minimum_value
            +
            number_of_steps * step
        )

        latest_datetime = decode_numeric_time(
            latest_value,
            coordinate_unit
        )

        if latest_datetime is None:

            continue

        # ----------------------------------------------------
        # Safety correction using ONLY source step.
        # ----------------------------------------------------

        while latest_datetime > now:

            latest_value -= step

            latest_datetime = (
                decode_numeric_time(
                    latest_value,
                    coordinate_unit
                )
            )

            if latest_datetime is None:

                break

        if (
            latest_datetime is not None
            and latest_datetime <= now
        ):

            valid_candidates.append(
                {
                    "datetime":
                        latest_datetime,

                    "source":
                        metadata,

                    "selection_method":
                        "SOURCE_STEP_BACKTRACK_NON_FUTURE",
                }
            )

    if not valid_candidates:

        print(
            "\nERROR: No real non-future "
            "Copernicus observation could "
            "be established."
        )

        print(
            "No fabricated date will be used."
        )

        return None

    # --------------------------------------------------------
    # Select the latest real observation across ALL versions
    # and parts.
    # --------------------------------------------------------

    valid_candidates.sort(
        key=lambda item: item["datetime"],
        reverse=True
    )

    selected = valid_candidates[0]

    latest_datetime = selected[
        "datetime"
    ]

    metadata = selected[
        "source"
    ]

    # --------------------------------------------------------
    # Final future check.
    # --------------------------------------------------------

    if latest_datetime > now:

        print(
            "\nERROR: Selected source "
            "datetime is in the future."
        )

        return None

    latest_date = (
        latest_datetime.strftime(
            "%Y-%m-%d"
        )
    )

    print(
        "\n================================================"
    )

    print(
        "SELECTED REAL COPERNICUS OBSERVATION"
    )

    print(
        "================================================"
    )

    print(
        f"Datetime          : "
        f"{latest_datetime.isoformat()}"
    )

    print(
        f"Date              : "
        f"{latest_date}"
    )

    print(
        f"Selection method  : "
        f"{selected['selection_method']}"
    )

    print(
        f"Version index     : "
        f"{metadata['version_index']}"
    )

    print(
        f"Part              : "
        f"{metadata['part_name']}"
    )

    print(
        f"Coordinate ID     : "
        f"{metadata['coordinate_id']}"
    )

    print(
        f"Coordinate unit   : "
        f"{metadata['coordinate_unit']}"
    )

    print(
        f"Catalogue maximum : "
        f"{metadata['maximum_datetime']}"
    )

    return {

        "date":
            latest_date,

        "datetime":
            latest_datetime.isoformat(),

        "catalogue_maximum":
            metadata[
                "maximum_datetime"
            ],

        "version_index":
            metadata[
                "version_index"
            ],

        "part":
            metadata[
                "part_name"
            ],

        "coordinate_id":
            metadata[
                "coordinate_id"
            ],

        "coordinate_unit":
            metadata[
                "coordinate_unit"
            ],

        "selection_method":
            selected[
                "selection_method"
            ],
    }


# ============================================================
# LOCAL DATE
# ============================================================

def inspect_local_date(
    source_name
):

    try:

        import xarray as xr

    except Exception:

        return None, None

    candidates = (
        LOCAL_FILES.get(
            source_name,
            []
        )
    )

    for path in candidates:

        if not path.exists():
            continue

        try:

            with xr.open_dataset(
                path,
                decode_times=True
            ) as ds:

                if "time" not in ds:
                    continue

                values = np.asarray(
                    ds["time"].values
                )

                if values.size == 0:
                    continue

                latest = values.max()

                try:

                    if np.issubdtype(
                        values.dtype,
                        np.datetime64
                    ):

                        date_text = (
                            np.datetime_as_string(
                                latest,
                                unit="D"
                            )
                        )

                        return (
                            str(date_text),
                            str(path)
                        )

                except Exception:
                    pass

                if hasattr(
                    latest,
                    "strftime"
                ):

                    return (
                        latest.strftime(
                            "%Y-%m-%d"
                        ),
                        str(path)
                    )

        except Exception:

            continue

    return None, None


# ============================================================
# COPERNICUS SOURCE CHECK
# ============================================================

COPERNICUS_CACHE = {}


def check_copernicus(
    source_name,
    dataset_id
):

    print("\n" + "=" * 70)
    print(source_name.upper())
    print("=" * 70)

    # --------------------------------------------------------
    # Reuse exact same physical dataset when applicable.
    # --------------------------------------------------------

    if dataset_id not in COPERNICUS_CACHE:

        candidates = (
            get_copernicus_time_candidates(
                dataset_id
            )
        )

        latest = (
            find_latest_non_future_date(
                candidates
            )
        )

        if latest is None:

            COPERNICUS_CACHE[
                dataset_id
            ] = {

                "status":
                    "SOURCE_DATE_UNAVAILABLE",

                "date":
                    None,

                "datetime":
                    None,
            }

        else:

            COPERNICUS_CACHE[
                dataset_id
            ] = {

                "status":
                    "SOURCE_DATE_FOUND",

                "date":
                    latest["date"],

                "datetime":
                    latest["datetime"],

                "catalogue_maximum":
                    latest[
                        "catalogue_maximum"
                    ],

                "version_index":
                    latest[
                        "version_index"
                    ],

                "part":
                    latest[
                        "part"
                    ],

                "coordinate_id":
                    latest[
                        "coordinate_id"
                    ],

                "coordinate_unit":
                    latest[
                        "coordinate_unit"
                    ],

                "selection_method":
                    latest[
                        "selection_method"
                    ],
            }

    result = dict(
        COPERNICUS_CACHE[
            dataset_id
        ]
    )

    local_date, local_file = (
        inspect_local_date(
            source_name
        )
    )

    result[
        "local_date"
    ] = local_date

    result[
        "local_file"
    ] = local_file

    if (
        result.get("date")
        is not None
        and local_date is not None
    ):

        result[
            "local_is_current"
        ] = (
            local_date
            ==
            result["date"]
        )

    else:

        result[
            "local_is_current"
        ] = None

    print(
        f"\nSource latest real date:"
        f" {result.get('date')}"
    )

    print(
        f"Source latest real datetime:"
        f" {result.get('datetime')}"
    )

    print(
        f"Local date:"
        f" {local_date}"
    )

    if local_file:

        print(
            f"Local file:"
            f" {local_file}"
        )

    return result


# ============================================================
# CHLOROPHYLL
# ============================================================

def get_granule_time(
    granule
):

    try:

        umm = granule.get(
            "umm",
            {}
        )

        temporal = (
            umm.get(
                "TemporalExtent",
                {}
            )
        )

        range_dt = (
            temporal.get(
                "RangeDateTime",
                {}
            )
        )

        ending = (
            range_dt.get(
                "EndingDateTime"
            )
        )

        if ending:

            return ensure_utc(
                datetime.fromisoformat(
                    ending.replace(
                        "Z",
                        "+00:00"
                    )
                )
            )

    except Exception:

        pass

    return None


def check_chlorophyll():

    print("\n" + "=" * 70)
    print("CHLOROPHYLL")
    print("=" * 70)

    try:

        import earthaccess

    except Exception as error:

        print(
            f"ERROR importing earthaccess: "
            f"{error}"
        )

        return {

            "status":
                "SOURCE_DATE_UNAVAILABLE",

            "date":
                None,
        }

    today = NOW_UTC.date()

    start_date = (
        today
        - timedelta(days=3)
    )

    try:

        granules = (
            earthaccess.search_data(
                short_name="MODISA_L2_OC_NRT",
                temporal=(
                    start_date.isoformat(),
                    today.isoformat()
                ),
                count=100
            )
        )

    except Exception as error:

        print(
            f"ERROR searching NASA source: "
            f"{error}"
        )

        return {

            "status":
                "SOURCE_DATE_UNAVAILABLE",

            "date":
                None,
        }

    candidates = []

    for granule in granules:

        dt = get_granule_time(
            granule
        )

        if dt is None:
            continue

        if dt > NOW_UTC:
            continue

        candidates.append(
            (
                dt,
                granule
            )
        )

    candidates.sort(
        key=lambda x: x[0],
        reverse=True
    )

    if not candidates:

        print(
            "No real NASA chlorophyll "
            "granule found."
        )

        return {

            "status":
                "SOURCE_DATE_UNAVAILABLE",

            "date":
                None,
        }

    latest_dt = (
        candidates[0][0]
    )

    latest_date = (
        latest_dt.strftime(
            "%Y-%m-%d"
        )
    )

    print(
        f"Latest real NASA source: "
        f"{latest_dt.isoformat()}"
    )

    return {

        "status":
            "SOURCE_DATE_FOUND",

        "date":
            latest_date,

        "datetime":
            latest_dt.isoformat(),

        "local_usability_validation":
            "handled_by_chlorophyll_pipeline",
    }


# ============================================================
# SST
# ============================================================

def check_sst():

    print("\n" + "=" * 70)
    print("SST")
    print("=" * 70)

    checker = (
        PYTHON_DIR /
        "check_latest_sst_source.py"
    )

    if not checker.exists():

        print(
            "ERROR: SST checker not found."
        )

        return {

            "status":
                "SOURCE_DATE_UNAVAILABLE",

            "date":
                None,
        }

    try:

        completed = subprocess.run(
            [
                sys.executable,
                str(checker)
            ],
            cwd=str(BASE_DIR),
            capture_output=True,
            text=True,
            timeout=180
        )

    except Exception as error:

        print(
            f"ERROR running SST checker: "
            f"{error}"
        )

        return {

            "status":
                "SOURCE_DATE_UNAVAILABLE",

            "date":
                None,
        }

    output = (
        completed.stdout
        + "\n"
        + completed.stderr
    )

    # --------------------------------------------------------
    # Accept only explicit SST checker output.
    # --------------------------------------------------------

    patterns = [

        r"Latest\s+real\s+observation\s*:\s*"
        r"([0-9]{4}-[0-9]{2}-[0-9]{2}"
        r"(?:T[0-9:.+\-Z]+)?"
        r"|[0-9]{4}-[0-9]{2}-[0-9]{2})",

        r"latest\s+real\s+observation\s*"
        r"([0-9]{4}-[0-9]{2}-[0-9]{2}"
        r"(?:T[0-9:.+\-Z]+)?"
        r"|[0-9]{4}-[0-9]{2}-[0-9]{2})",

        r"SARGAWATCH_CURRENT_DATE\s*=\s*"
        r"([0-9]{4}-[0-9]{2}-[0-9]{2})",
    ]

    found = None

    for pattern in patterns:

        match = re.search(
            pattern,
            output,
            re.IGNORECASE
        )

        if match:

            found = parse_datetime(
                match.group(1)
            )

            if found:
                break

    if found is None:

        print(
            "ERROR: NOAA SST source "
            "date could not be read."
        )

        return {

            "status":
                "SOURCE_DATE_UNAVAILABLE",

            "date":
                None,
        }

    if found > NOW_UTC:

        print(
            "ERROR: SST source date "
            "is in the future."
        )

        return {

            "status":
                "SOURCE_DATE_UNAVAILABLE",

            "date":
                None,
        }

    print(
        f"Latest real NOAA SST: "
        f"{found.isoformat()}"
    )

    return {

        "status":
            "SOURCE_DATE_FOUND",

        "date":
            found.strftime(
                "%Y-%m-%d"
            ),

        "datetime":
            found.isoformat(),
    }


# ============================================================
# MAIN
# ============================================================

def main():

    results = {}

    # --------------------------------------------------------
    # 1. Chlorophyll
    # --------------------------------------------------------

    results[
        "chlorophyll"
    ] = check_chlorophyll()

    # --------------------------------------------------------
    # 2. SST
    # --------------------------------------------------------

    results[
        "sst"
    ] = check_sst()

    # --------------------------------------------------------
    # 3. Currents
    # --------------------------------------------------------

    results[
        "currents"
    ] = check_copernicus(
        "currents",
        DATASET_IDS["currents"]
    )

    # --------------------------------------------------------
    # 4. SSH
    # --------------------------------------------------------

    results[
        "ssh"
    ] = check_copernicus(
        "ssh",
        DATASET_IDS["ssh"]
    )

    # --------------------------------------------------------
    # 5. Salinity
    # --------------------------------------------------------

    results[
        "salinity"
    ] = check_copernicus(
        "salinity",
        DATASET_IDS["salinity"]
    )

    # --------------------------------------------------------
    # 6. Wind
    # --------------------------------------------------------

    results[
        "wind"
    ] = check_copernicus(
        "wind",
        DATASET_IDS["wind"]
    )

    # --------------------------------------------------------
    # 7. Waves
    # --------------------------------------------------------

    results[
        "waves"
    ] = check_copernicus(
        "waves",
        DATASET_IDS["waves"]
    )

    # --------------------------------------------------------
    # 8. Nutrients
    # --------------------------------------------------------

    results[
        "nutrients"
    ] = check_copernicus(
        "nutrients",
        DATASET_IDS["nutrients"]
    )

    # --------------------------------------------------------
    # 9. Eddy
    # --------------------------------------------------------

    results[
        "eddy"
    ] = check_copernicus(
        "eddy",
        DATASET_IDS["eddy"]
    )

    # ========================================================
    # SUMMARY
    # ========================================================

    print("\n" + "=" * 70)
    print("STEP 1B SUMMARY")
    print("=" * 70)

    resolved = 0

    ordered_sources = [

        "chlorophyll",
        "sst",
        "currents",
        "ssh",
        "salinity",
        "wind",
        "waves",
        "nutrients",
        "eddy",
    ]

    for source in ordered_sources:

        result = results[
            source
        ]

        status = result.get(
            "status",
            "SOURCE_DATE_UNAVAILABLE"
        )

        date = result.get(
            "date"
        )

        print(
            f"{source:<14} | "
            f"{status:<43} | "
            f"{date}"
        )

        if (
            status
            == "SOURCE_DATE_FOUND"
            and date is not None
        ):

            resolved += 1

    print(
        f"\nResolved: {resolved}/9"
    )

    # ========================================================
    # SCIENTIFIC SAFETY
    # ========================================================

    print("\nScientific safety:")

    print(
        "Download performed       : NO"
    )

    print(
        "Processing performed     : NO"
    )

    print(
        "Interpolation            : NO"
    )

    print(
        "Temporal interpolation   : NO"
    )

    print(
        "Spatial averaging        : NO"
    )

    print(
        "Resampling               : NO"
    )

    print(
        "Imputation               : NO"
    )

    print(
        "Synthetic observations   : NO"
    )

    print(
        "Fabricated dates         : NO"
    )

    print(
        "Coordinate modification : NO"
    )

    print(
        "Label modification      : NO"
    )

    # ========================================================
    # SAVE JSON
    # ========================================================

    status_file = (
        PROCESSED_DIR /
        "source_latest_status.json"
    )

    payload = {

        "generated_at_utc":
            NOW_UTC.isoformat(),

        "resolved":
            resolved,

        "total":
            9,

        "scientific_safety": {

            "download":
                False,

            "processing":
                False,

            "interpolation":
                False,

            "temporal_interpolation":
                False,

            "spatial_averaging":
                False,

            "resampling":
                False,

            "imputation":
                False,

            "synthetic_observations":
                False,

            "fabricated_dates":
                False,

            "coordinate_modification":
                False,

            "label_modification":
                False,
        },

        "results":
            results,
    }

    with open(
        status_file,
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            payload,
            f,
            indent=2,
            default=str
        )

    print(
        f"\nStatus file written:"
        f"\n{status_file}"
    )

    # ========================================================
    # FINAL RESULT
    # ========================================================

    if resolved == 9:

        print(
            "\nSARGAWATCH_RESULT="
            "SOURCE_LATEST_DATE_CHECK_PASS"
        )

        return 0

    print(
        "\nSARGAWATCH_RESULT="
        "SOURCE_LATEST_DATE_CHECK_INCOMPLETE"
    )

    return 1


# ============================================================
# RUN
# ============================================================

if __name__ == "__main__":

    sys.exit(
        main()
    )