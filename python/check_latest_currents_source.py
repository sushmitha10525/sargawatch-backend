"""
======================================================================
SARGAWATCH
OCEAN CURRENT DOWNLOADER
======================================================================

PURPOSE
-------
Automatically discover and download the latest REAL Copernicus Marine
ocean-current data that is NOT in the future.

DATASET
-------
cmems_mod_glo_phy-cur_anfc_0.083deg_P1D-m

PRODUCT
-------
Global Ocean Physics Analysis and Forecast

VARIABLES
---------
uo = Eastward sea-water velocity
vo = Northward sea-water velocity

REGION
------
Longitude: 40E to 120E
Latitude : -30N to 30N

DEPTH
------
0.49402499198913574 m

SCIENTIFIC SAFETY
-----------------
REAL Copernicus values only

NO synthetic values
NO imputation
NO interpolation
NO temporal interpolation
NO spatial averaging
NO resampling
NO fabricated observations
NO fabricated dates
NO coordinate modification
NO label modification

UPDATE LOGIC
------------
1. Inspect local current dataset.
2. Read REAL Copernicus metadata.
3. Locate the REAL time coordinate.
4. Read minimum, maximum and step.
5. Calculate the latest date <= current UTC date.
6. Compare with local data.
7. Download only when necessary.
8. Validate downloaded NetCDF.
9. Replace local file only after successful validation.

IMPORTANT NETCDF READER
-----------------------
The local environment has a broken _netCDF4 DLL.

Therefore this downloader explicitly uses:

    engine="h5netcdf"

for xarray NetCDF reads.

This does NOT modify the downloaded scientific data.
It only changes the local file-reading backend.
======================================================================
"""

import os
import sys
from datetime import datetime, timedelta, timezone

import numpy as np
import xarray as xr

import copernicusmarine


# ======================================================================
# HEADER
# ======================================================================

print("=" * 70)
print("SARGAWATCH OCEAN CURRENT DOWNLOADER")
print("=" * 70)

print("\nSCIENTIFIC SAFETY MODE")
print("-" * 70)

print("Real Copernicus current data only")
print("No synthetic values")
print("No imputation")
print("No interpolation")
print("No temporal interpolation")
print("No spatial averaging")
print("No resampling")
print("No fabricated observations")
print("No fabricated dates")
print("No coordinate modification")
print("No label modification")


# ======================================================================
# CONFIGURATION
# ======================================================================

DATASET_ID = (
    "cmems_mod_glo_phy-cur_anfc_0.083deg_P1D-m"
)


# ======================================================================
# OUTPUT FOLDER
# ======================================================================

OUTPUT_FOLDER = os.path.join(
    "datasets",
    "currents"
)

os.makedirs(
    OUTPUT_FOLDER,
    exist_ok=True
)


# ======================================================================
# PRODUCTION OUTPUT FILE
# ======================================================================

OUTPUT_FILE = os.path.join(
    OUTPUT_FOLDER,
    "indian_ocean_currents_latest.nc"
)


# ======================================================================
# TEMPORARY DOWNLOAD FILENAME
# ======================================================================

TEMPORARY_FILENAME = (
    "indian_ocean_currents_download.nc"
)

TEMPORARY_FILE = os.path.join(
    OUTPUT_FOLDER,
    TEMPORARY_FILENAME
)


# ======================================================================
# SARGAWATCH REGION
# ======================================================================

MIN_LONGITUDE = 40.0
MAX_LONGITUDE = 120.0

MIN_LATITUDE = -30.0
MAX_LATITUDE = 30.0


# ======================================================================
# CURRENT VARIABLES
# ======================================================================

VARIABLES = [
    "uo",
    "vo"
]


# ======================================================================
# SURFACE DEPTH
# ======================================================================

SURFACE_DEPTH = (
    0.49402499198913574
)


# ======================================================================
# OPTIONAL MANUAL DATE
# ======================================================================

MANUAL_DATE = None


if len(sys.argv) >= 2:

    MANUAL_DATE = sys.argv[1].strip()

    try:

        datetime.strptime(
            MANUAL_DATE,
            "%Y-%m-%d"
        )

    except ValueError:

        print("\n" + "=" * 70)
        print("INVALID DATE")
        print("=" * 70)

        print(
            "\nUse:"
        )

        print(
            "python download_currents.py YYYY-MM-DD"
        )

        sys.exit(1)


# ======================================================================
# UTC TODAY
# ======================================================================

def get_today_utc_date():

    """
    Return today's actual UTC calendar date.

    This is the system clock date, not a fabricated
    Copernicus observation date.
    """

    now_utc = datetime.now(
        timezone.utc
    )

    return now_utc.date()


# ======================================================================
# MILLISECONDS -> DATETIME
# ======================================================================

def milliseconds_to_datetime(
    milliseconds
):

    """
    Convert Copernicus time coordinate from:

        milliseconds since 1970-01-01 00:00:00Z

    into a timezone-aware UTC datetime.

    No date is fabricated.
    """

    try:

        milliseconds = float(
            milliseconds
        )

        seconds = (
            milliseconds /
            1000.0
        )

        return datetime.fromtimestamp(
            seconds,
            tz=timezone.utc
        )

    except Exception as error:

        print(
            "\nERROR converting "
            "Copernicus timestamp:"
        )

        print(
            error
        )

        return None


# ======================================================================
# DATETIME -> MILLISECONDS
# ======================================================================

def datetime_to_milliseconds(
    value
):

    """
    Convert a real UTC datetime into Unix milliseconds.

    Used only to calculate which REAL Copernicus time
    coordinate is the latest one not exceeding today.
    """

    epoch = datetime(
        1970,
        1,
        1,
        tzinfo=timezone.utc
    )

    delta = (
        value -
        epoch
    )

    return (
        delta.total_seconds()
        *
        1000.0
    )


# ======================================================================
# FIND TIME COORDINATE
# ======================================================================

def find_time_coordinate(
    catalog
):

    """
    Locate the REAL Copernicus time coordinate.

    Preference:
        arco-geo-series

    The Copernicus diagnostic confirmed that this service
    contains:

        coordinate_id = time
        minimum_value
        maximum_value
        step
    """

    products = getattr(
        catalog,
        "products",
        None
    )

    if not products:
        return None

    preferred_services = []
    other_services = []

    for product in products:

        datasets = getattr(
            product,
            "datasets",
            None
        )

        if not datasets:
            continue

        for dataset in datasets:

            versions = getattr(
                dataset,
                "versions",
                None
            )

            if not versions:
                continue

            for version in versions:

                parts = getattr(
                    version,
                    "parts",
                    None
                )

                if not parts:
                    continue

                for part in parts:

                    services = getattr(
                        part,
                        "services",
                        None
                    )

                    if not services:
                        continue

                    for service in services:

                        service_name = str(
                            getattr(
                                service,
                                "service_short_name",
                                ""
                            )
                        ).lower()

                        service_full_name = str(
                            getattr(
                                service,
                                "service_name",
                                ""
                            )
                        ).lower()

                        if (
                            service_name
                            in [
                                "geoseries",
                                "arco-geo-series"
                            ]
                            or
                            "arco-geo-series"
                            in service_full_name
                        ):

                            preferred_services.append(
                                service
                            )

                        else:

                            other_services.append(
                                service
                            )

    services_to_check = (
        preferred_services
        +
        other_services
    )

    for service in services_to_check:

        variables = getattr(
            service,
            "variables",
            None
        )

        if not variables:
            continue

        for variable in variables:

            coordinates = getattr(
                variable,
                "coordinates",
                None
            )

            if not coordinates:
                continue

            for coordinate in coordinates:

                coordinate_id = str(
                    getattr(
                        coordinate,
                        "coordinate_id",
                        ""
                    )
                ).lower()

                if coordinate_id != "time":
                    continue

                maximum_value = getattr(
                    coordinate,
                    "maximum_value",
                    None
                )

                if maximum_value is None:
                    continue

                return coordinate

    return None


# ======================================================================
# READ COPERNICUS TIME METADATA
# ======================================================================

def get_copernicus_time_metadata():

    """
    Read REAL Copernicus time metadata.
    """

    print("\n" + "=" * 70)
    print("CHECKING COPERNICUS DATASET TIME COVERAGE")
    print("=" * 70)

    print(
        "\nDataset:"
    )

    print(
        DATASET_ID
    )

    try:

        catalog = copernicusmarine.describe(
            dataset_id=DATASET_ID,
            disable_progress_bar=True
        )

    except Exception as error:

        print(
            "\nERROR: Copernicus metadata request failed."
        )

        print(
            error
        )

        return None

    print(
        "\nCopernicus metadata received."
    )

    time_coordinate = (
        find_time_coordinate(
            catalog
        )
    )

    if time_coordinate is None:

        print(
            "\nERROR: REAL time coordinate "
            "could not be located."
        )

        return None

    minimum_value = getattr(
        time_coordinate,
        "minimum_value",
        None
    )

    maximum_value = getattr(
        time_coordinate,
        "maximum_value",
        None
    )

    step = getattr(
        time_coordinate,
        "step",
        None
    )

    coordinate_unit = getattr(
        time_coordinate,
        "coordinate_unit",
        None
    )

    print(
        "\nCopernicus time coordinate:"
    )

    print(
        f"coordinate_id = "
        f"{getattr(time_coordinate, 'coordinate_id', None)}"
    )

    print(
        f"coordinate_unit = "
        f"{coordinate_unit}"
    )

    print(
        f"minimum_value = "
        f"{minimum_value}"
    )

    print(
        f"maximum_value = "
        f"{maximum_value}"
    )

    print(
        f"step = "
        f"{step}"
    )

    if (
        minimum_value is None
        or maximum_value is None
        or step is None
    ):

        print(
            "\nERROR: Copernicus time metadata "
            "is incomplete."
        )

        return None

    if float(step) <= 0:

        print(
            "\nERROR: Copernicus time step "
            "is invalid."
        )

        return None

    return {
        "minimum_value": float(
            minimum_value
        ),
        "maximum_value": float(
            maximum_value
        ),
        "step": float(
            step
        ),
        "coordinate_unit": str(
            coordinate_unit
        )
    }


# ======================================================================
# CHECK MANUAL DATE AGAINST REAL COPERNICUS GRID
# ======================================================================

def validate_manual_date_against_metadata(
    manual_date,
    time_metadata
):

    """
    Verify that a manually supplied date:

    1. Is a valid calendar date.
    2. Is not in the future.
    3. Is inside the REAL Copernicus metadata range.
    4. Lies on the REAL Copernicus time grid.

    No date is fabricated.
    """

    try:

        manual_datetime = (
            datetime.strptime(
                manual_date,
                "%Y-%m-%d"
            ).replace(
                tzinfo=timezone.utc
            )
        )

    except ValueError:

        print(
            "\nERROR: Invalid manual date."
        )

        return False

    today_date = get_today_utc_date()

    today_datetime = datetime(
        today_date.year,
        today_date.month,
        today_date.day,
        tzinfo=timezone.utc
    )

    if manual_datetime > today_datetime:

        print(
            "\nERROR: Manual date is "
            "in the future."
        )

        return False

    minimum_value = (
        time_metadata["minimum_value"]
    )

    maximum_value = (
        time_metadata["maximum_value"]
    )

    step = (
        time_metadata["step"]
    )

    manual_value = (
        datetime_to_milliseconds(
            manual_datetime
        )
    )

    tolerance = 1e-3

    if (
        manual_value <
        minimum_value - tolerance
        or
        manual_value >
        maximum_value + tolerance
    ):

        print(
            "\nERROR: Manual date is outside "
            "the REAL Copernicus dataset range."
        )

        print(
            f"Manual date: {manual_date}"
        )

        print(
            "No fabricated date will be used."
        )

        return False

    steps = (
        (manual_value - minimum_value)
        /
        step
    )

    nearest_step = round(
        steps
    )

    reconstructed = (
        minimum_value
        +
        nearest_step * step
    )

    if abs(
        reconstructed -
        manual_value
    ) > tolerance:

        print(
            "\nERROR: Manual date does not "
            "match the REAL Copernicus "
            "time coordinate grid."
        )

        print(
            f"Manual date: {manual_date}"
        )

        print(
            "\nNo fabricated date will be used."
        )

        return False

    return True


# ======================================================================
# FIND LATEST NON-FUTURE REAL DATE
# ======================================================================

def find_latest_non_future_date(
    time_metadata
):

    """
    Determine the latest REAL Copernicus time coordinate
    that is <= today's UTC date.
    """

    minimum_value = (
        time_metadata[
            "minimum_value"
        ]
    )

    maximum_value = (
        time_metadata[
            "maximum_value"
        ]
    )

    step = (
        time_metadata[
            "step"
        ]
    )

    coordinate_unit = (
        time_metadata[
            "coordinate_unit"
        ]
    )

    print("\n" + "=" * 70)
    print("SELECTING LATEST NON-FUTURE COPERNICUS DATE")
    print("=" * 70)

    unit_lower = (
        coordinate_unit.lower()
    )

    if (
        "millisecond"
        not in unit_lower
    ):

        print(
            "\nERROR: Unexpected Copernicus "
            "time coordinate unit:"
        )

        print(
            coordinate_unit
        )

        print(
            "\nNo date will be fabricated."
        )

        return None

    minimum_datetime = (
        milliseconds_to_datetime(
            minimum_value
        )
    )

    maximum_datetime = (
        milliseconds_to_datetime(
            maximum_value
        )
    )

    if (
        minimum_datetime is None
        or maximum_datetime is None
    ):
        return None

    print(
        "\nREAL Copernicus minimum:"
    )

    print(
        minimum_datetime.isoformat()
    )

    print(
        "\nREAL Copernicus maximum:"
    )

    print(
        maximum_datetime.isoformat()
    )

    today_date = (
        get_today_utc_date()
    )

    today_start = datetime(
        today_date.year,
        today_date.month,
        today_date.day,
        tzinfo=timezone.utc
    )

    today_end = (
        today_start
        +
        timedelta(days=1)
        -
        timedelta(milliseconds=1)
    )

    print(
        "\nToday's actual UTC date:"
    )

    print(
        today_date.isoformat()
    )

    print(
        "\nToday's UTC end:"
    )

    print(
        today_end.isoformat()
    )

    if minimum_datetime > today_end:

        print(
            "\nERROR:"
        )

        print(
            "The earliest Copernicus time is "
            "already in the future."
        )

        print(
            "No non-future observation exists."
        )

        return None

    if maximum_datetime <= today_end:

        latest_valid_datetime = (
            maximum_datetime
        )

    else:

        elapsed = (
            datetime_to_milliseconds(
                today_end
            )
            -
            minimum_value
        )

        if elapsed < 0:

            print(
                "\nERROR: No valid "
                "non-future time."
            )

            return None

        number_of_steps = int(
            np.floor(
                elapsed /
                step
            )
        )

        latest_valid_milliseconds = (
            minimum_value
            +
            (
                number_of_steps
                *
                step
            )
        )

        if (
            latest_valid_milliseconds
            >
            datetime_to_milliseconds(
                today_end
            )
        ):

            latest_valid_milliseconds -= (
                step
            )

        if (
            latest_valid_milliseconds
            <
            minimum_value
        ):

            print(
                "\nERROR: Could not identify "
                "a valid non-future coordinate."
            )

            return None

        latest_valid_datetime = (
            milliseconds_to_datetime(
                latest_valid_milliseconds
            )
        )

        if latest_valid_datetime is None:
            return None

    if (
        latest_valid_datetime
        >
        today_end
    ):

        print(
            "\nERROR: Selected date is "
            "still in the future."
        )

        print(
            "Download aborted safely."
        )

        return None

    latest_date = (
        latest_valid_datetime.strftime(
            "%Y-%m-%d"
        )
    )

    print(
        "\nREAL latest non-future "
        "Copernicus datetime:"
    )

    print(
        latest_valid_datetime.isoformat()
    )

    print(
        "\nREAL latest non-future "
        "Copernicus date:"
    )

    print(
        latest_date
    )

    return latest_date


# ======================================================================
# INSPECT LOCAL DATASET
# ======================================================================

def inspect_local_dataset():

    """
    Inspect existing local current dataset.

    IMPORTANT:
    h5netcdf is explicitly used because the local
    _netCDF4 DLL is broken.
    """

    print("\n" + "=" * 70)
    print("CHECKING LOCAL CURRENT DATA")
    print("=" * 70)

    if not os.path.exists(
        OUTPUT_FILE
    ):

        print(
            "\nNo local current dataset found."
        )

        return (
            None,
            None,
            None,
            None,
            None
        )

    print(
        "\nLocal current dataset found:"
    )

    print(
        OUTPUT_FILE
    )

    try:

        with xr.open_dataset(
            OUTPUT_FILE,
            engine="h5netcdf"
        ) as ds:

            print(
                "\nLocal dimensions:"
            )

            print(
                dict(ds.sizes)
            )

            local_date = None

            if "time" in ds.coords:

                time_values = np.asarray(
                    ds["time"].values
                )

                if time_values.size > 0:

                    latest_time = (
                        time_values.max()
                    )

                    try:

                        if np.issubdtype(
                            time_values.dtype,
                            np.datetime64
                        ):

                            local_date = (
                                np.datetime_as_string(
                                    latest_time,
                                    unit="D"
                                )
                            )

                    except Exception:
                        pass

                    if local_date is None:

                        try:

                            numeric_value = float(
                                latest_time
                            )

                            if numeric_value > 1e11:

                                local_date = (
                                    milliseconds_to_datetime(
                                        numeric_value
                                    ).strftime(
                                        "%Y-%m-%d"
                                    )
                                )

                            elif numeric_value > 1e9:

                                local_date = (
                                    datetime.fromtimestamp(
                                        numeric_value,
                                        tz=timezone.utc
                                    ).strftime(
                                        "%Y-%m-%d"
                                    )
                                )

                        except Exception:
                            pass

            latitude_name = None

            for name in [
                "latitude",
                "lat"
            ]:

                if name in ds.coords:

                    latitude_name = name
                    break

            longitude_name = None

            for name in [
                "longitude",
                "lon"
            ]:

                if name in ds.coords:

                    longitude_name = name
                    break

            if latitude_name is None:

                print(
                    "\nLatitude coordinate not found."
                )

                return (
                    local_date,
                    None,
                    None,
                    None,
                    None
                )

            if longitude_name is None:

                print(
                    "\nLongitude coordinate not found."
                )

                return (
                    local_date,
                    None,
                    None,
                    None,
                    None
                )

            lat = np.asarray(
                ds[
                    latitude_name
                ].values,
                dtype=float
            )

            lon = np.asarray(
                ds[
                    longitude_name
                ].values,
                dtype=float
            )

            finite_lat = lat[
                np.isfinite(lat)
            ]

            finite_lon = lon[
                np.isfinite(lon)
            ]

            if finite_lat.size == 0:

                return (
                    local_date,
                    None,
                    None,
                    None,
                    None
                )

            if finite_lon.size == 0:

                return (
                    local_date,
                    None,
                    None,
                    None,
                    None
                )

            latitude_min = float(
                finite_lat.min()
            )

            latitude_max = float(
                finite_lat.max()
            )

            longitude_min = float(
                finite_lon.min()
            )

            longitude_max = float(
                finite_lon.max()
            )

            print(
                "\nLocal observation date:"
            )

            print(
                local_date
            )

            print(
                "\nLocal coverage:"
            )

            print(
                f"Latitude : "
                f"{latitude_min} to "
                f"{latitude_max}"
            )

            print(
                f"Longitude: "
                f"{longitude_min} to "
                f"{longitude_max}"
            )

            return (
                local_date,
                latitude_min,
                latitude_max,
                longitude_min,
                longitude_max
            )

    except Exception as error:

        print(
            "\nWARNING: Could not inspect "
            "local current dataset."
        )

        print(
            error
        )

        return (
            None,
            None,
            None,
            None,
            None
        )


# ======================================================================
# LOCAL COVERAGE CHECK
# ======================================================================

def local_coverage_complete(
    latitude_min,
    latitude_max,
    longitude_min,
    longitude_max
):

    if (
        latitude_min is None
        or latitude_max is None
        or longitude_min is None
        or longitude_max is None
    ):

        return False

    latitude_ok = (
        latitude_min <= MIN_LATITUDE
        and
        latitude_max >= MAX_LATITUDE
    )

    longitude_ok = (
        longitude_min <= MIN_LONGITUDE
        and
        longitude_max >= MAX_LONGITUDE
    )

    return (
        latitude_ok
        and
        longitude_ok
    )


# ======================================================================
# UPDATE DECISION
# ======================================================================

def choose_download_date():

    print("\n" + "=" * 70)
    print("CURRENT DATA UPDATE DECISION")
    print("=" * 70)

    (
        local_date,
        local_lat_min,
        local_lat_max,
        local_lon_min,
        local_lon_max
    ) = inspect_local_dataset()

    time_metadata = (
        get_copernicus_time_metadata()
    )

    if time_metadata is None:

        print("\n" + "=" * 70)
        print("COPERNICUS METADATA ERROR")
        print("=" * 70)

        print(
            "\nLatest non-future date could not "
            "be determined."
        )

        print(
            "\nNo fabricated date will be used."
        )

        return (
            "METADATA_ERROR",
            None
        )

    latest_non_future_date = (
        find_latest_non_future_date(
            time_metadata
        )
    )

    if latest_non_future_date is None:

        print("\n" + "=" * 70)
        print("NO NON-FUTURE COPERNICUS DATE")
        print("=" * 70)

        print(
            "\nNo valid Copernicus date <= "
            "today was found."
        )

        print(
            "\nNo download will be performed."
        )

        return (
            "METADATA_ERROR",
            None
        )

    # ------------------------------------------------------------------
    # MANUAL DATE
    # ------------------------------------------------------------------

    if MANUAL_DATE is not None:

        print(
            "\nManual date requested:"
        )

        print(
            MANUAL_DATE
        )

        valid_manual = (
            validate_manual_date_against_metadata(
                MANUAL_DATE,
                time_metadata
            )
        )

        if not valid_manual:

            print(
                "\nManual date rejected."
            )

            return (
                "METADATA_ERROR",
                None
            )

        print(
            "\nManual date is a REAL "
            "Copernicus grid date."
        )

        return (
            MANUAL_DATE,
            latest_non_future_date
        )

    # ------------------------------------------------------------------
    # SPATIAL COVERAGE
    # ------------------------------------------------------------------

    coverage_ok = local_coverage_complete(
        local_lat_min,
        local_lat_max,
        local_lon_min,
        local_lon_max
    )

    print(
        "\nCopernicus latest non-future date:"
    )

    print(
        latest_non_future_date
    )

    print(
        "\nLocal date:"
    )

    print(
        local_date
    )

    print(
        "\nLocal spatial coverage complete:"
    )

    print(
        "YES"
        if coverage_ok
        else
        "NO"
    )

    # ------------------------------------------------------------------
    # NO LOCAL DATA
    # ------------------------------------------------------------------

    if local_date is None:

        print(
            "\nNo usable local observation date."
        )

        print(
            "Initial download required."
        )

        return (
            latest_non_future_date,
            latest_non_future_date
        )

    # ------------------------------------------------------------------
    # COMPARE DATES
    # ------------------------------------------------------------------

    try:

        local_dt = datetime.strptime(
            local_date,
            "%Y-%m-%d"
        )

        latest_dt = datetime.strptime(
            latest_non_future_date,
            "%Y-%m-%d"
        )

    except Exception as error:

        print(
            "\nERROR comparing dates:"
        )

        print(
            error
        )

        return (
            "METADATA_ERROR",
            None
        )

    # ------------------------------------------------------------------
    # NEWER COPERNICUS DATA
    # ------------------------------------------------------------------

    if latest_dt > local_dt:

        print(
            "\nNEWER REAL COPERNICUS CURRENT "
            "DATA IS AVAILABLE."
        )

        print(
            f"\nLocal date : {local_date}"
        )

        print(
            f"New date   : "
            f"{latest_non_future_date}"
        )

        return (
            latest_non_future_date,
            latest_non_future_date
        )

    # ------------------------------------------------------------------
    # SAME DATE BUT INCOMPLETE COVERAGE
    # ------------------------------------------------------------------

    if (
        latest_dt == local_dt
        and not coverage_ok
    ):

        print(
            "\nLocal date matches latest "
            "non-future Copernicus date."
        )

        print(
            "However, local spatial coverage "
            "is incomplete."
        )

        print(
            "\nComplete real download required."
        )

        return (
            latest_non_future_date,
            latest_non_future_date
        )

    # ------------------------------------------------------------------
    # ALREADY CURRENT
    # ------------------------------------------------------------------

    if (
        latest_dt == local_dt
        and coverage_ok
    ):

        print(
            "\nLocal current dataset is "
            "already up to date."
        )

        return (
            None,
            latest_non_future_date
        )

    # ------------------------------------------------------------------
    # LOCAL NEWER
    # ------------------------------------------------------------------

    if local_dt > latest_dt:

        print(
            "\nLocal dataset is newer than "
            "latest non-future Copernicus metadata."
        )

        print(
            "No replacement will be performed."
        )

        return (
            None,
            latest_non_future_date
        )

    return (
        "METADATA_ERROR",
        None
    )


# ======================================================================
# FIND ACTUAL COPERNICUS OUTPUT FILE
# ======================================================================

def find_actual_downloaded_file(
    download_result,
    before_files
):

    """
    Determine the REAL file created by Copernicus.

    Priority:

    1. file_path returned by Copernicus.
    2. Expected output file.
    3. Newly created NetCDF file.

    Existing unrelated files are never guessed.
    """

    print("\n" + "=" * 70)
    print("LOCATING ACTUAL COPERNICUS DOWNLOAD")
    print("=" * 70)

    # ------------------------------------------------------------------
    # 1. COPERNICUS RETURNED FILE PATH
    # ------------------------------------------------------------------

    returned_path = getattr(
        download_result,
        "file_path",
        None
    )

    if returned_path is not None:

        try:

            returned_path = os.fspath(
                returned_path
            )

        except Exception:

            returned_path = str(
                returned_path
            )

        print(
            "\nCopernicus returned file_path:"
        )

        print(
            returned_path
        )

        if not os.path.isabs(
            returned_path
        ):

            returned_absolute = os.path.abspath(
                returned_path
            )

        else:

            returned_absolute = returned_path

        if os.path.exists(
            returned_absolute
        ):

            print(
                "\nPASS: Returned file exists."
            )

            return returned_absolute

    # ------------------------------------------------------------------
    # 2. EXPECTED OUTPUT
    # ------------------------------------------------------------------

    expected_path = os.path.abspath(
        TEMPORARY_FILE
    )

    print(
        "\nExpected Copernicus output:"
    )

    print(
        expected_path
    )

    if os.path.exists(
        expected_path
    ):

        print(
            "\nPASS: Expected output file exists."
        )

        return expected_path

    # ------------------------------------------------------------------
    # 3. NEWLY CREATED NETCDF FILES
    # ------------------------------------------------------------------

    print(
        "\nChecking for newly created "
        "NetCDF files..."
    )

    try:

        after_files = {
            name
            for name in os.listdir(
                OUTPUT_FOLDER
            )
        }

    except Exception as error:

        print(
            "\nERROR reading output directory:"
        )

        print(
            error
        )

        return None

    new_files = sorted(
        after_files -
        before_files
    )

    print(
        "\nNew files found:"
    )

    if not new_files:

        print(
            "  None"
        )

    else:

        for name in new_files:

            print(
                f"  {name}"
            )

    new_nc_files = []

    for name in new_files:

        lower_name = (
            name.lower()
        )

        if (
            lower_name.endswith(".nc")
            or
            lower_name.endswith(".nc4")
            or
            lower_name.endswith(".netcdf")
        ):

            new_nc_files.append(
                name
            )

    if len(new_nc_files) == 1:

        detected_path = os.path.abspath(
            os.path.join(
                OUTPUT_FOLDER,
                new_nc_files[0]
            )
        )

        print(
            "\nPASS: One newly created "
            "NetCDF found:"
        )

        print(
            detected_path
        )

        return detected_path

    if len(new_nc_files) > 1:

        print(
            "\nERROR: Multiple newly created "
            "NetCDF files found."
        )

        print(
            "The script will not guess."
        )

        for name in new_nc_files:

            print(
                f"  {name}"
            )

        return None

    print(
        "\nERROR: No actual downloaded "
        "NetCDF file could be located."
    )

    return None


# ======================================================================
# VALIDATE DOWNLOADED DATA
# ======================================================================

def validate_download(
    filename,
    expected_date
):

    print("\n" + "=" * 70)
    print("VALIDATING DOWNLOADED CURRENT DATA")
    print("=" * 70)

    # ------------------------------------------------------------------
    # FILE EXISTENCE
    # ------------------------------------------------------------------

    if not os.path.exists(
        filename
    ):

        print(
            "\nERROR: Downloaded file "
            "does not exist."
        )

        print(
            f"Path checked: {filename}"
        )

        return False

    file_size = os.path.getsize(
        filename
    )

    print(
        f"\nFile size:"
        f" {file_size:,} bytes"
    )

    if file_size <= 0:

        print(
            "\nERROR: Downloaded file is empty."
        )

        return False

    # ------------------------------------------------------------------
    # OPEN NETCDF
    #
    # IMPORTANT:
    # Explicit h5netcdf backend.
    # This avoids the broken _netCDF4 DLL.
    # ------------------------------------------------------------------

    try:

        with xr.open_dataset(
            filename,
            engine="h5netcdf"
        ) as ds:

            print(
                "\nNetCDF dimensions:"
            )

            print(
                dict(ds.sizes)
            )

            # ----------------------------------------------------------
            # VARIABLES
            # ----------------------------------------------------------

            for variable in VARIABLES:

                if variable not in ds:

                    print(
                        f"\nERROR: Missing variable:"
                        f" {variable}"
                    )

                    return False

                print(
                    f"Variable {variable}: FOUND"
                )

            # ----------------------------------------------------------
            # LATITUDE / LONGITUDE
            # ----------------------------------------------------------

            latitude_name = None
            longitude_name = None

            for name in [
                "latitude",
                "lat"
            ]:

                if name in ds.coords:

                    latitude_name = name
                    break

            for name in [
                "longitude",
                "lon"
            ]:

                if name in ds.coords:

                    longitude_name = name
                    break

            if latitude_name is None:

                print(
                    "\nERROR: Latitude coordinate missing."
                )

                return False

            if longitude_name is None:

                print(
                    "\nERROR: Longitude coordinate missing."
                )

                return False

            # ----------------------------------------------------------
            # LATITUDE
            # ----------------------------------------------------------

            lat = np.asarray(
                ds[
                    latitude_name
                ].values,
                dtype=float
            )

            finite_lat = lat[
                np.isfinite(lat)
            ]

            if finite_lat.size == 0:

                print(
                    "\nERROR: No finite latitude values."
                )

                return False

            actual_lat_min = float(
                finite_lat.min()
            )

            actual_lat_max = float(
                finite_lat.max()
            )

            # ----------------------------------------------------------
            # LONGITUDE
            # ----------------------------------------------------------

            lon = np.asarray(
                ds[
                    longitude_name
                ].values,
                dtype=float
            )

            finite_lon = lon[
                np.isfinite(lon)
            ]

            if finite_lon.size == 0:

                print(
                    "\nERROR: No finite longitude values."
                )

                return False

            actual_lon_min = float(
                finite_lon.min()
            )

            actual_lon_max = float(
                finite_lon.max()
            )

            print(
                "\nActual downloaded coverage:"
            )

            print(
                f"Latitude : "
                f"{actual_lat_min} to "
                f"{actual_lat_max}"
            )

            print(
                f"Longitude: "
                f"{actual_lon_min} to "
                f"{actual_lon_max}"
            )

            # ----------------------------------------------------------
            # COVERAGE
            # ----------------------------------------------------------

            latitude_complete = (
                actual_lat_min <= MIN_LATITUDE
                and
                actual_lat_max >= MAX_LATITUDE
            )

            longitude_complete = (
                actual_lon_min <= MIN_LONGITUDE
                and
                actual_lon_max >= MAX_LONGITUDE
            )

            print(
                f"\nLatitude coverage complete:"
                f" {'YES' if latitude_complete else 'NO'}"
            )

            print(
                f"Longitude coverage complete:"
                f" {'YES' if longitude_complete else 'NO'}"
            )

            if not latitude_complete:

                print(
                    "\nERROR: Latitude coverage incomplete."
                )

                return False

            if not longitude_complete:

                print(
                    "\nERROR: Longitude coverage incomplete."
                )

                return False

            # ----------------------------------------------------------
            # TIME
            # ----------------------------------------------------------

            if "time" not in ds.coords:

                print(
                    "\nERROR: Downloaded dataset "
                    "has no time coordinate."
                )

                return False

            time_values = np.asarray(
                ds["time"].values
            )

            if time_values.size == 0:

                print(
                    "\nERROR: Empty time coordinate."
                )

                return False

            print(
                "\nDownloaded observation time:"
            )

            print(
                time_values
            )

            # ----------------------------------------------------------
            # DOWNLOADED DATE
            # ----------------------------------------------------------

            downloaded_date = None

            latest_time = (
                time_values.max()
            )

            try:

                if np.issubdtype(
                    time_values.dtype,
                    np.datetime64
                ):

                    downloaded_date = (
                        np.datetime_as_string(
                            latest_time,
                            unit="D"
                        )
                    )

                else:

                    numeric_time = float(
                        latest_time
                    )

                    if numeric_time > 1e11:

                        downloaded_date = (
                            milliseconds_to_datetime(
                                numeric_time
                            ).strftime(
                                "%Y-%m-%d"
                            )
                        )

                    elif numeric_time > 1e9:

                        downloaded_date = (
                            datetime.fromtimestamp(
                                numeric_time,
                                tz=timezone.utc
                            ).strftime(
                                "%Y-%m-%d"
                            )
                        )

            except Exception as error:

                print(
                    "\nERROR interpreting "
                    "downloaded time:"
                )

                print(
                    error
                )

                return False

            print(
                "\nDownloaded date:"
            )

            print(
                downloaded_date
            )

            print(
                "\nExpected date:"
            )

            print(
                expected_date
            )

            # ----------------------------------------------------------
            # DATE MATCH
            # ----------------------------------------------------------

            if (
                downloaded_date is None
                or
                downloaded_date != expected_date
            ):

                print(
                    "\nERROR: Downloaded observation "
                    "date does not match requested "
                    "REAL date."
                )

                return False

            # ----------------------------------------------------------
            # FUTURE PROTECTION
            # ----------------------------------------------------------

            today_date = (
                get_today_utc_date()
            )

            downloaded_datetime = (
                datetime.strptime(
                    downloaded_date,
                    "%Y-%m-%d"
                ).date()
            )

            if downloaded_datetime > today_date:

                print(
                    "\nERROR: Downloaded data "
                    "is from a future date."
                )

                return False

            # ----------------------------------------------------------
            # DEPTH
            # ----------------------------------------------------------

            if "depth" not in ds.coords:

                print(
                    "\nERROR: Depth coordinate missing."
                )

                return False

            depth_values = np.asarray(
                ds["depth"].values,
                dtype=float
            )

            finite_depth = depth_values[
                np.isfinite(depth_values)
            ]

            if finite_depth.size == 0:

                print(
                    "\nERROR: No finite depth values."
                )

                return False

            actual_depth = float(
                finite_depth[0]
            )

            print(
                "\nDownloaded depth:"
            )

            print(
                actual_depth
            )

            if not np.isclose(
                actual_depth,
                SURFACE_DEPTH,
                rtol=0.0,
                atol=1e-5
            ):

                print(
                    "\nERROR: Downloaded depth "
                    "does not match requested "
                    "surface depth."
                )

                return False

            print(
                "Depth check: PASS"
            )

            # ----------------------------------------------------------
            # CURRENT VALUES
            # ----------------------------------------------------------

            for variable in VARIABLES:

                values = np.asarray(
                    ds[
                        variable
                    ].values,
                    dtype=float
                )

                finite_values = values[
                    np.isfinite(values)
                ]

                finite_count = int(
                    finite_values.size
                )

                print(
                    f"\n{variable} finite values:"
                    f" {finite_count:,}"
                )

                if finite_count == 0:

                    print(
                        f"\nERROR: No finite "
                        f"{variable} values."
                    )

                    return False

                print(
                    f"{variable} minimum:"
                    f" {finite_values.min()}"
                )

                print(
                    f"{variable} maximum:"
                    f" {finite_values.max()}"
                )

            # ----------------------------------------------------------
            # COORDINATE UNIQUENESS
            # ----------------------------------------------------------

            if (
                len(
                    np.unique(
                        finite_lat
                    )
                )
                !=
                len(finite_lat)
            ):

                print(
                    "\nERROR: Duplicate latitude "
                    "coordinates detected."
                )

                return False

            if (
                len(
                    np.unique(
                        finite_lon
                    )
                )
                !=
                len(finite_lon)
            ):

                print(
                    "\nERROR: Duplicate longitude "
                    "coordinates detected."
                )

                return False

            print(
                "\nCoordinate uniqueness:"
            )

            print(
                "YES"
            )

            # ----------------------------------------------------------
            # SCIENTIFIC SAFETY AUDIT
            # ----------------------------------------------------------

            print("\n" + "=" * 70)
            print("SCIENTIFIC SAFETY AUDIT")
            print("=" * 70)

            print(
                "Real Copernicus current values : YES"
            )

            print(
                "Synthetic current values       : NO"
            )

            print(
                "Current imputation             : NO"
            )

            print(
                "Current interpolation          : NO"
            )

            print(
                "Temporal interpolation         : NO"
            )

            print(
                "Spatial averaging              : NO"
            )

            print(
                "Resampling                     : NO"
            )

            print(
                "Coordinate modification        : NO"
            )

            print(
                "Fabricated dates               : NO"
            )

            print(
                "Fabricated observations        : NO"
            )

            print(
                "Label modification             : NO"
            )

            print(
                "\nVALIDATION RESULT: PASS"
            )

            return True

    except Exception as error:

        print(
            "\nERROR validating current NetCDF:"
        )

        print(
            error
        )

        return False


# ======================================================================
# MAIN
# ======================================================================

def main():

    # ------------------------------------------------------------------
    # DETERMINE REQUIRED DATE
    # ------------------------------------------------------------------

    (
        download_date,
        latest_available
    ) = choose_download_date()

    # ------------------------------------------------------------------
    # METADATA FAILURE
    # ------------------------------------------------------------------

    if download_date == "METADATA_ERROR":

        print("\n" + "=" * 70)
        print("OCEAN CURRENT UPDATE FAILED SAFELY")
        print("=" * 70)

        print(
            "\nLatest non-future Copernicus date "
            "could not be determined."
        )

        print(
            "\nNo fabricated date used."
        )

        print(
            "No download performed."
        )

        print(
            "Local data was NOT declared current."
        )

        print(
            "\nSARGAWATCH_RESULT=FAILED"
        )

        sys.exit(1)

    # ------------------------------------------------------------------
    # ALREADY CURRENT
    # ------------------------------------------------------------------

    if download_date is None:

        print("\n" + "=" * 70)
        print("OCEAN CURRENT DATA ALREADY CURRENT")
        print("=" * 70)

        print(
            "\nLatest verified non-future "
            "Copernicus date:"
        )

        print(
            latest_available
        )

        print(
            "\nNo download performed."
        )

        print(
            "\nSARGAWATCH_RESULT=ALREADY_CURRENT"
        )

        return

    # ------------------------------------------------------------------
    # FINAL FUTURE-DATE PROTECTION
    # ------------------------------------------------------------------

    today_date = (
        get_today_utc_date()
    )

    try:

        requested_date = (
            datetime.strptime(
                download_date,
                "%Y-%m-%d"
            ).date()
        )

    except ValueError:

        print(
            "\nERROR: Invalid requested date."
        )

        print(
            "\nSARGAWATCH_RESULT=FAILED"
        )

        sys.exit(1)

    if requested_date > today_date:

        print(
            "\nERROR: Requested date is "
            "in the future."
        )

        print(
            "\nNo future observation will "
            "be downloaded."
        )

        print(
            "\nSARGAWATCH_RESULT=FAILED"
        )

        sys.exit(1)

    # ------------------------------------------------------------------
    # CLEAN ONLY OUR TEMPORARY FILE
    # ------------------------------------------------------------------

    if os.path.exists(
        TEMPORARY_FILE
    ):

        try:

            os.remove(
                TEMPORARY_FILE
            )

            print(
                "\nPrevious temporary current "
                "download removed."
            )

        except Exception as error:

            print(
                "\nWARNING: Could not remove "
                "previous temporary file:"
            )

            print(
                error
            )

            print(
                "\nDownload aborted safely."
            )

            print(
                "\nSARGAWATCH_RESULT=FAILED"
            )

            sys.exit(1)

    # ------------------------------------------------------------------
    # SNAPSHOT OUTPUT DIRECTORY
    # ------------------------------------------------------------------

    try:

        before_files = {
            name
            for name in os.listdir(
                OUTPUT_FOLDER
            )
        }

    except Exception as error:

        print(
            "\nERROR: Cannot inspect current "
            "currents output directory."
        )

        print(
            error
        )

        print(
            "\nSARGAWATCH_RESULT=FAILED"
        )

        sys.exit(1)

    # ------------------------------------------------------------------
    # DOWNLOAD
    # ------------------------------------------------------------------

    print("\n" + "=" * 70)
    print("DOWNLOADING OCEAN CURRENT DATA")
    print("=" * 70)

    print(
        "\nSource:"
    )

    print(
        "Copernicus Marine"
    )

    print(
        "\nDataset:"
    )

    print(
        DATASET_ID
    )

    print(
        "\nREAL observation date:"
    )

    print(
        download_date
    )

    print(
        "\nVariables:"
    )

    print(
        "uo = Eastward sea-water velocity"
    )

    print(
        "vo = Northward sea-water velocity"
    )

    print(
        "\nRegion:"
    )

    print(
        f"Longitude: "
        f"{MIN_LONGITUDE} to "
        f"{MAX_LONGITUDE}"
    )

    print(
        f"Latitude : "
        f"{MIN_LATITUDE} to "
        f"{MAX_LATITUDE}"
    )

    print(
        "\nSurface depth:"
    )

    print(
        f"{SURFACE_DEPTH} m"
    )

    print(
        "\nCopernicus output directory:"
    )

    print(
        os.path.abspath(
            OUTPUT_FOLDER
        )
    )

    print(
        "\nCopernicus output filename:"
    )

    print(
        TEMPORARY_FILENAME
    )

    # ------------------------------------------------------------------
    # COPERNICUS SUBSET
    # ------------------------------------------------------------------

    try:

        download_result = (
            copernicusmarine.subset(

                dataset_id=DATASET_ID,

                variables=VARIABLES,

                minimum_longitude=(
                    MIN_LONGITUDE
                ),

                maximum_longitude=(
                    MAX_LONGITUDE
                ),

                minimum_latitude=(
                    MIN_LATITUDE
                ),

                maximum_latitude=(
                    MAX_LATITUDE
                ),

                minimum_depth=(
                    SURFACE_DEPTH
                ),

                maximum_depth=(
                    SURFACE_DEPTH
                ),

                start_datetime=(
                    f"{download_date}T00:00:00"
                ),

                end_datetime=(
                    f"{download_date}T00:00:00"
                ),

                output_directory=(
                    OUTPUT_FOLDER
                ),

                output_filename=(
                    TEMPORARY_FILENAME
                ),

                file_format="netcdf",

                overwrite=True,

                disable_progress_bar=False
            )
        )

    except Exception as error:

        print("\n" + "=" * 70)
        print("CURRENT DOWNLOAD FAILED")
        print("=" * 70)

        print(
            "\nError:"
        )

        print(
            error
        )

        print(
            "\nPython executable:"
        )

        print(
            sys.executable
        )

        print(
            "\nCopernicus output directory:"
        )

        print(
            os.path.abspath(
                OUTPUT_FOLDER
            )
        )

        print(
            "\nCurrent directory contents:"
        )

        try:

            for name in sorted(
                os.listdir(
                    OUTPUT_FOLDER
                )
            ):

                print(
                    f"  {name}"
                )

        except Exception as listing_error:

            print(
                f"  Could not list directory: "
                f"{listing_error}"
            )

        print(
            "\nSARGAWATCH_RESULT=FAILED"
        )

        sys.exit(1)

    # ------------------------------------------------------------------
    # PRINT RETURN OBJECT
    # ------------------------------------------------------------------

    print("\n" + "=" * 70)
    print("COPERNICUS DOWNLOAD RESPONSE")
    print("=" * 70)

    print(
        "\nReturned object:"
    )

    print(
        download_result
    )

    returned_file_path = getattr(
        download_result,
        "file_path",
        None
    )

    print(
        "\nReturned file_path:"
    )

    print(
        returned_file_path
    )

    # ------------------------------------------------------------------
    # LOCATE ACTUAL DOWNLOAD
    # ------------------------------------------------------------------

    actual_downloaded_file = (
        find_actual_downloaded_file(
            download_result,
            before_files
        )
    )

    if actual_downloaded_file is None:

        print("\n" + "=" * 70)
        print("CURRENT DATA DOWNLOAD FAILED")
        print("=" * 70)

        print(
            "\nCopernicus reported the download "
            "operation, but no actual NetCDF "
            "file could be located."
        )

        print(
            "\nThe production file was NOT modified."
        )

        print(
            "\nSARGAWATCH_RESULT=FAILED"
        )

        sys.exit(1)

    # ------------------------------------------------------------------
    # FINAL EXISTENCE CHECK
    # ------------------------------------------------------------------

    if not os.path.exists(
        actual_downloaded_file
    ):

        print(
            "\nERROR: Actual downloaded path "
            "does not exist."
        )

        print(
            actual_downloaded_file
        )

        print(
            "\nSARGAWATCH_RESULT=FAILED"
        )

        sys.exit(1)

    print(
        "\nActual downloaded file:"
    )

    print(
        actual_downloaded_file
    )

    print(
        "\nActual downloaded size:"
    )

    print(
        f"{os.path.getsize(actual_downloaded_file):,} bytes"
    )

    # ------------------------------------------------------------------
    # VALIDATE
    # ------------------------------------------------------------------

    validation_success = (
        validate_download(
            actual_downloaded_file,
            download_date
        )
    )

    if not validation_success:

        print("\n" + "=" * 70)
        print("CURRENT DATA VALIDATION FAILED")
        print("=" * 70)

        print(
            "\nDownloaded file will NOT "
            "replace existing data."
        )

        # --------------------------------------------------------------
        # IMPORTANT:
        # Keep the failed file if validation fails.
        #
        # This prevents another diagnostic cycle from
        # deleting the evidence we need.
        # --------------------------------------------------------------

        print(
            "\nDownloaded file retained for diagnostics:"
        )

        print(
            actual_downloaded_file
        )

        print(
            "\nNo production data was modified."
        )

        print(
            "\nSARGAWATCH_RESULT=FAILED"
        )

        sys.exit(1)

    # ------------------------------------------------------------------
    # PROMOTE VALIDATED FILE
    # ------------------------------------------------------------------

    print("\n" + "=" * 70)
    print("PROMOTING VALIDATED CURRENT DATA")
    print("=" * 70)

    try:

        # Remove previous production file ONLY
        # after validation has passed.

        if os.path.exists(
            OUTPUT_FILE
        ):

            os.remove(
                OUTPUT_FILE
            )

        os.replace(
            actual_downloaded_file,
            OUTPUT_FILE
        )

    except Exception as error:

        print(
            "\nERROR promoting validated "
            "current dataset:"
        )

        print(
            error
        )

        print(
            "\nThe downloaded data was validated, "
            "but promotion failed."
        )

        print(
            "\nSARGAWATCH_RESULT=FAILED"
        )

        sys.exit(1)

    # ------------------------------------------------------------------
    # FINAL FILE CHECK
    # ------------------------------------------------------------------

    if not os.path.exists(
        OUTPUT_FILE
    ):

        print(
            "\nERROR: Final production "
            "current dataset does not exist."
        )

        print(
            "\nSARGAWATCH_RESULT=FAILED"
        )

        sys.exit(1)

    final_size = os.path.getsize(
        OUTPUT_FILE
    )

    # ------------------------------------------------------------------
    # FINAL PRODUCTION VALIDATION
    #
    # Re-open the promoted file using h5netcdf.
    # This verifies that the exact production path
    # contains the validated file.
    # ------------------------------------------------------------------

    print(
        "\nChecking final production file..."
    )

    try:

        with xr.open_dataset(
            OUTPUT_FILE,
            engine="h5netcdf"
        ) as final_ds:

            print(
                "Final production file readable: YES"
            )

            print(
                f"Final dimensions: "
                f"{dict(final_ds.sizes)}"
            )

            if "time" not in final_ds.coords:

                print(
                    "\nERROR: Final production file "
                    "has no time coordinate."
                )

                sys.exit(1)

    except Exception as error:

        print(
            "\nERROR reading final production file:"
        )

        print(
            error
        )

        print(
            "\nSARGAWATCH_RESULT=FAILED"
        )

        sys.exit(1)

    # ------------------------------------------------------------------
    # SUCCESS
    # ------------------------------------------------------------------

    print("\n" + "=" * 70)
    print("OCEAN CURRENT DOWNLOAD SUCCESSFUL")
    print("=" * 70)

    print(
        "\nSource:"
    )

    print(
        "Copernicus Marine"
    )

    print(
        "\nDataset:"
    )

    print(
        DATASET_ID
    )

    print(
        "\nREAL observation date:"
    )

    print(
        download_date
    )

    print(
        "\nOutput:"
    )

    print(
        OUTPUT_FILE
    )

    print(
        f"\nFile size:"
        f" {final_size:,} bytes"
    )

    print(
        "\nScientific safety:"
    )

    print(
        "Real values                 : YES"
    )

    print(
        "Synthetic values            : NO"
    )

    print(
        "Imputation                  : NO"
    )

    print(
        "Interpolation              : NO"
    )

    print(
        "Temporal interpolation     : NO"
    )

    print(
        "Spatial averaging           : NO"
    )

    print(
        "Resampling                  : NO"
    )

    print(
        "Fabricated observations     : NO"
    )

    print(
        "Fabricated dates            : NO"
    )

    print(
        "Coordinate modification     : NO"
    )

    print(
        "Label modification          : NO"
    )

    print(
        "\nSARGAWATCH_RESULT=DOWNLOADED"
    )

    print(
        f"SARGAWATCH_CURRENT_DATE="
        f"{download_date}"
    )

    print("\n" + "=" * 70)
    print("CURRENT DOWNLOAD COMPLETE")
    print("=" * 70)


# ======================================================================
# RUN
# ======================================================================

if __name__ == "__main__":

    main()