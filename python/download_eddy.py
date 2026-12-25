"""
======================================================================
SARGAWATCH EDDY SOURCE DATA DOWNLOADER
======================================================================

PURPOSE
-------
Download REAL CMEMS Sea Surface Height (SSH / zos) data.

IMPORTANT
---------
zos is NOT itself an eddy label.

zos = Sea Surface Height.

Later, eddy characteristics will be derived mathematically from
this real SSH source field.

SCIENTIFIC SAFETY
-----------------
NO hard-coded observation date
NO fabricated dates
NO fabricated values
NO interpolation
NO imputation
NO temporal interpolation
NO spatial averaging
NO resampling
NO coordinate modification
NO synthetic eddy labels
NO guessed depth

DATE HANDLING
-------------
The actual CMEMS time coordinate is discovered dynamically.

The catalogue time coordinate may be represented as:

    ISO datetime
    milliseconds since ...
    microseconds since ...
    seconds since ...
    minutes since ...
    hours since ...
    days since ...

The script decodes the actual CMEMS coordinate.

The downloaded file's OWN time coordinate is then treated as the
authoritative observation time.

DOWNLOAD SAFETY
---------------
The data is first downloaded to a temporary file.

The temporary file is independently validated with h5py.

Only after validation passes is the temporary file promoted to the
final file.

If anything fails, the existing final file is NOT modified.

IMPORTANT ZOS DIMENSION RULE
----------------------------
zos is Sea Surface Height.

It is NOT automatically a depth-dependent variable.

Therefore this script does NOT assume:

    time x depth x latitude x longitude

Instead, it validates zos against the dimensions actually present
in the downloaded CMEMS source file.

Possible valid source layout:

    time x latitude x longitude

or, if CMEMS supplies a depth dimension:

    time x depth x latitude x longitude

No dimension is fabricated.
======================================================================
"""

import os
import re
from datetime import datetime, timezone, timedelta

import numpy as np
import h5py
import copernicusmarine
from copernicusmarine import subset


# ======================================================================
# CONFIGURATION
# ======================================================================

DATASET_ID = (
    "cmems_mod_glo_phy_my_0.083deg_P1D-m"
)

VARIABLE = "zos"


# ======================================================================
# OUTPUT
# ======================================================================

OUTPUT_FOLDER = os.path.join(
    "datasets",
    "eddy"
)

os.makedirs(
    OUTPUT_FOLDER,
    exist_ok=True
)

OUTPUT_FILE = os.path.join(
    OUTPUT_FOLDER,
    "indian_ocean_eddy_sla.nc"
)

TEMP_FILE = os.path.join(
    OUTPUT_FOLDER,
    "indian_ocean_eddy_sla_download_temp.nc"
)


# ======================================================================
# INDIAN OCEAN REGION
# ======================================================================

MIN_LONGITUDE = 40.0
MAX_LONGITUDE = 120.0

MIN_LATITUDE = -30.0
MAX_LATITUDE = 30.0


# ======================================================================
# GENERAL HELPERS
# ======================================================================

def scalar_value(value):
    """
    Convert numpy/HDF5 scalar values into normal Python values.
    """

    if isinstance(value, np.ndarray):

        if value.size == 1:
            value = value.reshape(-1)[0]

    if isinstance(value, bytes):

        value = value.decode(
            "utf-8",
            errors="replace"
        )

    return value


# ======================================================================
# REFERENCE DATE CLEANER
# ======================================================================

def clean_time_origin(origin_text):
    """
    Clean a CF/CMEMS time origin.

    Example input:

        1970-01-01 00:00:00Z (no leap seconds)

    Becomes:

        1970-01-01 00:00:00Z

    IMPORTANT
    ---------
    '(no leap seconds)' is metadata, not part of the ISO datetime.
    """

    if origin_text is None:

        raise ValueError(
            "Time origin is missing."
        )

    origin_text = str(
        origin_text
    ).strip()

    # --------------------------------------------------------------
    # Remove CMEMS metadata suffix
    # --------------------------------------------------------------

    origin_text = re.sub(
        r"\s*\(no\s+leap\s+seconds\)\s*$",
        "",
        origin_text,
        flags=re.IGNORECASE
    ).strip()

    # --------------------------------------------------------------
    # Remove possible surrounding whitespace
    # --------------------------------------------------------------

    origin_text = origin_text.strip()

    return origin_text


# ======================================================================
# DATETIME PARSER
# ======================================================================

def parse_datetime_value(value):
    """
    Parse ISO datetime/date values returned by catalogue metadata.
    """

    if isinstance(
        value,
        datetime
    ):

        if value.tzinfo is None:

            value = value.replace(
                tzinfo=timezone.utc
            )

        else:

            value = value.astimezone(
                timezone.utc
            )

        return value


    if isinstance(
        value,
        bytes
    ):

        value = value.decode(
            "utf-8",
            errors="replace"
        )


    if not isinstance(
        value,
        str
    ):

        return None


    text = value.strip()


    # --------------------------------------------------------------
    # Remove CMEMS metadata suffix if present
    # --------------------------------------------------------------

    text = clean_time_origin(
        text
    )


    # --------------------------------------------------------------
    # ISO datetime
    # --------------------------------------------------------------

    try:

        iso_text = text

        if iso_text.endswith(
            "Z"
        ):

            iso_text = (
                iso_text[:-1]
                + "+00:00"
            )

        result = datetime.fromisoformat(
            iso_text
        )

        if result.tzinfo is None:

            result = result.replace(
                tzinfo=timezone.utc
            )

        else:

            result = result.astimezone(
                timezone.utc
            )

        return result

    except Exception:

        pass


    # --------------------------------------------------------------
    # Date only
    # --------------------------------------------------------------

    try:

        result = datetime.strptime(
            text,
            "%Y-%m-%d"
        )

        return result.replace(
            tzinfo=timezone.utc
        )

    except Exception:

        pass


    return None


# ======================================================================
# NUMERIC CF TIME DECODER
# ======================================================================

def decode_numeric_time(
    value,
    units
):
    """
    Decode numeric CF/CMEMS time coordinates.

    Supported:

        milliseconds since ...
        microseconds since ...
        seconds since ...
        minutes since ...
        hours since ...
        days since ...

    The date comes entirely from the supplied units string.

    No date is invented.
    """

    value = float(
        value
    )

    units = scalar_value(
        units
    )

    if not isinstance(
        units,
        str
    ):

        raise ValueError(
            f"Time units are not a string: {units}"
        )


    text = units.strip()


    # --------------------------------------------------------------
    # Generic CF pattern
    # --------------------------------------------------------------

    match = re.match(
        r"^\s*"
        r"(milliseconds|millisecond|"
        r"microseconds|microsecond|"
        r"seconds|second|"
        r"minutes|minute|"
        r"hours|hour|"
        r"days|day)"
        r"\s+since\s+(.+?)\s*$",
        text,
        flags=re.IGNORECASE
    )


    if not match:

        raise ValueError(
            f"Unsupported numeric time units: {units}"
        )


    unit_name = (
        match.group(1)
        .lower()
    )

    origin_text = (
        match.group(2)
        .strip()
    )


    # --------------------------------------------------------------
    # CRITICAL FIX:
    # Remove "(no leap seconds)"
    # --------------------------------------------------------------

    origin_text = clean_time_origin(
        origin_text
    )


    # --------------------------------------------------------------
    # Convert Z to UTC ISO offset
    # --------------------------------------------------------------

    if origin_text.endswith(
        "Z"
    ):

        origin_text = (
            origin_text[:-1]
            + "+00:00"
        )


    # --------------------------------------------------------------
    # Parse origin
    # --------------------------------------------------------------

    try:

        origin = datetime.fromisoformat(
            origin_text
        )

    except Exception as error:

        raise ValueError(
            "Could not parse CMEMS time origin: "
            f"{origin_text}"
        ) from error


    # --------------------------------------------------------------
    # Ensure UTC
    # --------------------------------------------------------------

    if origin.tzinfo is None:

        origin = origin.replace(
            tzinfo=timezone.utc
        )

    else:

        origin = origin.astimezone(
            timezone.utc
        )


    # --------------------------------------------------------------
    # Convert value
    # --------------------------------------------------------------

    if unit_name in (
        "milliseconds",
        "millisecond"
    ):

        return origin + timedelta(
            milliseconds=value
        )


    if unit_name in (
        "microseconds",
        "microsecond"
    ):

        return origin + timedelta(
            microseconds=value
        )


    if unit_name in (
        "seconds",
        "second"
    ):

        return origin + timedelta(
            seconds=value
        )


    if unit_name in (
        "minutes",
        "minute"
    ):

        return origin + timedelta(
            minutes=value
        )


    if unit_name in (
        "hours",
        "hour"
    ):

        return origin + timedelta(
            hours=value
        )


    if unit_name in (
        "days",
        "day"
    ):

        return origin + timedelta(
            days=value
        )


    raise ValueError(
        f"Unsupported time unit: {unit_name}"
    )


# ======================================================================
# UNIVERSAL CATALOGUE TIME DECODER
# ======================================================================

def decode_catalogue_time(
    value,
    units=None
):
    """
    Decode a Copernicus catalogue time coordinate.

    Handles:

        datetime
        ISO datetime
        date
        numeric CF time
    """

    # --------------------------------------------------------------
    # datetime
    # --------------------------------------------------------------

    if isinstance(
        value,
        datetime
    ):

        result = value

        if result.tzinfo is None:

            result = result.replace(
                tzinfo=timezone.utc
            )

        else:

            result = result.astimezone(
                timezone.utc
            )

        return result


    # --------------------------------------------------------------
    # String
    # --------------------------------------------------------------

    if isinstance(
        value,
        str
    ):

        result = parse_datetime_value(
            value
        )

        if result is not None:

            return result


    # --------------------------------------------------------------
    # Numeric
    # --------------------------------------------------------------

    if isinstance(
        value,
        (
            int,
            float,
            np.integer,
            np.floating
        )
    ):

        if units is None:

            raise ValueError(
                "Numeric time coordinate has no units."
            )

        return decode_numeric_time(
            value,
            units
        )


    raise ValueError(
        "Unsupported time value type: "
        f"{type(value)}"
    )


# ======================================================================
# DISCOVER ACTUAL CMEMS TIME RANGE
# ======================================================================

def discover_dataset_time():

    print(
        "\n"
        + "=" * 70
    )

    print(
        "1. DISCOVERING ACTUAL CMEMS DATASET TIME RANGE"
    )

    print(
        "=" * 70
    )


    print(
        "\nDataset:"
    )

    print(
        DATASET_ID
    )


    print(
        "\nRequesting Copernicus Marine metadata..."
    )


    try:

        catalogue = copernicusmarine.describe(
            dataset_id=DATASET_ID,
            show_all_versions=True
        )

    except Exception as error:

        print(
            "\nFAIL: Could not access Copernicus catalogue."
        )

        print(
            error
        )

        raise


    print(
        "\nPASS: Copernicus Marine catalogue accessed."
    )


    # ==================================================================
    # PRODUCTS
    # ==================================================================

    products = getattr(
        catalogue,
        "products",
        None
    )


    if not products:

        raise RuntimeError(
            "No products found in Copernicus catalogue."
        )


    print(
        f"\nProducts found: {len(products)}"
    )


    # ==================================================================
    # FIND DATASET
    # ==================================================================

    dataset_entry = None


    for product in products:

        datasets = getattr(
            product,
            "datasets",
            []
        )


        for dataset in datasets:

            current_id = getattr(
                dataset,
                "dataset_id",
                None
            )


            if current_id == DATASET_ID:

                dataset_entry = dataset

                break


        if dataset_entry is not None:

            break


    if dataset_entry is None:

        raise RuntimeError(
            "Requested dataset was not found."
        )


    print(
        "\nPASS: Requested dataset located:"
    )

    print(
        DATASET_ID
    )


    # ==================================================================
    # DATASET VERSIONS
    # ==================================================================

    versions = getattr(
        dataset_entry,
        "versions",
        []
    )


    if not versions:

        raise RuntimeError(
            "No dataset versions found."
        )


    print(
        f"\nDataset versions found: "
        f"{len(versions)}"
    )


    selected_version = versions[0]


    print(
        "\nCatalogue version:"
    )

    print(
        getattr(
            selected_version,
            "version",
            "not explicitly named"
        )
    )


    # ==================================================================
    # DEFAULT PART
    # ==================================================================

    try:

        part = selected_version.get_part(
            "default"
        )

    except Exception as error:

        raise RuntimeError(
            "Could not access default dataset part."
        ) from error


    print(
        "\nPASS: Default dataset part obtained."
    )


    # ==================================================================
    # COORDINATES
    # ==================================================================

    try:

        coordinates = part.get_coordinates()

    except Exception as error:

        raise RuntimeError(
            "Could not retrieve actual dataset coordinates."
        ) from error


    if "time" not in coordinates:

        raise RuntimeError(
            "Actual CMEMS dataset does not expose "
            "a time coordinate."
        )


    time_entries = coordinates[
        "time"
    ]


    if not time_entries:

        raise RuntimeError(
            "CMEMS time coordinate is empty."
        )


    time_coordinate = time_entries[
        0
    ]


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


    coordinate_unit = getattr(
        time_coordinate,
        "coordinate_unit",
        None
    )


    if minimum_value is None:

        raise RuntimeError(
            "CMEMS minimum time coordinate is missing."
        )


    if maximum_value is None:

        raise RuntimeError(
            "CMEMS maximum time coordinate is missing."
        )


    if coordinate_unit is None:

        raise RuntimeError(
            "CMEMS time coordinate unit is missing."
        )


    # ==================================================================
    # DISPLAY
    # ==================================================================

    print(
        "\n"
        + "=" * 70
    )

    print(
        "2. ACTUAL CMEMS TIME COORDINATE"
    )

    print(
        "=" * 70
    )


    print(
        "\nCoordinate unit:"
    )

    print(
        coordinate_unit
    )


    print(
        "\nDataset minimum:"
    )

    print(
        minimum_value
    )


    print(
        "\nDataset maximum:"
    )

    print(
        maximum_value
    )


    # ==================================================================
    # DECODE ACTUAL MAXIMUM
    # ==================================================================

    try:

        maximum_datetime = decode_catalogue_time(
            maximum_value,
            coordinate_unit
        )

    except Exception as error:

        print(
            "\nFAIL: Could not decode CMEMS time coordinate."
        )

        print(
            error
        )

        raise


    print(
        "\n"
        + "=" * 70
    )

    print(
        "3. DYNAMIC OBSERVATION DATE"
    )

    print(
        "=" * 70
    )


    print(
        "\nDecoded CMEMS maximum time:"
    )

    print(
        maximum_datetime.isoformat()
    )


    now_utc = datetime.now(
        timezone.utc
    )


    print(
        "\nCurrent UTC time:"
    )

    print(
        now_utc.isoformat()
    )


    if maximum_datetime > now_utc:

        raise RuntimeError(
            "CMEMS maximum time is in the future."
        )


    requested_date = maximum_datetime.strftime(
        "%Y-%m-%d"
    )


    print(
        "\nDynamically selected date:"
    )

    print(
        requested_date
    )


    print(
        "\nPASS: Date dynamically obtained from "
        "the actual CMEMS time coordinate."
    )


    return requested_date


# ======================================================================
# DOWNLOAD
# ======================================================================

def download_source(
    requested_date
):

    print(
        "\n"
        + "=" * 70
    )

    print(
        "4. PREPARING TEMPORARY DOWNLOAD"
    )

    print(
        "=" * 70
    )


    if os.path.exists(
        TEMP_FILE
    ):

        print(
            "Existing temporary file found."
        )

        print(
            "Removing stale temporary file."
        )

        os.remove(
            TEMP_FILE
        )

    else:

        print(
            "No previous temporary file."
        )


    print(
        "\n"
        + "=" * 70
    )

    print(
        "5. PREPARING REAL SSH REQUEST"
    )

    print(
        "=" * 70
    )


    print(
        f"""
Dataset:
{DATASET_ID}

Variable:
{VARIABLE}

Longitude:
{MIN_LONGITUDE} to {MAX_LONGITUDE}

Latitude:
{MIN_LATITUDE} to {MAX_LATITUDE}

Date:
{requested_date}

Depth:
NOT REQUESTED

The script does not fabricate or guess a depth.
"""


    )


    print(
        "\n"
        + "=" * 70
    )

    print(
        "6. DOWNLOADING REAL CMEMS SSH DATA"
    )

    print(
        "=" * 70
    )


    try:

        response = subset(

            dataset_id=DATASET_ID,

            variables=[
                VARIABLE
            ],

            minimum_longitude=MIN_LONGITUDE,
            maximum_longitude=MAX_LONGITUDE,

            minimum_latitude=MIN_LATITUDE,
            maximum_latitude=MAX_LATITUDE,

            start_datetime=(
                f"{requested_date}T00:00:00"
            ),

            end_datetime=(
                f"{requested_date}T00:00:00"
            ),

            coordinates_selection_method="inside",

            output_filename=TEMP_FILE,

            overwrite=True
        )


    except Exception as error:

        print(
            "\n"
            + "=" * 70
        )

        print(
            "EDDY SOURCE DOWNLOAD FAILED"
        )

        print(
            "=" * 70
        )

        print(
            error
        )

        print(
            "\nExisting final file was NOT modified."
        )

        return False


    print(
        "\nPASS: Copernicus Marine subset completed."
    )


    print(
        "\nCopernicus response:"
    )

    print(
        response
    )


    return True


# ======================================================================
# RAW FILE VALIDATION
# ======================================================================

def validate_raw_file(
    requested_date
):

    print(
        "\n"
        + "=" * 70
    )

    print(
        "7. CHECKING DOWNLOADED RAW FILE"
    )

    print(
        "=" * 70
    )


    if not os.path.exists(
        TEMP_FILE
    ):

        print(
            "FAIL: Temporary file does not exist."
        )

        return False


    file_size = os.path.getsize(
        TEMP_FILE
    )


    print(
        "\nTemporary file:"
    )

    print(
        TEMP_FILE
    )


    print(
        "\nFile size:"
    )

    print(
        f"{file_size:,} bytes"
    )


    if file_size <= 0:

        print(
            "FAIL: Empty downloaded file."
        )

        return False


    print(
        "PASS: Downloaded file is non-empty."
    )


    # ==================================================================
    # OPEN H5PY
    # ==================================================================

    print(
        "\n"
        + "=" * 70
    )

    print(
        "8. OPENING RAW FILE WITH H5PY"
    )

    print(
        "=" * 70
    )


    try:

        h5 = h5py.File(
            TEMP_FILE,
            "r"
        )

    except Exception as error:

        print(
            "FAIL: h5py could not open raw file."
        )

        print(
            error
        )

        return False


    print(
        "PASS: Raw file opened successfully."
    )


    with h5:

        # ==============================================================
        # REQUIRED COORDINATES
        # ==============================================================

        print(
            "\n"
            + "=" * 70
        )

        print(
            "9. CHECKING REQUIRED SOURCE DATASETS"
        )

        print(
            "=" * 70
        )


        required_coordinates = [
            "latitude",
            "longitude",
            "time"
        ]


        for name in required_coordinates:

            if name in h5:

                print(
                    f"PASS: {name}"
                )

            else:

                print(
                    f"FAIL: Missing required coordinate: {name}"
                )

                return False


        # ==============================================================
        # ZOS
        # ==============================================================

        if "zos" not in h5:

            print(
                "FAIL: zos variable missing."
            )

            return False


        print(
            "PASS: zos"
        )


        # ==============================================================
        # OPTIONAL DEPTH
        # ==============================================================

        has_depth = (
            "depth" in h5
        )


        if has_depth:

            print(
                "PASS: depth coordinate present in source file."
            )

        else:

            print(
                "INFO: No depth coordinate present."
            )

            print(
                "This is acceptable for a surface-height zos field."
            )


        # ==============================================================
        # READ COORDINATES
        # ==============================================================

        print(
            "\n"
            + "=" * 70
        )

        print(
            "10. VALIDATING ACTUAL SOURCE COORDINATES"
        )

        print(
            "=" * 70
        )


        latitude = np.asarray(
            h5[
                "latitude"
            ][...]
        )


        longitude = np.asarray(
            h5[
                "longitude"
            ][...]
        )


        time_values = np.asarray(
            h5[
                "time"
            ][...]
        )


        print(
            f"Latitude count: {latitude.size}"
        )

        print(
            f"Longitude count: {longitude.size}"
        )

        print(
            f"Time count: {time_values.size}"
        )


        if has_depth:

            depth = np.asarray(
                h5[
                    "depth"
                ][...]
            )

            print(
                f"Depth count: {depth.size}"
            )

        else:

            depth = None


        # ==============================================================
        # FINITE COORDINATES
        # ==============================================================

        if not np.all(
            np.isfinite(latitude)
        ):

            print(
                "FAIL: Latitude contains non-finite values."
            )

            return False


        if not np.all(
            np.isfinite(longitude)
        ):

            print(
                "FAIL: Longitude contains non-finite values."
            )

            return False


        if has_depth:

            if not np.all(
                np.isfinite(depth)
            ):

                print(
                    "FAIL: Depth contains non-finite values."
                )

                return False


        # ==============================================================
        # RANGE
        # ==============================================================

        print(
            "\nLatitude range:"
        )

        print(
            f"{latitude.min()} to {latitude.max()}"
        )


        print(
            "\nLongitude range:"
        )

        print(
            f"{longitude.min()} to {longitude.max()}"
        )


        if has_depth:

            print(
                "\nDepth range:"
            )

            print(
                f"{depth.min()} to {depth.max()} m"
            )


        print(
            "\nRaw time values:"
        )

        print(
            time_values
        )


        # ==============================================================
        # REGION VALIDATION
        # ==============================================================

        print(
            "\n"
            + "=" * 70
        )

        print(
            "11. CHECKING REQUESTED REGION"
        )

        print(
            "=" * 70
        )


        if latitude.min() < MIN_LATITUDE:

            print(
                "FAIL: Latitude below requested region."
            )

            return False


        if latitude.max() > MAX_LATITUDE:

            print(
                "FAIL: Latitude above requested region."
            )

            return False


        if longitude.min() < MIN_LONGITUDE:

            print(
                "FAIL: Longitude below requested region."
            )

            return False


        if longitude.max() > MAX_LONGITUDE:

            print(
                "FAIL: Longitude above requested region."
            )

            return False


        print(
            "PASS: Coordinates are inside requested region."
        )


        # ==============================================================
        # ACTUAL RAW TIME
        # ==============================================================

        print(
            "\n"
            + "=" * 70
        )

        print(
            "12. CHECKING ACTUAL DOWNLOADED OBSERVATION TIME"
        )

        print(
            "=" * 70
        )


        time_dataset = h5[
            "time"
        ]


        time_units = scalar_value(
            time_dataset.attrs.get(
                "units",
                ""
            )
        )


        calendar = scalar_value(
            time_dataset.attrs.get(
                "calendar",
                "gregorian"
            )
        )


        print(
            f"Time units: {time_units}"
        )


        print(
            f"Calendar: {calendar}"
        )


        decoded_times = []


        for raw_value in time_values.reshape(-1):

            decoded = decode_catalogue_time(
                raw_value,
                time_units
            )

            decoded_times.append(
                decoded
            )


        if len(
            decoded_times
        ) != 1:

            print(
                "FAIL: Expected exactly one "
                "daily observation."
            )

            print(
                f"Found: {len(decoded_times)}"
            )

            return False


        actual_time = decoded_times[
            0
        ]


        actual_date = actual_time.strftime(
            "%Y-%m-%d"
        )


        print(
            "\nActual downloaded observation:"
        )

        print(
            actual_time.isoformat()
        )


        print(
            "\nRequested dynamic date:"
        )

        print(
            requested_date
        )


        print(
            "\nActual source date:"
        )

        print(
            actual_date
        )


        if actual_date != requested_date:

            print(
                "\nFAIL: Actual downloaded date "
                "does not match requested date."
            )

            print(
                "Temporary file will NOT be promoted."
            )

            return False


        print(
            "\nPASS: Actual source date matches "
            "dynamically discovered CMEMS date."
        )


        if actual_time > datetime.now(
            timezone.utc
        ):

            print(
                "FAIL: Actual observation is in the future."
            )

            return False


        print(
            "PASS: Observation is not in the future."
        )


        # ==============================================================
        # DEPTH INFORMATION
        # ==============================================================

        print(
            "\n"
            + "=" * 70
        )

        print(
            "13. CHECKING SOURCE DEPTH INFORMATION"
        )

        print(
            "=" * 70
        )


        if has_depth:

            shallowest_index = int(
                np.argmin(
                    depth
                )
            )


            shallowest_depth = float(
                depth[
                    shallowest_index
                ]
            )


            print(
                "Number of source depth levels:"
            )

            print(
                depth.size
            )


            print(
                "\nShallowest source depth:"
            )

            print(
                f"{shallowest_depth} m"
            )


            if shallowest_depth < 0:

                print(
                    "FAIL: Negative depth detected."
                )

                return False


            print(
                "PASS: Actual source depth axis is valid."
            )

        else:

            print(
                "PASS: No depth axis was required or fabricated."
            )


        # ==============================================================
        # ZOS ARRAY SHAPE
        # ==============================================================

        print(
            "\n"
            + "=" * 70
        )

        print(
            "14. CHECKING ZOS ARRAY SHAPE"
        )

        print(
            "=" * 70
        )


        zos = h5[
            "zos"
        ]


        print(
            "\nzos shape:"
        )

        print(
            zos.shape
        )


        # --------------------------------------------------------------
        # Expected shape based ONLY on coordinates actually present
        # --------------------------------------------------------------

        if has_depth:

            expected_shape = (
                time_values.size,
                depth.size,
                latitude.size,
                longitude.size
            )

            valid_dimension_layouts = [
                expected_shape
            ]

        else:

            expected_shape = (
                time_values.size,
                latitude.size,
                longitude.size
            )

            valid_dimension_layouts = [
                expected_shape
            ]


        print(
            "\nExpected source-coordinate shape:"
        )

        print(
            expected_shape
        )


        if zos.shape not in valid_dimension_layouts:

            print(
                "\nFAIL: zos dimensions do not match "
                "the actual source coordinates."
            )

            print(
                "No dimension will be fabricated."
            )

            return False


        print(
            "\nPASS: zos dimensions match "
            "actual source coordinates."
        )


        # ==============================================================
        # ZOS VALUES
        # ==============================================================

        print(
            "\n"
            + "=" * 70
        )

        print(
            "15. VALIDATING REAL SSH SOURCE VALUES"
        )

        print(
            "=" * 70
        )


        fill_value = zos.attrs.get(
            "_FillValue",
            None
        )


        valid_min = zos.attrs.get(
            "valid_min",
            None
        )


        valid_max = zos.attrs.get(
            "valid_max",
            None
        )


        if fill_value is not None:

            fill_value = float(
                np.asarray(
                    fill_value
                ).reshape(-1)[0]
            )

            print(
                f"_FillValue: {fill_value}"
            )

        else:

            print(
                "_FillValue: not provided"
            )


        if valid_min is not None:

            valid_min = float(
                np.asarray(
                    valid_min
                ).reshape(-1)[0]
            )

            print(
                f"valid_min: {valid_min}"
            )

        else:

            print(
                "valid_min: not provided"
            )


        if valid_max is not None:

            valid_max = float(
                np.asarray(
                    valid_max
                ).reshape(-1)[0]
            )

            print(
                f"valid_max: {valid_max}"
            )

        else:

            print(
                "valid_max: not provided"
            )


        # ==============================================================
        # READ REAL SOURCE VALUES
        # ==============================================================

        data = np.asarray(
            zos[...]
        )


        finite_mask = np.isfinite(
            data
        )


        if fill_value is not None:

            fill_mask = (
                data == fill_value
            )

        else:

            fill_mask = np.zeros(
                data.shape,
                dtype=bool
            )


        valid_mask = (
            finite_mask
            & ~fill_mask
        )


        total_count = data.size


        valid_count = int(
            np.count_nonzero(
                valid_mask
            )
        )


        fill_count = int(
            np.count_nonzero(
                fill_mask
            )
        )


        nonfinite_count = int(
            np.count_nonzero(
                ~finite_mask
            )
        )


        print(
            "\nTotal source cells:"
        )

        print(
            f"{total_count:,}"
        )


        print(
            "Valid source cells:"
        )

        print(
            f"{valid_count:,}"
        )


        print(
            "Fill-value cells:"
        )

        print(
            f"{fill_count:,}"
        )


        print(
            "Non-finite cells:"
        )

        print(
            f"{nonfinite_count:,}"
        )


        if valid_count == 0:

            print(
                "FAIL: No valid SSH source values."
            )

            return False


        valid_data = data[
            valid_mask
        ]


        print(
            "\nMinimum valid SSH:"
        )

        print(
            valid_data.min()
        )


        print(
            "\nMaximum valid SSH:"
        )

        print(
            valid_data.max()
        )


        print(
            "\nMean valid SSH:"
        )

        print(
            valid_data.mean()
        )


        # ==============================================================
        # SOURCE VALID RANGE
        # ==============================================================

        if valid_min is not None:

            if np.any(
                valid_data < valid_min
            ):

                print(
                    "FAIL: SSH values below valid_min."
                )

                return False


        if valid_max is not None:

            if np.any(
                valid_data > valid_max
            ):

                print(
                    "FAIL: SSH values above valid_max."
                )

                return False


        print(
            "\nPASS: Real SSH values are inside "
            "the source valid range."
        )


        # ==============================================================
        # PROVENANCE
        # ==============================================================

        print(
            "\n"
            + "=" * 70
        )

        print(
            "16. CHECKING SOURCE PROVENANCE"
        )

        print(
            "=" * 70
        )


        provenance_keys = [
            "title",
            "institution",
            "producer",
            "credit",
            "references"
        ]


        provenance_found = 0


        for key in provenance_keys:

            if key in h5.attrs:

                provenance_found += 1

                print(
                    f"{key}: "
                    f"{scalar_value(h5.attrs[key])}"
                )


        if provenance_found == 0:

            print(
                "\nWARNING: No expected root provenance "
                "attributes were found."
            )

        else:

            print(
                "\nPASS: Source provenance metadata available."
            )


    # ==================================================================
    # VALIDATION COMPLETE
    # ==================================================================

    print(
        "\n"
        + "=" * 70
    )

    print(
        "RAW SSH SOURCE VALIDATION PASS"
    )

    print(
        "=" * 70
    )


    return True


# ======================================================================
# MAIN
# ======================================================================

def main():

    print(
        "=" * 70
    )

    print(
        "SARGAWATCH EDDY SOURCE DATA DOWNLOADER"
    )

    print(
        "=" * 70
    )


    print(
        f"""
Dataset:
{DATASET_ID}

Variable:
zos = Sea Surface Height

Region:
Longitude: 40E to 120E
Latitude : -30 to 30

Scientific safety:
NO hard-coded observation date
NO fabricated dates
NO fabricated values
NO interpolation
NO imputation
NO temporal interpolation
NO spatial averaging
NO resampling
NO coordinate modification
NO synthetic eddy labels
NO guessed depth
"""
    )


    # ==================================================================
    # 1. DISCOVER ACTUAL DATE
    # ==================================================================

    try:

        requested_date = (
            discover_dataset_time()
        )

    except Exception as error:

        print(
            "\n"
            + "=" * 70
        )

        print(
            "EDDY DATE DISCOVERY FAILED"
        )

        print(
            "=" * 70
        )

        print(
            error
        )

        print(
            "\nExisting final file was NOT modified."
        )

        return 1


    # ==================================================================
    # 2. DOWNLOAD
    # ==================================================================

    if not download_source(
        requested_date
    ):

        return 1


    # ==================================================================
    # 3. VALIDATE
    # ==================================================================

    validation_passed = (
        validate_raw_file(
            requested_date
        )
    )


    if not validation_passed:

        print(
            "\n"
            + "=" * 70
        )

        print(
            "EDDY SOURCE VALIDATION FAILED"
        )

        print(
            "=" * 70
        )

        print(
            "Temporary file will NOT replace "
            "existing final file."
        )

        return 1


    # ==================================================================
    # 4. PROMOTE VERIFIED SOURCE
    # ==================================================================

    print(
        "\n"
        + "=" * 70
    )

    print(
        "17. FINALIZING VERIFIED EDDY SOURCE"
    )

    print(
        "=" * 70
    )


    print(
        "The real SSH source file passed "
        "independent validation."
    )


    print(
        "\nPromoting:"
    )

    print(
        TEMP_FILE
    )


    print(
        "\nTo:"
    )

    print(
        OUTPUT_FILE
    )


    try:

        os.replace(
            TEMP_FILE,
            OUTPUT_FILE
        )

    except Exception as error:

        print(
            "\nFAIL: Could not promote "
            "temporary file."
        )

        print(
            error
        )

        return 1


    final_size = os.path.getsize(
        OUTPUT_FILE
    )


    # ==================================================================
    # FINAL SUMMARY
    # ==================================================================

    print(
        "\n"
        + "=" * 70
    )

    print(
        "EDDY SOURCE DOWNLOAD SUMMARY"
    )

    print(
        "=" * 70
    )


    print(
        f"""
Dataset:
{DATASET_ID}

Variable:
zos = Sea Surface Height

Dynamically discovered date:
{requested_date}

Region:
{MIN_LONGITUDE}E to {MAX_LONGITUDE}E
{MIN_LATITUDE} to {MAX_LATITUDE}

Final source:
{OUTPUT_FILE}

Final file size:
{final_size:,} bytes

IMPORTANT:
This is REAL CMEMS SSH data.

It is NOT an eddy label.

Eddy characteristics will be derived later
from this real SSH source field.
"""
    )


    print(
        "=" * 70
    )

    print(
        "EDDY SOURCE DOWNLOAD COMPLETE"
    )

    print(
        "=" * 70
    )


    print(
        "\nScientific safety:"
    )

    print(
        "NO fabricated dates"
    )

    print(
        "NO fabricated values"
    )

    print(
        "NO interpolation"
    )

    print(
        "NO imputation"
    )

    print(
        "NO temporal interpolation"
    )

    print(
        "NO spatial averaging"
    )

    print(
        "NO resampling"
    )

    print(
        "NO coordinate modification"
    )


    print(
        "\nSARGAWATCH_RESULT="
        "EDDY_SOURCE_DOWNLOAD_COMPLETE"
    )


    return 0


# ======================================================================
# ENTRY POINT
# ======================================================================

if __name__ == "__main__":

    raise SystemExit(
        main()
    )