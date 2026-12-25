from pathlib import Path

p = Path(r".\python\process_turbidity.py")

text = p.read_text(encoding="utf-8")

# ---------------------------------------------------------------
# Add NASA timestamp helpers after the existing imports.
# ---------------------------------------------------------------

anchor = "import h5netcdf"

if anchor not in text:
    raise RuntimeError(
        "Could not find import anchor in process_turbidity.py"
    )

helper = r'''

# ================================================================
# STEP 42 NASA SOURCE TIMESTAMP PROVENANCE
# ================================================================

def _decode_nasa_attribute(value):
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")

    if isinstance(value, np.bytes_):
        return bytes(value).decode("utf-8", errors="replace")

    if isinstance(value, np.ndarray) and value.size == 1:
        value = value.reshape(-1)[0]

        if isinstance(value, bytes):
            return value.decode("utf-8", errors="replace")

    return value


def _parse_nasa_timestamp(value):
    value = _decode_nasa_attribute(value)

    if value is None:
        return None

    value = str(value).strip()

    if not value:
        return None

    if value.endswith("Z"):
        value = value[:-1] + "+00:00"

    try:
        dt = datetime.fromisoformat(value)

        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)

        return dt.astimezone(timezone.utc)

    except ValueError:
        pass

    for fmt in [
        "%Y-%m-%dT%H:%M:%S.%f",
        "%Y-%m-%dT%H:%M:%S",
        "%Y-%m-%d %H:%M:%S.%f",
        "%Y-%m-%d %H:%M:%S",
    ]:
        try:
            dt = datetime.strptime(value, fmt)
            return dt.replace(tzinfo=timezone.utc)
        except ValueError:
            continue

    return None


def _get_nasa_source_timestamp(source_file):
    """
    Read the actual timestamp from the NASA MODIS source file.

    Priority:
        1. time_coverage_end
        2. time_coverage_start
        3. time_end
        4. time_start

    Filename timestamp is NOT used.
    """

    source_path = (
        DATASET_DIR /
        "turbidity" /
        source_file
    )

    if not source_path.exists():

        raise FileNotFoundError(
            f"NASA source file not found: {source_path}"
        )

    with h5py.File(
        source_path,
        "r"
    ) as h5:

        for attribute_name in [
            "time_coverage_end",
            "time_coverage_start",
            "time_end",
            "time_start",
        ]:

            if attribute_name not in h5.attrs:
                continue

            dt = _parse_nasa_timestamp(
                h5.attrs[attribute_name]
            )

            if dt is not None:
                return dt

    raise ValueError(
        "NASA observation timestamp metadata not found: "
        f"{source_file}"
    )


def _repair_csv_nasa_timestamps(df):
    """
    Replace only observation_date and observation_time.

    latitude, longitude, Kd_490 and source_file are untouched.

    No interpolation.
    No resampling.
    No imputation.
    No synthetic values.
    """

    if "source_file" not in df.columns:
        raise ValueError(
            "source_file column is required for NASA timestamp provenance."
        )

    source_names = (
        df["source_file"]
        .dropna()
        .astype(str)
        .unique()
    )

    timestamp_map = {}

    print()
    print("=" * 70)
    print("NASA SOURCE TIMESTAMP PROVENANCE")
    print("=" * 70)

    print(
        "Unique source files:",
        len(source_names)
    )

    for index, source_name in enumerate(
        source_names,
        start=1
    ):

        dt = _get_nasa_source_timestamp(
            source_name
        )

        timestamp_map[source_name] = dt

        print(
            f"[{index}/{len(source_names)}] "
            f"{source_name}"
        )

        print(
            "    NASA timestamp:",
            dt.isoformat()
        )

    # ------------------------------------------------------------
    # Vectorized mapping.
    # ------------------------------------------------------------

    mapped_times = (
        df["source_file"]
        .map(timestamp_map)
    )

    if mapped_times.isna().any():

        missing_count = int(
            mapped_times.isna().sum()
        )

        raise ValueError(
            "NASA timestamp could not be mapped for "
            f"{missing_count:,} rows."
        )

    # ------------------------------------------------------------
    # Only timestamp columns are replaced.
    # ------------------------------------------------------------

    df["observation_time"] = mapped_times.map(
        lambda dt:
        dt.strftime(
            "%Y-%m-%dT%H:%M:%S.%fZ"
        )
    )

    df["observation_date"] = mapped_times.map(
        lambda dt:
        dt.strftime("%Y-%m-%d")
    )

    print()
    print(
        "NASA source timestamps applied:",
        len(timestamp_map)
    )

    print(
        "Pixel coordinates unchanged."
    )

    print(
        "Kd_490 values unchanged."
    )

    print(
        "No interpolation."
    )

    print(
        "No imputation."
    )

    print(
        "No resampling."
    )

    print(
        "No spatial averaging."
    )

    return df
'''

if "def _repair_csv_nasa_timestamps" not in text:

    text = text.replace(
        anchor,
        anchor + helper,
        1
    )

# ---------------------------------------------------------------
# Find the pandas CSV read that loads the turbidity CSV.
# ---------------------------------------------------------------

needle_candidates = [
    'pd.read_csv(CSV_FILE)',
    'pd.read_csv(INPUT_CSV)',
    'pd.read_csv(INPUT_FILE)',
]

found = None

for needle in needle_candidates:

    if needle in text:
        found = needle
        break

if found is None:

    raise RuntimeError(
        "Could not find the existing turbidity CSV read in "
        "process_turbidity.py. No changes were made."
    )

# ---------------------------------------------------------------
# Insert timestamp repair immediately after CSV loading.
# ---------------------------------------------------------------

replacement = (
    found
    + "\n\n"
    + "df = _repair_csv_nasa_timestamps(df)"
)

if "_repair_csv_nasa_timestamps(df)" not in text:

    text = text.replace(
        found,
        replacement,
        1
    )

# ---------------------------------------------------------------
# Preserve provenance metadata in NetCDF.
# ---------------------------------------------------------------

old = (
    'nc.attrs["observation_time_source"] = ('
)

if old in text:

    start = text.index(old)

    # Replace only the existing assignment block up to its closing
    # line containing the source string.
    lines = text[start:].splitlines()

    replacement_lines = [
        'nc.attrs["observation_time_source"] = (',
        '    "NASA source file metadata: "',
        '    "time_coverage_end, fallback time_coverage_start"',
        ')',
    ]

    consumed = 0

    for i, line in enumerate(lines):

        consumed = i + 1

        if line.strip() == ")":
            break

    old_block = "\n".join(lines[:consumed])

    text = text.replace(
        old_block,
        "\n".join(replacement_lines),
        1
    )

p.write_text(
    text,
    encoding="utf-8"
)

print(
    "SARGAWATCH_RESULT="
    "PROCESS_TURBIDITY_NASA_TIMESTAMP_PATCHED"
)
