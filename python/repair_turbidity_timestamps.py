import os
import shutil
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import h5py
import pandas as pd


BASE = Path(__file__).resolve().parent

CSV = BASE / "processed_data" / "sargawatch_grid_turbidity.csv"
BACKUP = BASE / "processed_data" / "sargawatch_grid_turbidity_TIMESTAMP_BACKUP.csv"
TURBIDITY_DIR = BASE / "datasets" / "turbidity"

TEMP = CSV.with_name(
    "sargawatch_grid_turbidity_TIMESTAMP_REPAIRED.tmp.csv"
)


def parse_datetime(value):

    if isinstance(value, bytes):
        value = value.decode(
            "utf-8",
            errors="replace"
        )

    value = str(value).strip()

    if value.endswith("Z"):
        value = value[:-1] + "+00:00"

    try:

        dt = datetime.fromisoformat(value)

        if dt.tzinfo is None:
            dt = dt.replace(
                tzinfo=timezone.utc
            )

        return dt.astimezone(
            timezone.utc
        )

    except ValueError:

        for fmt in [
            "%Y-%m-%dT%H:%M:%S.%f",
            "%Y-%m-%dT%H:%M:%S",
            "%Y-%m-%d %H:%M:%S.%f",
            "%Y-%m-%d %H:%M:%S",
        ]:

            try:

                dt = datetime.strptime(
                    value,
                    fmt
                )

                return dt.replace(
                    tzinfo=timezone.utc
                )

            except ValueError:
                pass

    raise ValueError(
        f"Could not parse NASA timestamp: {value}"
    )


def get_nasa_timestamp(source_file):

    path = TURBIDITY_DIR / source_file

    if not path.exists():

        raise FileNotFoundError(
            f"NASA source file missing: {path}"
        )

    with h5py.File(path, "r") as h5:

        for name in [
            "time_coverage_end",
            "time_coverage_start",
            "time_end",
            "time_start",
        ]:

            if name not in h5.attrs:
                continue

            return parse_datetime(
                h5.attrs[name]
            )

    raise ValueError(
        f"No NASA observation timestamp found: {source_file}"
    )


print("=" * 70)
print("SARGAWATCH TURBIDITY TIMESTAMP REPAIR")
print("=" * 70)

if not CSV.exists():
    raise FileNotFoundError(CSV)

if not BACKUP.exists():
    raise RuntimeError(
        "Backup file does not exist. "
        "Create the backup first."
    )

if TEMP.exists():
    TEMP.unlink()

print()
print("Original CSV:", CSV)
print("Backup CSV:  ", BACKUP)

# ---------------------------------------------------------------
# Build NASA timestamp map from source files actually referenced
# by the CSV.
# ---------------------------------------------------------------

print()
print("=" * 70)
print("READING SOURCE FILE TIMESTAMPS")
print("=" * 70)

source_names = set()

for chunk in pd.read_csv(
    CSV,
    usecols=["source_file"],
    chunksize=500_000
):

    source_names.update(
        chunk["source_file"]
        .dropna()
        .astype(str)
        .unique()
    )

source_names = sorted(source_names)

print(
    "Unique source files:",
    len(source_names)
)

timestamp_map = {}

for i, source_file in enumerate(
    source_names,
    start=1
):

    dt = get_nasa_timestamp(
        source_file
    )

    timestamp_map[source_file] = dt

    print(
        f"[{i}/{len(source_names)}] "
        f"{source_file}"
    )

    print(
        "    NASA:",
        dt.isoformat()
    )

# ---------------------------------------------------------------
# Rewrite CSV to temporary file.
# ONLY observation_date and observation_time change.
# ---------------------------------------------------------------

print()
print("=" * 70)
print("REPAIRING TIMESTAMP COLUMNS")
print("=" * 70)

first_chunk = True
rows = 0

for chunk in pd.read_csv(
    CSV,
    chunksize=500_000
):

    mapped = chunk["source_file"].map(
        timestamp_map
    )

    if mapped.isna().any():

        raise RuntimeError(
            "Some rows could not be mapped to NASA timestamps."
        )

    chunk["observation_time"] = mapped.map(
        lambda dt:
        dt.strftime(
            "%Y-%m-%dT%H:%M:%S.%fZ"
        )
    )

    chunk["observation_date"] = mapped.map(
        lambda dt:
        dt.strftime("%Y-%m-%d")
    )

    chunk.to_csv(
        TEMP,
        mode="w" if first_chunk else "a",
        header=first_chunk,
        index=False
    )

    first_chunk = False
    rows += len(chunk)

    print(
        f"Rows repaired: {rows:,}"
    )

# ---------------------------------------------------------------
# Safety check.
# ---------------------------------------------------------------

if rows == 0:
    raise RuntimeError(
        "No rows were written."
    )

if not TEMP.exists():
    raise RuntimeError(
        "Temporary repaired CSV was not created."
    )

print()
print(
    "Temporary repaired CSV created:"
)
print(TEMP)

print()
print(
    "Rows repaired:",
    f"{rows:,}"
)

# ---------------------------------------------------------------
# Atomic replacement.
# Original remains safely backed up.
# ---------------------------------------------------------------

os.replace(
    TEMP,
    CSV
)

print()
print("=" * 70)
print("TIMESTAMP REPAIR COMPLETE")
print("=" * 70)

print()
print(
    "Original data backup:",
    BACKUP
)

print(
    "Repaired CSV:",
    CSV
)

print()
print(
    "Only observation_date and observation_time "
    "were corrected from NASA source metadata."
)

print(
    "latitude unchanged."
)

print(
    "longitude unchanged."
)

print(
    "Kd_490 unchanged."
)

print(
    "source_file unchanged."
)

print()
print(
    "SARGAWATCH_RESULT="
    "TURBIDITY_TIMESTAMP_REPAIR_COMPLETE"
)
