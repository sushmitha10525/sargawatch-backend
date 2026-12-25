"""
======================================================================
SARGAWATCH STEP 51 DATE DIAGNOSTIC
======================================================================

PURPOSE
-------
Diagnose why verified positive Sargassum observations have no
acceptable biological observation dates.

THIS IS DIAGNOSTIC ONLY.

SCIENTIFIC SAFETY
-----------------
- No labels created
- No labels modified
- No dates created
- No dates inferred
- No interpolation
- No nearest-date matching
- No environmental timestamp used as biological date
- No filename date used
- No internet access
======================================================================
"""

from pathlib import Path
import pandas as pd


BASE = Path(__file__).resolve().parent
PROCESSED = BASE / "processed_data"
DATASETS = BASE / "datasets"


FILES = {
    "original_obis":
        DATASETS / "obis" / "sargassum_obis.csv",

    "step23_occurrences":
        PROCESSED / "step23_obis_sargassum" /
        "obis_sargassum_occurrences.csv",

    "step23_presence":
        PROCESSED / "step23_obis_sargassum" /
        "obis_sargassum_presence_records.csv",

    "verified_labels":
        PROCESSED / "step23_obis_sargassum" /
        "step23_verified_sargassum_labels.csv",
}


DATE_KEYWORDS = [
    "eventdate",
    "event_date",
    "observationdate",
    "observation_date",
    "occurrencedate",
    "occurrence_date",
    "date",
    "year",
    "month",
    "day",
]


def inspect_file(name, path):

    print("\n" + "=" * 70)
    print(name.upper())
    print("=" * 70)

    print("Path:")
    print(path)

    if not path.exists():
        print("STATUS: FILE NOT FOUND")
        return

    try:
        df = pd.read_csv(
            path,
            nrows=5,
            low_memory=False
        )
    except Exception as e:
        print("READ ERROR:")
        print(e)
        return

    print("\nColumns:")
    for col in df.columns:
        print("  ", col)

    print("\nPotential date columns:")

    found = []

    for col in df.columns:

        normalized = (
            str(col)
            .lower()
            .replace("-", "")
            .replace(" ", "")
        )

        if any(keyword in normalized for keyword in DATE_KEYWORDS):
            found.append(col)

    if found:
        for col in found:
            print("  FOUND:", col)
    else:
        print("  NONE")

    print("\nFirst 5 rows:")
    print(df.to_string(index=False))


def inspect_verified_full():

    path = FILES["verified_labels"]

    print("\n" + "=" * 70)
    print("VERIFIED POSITIVE RECORD DATE CONTENT")
    print("=" * 70)

    if not path.exists():
        print("Verified file missing.")
        return

    df = pd.read_csv(path, low_memory=False)

    print("Rows:", len(df))
    print("Columns:", list(df.columns))

    print("\nPossible label columns:")

    for col in df.columns:
        unique = df[col].dropna().astype(str).str.lower().unique()

        if any(
            value in {
                "1",
                "positive",
                "present",
                "presence",
                "true"
            }
            for value in unique
        ):
            print(
                f"  {col}: "
                f"{df[col].dropna().value_counts().to_dict()}"
            )

    print("\nPotential date columns:")

    date_columns = []

    for col in df.columns:

        normalized = (
            str(col)
            .lower()
            .replace("-", "")
            .replace(" ", "")
        )

        if any(keyword in normalized for keyword in DATE_KEYWORDS):
            date_columns.append(col)

    if not date_columns:
        print("  NONE")
    else:

        for col in date_columns:

            print(f"\nCOLUMN: {col}")

            values = df[col].dropna()

            print("  Non-null:", len(values))

            if len(values):
                print(
                    "  Sample:",
                    values.astype(str).head(10).tolist()
                )

    print("\nFULL VERIFIED DATA SAMPLE:")
    print(df.head(20).to_string(index=False))


def main():

    print("=" * 70)
    print("SARGAWATCH STEP 51 DATE DIAGNOSTIC")
    print("=" * 70)

    print("""
SCIENTIFIC DIAGNOSTIC MODE

No labels will be changed.
No dates will be created.
No dates will be inferred.
No environmental dates will be accepted.
No internet access.
""")

    for name, path in FILES.items():
        inspect_file(name, path)

    inspect_verified_full()

    print("\n" + "=" * 70)
    print("DIAGNOSTIC COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    main()
    