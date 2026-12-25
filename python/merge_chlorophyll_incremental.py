import csv
import json
import math
import shutil
from pathlib import Path

BASE = Path(__file__).resolve().parent
OUT = BASE / "processed_data"
MASTER = OUT / "chlorophyll_clean.csv"
STAGE = OUT / "chlorophyll_incremental_stage.csv"
MANIFEST_PATH = OUT / "chlorophyll_processing_manifest.json"
CANDIDATE = OUT / "chlorophyll_merged_candidate.csv"
EXPECTED_HEADER = "latitude,longitude,chlorophyll,chlorophyll_normalized"


def fail(message):
    raise RuntimeError(message)


def read_number(value, label):
    try:
        result = float(value)
    except (TypeError, ValueError):
        fail(f"Invalid numeric value for {label}: {value!r}")
    if not math.isfinite(result):
        fail(f"Non-finite value for {label}.")
    return result


def main():
    for path in (MASTER, STAGE, MANIFEST_PATH):
        if not path.is_file():
            fail(f"Required file is missing: {path}")

    if CANDIDATE.exists():
        fail(f"Candidate already exists; inspect it before proceeding: {CANDIDATE}")

    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    expected_master_rows = int(manifest.get("final_rows", -1))
    normalization = manifest.get("normalization", {})
    old_min = read_number(normalization.get("global_min"), "global_min")
    old_max = read_number(normalization.get("global_max"), "global_max")

    if expected_master_rows < 1 or old_max <= old_min:
        fail("Manifest row count or normalization range is invalid.")

    master_size = MASTER.stat().st_size
    if shutil.disk_usage(OUT).free < master_size + 250_000_000:
        fail("Insufficient free disk space for a separate merged candidate.")

    # Read unique stage observations, preserving their raw values.
    stage_rows = []
    stage_keys = set()
    stage_min = float("inf")
    stage_max = float("-inf")

    with STAGE.open("r", encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        required = {"latitude", "longitude", "chlorophyll"}
        if not required.issubset(set(reader.fieldnames or [])):
            fail(f"Unexpected staging CSV columns: {reader.fieldnames}")

        for row_number, row in enumerate(reader, start=2):
            lat = read_number(row["latitude"], f"stage row {row_number} latitude")
            lon = read_number(row["longitude"], f"stage row {row_number} longitude")
            chl = read_number(row["chlorophyll"], f"stage row {row_number} chlorophyll")

            if chl <= 0 or chl >= 100:
                fail(f"Invalid chlorophyll value at staging row {row_number}.")

            stage_min = min(stage_min, chl)
            stage_max = max(stage_max, chl)

            key = (lat, lon, chl)
            if key not in stage_keys:
                stage_keys.add(key)
                stage_rows.append(key)

    if not stage_rows:
        fail("Stage contains no observations.")

    # The combined raw range is shared by all observations.
    global_min = min(old_min, stage_min)
    global_max = max(old_max, stage_max)
    span = global_max - global_min
    if span <= 0:
        fail("Combined normalization range is invalid.")

    print(f"Combined global minimum: {global_min:.17g}")
    print(f"Combined global maximum: {global_max:.17g}")

    pending = set(stage_keys)
    master_rows = 0
    master_min = float("inf")
    master_max = float("-inf")
    candidate_created = False
    appended = 0

    try:
        with MASTER.open("rb") as source:
            header = source.readline().decode("utf-8-sig").rstrip("\r\n")
            if header != EXPECTED_HEADER:
                fail(f"Unexpected master CSV header: {header!r}")

            with CANDIDATE.open("x", encoding="utf-8", newline="") as target:
                candidate_created = True
                target.write(EXPECTED_HEADER + "\n")

                for raw_line in source:
                    line = raw_line.decode("utf-8").rstrip("\r\n")
                    if not line:
                        continue

                    fields = line.split(",")
                    if len(fields) != 4:
                        fail(f"Malformed master row near data row {master_rows + 1}.")

                    lat, lon, chl, old_normalized = (
                        read_number(value, f"master row {master_rows + 1}")
                        for value in fields
                    )

                    if not old_min <= chl <= old_max:
                        fail(
                            f"Master chlorophyll outside old range at row "
                            f"{master_rows + 1}."
                        )

                    expected_old = (chl - old_min) / (old_max - old_min)
                    if abs(old_normalized - expected_old) > 1e-6:
                        fail(
                            f"Existing normalization mismatch at master row "
                            f"{master_rows + 1}."
                        )

                    master_min = min(master_min, chl)
                    master_max = max(master_max, chl)
                    pending.discard((lat, lon, chl))

                    new_normalized = (chl - global_min) / span
                    if not 0.0 <= new_normalized <= 1.0:
                        fail("Recalculated master normalization is outside [0,1].")

                    target.write(
                        f"{lat:.17g},{lon:.17g},{chl:.17g},"
                        f"{new_normalized:.17g}\n"
                    )
                    master_rows += 1

                    if master_rows % 1_000_000 == 0:
                        print(f"Recalculated {master_rows:,} master rows...", flush=True)

                if master_rows != expected_master_rows:
                    fail(
                        f"Master/manifest row mismatch: CSV has {master_rows:,}; "
                        f"manifest says {expected_master_rows:,}."
                    )

                if master_rows == 0:
                    fail("Master CSV contains no observations.")

                if not math.isclose(master_min, old_min, rel_tol=1e-9, abs_tol=1e-12):
                    fail(f"Master minimum differs from manifest: {master_min}")
                if not math.isclose(master_max, old_max, rel_tol=1e-9, abs_tol=1e-9):
                    fail(f"Master maximum differs from manifest: {master_max}")

                for lat, lon, chl in stage_rows:
                    if (lat, lon, chl) not in pending:
                        continue

                    new_normalized = (chl - global_min) / span
                    if not 0.0 <= new_normalized <= 1.0:
                        fail("Calculated stage normalization is outside [0,1].")

                    target.write(
                        f"{lat:.17g},{lon:.17g},{chl:.17g},"
                        f"{new_normalized:.17g}\n"
                    )
                    appended += 1

        expected_total = master_rows + appended
        if CANDIDATE.stat().st_size <= 0:
            fail("Candidate CSV is empty.")

        print("\nMERGED CANDIDATE READY")
        print(f"Original master rows: {master_rows:,}")
        print(f"Unique staging rows: {len(stage_rows):,}")
        print(f"New rows appended: {appended:,}")
        print(f"Duplicates skipped: {len(stage_rows) - appended:,}")
        print(f"Candidate total rows: {expected_total:,}")
        print(f"Candidate size: {CANDIDATE.stat().st_size:,} bytes")
        print(f"Candidate: {CANDIDATE}")
        print("Live master and official manifest remain unchanged.")
        print("SARGAWATCH_RESULT=CHLOROPHYLL_MERGE_CANDIDATE_READY")

    except BaseException:
        if candidate_created and CANDIDATE.exists():
            CANDIDATE.unlink()
        raise


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"CHLOROPHYLL_MERGE_FAIL: {exc}")
        raise