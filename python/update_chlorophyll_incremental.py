from pathlib import Path
from datetime import datetime, timezone
import argparse
import csv
import json
import math
import os
import subprocess
import sys

BASE = Path(__file__).resolve().parent
OUT = BASE / "processed_data"
DATA = BASE / "datasets" / "chlorophyll"

MASTER = OUT / "chlorophyll_clean.csv"
MANIFEST = OUT / "chlorophyll_processing_manifest.json"
INVENTORY = OUT / "chlorophyll_granule_inventory.csv"

STAGE = OUT / "chlorophyll_incremental_stage.csv"
STAGE_INVENTORY = OUT / "chlorophyll_incremental_inventory.csv"
STAGE_MANIFEST = OUT / "chlorophyll_incremental_manifest.json"
CANDIDATE = OUT / "chlorophyll_merged_candidate.csv"

PENDING_INVENTORY = OUT / "chlorophyll_incremental_inventory.pending.csv"
PENDING_MANIFEST = OUT / "chlorophyll_incremental_manifest.pending.json"
MARKER = OUT / "chlorophyll_incremental_promotion_in_progress.json"

PROCESSOR = BASE / "process_chlorophyll.py"
MERGER = BASE / "merge_chlorophyll_incremental.py"
HEADER = ["latitude", "longitude", "chlorophyll", "chlorophyll_normalized"]


def fail(message):
    raise RuntimeError(message)


def snapshot(path):
    stat = path.stat()
    return stat.st_size, stat.st_mtime_ns


def finite(value, label):
    try:
        result = float(value)
    except (TypeError, ValueError):
        fail(f"Invalid number in {label}: {value!r}")
    if not math.isfinite(result):
        fail(f"Non-finite number in {label}.")
    return result


def read_csv(path):
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames:
            fail(f"CSV has no header: {path}")
        return reader.fieldnames, list(reader)


def main():
    parser = argparse.ArgumentParser(
        description="Safely stage and optionally promote new chlorophyll granules."
    )
    parser.add_argument(
        "--promote",
        action="store_true",
        help="Process, validate, and promote new granules. Without this flag, only discover files.",
    )
    args = parser.parse_args()

    for path in (MASTER, MANIFEST, INVENTORY, PROCESSOR, MERGER):
        if not path.is_file():
            fail(f"Required file is missing: {path}")
    if not DATA.is_dir():
        fail(f"Dataset directory is missing: {DATA}")
    if MARKER.exists():
        fail(
            f"Interrupted promotion marker exists: {MARKER}. "
            "Stop for manual recovery; do not rerun promotion."
        )

    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    selected = manifest.get("files_selected", [])
    if not isinstance(selected, list):
        fail("Official manifest files_selected is not a list.")

    inventory_fields, official_rows = read_csv(INVENTORY)
    if "source_filename" not in inventory_fields or "status" not in inventory_fields:
        fail("Official inventory is missing required columns.")

    tracked = {Path(str(name)).name for name in selected}
    for row in official_rows:
        name = (row.get("source_filename") or "").strip()
        if name:
            tracked.add(Path(name).name)

    candidates = sorted(
        path for path in DATA.glob("AQUA_MODIS.*.L2.OC.NRT.nc")
        if path.is_file() and path.name not in tracked
    )

    print(f"Tracked granules: {len(tracked):,}")
    print(f"New granules discovered: {len(candidates):,}")
    print(f"Existing master rows: {manifest.get('final_rows')}")

    if not candidates:
        print("No new chlorophyll granules. Nothing to process.")
        print("SARGAWATCH_RESULT=CHLOROPHYLL_NO_NEW_DATA")
        return

    for path in candidates:
        print(f"  NEW: {path.name}")

    if not args.promote:
        print("\nDRY RUN ONLY. No files or official metadata were changed.")
        print("After reviewing the discovered filenames, use --promote to process them.")
        print("SARGAWATCH_RESULT=CHLOROPHYLL_DRY_RUN_COMPLETE")
        return

    for path in (
        STAGE, STAGE_INVENTORY, STAGE_MANIFEST, CANDIDATE,
        PENDING_INVENTORY, PENDING_MANIFEST,
    ):
        if path.exists():
            fail(f"Existing artifact requires inspection: {path}")

    original_snapshots = {
        path: snapshot(path) for path in (MASTER, MANIFEST, INVENTORY)
    }
    original_rows = int(manifest.get("final_rows", -1))
    if original_rows < 1:
        fail("Official manifest final_rows is invalid.")

    command = [
        sys.executable, str(PROCESSOR), "--files",
        *[str(path.resolve()) for path in candidates],
        "--no-map",
        "--output-csv", str(STAGE),
        "--output-inventory", str(STAGE_INVENTORY),
        "--output-manifest", str(STAGE_MANIFEST),
    ]

    print("\nProcessing new granules into staging files only...")
    result = subprocess.run(command, cwd=str(BASE), check=False)

    if result.returncode != 0:
        fail(
            f"Processor exited with code {result.returncode}. "
            "Official master and metadata were not promoted. Inspect staging artifacts."
        )
    for path in (STAGE, STAGE_INVENTORY, STAGE_MANIFEST):
        if not path.is_file():
            fail(f"Processor output is missing: {path}")

    stage_fields, stage_rows = read_csv(STAGE_INVENTORY)
    if not {"source_filename", "status"}.issubset(stage_fields):
        fail("Staging inventory is missing required columns.")

    stage_names = []
    for row in stage_rows:
        name = Path((row.get("source_filename") or "").strip()).name
        status = (row.get("status") or "").strip().upper()
        if not name or status not in {"SUCCESS", "EMPTY"}:
            fail(f"Invalid staging inventory row: {row}")
        stage_names.append(name)

    expected_names = {path.name for path in candidates}
    if len(stage_names) != len(set(stage_names)):
        fail("Staging inventory contains duplicate source filenames.")
    if set(stage_names) != expected_names:
        fail("Staging inventory does not match the newly selected granules.")
    if expected_names & tracked:
        fail("A staged granule is already present in the official tracking data.")
    if not any((r.get("status") or "").upper() == "SUCCESS" for r in stage_rows):
        fail("No successful granules were staged; nothing will be promoted.")

    stage_manifest = json.loads(STAGE_MANIFEST.read_text(encoding="utf-8"))
    stage_rows_before = int(stage_manifest.get("rows_before_final_cleaning", 0))
    stage_duplicates = int(stage_manifest.get("exact_duplicate_rows_removed", 0))
    if stage_rows_before < 0 or stage_duplicates < 0:
        fail("Staging manifest contains invalid row statistics.")

    print("\nMerging into a separate candidate; the official master remains untouched...")
    merge_result = subprocess.run(
        [sys.executable, str(MERGER)],
        cwd=str(BASE),
        check=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if merge_result.stdout:
        print(merge_result.stdout, end="")
    if merge_result.stderr:
        print(merge_result.stderr, file=sys.stderr, end="")
    if merge_result.returncode != 0 or not CANDIDATE.is_file():
        fail("Candidate merge failed. Official files were not promoted.")

    expected_total = None
    for line in merge_result.stdout.splitlines():
        if line.strip().startswith("Candidate total rows:"):
            expected_total = int(line.split(":", 1)[1].strip().replace(",", ""))
            break
    if expected_total is None:
        fail("Merger did not report Candidate total rows; refusing promotion.")

    normalization = manifest.get("normalization", {})
    old_global_min = finite(normalization.get("global_min"), "official global_min")
    old_global_max = finite(normalization.get("global_max"), "official global_max")
    if old_global_max <= old_global_min:
        fail("Official normalization range is invalid.")

    stage_normalization = stage_manifest.get("normalization", {})
    stage_global_min = finite(
        stage_normalization.get("global_min"), "staged global_min"
    )
    stage_global_max = finite(
        stage_normalization.get("global_max"), "staged global_max"
    )
    if stage_global_max <= stage_global_min:
        fail("Staged normalization range is invalid.")

    # The merger normalizes all historical and staged rows against this combined range.
    global_min = min(old_global_min, stage_global_min)
    global_max = max(old_global_max, stage_global_max)
    if global_max <= global_min:
        fail("Combined normalization range is invalid.")

    count = 0
    sums = {"latitude": 0.0, "longitude": 0.0, "chlorophyll": 0.0}
    mins = {"latitude": math.inf, "longitude": math.inf, "chlorophyll": math.inf}
    maxs = {"latitude": -math.inf, "longitude": -math.inf, "chlorophyll": -math.inf}

    with CANDIDATE.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != HEADER:
            fail(f"Unexpected candidate header: {reader.fieldnames}")
        for row_number, row in enumerate(reader, start=2):
            values = {
                "latitude": finite(row["latitude"], f"candidate row {row_number} latitude"),
                "longitude": finite(row["longitude"], f"candidate row {row_number} longitude"),
                "chlorophyll": finite(row["chlorophyll"], f"candidate row {row_number} chlorophyll"),
                "chlorophyll_normalized": finite(
                    row["chlorophyll_normalized"],
                    f"candidate row {row_number} normalized chlorophyll",
                ),
            }
            chl = values["chlorophyll"]
            norm = values["chlorophyll_normalized"]
            expected_norm = (chl - global_min) / (global_max - global_min)
            if chl <= 0 or chl >= 100:
                fail(f"Invalid chlorophyll value at candidate row {row_number}.")
            if not global_min <= chl <= global_max:
                fail(f"Chlorophyll outside official normalization range at row {row_number}.")
            if norm < -1e-9 or norm > 1 + 1e-9:
                fail(f"Normalized chlorophyll outside [0,1] at row {row_number}.")
            if abs(norm - expected_norm) > 1e-6:
                fail(f"Normalization mismatch at candidate row {row_number}.")

            count += 1
            for key in sums:
                value = values[key]
                sums[key] += value
                mins[key] = min(mins[key], value)
                maxs[key] = max(maxs[key], value)

    if count == 0:
        fail("Candidate contains no observations.")
    if not math.isclose(mins["chlorophyll"], global_min, rel_tol=1e-9, abs_tol=1e-12):
        fail("Candidate minimum does not match the combined normalization range.")
    if not math.isclose(maxs["chlorophyll"], global_max, rel_tol=1e-9, abs_tol=1e-9):
        fail("Candidate maximum does not match the combined normalization range.")

    if expected_total is None or count != expected_total:
        fail(
            f"Candidate row count mismatch: scanned={count:,}, "
            f"merger_reported={expected_total!r}. Refusing promotion."
        )
    if count < original_rows:
        fail("Candidate has fewer rows than the official master.")

    appended = count - original_rows
    print(f"\nOriginal master rows: {original_rows:,}")
    print(f"New rows appended: {appended:,}")
    print(f"Candidate total rows: {count:,}")

    combined_rows = official_rows + stage_rows
    combined_names = [
        (r.get("source_filename") or "").strip() for r in combined_rows
    ]
    if len(combined_names) != len(set(combined_names)):
        fail("Combined inventory contains duplicate source filenames.")

    new_manifest = dict(manifest)
    files_selected = list(selected)
    for name in stage_names:
        if name not in {Path(str(x)).name for x in files_selected}:
            files_selected.append(name)

    new_manifest["files_selected"] = files_selected
    new_manifest["source_granules_selected"] = len(files_selected)
    new_manifest["successful_granules"] = sum(
        (r.get("status") or "").upper() == "SUCCESS" for r in combined_rows
    )
    new_manifest["failed_or_empty_granules"] = sum(
        (r.get("status") or "").upper() in {"EMPTY", "FAILED"} for r in combined_rows
    )
    new_manifest["rows_before_final_cleaning"] = (
        int(manifest.get("rows_before_final_cleaning", original_rows)) + stage_rows_before
    )
    new_manifest["exact_duplicate_rows_removed"] = (
        int(manifest.get("exact_duplicate_rows_removed", 0)) + stage_duplicates
    )
    new_manifest["final_rows"] = count
    new_manifest["processing_mode"] = "INCREMENTAL_UPDATE"
    new_manifest["generated_at_utc"] = datetime.now(timezone.utc).isoformat()
    updated_normalization = dict(normalization)
    updated_normalization.update({
        "method": "global_min_max",
        "formula": "(chlorophyll - global_min) / (global_max - global_min)",
        "global_min": global_min,
        "global_max": global_max,
        "normalized_min": 0.0,
        "normalized_max": 1.0,
        "all_observations_use_same_global_range": True,
    })
    new_manifest["normalization"] = updated_normalization
    new_manifest["statistics"] = {
        "latitude_min": mins["latitude"],
        "latitude_max": maxs["latitude"],
        "longitude_min": mins["longitude"],
        "longitude_max": maxs["longitude"],
        "chlorophyll_min": mins["chlorophyll"],
        "chlorophyll_max": maxs["chlorophyll"],
        "chlorophyll_mean": sums["chlorophyll"] / count if count else None,
    }

    with PENDING_INVENTORY.open("x", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=inventory_fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(combined_rows)

    with PENDING_MANIFEST.open("x", encoding="utf-8", newline="\n") as handle:
        json.dump(new_manifest, handle, indent=2, ensure_ascii=False)
        handle.write("\n")

    for path, old_snapshot in original_snapshots.items():
        if snapshot(path) != old_snapshot:
            fail(f"Official file changed during processing; refusing promotion: {path}")

    marker_data = {
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "master": str(MASTER),
        "inventory": str(INVENTORY),
        "manifest": str(MANIFEST),
        "candidate_rows": count,
        "appended_rows": appended,
        "phase": "promotion_started",
    }
    with MARKER.open("x", encoding="utf-8") as handle:
        json.dump(marker_data, handle, indent=2)

    try:
        if appended > 0:
            os.replace(CANDIDATE, MASTER)
        else:
            CANDIDATE.unlink()

        marker_data["phase"] = "master_processed"
        MARKER.write_text(json.dumps(marker_data, indent=2), encoding="utf-8")
        os.replace(PENDING_INVENTORY, INVENTORY)
        marker_data["phase"] = "inventory_promoted"
        MARKER.write_text(json.dumps(marker_data, indent=2), encoding="utf-8")
        os.replace(PENDING_MANIFEST, MANIFEST)
        MARKER.unlink()
    except Exception:
        print(
            "\nPROMOTION INTERRUPTED. Marker retained. Do not rerun; "
            "manual recovery is required.",
            file=sys.stderr,
        )
        raise

    print("\nIncremental chlorophyll promotion completed.")
    print(f"Official master rows: {count:,}")
    print(f"Granules tracked: {len(files_selected):,}")
    print("No backup files were created.")
    print("SARGAWATCH_RESULT=CHLOROPHYLL_PROMOTION_SUCCESS")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"INCREMENTAL_UPDATE_FAIL: {exc}", file=sys.stderr)
        sys.exit(1)