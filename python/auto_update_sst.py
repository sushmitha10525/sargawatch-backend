import os
import subprocess
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
PYTHON = Path(sys.executable)
DOWNLOADER = BASE_DIR / "download_sst_latest.py"
PROCESSOR = BASE_DIR / "process_sst.py"
STATUS_UPDATER = BASE_DIR / "update_sst_status.py"

def run_script(label, script, accepted_markers=None):
    print(f"\n{'=' * 60}", flush=True)
    print(label, flush=True)
    print(f"Script: {script}", flush=True)
    print("=" * 60, flush=True)

    if not script.is_file():
        print(f"ERROR: Required script not found: {script}", flush=True)
        return False, ""

    result = subprocess.run(
        [str(PYTHON), str(script)],
        cwd=str(BASE_DIR),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env={**os.environ, "PYTHONIOENCODING": "utf-8"},
    )

    output = (result.stdout or "") + (result.stderr or "")
    print(output, end="" if output.endswith("\n") else "\n", flush=True)
    print(f"Exit code: {result.returncode}", flush=True)

    if result.returncode != 0:
        print(f"ERROR: {label} failed.", flush=True)
        return False, output

    if accepted_markers:
        found = [marker for marker in accepted_markers if marker in output]
        if not found:
            print(f"ERROR: Expected result marker missing for {label}.", flush=True)
            return False, output
        print(f"Confirmed result: {found[0]}", flush=True)

    return True, output

def main():
    print("=" * 60)
    print("SARGAWATCH AUTOMATIC SST UPDATE")
    print(f"Python directory: {BASE_DIR}")
    print(f"Python executable: {PYTHON}")
    print("=" * 60)

    for required in (DOWNLOADER, PROCESSOR, STATUS_UPDATER):
        if not required.is_file():
            print(f"ERROR: Required file missing: {required}")
            print("SARGAWATCH_RESULT=FAILED")
            return 1

    ok, output = run_script(
        "STEP 1: DOWNLOAD ACTUAL NOAA SST OBSERVATIONS",
        DOWNLOADER,
        ("SARGAWATCH_RESULT=DOWNLOADED", "SARGAWATCH_RESULT=UP_TO_DATE"),
    )
    if not ok:
        print("SARGAWATCH_RESULT=FAILED")
        return 1

    if "SARGAWATCH_RESULT=DOWNLOADED" in output:
        print("\nNew NOAA observations downloaded; processing is required.")
        ok, _ = run_script(
            "STEP 2: PROCESS NOAA SST OBSERVATIONS",
            PROCESSOR,
            ("SARGAWATCH_RESULT=SST_PROCESSING_COMPLETE",),
        )
        if not ok:
            print(
                "ERROR: Processing did not complete successfully. "
                "The status updater will not run."
            )
            print("SARGAWATCH_RESULT=FAILED")
            return 1
    else:
        print(
            "\nNOAA source is already up to date; skipping SST processing "
            "to avoid unnecessary rewrites."
        )

    ok, _ = run_script(
        "STEP 3: UPDATE SST STATUS METADATA",
        STATUS_UPDATER,
        ("SARGAWATCH_RESULT=STATUS_UPDATED",),
    )
    if not ok:
        print("SARGAWATCH_RESULT=FAILED")
        return 1

    print("\nSARGAWATCH SST UPDATE COMPLETE")
    print("SARGAWATCH_RESULT=SST_UPDATE_COMPLETE")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
