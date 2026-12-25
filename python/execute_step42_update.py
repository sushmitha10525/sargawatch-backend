
from pathlib import Path
import json
import subprocess
import sys
from datetime import datetime, timezone


# ========================================================================
# SARGAWATCH STEP 42
# AUTOMATIC ENVIRONMENT UPDATE EXECUTOR
# ========================================================================

ROOT = Path(__file__).resolve().parent.parent
PYTHON_DIR = ROOT / "python"

# Step 42 plan/audit remain at project-root processed_data
PROCESSED_DIR = ROOT / "processed_data"

PLAN_FILE = PROCESSED_DIR / "environment_update_plan.json"
AUDIT_FILE = PROCESSED_DIR / "environment_update_audit.json"


# ========================================================================
# DATASET CONFIGURATION
# ========================================================================

DATASETS = {
    "chlorophyll": {
        "downloader": "download_chlorophyll_target.py",
        "processor": "process_chlorophyll.py",
        "validator": "validate_chlorophyll.py",
    },

    "sst": {
        "downloader": "download_sst_latest.py",
        "processor": "process_sst.py",
        "validator": "validate_sst_step42.py",
    },

    "currents": {
        "downloader": "download_currents.py",
        "processor": "process_currents.py",
        "validator": "validate_currents.py",
    },

    "ssh": {
        "downloader": "download_ssh.py",
        "processor": "process_ssh.py",
        "validator": "validate_ssh.py",
    },

    "salinity": {
        "downloader": "download_salinity.py",
        "processor": "process_salinity.py",
        "validator": "validate_salinity.py",
    },

    "wind": {
        "downloader": "download_wind_safe.py",
        "processor": "process_wind.py",
        "validator": "validate_wind.py",
    },

    "waves": {
        "downloader": "download_wave.py",
        "processor": "process_wave.py",
        "validator": "validate_wave.py",
    },

    "nutrients": {
        "downloader": "download_nutrients.py",
        "processor": "build_step23_process_nutrients.py",
        "validator": "validate_nutrients_h5.py",
    },

    "eddy": {
        "downloader": "download_eddy.py",
        "processor": "process_eddy.py",
        "validator": "validate_eddy.py",
    },

    "turbidity": {
        "downloader": "download_turbidity.py",
        "processor": "process_turbidity.py",
        "validator": "validate_turbidity.py",
    },
}


# ========================================================================
# UTC TIMESTAMP
# ========================================================================

def utc_now():
    return datetime.now(timezone.utc).isoformat()


# ========================================================================
# RUN ONE SCRIPT
# ========================================================================

def run_script(script_name, dataset, stage):

    script_path = PYTHON_DIR / script_name

    if not script_path.is_file():
        raise RuntimeError(
            f"{dataset}: {stage} script not found: {script_path}"
        )

    print()
    print("=" * 72)
    print(f"{dataset.upper()} - {stage.upper()}")
    print("=" * 72)

    print("Script:")
    print(script_path)

    # IMPORTANT:
    # Child scripts are executed from the python directory because
    # their relative paths such as datasets/... and processed_data/...
    # belong to the Python project directory.
    print("Working directory:")
    print(PYTHON_DIR)

    try:

        # ------------------------------------------------------------
        # CHILD PYTHON UTF-8 MODE
        # ------------------------------------------------------------
        #
        # Some existing scripts print Unicode symbols such as:
        #
        #   ✅
        #   ❌
        #   ⚠️
        #
        # Windows cp1252 can fail to encode these characters.
        #
        # -X utf8 forces Python UTF-8 mode.
        # encoding="utf-8" ensures the captured output is decoded as UTF-8.
        # errors="replace" prevents a console-output character from
        # destroying an otherwise successful subprocess.
        # ------------------------------------------------------------

        result = subprocess.run(
            [
                sys.executable,
                "-X",
                "utf8",
                str(script_path),
            ],
            cwd=str(PYTHON_DIR),
            text=True,
            encoding="utf-8",
            errors="replace",
            capture_output=True,
        )

    except Exception as error:

        raise RuntimeError(
            f"{dataset}: unable to start {stage} script: {error}"
        )

    # ------------------------------------------------------------
    # PRINT SCRIPT OUTPUT
    # ------------------------------------------------------------

    if result.stdout:

        print()
        print(result.stdout.rstrip())

    if result.stderr:

        print()
        print("STDERR:")
        print(result.stderr.rstrip())

    # ------------------------------------------------------------
    # RETURN CODE CHECK
    # ------------------------------------------------------------

    if result.returncode != 0:

        raise RuntimeError(
            f"{dataset}: {stage} failed with exit code "
            f"{result.returncode}"
        )

    return {
        "returncode": result.returncode,
        "stdout": result.stdout,
        "stderr": result.stderr,
    }


# ========================================================================
# LOAD STEP 42 PLAN
# ========================================================================

def load_plan():

    if not PLAN_FILE.is_file():

        raise RuntimeError(
            f"Step 42 plan not found: {PLAN_FILE}"
        )

    try:

        with open(
            PLAN_FILE,
            "r",
            encoding="utf-8"
        ) as handle:

            return json.load(handle)

    except Exception as error:

        raise RuntimeError(
            f"Unable to read Step 42 plan: {error}"
        )


# ========================================================================
# SAVE AUDIT
# ========================================================================

def save_audit(audit):

    PROCESSED_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    temporary_audit = AUDIT_FILE.with_suffix(
        AUDIT_FILE.suffix + ".tmp"
    )

    with open(
        temporary_audit,
        "w",
        encoding="utf-8"
    ) as handle:

        json.dump(
            audit,
            handle,
            indent=2,
            ensure_ascii=False
        )

    # Atomic audit-file promotion
    temporary_audit.replace(
        AUDIT_FILE
    )


# ========================================================================
# CREATE DATASET AUDIT RECORD
# ========================================================================

def create_dataset_record(
    dataset_name,
    config
):

    return {

        "dataset":
            dataset_name,

        "decision":
            "UPDATE_REQUIRED",

        "downloader":
            config["downloader"],

        "processor":
            config["processor"],

        "validator":
            config["validator"],

        "download":
            "NOT_RUN",

        "processing":
            "NOT_RUN",

        "validation":
            "NOT_RUN",

        "status":
            "NOT_RUN",

        "download_return_code":
            None,

        "processing_return_code":
            None,

        "validation_return_code":
            None,

        "started_utc":
            utc_now(),

        "finished_utc":
            None,
    }


# ========================================================================
# MAIN
# ========================================================================

def main():

    print()
    print("=" * 72)
    print("SARGAWATCH STEP 42")
    print("AUTOMATIC ENVIRONMENT UPDATE EXECUTOR")
    print("=" * 72)

    print()
    print("Project root:")
    print(ROOT)

    print()
    print("Python directory:")
    print(PYTHON_DIR)

    print()
    print("Processed-data directory:")
    print(PROCESSED_DIR)

    print()
    print("Plan:")
    print(PLAN_FILE)

    print()
    print("Audit:")
    print(AUDIT_FILE)

    # ====================================================================
    # LOAD PLAN
    # ====================================================================

    plan = load_plan()

    datasets_plan = plan.get(
        "datasets",
        {}
    )

    if not isinstance(
        datasets_plan,
        dict
    ):

        raise RuntimeError(
            "Invalid Step 42 plan: "
            "'datasets' must be an object."
        )

    # ====================================================================
    # FIND UPDATE-REQUIRED DATASETS
    # ====================================================================

    update_required = []

    for dataset_name, dataset_info in datasets_plan.items():

        if not isinstance(
            dataset_info,
            dict
        ):

            raise RuntimeError(
                f"Invalid plan entry for dataset: "
                f"{dataset_name}"
            )

        decision = dataset_info.get(
            "decision"
        )

        if decision == "UPDATE_REQUIRED":

            if dataset_name not in DATASETS:

                raise RuntimeError(
                    "UPDATE_REQUIRED dataset has no "
                    f"executor configuration: {dataset_name}"
                )

            update_required.append(
                dataset_name
            )

    # ====================================================================
    # DISPLAY PLAN
    # ====================================================================

    print()
    print("=" * 72)
    print("STEP 42 PLAN")
    print("=" * 72)

    print()
    print("Datasets requiring update:")

    if update_required:

        for dataset_name in update_required:

            print(
                f"  - {dataset_name}"
            )

    else:

        print(
            "  NONE"
        )

    # ====================================================================
    # INITIAL AUDIT
    # ====================================================================

    audit = {

        "step":
            "42",

        "execution_mode":
            "AUTOMATIC_UPDATE",

        "started_utc":
            utc_now(),

        "finished_utc":
            None,

        "plan_file":
            str(PLAN_FILE),

        "updates_requested":
            update_required,

        "scientific_safety": {

            "synthetic_data":
                "NO",

            "imputation":
                "NO",

            "interpolation":
                "NO",

            "temporal_interpolation":
                "NO",

            "spatial_averaging":
                "NO",

            "resampling":
                "NO",

            "fabricated_values":
                "NO",

            "fabricated_dates":
                "NO",

            "coordinate_modification":
                "NO",

            "label_modification":
                "NO",
        },

        "datasets":
            {},

        "status":
            "STARTED",
    }

    save_audit(
        audit
    )

    # ====================================================================
    # NO UPDATE REQUIRED
    # ====================================================================

    if not update_required:

        audit["status"] = (
            "NO_UPDATE_REQUIRED"
        )

        audit["finished_utc"] = (
            utc_now()
        )

        save_audit(
            audit
        )

        print()
        print("=" * 72)
        print("STEP 42")
        print("NO ENVIRONMENTAL UPDATE REQUIRED")
        print("=" * 72)

        print()
        print(
            "SARGAWATCH_RESULT="
            "STEP42_NO_UPDATE_REQUIRED"
        )

        return 0

    # ====================================================================
    # EXECUTE REQUIRED DATASET UPDATES
    # ====================================================================

    for dataset_name in update_required:

        config = DATASETS[
            dataset_name
        ]

        record = create_dataset_record(
            dataset_name,
            config
        )

        audit["datasets"][
            dataset_name
        ] = record

        save_audit(
            audit
        )

        try:

            # ==============================================================
            # DOWNLOAD
            # ==============================================================

            print()
            print("=" * 72)

            print(
                f"{dataset_name.upper()} "
                "STEP 1/3 - DOWNLOAD"
            )

            print("=" * 72)

            download_result = run_script(
                config["downloader"],
                dataset_name,
                "download"
            )

            record["download"] = (
                "PASS"
            )

            record[
                "download_return_code"
            ] = download_result[
                "returncode"
            ]

            save_audit(
                audit
            )

            # ==============================================================
            # PROCESS
            # ==============================================================

            print()
            print("=" * 72)

            print(
                f"{dataset_name.upper()} "
                "STEP 2/3 - PROCESSING"
            )

            print("=" * 72)

            processing_result = run_script(
                config["processor"],
                dataset_name,
                "processing"
            )

            record["processing"] = (
                "PASS"
            )

            record[
                "processing_return_code"
            ] = processing_result[
                "returncode"
            ]

            save_audit(
                audit
            )

            # ==============================================================
            # INDEPENDENT VALIDATION
            # ==============================================================

            print()
            print("=" * 72)

            print(
                f"{dataset_name.upper()} "
                "STEP 3/3 - VALIDATION"
            )

            print("=" * 72)

            validation_result = run_script(
                config["validator"],
                dataset_name,
                "validation"
            )

            record["validation"] = (
                "PASS"
            )

            record[
                "validation_return_code"
            ] = validation_result[
                "returncode"
            ]

            save_audit(
                audit
            )

            # ==============================================================
            # DATASET SUCCESS
            # ==============================================================

            record["status"] = (
                "SUCCESS"
            )

            record["finished_utc"] = (
                utc_now()
            )

            save_audit(
                audit
            )

            print()
            print("=" * 72)

            print(
                f"{dataset_name.upper()} "
                "UPDATE SUCCESS"
            )

            print("=" * 72)

            print()
            print(
                "Download:    PASS"
            )

            print(
                "Processing:  PASS"
            )

            print(
                "Validation:  PASS"
            )

        except Exception as error:

            # ==============================================================
            # DATASET FAILURE
            # ==============================================================

            record["status"] = (
                "FAILED"
            )

            record["error"] = str(
                error
            )

            record["finished_utc"] = (
                utc_now()
            )

            audit["status"] = (
                "FAILED"
            )

            audit[
                "failed_dataset"
            ] = dataset_name

            audit[
                "finished_utc"
            ] = utc_now()

            save_audit(
                audit
            )

            print()
            print("=" * 72)
            print(
                "STEP 42 AUTOMATIC UPDATE FAILED"
            )
            print("=" * 72)

            print()
            print(
                "Dataset:",
                dataset_name
            )

            print()
            print(
                "Error:",
                error
            )

            print()
            print(
                "Audit:",
                AUDIT_FILE
            )

            print()
            print(
                "No further dataset updates "
                "will be executed."
            )

            print()
            print(
                "SARGAWATCH_RESULT="
                "STEP42_AUTOMATIC_UPDATE_FAILED"
            )

            return 1

    # ====================================================================
    # FINAL SUCCESS
    # ====================================================================

    audit["status"] = (
        "PASS"
    )

    audit["finished_utc"] = (
        utc_now()
    )

    save_audit(
        audit
    )

    print()
    print("=" * 72)
    print(
        "STEP 42 AUTOMATIC UPDATE COMPLETE"
    )
    print("=" * 72)

    print()
    print(
        "Updated datasets:"
    )

    for dataset_name in update_required:

        record = audit[
            "datasets"
        ][dataset_name]

        print(
            f"  - {dataset_name}: "
            f"{record['status']}"
        )

    print()
    print(
        "Audit:",
        AUDIT_FILE
    )

    print()
    print(
        "SARGAWATCH_RESULT="
        "STEP42_AUTOMATIC_UPDATE_PASS"
    )

    return 0


# ========================================================================
# ENTRY POINT
# ========================================================================

if __name__ == "__main__":

    sys.exit(
        main()
    )
