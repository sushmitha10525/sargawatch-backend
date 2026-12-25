import os
import sys
import subprocess
from datetime import datetime

# ==========================================================
# SARGAWATCH AUTOMATIC DATA + ML PIPELINE
# ==========================================================
#
# Automatic order:
#
# 1. Download latest chlorophyll
# 2. Process chlorophyll
# 3. Download/check latest SST
# 4. Process SST
# 5. Download latest ocean currents
# 6. Process ocean currents
# 7. Find latest usable turbidity granule
# 8. Process Kd_490
# 9. Combine Chlorophyll + Kd_490 + SST + Currents
# 10. Create bloom labels
# 11. Train Random Forest
# 12. Generate bloom predictions
#
# IMPORTANT:
# - ML training uses the NEW feature dataset.
# - Prediction uses the NEW 7-feature model.
# - The pipeline stops before ML if feature
#   combination fails.
# ==========================================================


print("")
print("==================================================")
print("       SARGAWATCH AUTOMATIC DATA + ML PIPELINE")
print("==================================================")

print("")
print("Pipeline started at:")
print(
    datetime.now().strftime(
        "%Y-%m-%d %H:%M:%S"
    )
)

# ==========================================================
# CONFIGURATION
# ==========================================================

PYTHON_DIR = os.path.dirname(
    os.path.abspath(__file__)
)

PYTHON_EXE = sys.executable

print("")
print("Python executable:")
print(PYTHON_EXE)

print("")
print("Python directory:")
print(PYTHON_DIR)

# ==========================================================
# RESULT STORAGE
# ==========================================================

results = {}


# ==========================================================
# RUN SCRIPT FUNCTION
# ==========================================================

def run_script(
    script_name,
    required=True
):
    """
    Run another Python script using the
    same Python environment.

    Returns:
        True  -> success
        False -> failure
    """

    script_path = os.path.join(
        PYTHON_DIR,
        script_name
    )

    print("")
    print("==================================================")
    print(f" RUNNING: {script_name}")
    print("==================================================")

    print("")
    print("File:")
    print(script_path)

    # ------------------------------------------------------
    # Check script
    # ------------------------------------------------------

    if not os.path.exists(
        script_path
    ):

        print("")
        print(
            f"❌ Script not found: "
            f"{script_path}"
        )

        results[
            script_name
        ] = False

        if required:

            print(
                "❌ This is a required step."
            )

        return False

    # ------------------------------------------------------
    # Execute script
    # ------------------------------------------------------

    try:

        result = subprocess.run(
            [
                PYTHON_EXE,
                script_path
            ],
            cwd=PYTHON_DIR,
            text=True
        )

        print("")
        print(
            f"Finished: {script_name}"
        )

        print(
            f"Exit code: {result.returncode}"
        )

        # --------------------------------------------------
        # SUCCESS
        # --------------------------------------------------

        if result.returncode == 0:

            print(
                f"✅ {script_name} "
                f"completed successfully."
            )

            results[
                script_name
            ] = True

            return True

        # --------------------------------------------------
        # FAILURE
        # --------------------------------------------------

        print(
            f"❌ {script_name} failed."
        )

        results[
            script_name
        ] = False

        if required:

            print(
                "❌ Required step failed."
            )

        else:

            print(
                "⚠️ Optional step failed; "
                "pipeline will continue."
            )

        return False

    except Exception as error:

        print("")
        print(
            f"❌ Error running "
            f"{script_name}"
        )

        print(
            "Error:",
            error
        )

        results[
            script_name
        ] = False

        return False


# ==========================================================
# VERIFY FILE FUNCTION
# ==========================================================

def verify_file(
    file_path,
    description
):
    """
    Verify that an expected output file
    was actually created.
    """

    print("")
    print(
        f"Checking {description}..."
    )

    if not os.path.exists(
        file_path
    ):

        print(
            f"❌ Missing: {file_path}"
        )

        return False

    file_size = os.path.getsize(
        file_path
    )

    print(
        f"✅ Found: {file_path}"
    )

    print(
        f"Size: {file_size:,} bytes"
    )

    return True


# ==========================================================
# STEP 1 — CHLOROPHYLL DOWNLOAD
# ==========================================================

print("")
print("==================================================")
print(" STEP 1 — CHLOROPHYLL DOWNLOAD")
print("==================================================")

chlorophyll_download_ok = run_script(
    "download_chlorophyll_target.py"
)

if not chlorophyll_download_ok:

    print("")
    print(
        "❌ Chlorophyll download failed."
    )

    print(
        "❌ Cannot safely continue."
    )

    raise SystemExit(1)


# ==========================================================
# STEP 2 — CHLOROPHYLL PROCESSING
# ==========================================================

print("")
print("==================================================")
print(" STEP 2 — CHLOROPHYLL PROCESSING")
print("==================================================")

chlorophyll_process_ok = run_script(
    "process_chlorophyll.py"
)

if not chlorophyll_process_ok:

    print("")
    print(
        "❌ Chlorophyll processing failed."
    )

    print(
        "❌ Cannot safely continue."
    )

    raise SystemExit(1)


# ==========================================================
# VERIFY CHLOROPHYLL OUTPUT
# ==========================================================

if not verify_file(
    "processed_data/chlorophyll_clean.csv",
    "clean chlorophyll dataset"
):

    print(
        "\n❌ Chlorophyll output is missing."
    )

    raise SystemExit(1)


# ==========================================================
# STEP 3 — SST AUTOMATIC UPDATE
# ==========================================================

print("")
print("==================================================")
print(" STEP 3 — SST AUTOMATIC UPDATE")
print("==================================================")

sst_download_ok = run_script(
    "download_sst_latest.py"
)

if not sst_download_ok:

    print("")
    print(
        "⚠️ SST downloader failed."
    )

    print(
        "❌ Cannot safely create fresh ML features."
    )

    raise SystemExit(1)


# ==========================================================
# STEP 4 — SST PROCESSING
# ==========================================================

print("")
print("==================================================")
print(" STEP 4 — SST PROCESSING")
print("==================================================")

sst_process_ok = run_script(
    "process_sst.py"
)

if not sst_process_ok:

    print("")
    print(
        "❌ SST processing failed."
    )

    raise SystemExit(1)


# ==========================================================
# VERIFY SST OUTPUT
# ==========================================================

if not verify_file(
    "datasets/sst/sst_clean.csv",
    "clean SST dataset"
):

    print(
        "\n❌ SST output is missing."
    )

    raise SystemExit(1)


# ==========================================================
# STEP 5 — OCEAN CURRENT DOWNLOAD
# ==========================================================

print("")
print("==================================================")
print(" STEP 5 — OCEAN CURRENT DOWNLOAD")
print("==================================================")

current_download_ok = run_script(
    "download_currents.py"
)

if not current_download_ok:

    print("")
    print(
        "❌ Ocean-current download failed."
    )

    raise SystemExit(1)


# ==========================================================
# STEP 6 — OCEAN CURRENT PROCESSING
# ==========================================================

print("")
print("==================================================")
print(" STEP 6 — OCEAN CURRENT PROCESSING")
print("==================================================")

current_process_ok = run_script(
    "process_currents.py"
)

if not current_process_ok:

    print("")
    print(
        "❌ Ocean-current processing failed."
    )

    raise SystemExit(1)


# ==========================================================
# VERIFY CURRENT OUTPUT
# ==========================================================

if not verify_file(
    "processed_data/indian_ocean_currents_processed.nc",
    "processed ocean-current dataset"
):

    print(
        "\n❌ Current processing output is missing."
    )

    raise SystemExit(1)


# ==========================================================
# STEP 7 — TURBIDITY DOWNLOAD
# ==========================================================
#
# This downloader is now chlorophyll-aware.
#
# It:
# - reads chlorophyll spatial coverage
# - searches MODIS L2
# - checks overlap
# - checks valid Kd_490
# - selects latest usable granule
# ==========================================================

print("")
print("==================================================")
print(" STEP 7 — TURBIDITY DOWNLOAD")
print("==================================================")

turbidity_download_ok = run_script(
    "download_turbidity.py"
)

if not turbidity_download_ok:

    print("")
    print(
        "❌ Turbidity download failed."
    )

    raise SystemExit(1)


# ==========================================================
# STEP 8 — TURBIDITY PROCESSING
# ==========================================================

print("")
print("==================================================")
print(" STEP 8 — TURBIDITY / Kd_490 PROCESSING")
print("==================================================")

print(" STEP 7B ? BUILD NASA TURBIDITY OUTPUTS")
turbidity_build_ok = run_script(
    "process_turbidity_before_step42_atomic_fix.py"
)
if not turbidity_build_ok:
    print("NASA turbidity build failed; stopping.")
    raise SystemExit(1)

turbidity_process_ok = run_script(
    "process_turbidity.py"
)

if not turbidity_process_ok:

    print("")
    print(
        "❌ Turbidity processing failed."
    )

    raise SystemExit(1)


# ==========================================================
# VERIFY TURBIDITY OUTPUT
# ==========================================================

if not verify_file(
    "processed_data/indian_ocean_turbidity_processed.nc",
    "processed Kd_490 dataset"
):

    print(
        "\n❌ Processed turbidity file is missing."
    )

    raise SystemExit(1)


# ==========================================================
# STEP 9 — COMBINE FEATURES
# ==========================================================

print("")
print("==================================================")
print(" STEP 9 — COMBINING ML FEATURES")
print("==================================================")

combine_ok = run_script(
    "combine_features.py"
)

if not combine_ok:

    print("")
    print(
        "❌ Feature combination failed."
    )

    print(
        "❌ ML prediction cannot safely continue."
    )

    raise SystemExit(1)


# ==========================================================
# VERIFY COMBINED DATASET
# ==========================================================

combined_file = (
    "processed_data/"
    "sargawatch_features_combined.csv"
)

if not verify_file(
    combined_file,
    "combined ML feature dataset"
):

    print(
        "\n❌ Combined feature dataset missing."
    )

    raise SystemExit(1)


# ==========================================================
# VERIFY COMBINED DATASET HAS ROWS
# ==========================================================

try:

    import pandas as pd

    combined_df = pd.read_csv(
        combined_file
    )

    print("")
    print(
        "Combined ML rows:",
        len(combined_df)
    )

    if len(combined_df) == 0:

        print(
            "\n❌ Combined dataset contains 0 rows."
        )

        raise SystemExit(1)

    print(
        "✅ Combined dataset is non-empty."
    )

except Exception as error:

    print(
        "\n❌ Could not verify combined dataset:"
    )

    print(error)

    raise SystemExit(1)


# ==========================================================
# STEP 10 — CREATE BLOOM LABELS
# ==========================================================

print("")
print("==================================================")
print(" STEP 10 — CREATE BLOOM LABELS")
print("==================================================")

labels_ok = run_script(
    "create_labels.py"
)

if not labels_ok:

    print("")
    print(
        "❌ Bloom-label creation failed."
    )

    raise SystemExit(1)


# ==========================================================
# VERIFY TRAINING DATASET
# ==========================================================

training_file = (
    "processed_data/"
    "sargawatch_training_dataset.csv"
)

if not verify_file(
    training_file,
    "ML training dataset"
):

    print(
        "\n❌ Training dataset missing."
    )

    raise SystemExit(1)


# ==========================================================
# VERIFY TRAINING DATASET HAS ROWS
# ==========================================================

try:

    training_df = pd.read_csv(
        training_file
    )

    print("")
    print(
        "Training rows:",
        len(training_df)
    )

    if len(training_df) == 0:

        print(
            "\n❌ Training dataset is empty."
        )

        raise SystemExit(1)

except Exception as error:

    print(
        "\n❌ Could not verify training dataset:"
    )

    print(error)

    raise SystemExit(1)


# ==========================================================
# STEP 11 — TRAIN ML MODEL
# ==========================================================
#
# This retrains the Random Forest using the
# latest training dataset.
#
# The current model uses:
#
# latitude
# longitude
# chlorophyll
# chlorophyll_normalized
# Kd_490
# SST
# current_speed
# ==========================================================

print("")
print("==================================================")
print(" STEP 11 — TRAIN ML MODEL")
print("==================================================")

model_ok = run_script(
    "train_model.py"
)

if not model_ok:

    print("")
    print(
        "❌ ML model training failed."
    )

    raise SystemExit(1)


# ==========================================================
# VERIFY MODEL
# ==========================================================

model_file = (
    "processed_data/"
    "sargawatch_model.pkl"
)

if not verify_file(
    model_file,
    "trained ML model"
):

    print(
        "\n❌ ML model file missing."
    )

    raise SystemExit(1)


# ==========================================================
# STEP 12 — BLOOM PREDICTION
# ==========================================================

print("")
print("==================================================")
print(" STEP 12 — BLOOM PREDICTION")
print("==================================================")

prediction_ok = run_script(
    "predict_bloom.py"
)

if not prediction_ok:

    print("")
    print(
        "❌ Bloom prediction failed."
    )

    raise SystemExit(1)


# ==========================================================
# VERIFY PREDICTIONS
# ==========================================================

prediction_file = (
    "processed_data/"
    "sargawatch_predictions.csv"
)

if not verify_file(
    prediction_file,
    "bloom prediction dataset"
):

    print(
        "\n❌ Prediction file missing."
    )

    raise SystemExit(1)


# ==========================================================
# FINAL PREDICTION SUMMARY
# ==========================================================

try:

    prediction_df = pd.read_csv(
        prediction_file
    )

    print("")
    print(
        "Prediction rows:",
        len(prediction_df)
    )

    if "prediction" in prediction_df.columns:

        print("")
        print(
            "Prediction distribution:"
        )

        print(
            prediction_df[
                "prediction"
            ].value_counts()
        )

    if "risk_level" in prediction_df.columns:

        print("")
        print(
            "Risk distribution:"
        )

        print(
            prediction_df[
                "risk_level"
            ].value_counts()
        )

except Exception as error:

    print(
        "\n⚠️ Could not display "
        "prediction summary:"
    )

    print(error)


# ==========================================================
# FINAL STATUS
# ==========================================================

print("")
print("==================================================")
print("     SARGAWATCH PIPELINE COMPLETE ✅")
print("==================================================")

print("")
print("Pipeline finished at:")
print(
    datetime.now().strftime(
        "%Y-%m-%d %H:%M:%S"
    )
)

print("")
print("STEP STATUS")
print("--------------------------------------------------")

for name, status in results.items():

    print(
        f"{name}: "
        f"{'✅ SUCCESS' if status else '❌ FAILED'}"
    )

print("")
print("Generated outputs:")
print(
    "✅ processed_data/chlorophyll_clean.csv"
)
print(
    "✅ datasets/sst/sst_clean.csv"
)
print(
    "✅ processed_data/"
    "indian_ocean_currents_processed.nc"
)
print(
    "✅ processed_data/"
    "indian_ocean_turbidity_processed.nc"
)
print(
    "✅ processed_data/"
    "sargawatch_features_combined.csv"
)
print(
    "✅ processed_data/"
    "sargawatch_training_dataset.csv"
)
print(
    "✅ processed_data/"
    "sargawatch_model.pkl"
)
print(
    "✅ processed_data/"
    "sargawatch_predictions.csv"
)

print("")
print("==================================================")
print(" SARGAWATCH_RESULT=PIPELINE_COMPLETE")
print("==================================================")