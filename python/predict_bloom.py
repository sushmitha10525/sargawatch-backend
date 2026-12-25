import os
import sys

import pandas as pd
import numpy as np
import joblib


# ==========================================================
# SARGAWATCH STEP 14
# BLOOM PREDICTION
# ==========================================================

print("==============================================")
print("SARGAWATCH STEP 14")
print("GENERATING BLOOM PREDICTIONS")
print("==============================================")


# ==========================================================
# PATHS
# ==========================================================

BASE_DIR = os.path.dirname(
    os.path.abspath(__file__)
)

PROCESSED_DIR = os.path.join(
    BASE_DIR,
    "processed_data"
)

MODEL_FILE = os.path.join(
    PROCESSED_DIR,
    "sargawatch_model.pkl"
)

INPUT_FILE = os.path.join(
    PROCESSED_DIR,
    "sargawatch_features_combined.csv"
)

OUTPUT_FILE = os.path.join(
    PROCESSED_DIR,
    "sargawatch_predictions.csv"
)


# ==========================================================
# FEATURES
# ==========================================================

FEATURES = [
    "chlorophyll",
    "chlorophyll_normalized",
    "Kd_490",
    "sst",
    "current_speed",
]


# ==========================================================
# CHECK PROCESSED DIRECTORY
# ==========================================================

os.makedirs(
    PROCESSED_DIR,
    exist_ok=True
)


# ==========================================================
# CHECK REQUIRED FILES
# ==========================================================

print("\n==============================================")
print("1. CHECKING REQUIRED FILES")
print("==============================================")

print("\nML model:")
print(MODEL_FILE)

print("\nFeature dataset:")
print(INPUT_FILE)

if not os.path.isfile(
    MODEL_FILE
):

    print(
        "\n❌ ML MODEL NOT FOUND"
    )

    print(
        "Expected:"
    )

    print(
        MODEL_FILE
    )

    print(
        "\nYou must first run:"
    )

    print(
        "python .\\train_model.py"
    )

    print(
        "\nSARGAWATCH_RESULT="
        "MODEL_MISSING"
    )

    sys.exit(1)

print(
    "\n✅ ML model found"
)


if not os.path.isfile(
    INPUT_FILE
):

    print(
        "\n❌ FEATURE DATASET NOT FOUND"
    )

    print(
        "Expected:"
    )

    print(
        INPUT_FILE
    )

    print(
        "\nSARGAWATCH_RESULT="
        "FEATURE_DATASET_MISSING"
    )

    sys.exit(1)

print(
    "✅ Feature dataset found"
)


# ==========================================================
# LOAD MODEL
# ==========================================================

print("\n==============================================")
print("2. LOADING ML MODEL")
print("==============================================")

try:

    model = joblib.load(
        MODEL_FILE
    )

except Exception as error:

    print(
        "\n❌ FAILED TO LOAD ML MODEL"
    )

    print(
        error
    )

    print(
        "\nSARGAWATCH_RESULT="
        "MODEL_LOAD_ERROR"
    )

    sys.exit(1)


print(
    "✅ Model loaded"
)

print(
    "Model type:",
    type(model).__name__
)


# ==========================================================
# LOAD FEATURE DATA
# ==========================================================

print("\n==============================================")
print("3. LOADING FEATURE DATASET")
print("==============================================")

try:

    df = pd.read_csv(
        INPUT_FILE
    )

except Exception as error:

    print(
        "\n❌ FAILED TO LOAD FEATURE DATASET"
    )

    print(
        error
    )

    print(
        "\nSARGAWATCH_RESULT="
        "FEATURE_DATASET_READ_ERROR"
    )

    sys.exit(1)


print(
    f"Rows: {len(df):,}"
)

print(
    "\nColumns:"
)

for column in df.columns:

    print(
        "-",
        column
    )


# ==========================================================
# CHECK FEATURES
# ==========================================================

print("\n==============================================")
print("4. CHECKING PREDICTION FEATURES")
print("==============================================")

missing_features = [
    feature
    for feature in FEATURES
    if feature not in df.columns
]

if missing_features:

    print(
        "\n❌ MISSING PREDICTION FEATURES"
    )

    for feature in missing_features:

        print(
            "-",
            feature
        )

    print(
        "\nSARGAWATCH_RESULT="
        "PREDICTION_FEATURES_MISSING"
    )

    sys.exit(1)


print(
    "✅ All prediction features available"
)


# ==========================================================
# CLEAN FEATURE VALUES
# ==========================================================

print("\n==============================================")
print("5. CLEANING FEATURE DATA")
print("==============================================")

before = len(df)

for feature in FEATURES:

    df[feature] = pd.to_numeric(
        df[feature],
        errors="coerce"
    )

df = df.replace(
    [np.inf, -np.inf],
    np.nan
)

df = df.dropna(
    subset=FEATURES
).reset_index(
    drop=True
)

after = len(df)

print(
    f"Rows before cleaning: {before:,}"
)

print(
    f"Rows after cleaning : {after:,}"
)

if df.empty:

    print(
        "\n❌ NO VALID ROWS AVAILABLE"
    )

    print(
        "\nSARGAWATCH_RESULT="
        "NO_VALID_PREDICTION_ROWS"
    )

    sys.exit(1)


# ==========================================================
# CREATE FEATURE MATRIX
# ==========================================================

X = df[
    FEATURES
].copy()


# ==========================================================
# VERIFY MODEL FEATURE COUNT
# ==========================================================

print("\n==============================================")
print("6. VERIFYING MODEL FEATURES")
print("==============================================")

expected_feature_count = len(
    FEATURES
)

print(
    "Prediction features:",
    expected_feature_count
)

if hasattr(
    model,
    "n_features_in_"
):

    print(
        "Model expects:",
        model.n_features_in_
    )

    if (
        model.n_features_in_
        != expected_feature_count
    ):

        print(
            "\n❌ MODEL FEATURE COUNT MISMATCH"
        )

        print(
            "Model expects:",
            model.n_features_in_
        )

        print(
            "Prediction provides:",
            expected_feature_count
        )

        print(
            "\nThe model must be retrained."
        )

        print(
            "\nSARGAWATCH_RESULT="
            "MODEL_FEATURE_MISMATCH"
        )

        sys.exit(1)

print(
    "✅ Model feature count matches"
)


# ==========================================================
# RUN PREDICTION
# ==========================================================

print("\n==============================================")
print("7. RUNNING BLOOM PREDICTION")
print("==============================================")

try:

    predictions = model.predict(
        X
    )

except Exception as error:

    print(
        "\n❌ PREDICTION FAILED"
    )

    print(
        error
    )

    print(
        "\nSARGAWATCH_RESULT="
        "PREDICTION_ERROR"
    )

    sys.exit(1)


print(
    "✅ Prediction completed"
)


# ==========================================================
# BLOOM PROBABILITY
# ==========================================================

print("\n==============================================")
print("8. CALCULATING BLOOM PROBABILITY")
print("==============================================")

if hasattr(
    model,
    "predict_proba"
):

    try:

        probabilities = model.predict_proba(
            X
        )

        classes = list(
            model.classes_
        )

        if 1 in classes:

            bloom_index = classes.index(
                1
            )

            df[
                "bloom_probability"
            ] = probabilities[
                :,
                bloom_index
            ]

        else:

            df[
                "bloom_probability"
            ] = 0.0

    except Exception as error:

        print(
            "\n⚠️ Probability calculation failed"
        )

        print(
            error
        )

        df[
            "bloom_probability"
        ] = np.nan

else:

    print(
        "⚠️ Model does not support probabilities"
    )

    df[
        "bloom_probability"
    ] = np.nan


# ==========================================================
# STORE PREDICTION
# ==========================================================

df[
    "prediction"
] = predictions.astype(
    int
)


# ==========================================================
# BLOOM STATUS
# ==========================================================

df[
    "bloom_status"
] = df[
    "prediction"
].map(
    {
        0: "No Bloom",
        1: "Bloom"
    }
)


# ==========================================================
# RISK LEVEL
# ==========================================================

def determine_risk(row):

    prediction = int(
        row["prediction"]
    )

    probability = row[
        "bloom_probability"
    ]

    if prediction == 0:

        return "Low"

    if pd.isna(
        probability
    ):

        return "High"

    if probability >= 0.80:

        return "High"

    if probability >= 0.50:

        return "Medium"

    return "Low"


df[
    "risk_level"
] = df.apply(
    determine_risk,
    axis=1
)


# ==========================================================
# RESULTS
# ==========================================================

print("\n==============================================")
print("9. PREDICTION RESULTS")
print("==============================================")

print(
    "\nPrediction distribution:"
)

print(
    df[
        "prediction"
    ].value_counts()
    .sort_index()
)


print(
    "\nBloom status:"
)

print(
    df[
        "bloom_status"
    ].value_counts()
)


print(
    "\nRisk distribution:"
)

print(
    df[
        "risk_level"
    ].value_counts()
)


# ==========================================================
# SUMMARY
# ==========================================================

total_rows = len(
    df
)

bloom_rows = int(
    (
        df["prediction"] == 1
    ).sum()
)

no_bloom_rows = int(
    (
        df["prediction"] == 0
    ).sum()
)

bloom_percentage = (
    bloom_rows / total_rows * 100
    if total_rows > 0
    else 0
)


print(
    "\nTotal prediction rows:",
    total_rows
)

print(
    "Bloom rows:",
    bloom_rows
)

print(
    "No-bloom rows:",
    no_bloom_rows
)

print(
    f"Bloom percentage: "
    f"{bloom_percentage:.2f}%"
)


# ==========================================================
# SAVE PREDICTIONS
# ==========================================================

print("\n==============================================")
print("10. SAVING PREDICTIONS")
print("==============================================")

try:

    df.to_csv(
        OUTPUT_FILE,
        index=False
    )

except Exception as error:

    print(
        "\n❌ FAILED TO SAVE PREDICTIONS"
    )

    print(
        error
    )

    print(
        "\nSARGAWATCH_RESULT="
        "PREDICTION_SAVE_ERROR"
    )

    sys.exit(1)


# ==========================================================
# VERIFY OUTPUT
# ==========================================================

if not os.path.isfile(
    OUTPUT_FILE
):

    print(
        "\n❌ PREDICTION FILE WAS NOT CREATED"
    )

    print(
        "\nSARGAWATCH_RESULT="
        "PREDICTION_FILE_NOT_CREATED"
    )

    sys.exit(1)


print(
    "\n✅ PREDICTION FILE CREATED"
)

print(
    "File:"
)

print(
    OUTPUT_FILE
)

print(
    f"Size: "
    f"{os.path.getsize(OUTPUT_FILE):,} bytes"
)


# ==========================================================
# PREVIEW
# ==========================================================

print("\n==============================================")
print("11. PREDICTION PREVIEW")
print("==============================================")

preview_columns = [
    "latitude",
    "longitude",
    "chlorophyll",
    "chlorophyll_normalized",
    "Kd_490",
    "sst",
    "current_speed",
    "prediction",
    "bloom_probability",
    "bloom_status",
    "risk_level",
]

print(
    df[
        preview_columns
    ].head().to_string(
        index=False
    )
)


# ==========================================================
# FINAL
# ==========================================================

print("\n==============================================")
print("STEP 14 COMPLETE ✅")
print("==============================================")

print(
    "\nOutput:"
)

print(
    "processed_data/"
    "sargawatch_predictions.csv"
)

print(
    "\nSARGAWATCH_RESULT="
    "BLOOM_PREDICTION_COMPLETE"
)