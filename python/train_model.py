import os
import sys

import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)


# ==========================================================
# SARGAWATCH STEP 13
# ML MODEL TRAINING
# ==========================================================

print("==============================================")
print("SARGAWATCH STEP 13")
print("TRAINING ML MODEL")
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

DATA_FILE = os.path.join(
    PROCESSED_DIR,
    "sargawatch_training_dataset.csv"
)

MODEL_FILE = os.path.join(
    PROCESSED_DIR,
    "sargawatch_model.pkl"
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

TARGET = "bloom_label"


# ==========================================================
# CHECK PROCESSED DIRECTORY
# ==========================================================

os.makedirs(
    PROCESSED_DIR,
    exist_ok=True
)


# ==========================================================
# CHECK TRAINING DATASET
# ==========================================================

print("\n==============================================")
print("1. CHECKING TRAINING DATASET")
print("==============================================")

print("Expected:")
print(DATA_FILE)

if not os.path.isfile(DATA_FILE):

    print("\n❌ TRAINING DATASET NOT FOUND")
    print("----------------------------------------------")

    print(
        "Required file:"
    )
    print(
        "processed_data/"
        "sargawatch_training_dataset.csv"
    )

    print("\nThis file is created by:")
    print("python .\\create_labels.py")

    print("\nCurrent pipeline:")
    print("Step 9  → Feature combination       ✅")
    print("Step 10 → Verified labels            ❌/pending")
    print("Step 11 → Training dataset           ❌")
    print("Step 13 → ML model training          ❌")
    print("Step 14 → Bloom prediction           ❌")

    print(
        "\nSARGAWATCH_RESULT="
        "TRAINING_DATASET_MISSING"
    )

    print(
        "SARGAWATCH_NEXT="
        "CREATE_VERIFIED_REFERENCE_LABELS"
    )

    sys.exit(1)

print("✅ Training dataset found")


# ==========================================================
# LOAD DATASET
# ==========================================================

print("\n==============================================")
print("2. LOADING TRAINING DATASET")
print("==============================================")

try:

    df = pd.read_csv(
        DATA_FILE
    )

except Exception as error:

    print("\n❌ ERROR READING TRAINING DATASET")
    print("----------------------------------------------")
    print(error)

    print(
        "\nSARGAWATCH_RESULT="
        "TRAINING_DATASET_READ_ERROR"
    )

    sys.exit(1)


print(
    f"Rows: {len(df):,}"
)

print(
    f"Columns: {len(df.columns)}"
)

print("\nColumns:")

for column in df.columns:
    print("-", column)


# ==========================================================
# REQUIRED COLUMNS
# ==========================================================

print("\n==============================================")
print("3. CHECKING REQUIRED COLUMNS")
print("==============================================")

required_columns = FEATURES + [
    TARGET
]

missing_columns = [
    column
    for column in required_columns
    if column not in df.columns
]

if missing_columns:

    print("\n❌ REQUIRED COLUMNS MISSING")
    print("----------------------------------------------")

    for column in missing_columns:
        print("-", column)

    print(
        "\nSARGAWATCH_RESULT="
        "TRAINING_COLUMNS_MISSING"
    )

    sys.exit(1)

print("✅ All required columns found")


# ==========================================================
# CLEAN NUMERIC DATA
# ==========================================================

print("\n==============================================")
print("4. CLEANING TRAINING DATA")
print("==============================================")

before = len(df)

for column in required_columns:

    df[column] = pd.to_numeric(
        df[column],
        errors="coerce"
    )

df = df.replace(
    [np.inf, -np.inf],
    np.nan
)

df = df.dropna(
    subset=required_columns
).copy()

after = len(df)

print(
    f"Rows before cleaning: {before:,}"
)

print(
    f"Rows after cleaning : {after:,}"
)

if after == 0:

    print("\n❌ NO VALID TRAINING ROWS")

    print(
        "\nSARGAWATCH_RESULT="
        "NO_VALID_TRAINING_ROWS"
    )

    sys.exit(1)


# ==========================================================
# VALIDATE BLOOM LABELS
# ==========================================================

print("\n==============================================")
print("5. VALIDATING BLOOM LABELS")
print("==============================================")

df[TARGET] = pd.to_numeric(
    df[TARGET],
    errors="coerce"
)

df = df.dropna(
    subset=[TARGET]
).copy()

# Make sure labels are integer values
if not df[TARGET].apply(
    lambda x: float(x).is_integer()
).all():

    print(
        "\n❌ BLOOM LABELS MUST BE INTEGER VALUES"
    )

    print(
        "Allowed values: 0 and 1"
    )

    print(
        "\nSARGAWATCH_RESULT="
        "INVALID_LABEL_VALUES"
    )

    sys.exit(1)

df[TARGET] = df[TARGET].astype(int)

labels = sorted(
    df[TARGET].unique().tolist()
)

print(
    "\nUnique labels:"
)
print(labels)

if not set(labels).issubset({0, 1}):

    print(
        "\n❌ INVALID BLOOM LABEL VALUES"
    )

    print(
        "Allowed:"
    )

    print(
        "0 = verified non-Sargassum"
    )

    print(
        "1 = verified Sargassum"
    )

    print(
        "\nFound:"
    )

    print(labels)

    print(
        "\nSARGAWATCH_RESULT="
        "INVALID_LABEL_VALUES"
    )

    sys.exit(1)


# ==========================================================
# LABEL DISTRIBUTION
# ==========================================================

print("\n==============================================")
print("6. LABEL DISTRIBUTION")
print("==============================================")

distribution = (
    df[TARGET]
    .value_counts()
    .sort_index()
)

print(distribution)

if df[TARGET].nunique() < 2:

    print(
        "\n❌ ONLY ONE CLASS PRESENT"
    )

    print(
        "Training requires both:"
    )

    print(
        "0 = verified non-Sargassum"
    )

    print(
        "1 = verified Sargassum"
    )

    print(
        "\nSARGAWATCH_RESULT="
        "ONE_CLASS_ONLY"
    )

    sys.exit(1)


# ==========================================================
# FEATURES AND TARGET
# ==========================================================

X = df[
    FEATURES
].copy()

y = df[
    TARGET
].copy()


# ==========================================================
# TRAIN / TEST SPLIT
# ==========================================================

print("\n==============================================")
print("7. TRAIN / TEST SPLIT")
print("==============================================")

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print(
    "Training rows:",
    len(X_train)
)

print(
    "Testing rows :",
    len(X_test)
)

print("\nTraining label distribution:")

print(
    y_train
    .value_counts()
    .sort_index()
)

print("\nTesting label distribution:")

print(
    y_test
    .value_counts()
    .sort_index()
)


# ==========================================================
# RANDOM FOREST
# ==========================================================

print("\n==============================================")
print("8. TRAINING RANDOM FOREST")
print("==============================================")

model = RandomForestClassifier(
    n_estimators=300,
    random_state=42,
    class_weight="balanced",
    n_jobs=-1
)

print(
    "Estimators:",
    300
)

print(
    "Class weight:",
    "balanced"
)

print(
    "\nTraining started..."
)

try:

    model.fit(
        X_train,
        y_train
    )

except Exception as error:

    print(
        "\n❌ MODEL TRAINING FAILED"
    )

    print(error)

    print(
        "\nSARGAWATCH_RESULT="
        "MODEL_TRAINING_ERROR"
    )

    sys.exit(1)

print(
    "✅ Random Forest training completed"
)


# ==========================================================
# MODEL EVALUATION
# ==========================================================

print("\n==============================================")
print("9. MODEL EVALUATION")
print("==============================================")

try:

    y_pred = model.predict(
        X_test
    )

except Exception as error:

    print(
        "\n❌ MODEL PREDICTION FAILED"
    )

    print(error)

    print(
        "\nSARGAWATCH_RESULT="
        "MODEL_EVALUATION_ERROR"
    )

    sys.exit(1)


accuracy = accuracy_score(
    y_test,
    y_pred
)

print(
    f"\nAccuracy: {accuracy:.4f}"
)


# ==========================================================
# CLASSIFICATION REPORT
# ==========================================================

print("\nClassification Report:")

print(
    classification_report(
        y_test,
        y_pred,
        labels=[0, 1],
        target_names=[
            "No Bloom",
            "Bloom"
        ],
        digits=4,
        zero_division=0
    )
)


# ==========================================================
# CONFUSION MATRIX
# ==========================================================

print("\nConfusion Matrix:")

cm = confusion_matrix(
    y_test,
    y_pred,
    labels=[0, 1]
)

print(cm)


# ==========================================================
# FEATURE IMPORTANCE
# ==========================================================

print("\n==============================================")
print("10. FEATURE IMPORTANCE")
print("==============================================")

importance = pd.DataFrame({
    "feature": FEATURES,
    "importance": model.feature_importances_
})

importance = importance.sort_values(
    "importance",
    ascending=False
)

print(
    importance.to_string(
        index=False
    )
)


# ==========================================================
# SAVE MODEL
# ==========================================================

print("\n==============================================")
print("11. SAVING ML MODEL")
print("==============================================")

try:

    joblib.dump(
        model,
        MODEL_FILE
    )

except Exception as error:

    print(
        "\n❌ MODEL SAVE ERROR"
    )

    print(error)

    print(
        "\nSARGAWATCH_RESULT="
        "MODEL_SAVE_ERROR"
    )

    sys.exit(1)


# ==========================================================
# VERIFY MODEL FILE
# ==========================================================

if not os.path.isfile(
    MODEL_FILE
):

    print(
        "\n❌ MODEL FILE WAS NOT CREATED"
    )

    print(
        "\nSARGAWATCH_RESULT="
        "MODEL_NOT_CREATED"
    )

    sys.exit(1)


print(
    "\n✅ ML MODEL SAVED"
)

print(
    "File:"
)

print(
    MODEL_FILE
)

print(
    f"Size: "
    f"{os.path.getsize(MODEL_FILE):,} bytes"
)


# ==========================================================
# FINAL RESULT
# ==========================================================

print("\n==============================================")
print("STEP 13 COMPLETE ✅")
print("==============================================")

print(
    f"Training rows : "
    f"{len(X_train):,}"
)

print(
    f"Testing rows  : "
    f"{len(X_test):,}"
)

print(
    f"Accuracy      : "
    f"{accuracy:.4f}"
)

print(
    "\nModel:"
)

print(
    "Random Forest"
)

print(
    "\nSARGAWATCH_RESULT="
    "MODEL_TRAINING_COMPLETE"
)