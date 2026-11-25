
from pathlib import Path

import joblib
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix
)

# ======================================
# 1. Project directories
# ======================================

PROJECT = Path(__file__).resolve().parents[2]

FEATURE_DIR = PROJECT / "data/processed/features"

MODEL_DIR = PROJECT / "models"
REPORT_DIR = PROJECT / "reports/model_evaluation"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

# ======================================
# 2. Load train and validation features
# ======================================

train = pd.read_csv(FEATURE_DIR / "train_mfcc.csv")
dev = pd.read_csv(FEATURE_DIR / "dev_mfcc.csv")

# 13 MFCC means + 13 standard deviations
feature_columns = []

for i in range(1, 14):
    feature_columns.extend([
        f"MFCC_{i}_mean",
        f"MFCC_{i}_std"
    ])

for name, df in [("train", train), ("dev", dev)]:
    missing = [
        c for c in feature_columns + ["Emotion"]
        if c not in df.columns
    ]

    if missing:
        raise ValueError(
            f"{name} is missing columns: {missing}"
        )

    if df["Emotion"].isna().any():
        raise ValueError(f"{name} contains missing labels")

if len(train) != 9988 or len(dev) != 1108:
    raise ValueError(
        "MFCC data is incomplete. "
        f"Train: {len(train)}, Dev: {len(dev)}"
    )

X_train = train[feature_columns].apply(
    pd.to_numeric, errors="coerce"
)

y_train = train["Emotion"]

X_dev = dev[feature_columns].apply(
    pd.to_numeric, errors="coerce"
)

y_dev = dev["Emotion"]

expected_emotions = {
    "neutral", "joy", "sadness", "anger",
    "fear", "surprise", "disgust"
}

if set(y_train) != expected_emotions:
    raise ValueError("Training emotion labels are incomplete")

# ======================================
# 3. Train Random Forest baseline
# ======================================

model = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("classifier", RandomForestClassifier(
        n_estimators=200,
        min_samples_leaf=2,
        class_weight="balanced_subsample",
        random_state=42,
        n_jobs=-1
    ))
])

print("Training speech emotion model...")

model.fit(X_train, y_train)

print("Training completed!")

# ======================================
# 4. Validation evaluation
# ======================================

predictions = model.predict(X_dev)

accuracy = accuracy_score(y_dev, predictions)

macro_f1 = f1_score(
    y_dev,
    predictions,
    average="macro",
    zero_division=0
)

weighted_f1 = f1_score(
    y_dev,
    predictions,
    average="weighted",
    zero_division=0
)

print("\n===== VALIDATION RESULTS =====")
print(f"Accuracy: {accuracy:.4f}")
print(f"Macro F1: {macro_f1:.4f}")
print(f"Weighted F1: {weighted_f1:.4f}")

labels = sorted(expected_emotions)

report = classification_report(
    y_dev,
    predictions,
    labels=labels,
    zero_division=0,
    output_dict=True
)

pd.DataFrame(report).transpose().to_csv(
    REPORT_DIR / "audio_validation_report.csv"
)

matrix = confusion_matrix(
    y_dev,
    predictions,
    labels=labels
)

pd.DataFrame(
    matrix,
    index=labels,
    columns=labels
).to_csv(
    REPORT_DIR / "audio_confusion_matrix.csv"
)

# ======================================
# 5. Save trained model
# ======================================

joblib.dump(
    {
        "model": model,
        "feature_columns": feature_columns,
        "labels": labels
    },
    MODEL_DIR / "audio_random_forest.joblib"
)

print("\nModel and reports saved successfully!")
