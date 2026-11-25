
from pathlib import Path

import joblib
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix
)

# ======================================
# 1. Directories
# ======================================

PROJECT = Path(__file__).resolve().parents[2]

FEATURE_DIR = PROJECT / "data/processed/features"
MODEL_DIR = PROJECT / "models"
REPORT_DIR = PROJECT / "reports/model_evaluation"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

# ======================================
# 2. Load train and validation data
# ======================================

train = pd.read_csv(FEATURE_DIR / "train_mfcc.csv")
dev = pd.read_csv(FEATURE_DIR / "dev_mfcc.csv")

feature_columns = [
    f"MFCC_{i}_{stat}"
    for i in range(1, 14)
    for stat in ["mean", "std"]
]

labels = [
    "anger", "disgust", "fear",
    "joy", "neutral", "sadness", "surprise"
]

if len(train) != 9988 or len(dev) != 1108:
    raise ValueError(
        f"Incomplete features: train={len(train)}, "
        f"dev={len(dev)}"
    )

X_train = train[feature_columns].apply(
    pd.to_numeric, errors="coerce"
)
y_train = train["Emotion"]

X_dev = dev[feature_columns].apply(
    pd.to_numeric, errors="coerce"
)
y_dev = dev["Emotion"]

# ======================================
# 3. Build SVM pipeline
# ======================================

model = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
    ("svm", SVC(
        kernel="rbf",
        C=1.0,
        gamma="scale",
        class_weight="balanced",
        random_state=42
    ))
])

# ======================================
# 4. Train
# ======================================

print("Training SVM speech emotion model...")

model.fit(X_train, y_train)

print("Training completed!")

# ======================================
# 5. Evaluate on validation data
# ======================================

predictions = model.predict(X_dev)

accuracy = accuracy_score(y_dev, predictions)

macro_f1 = f1_score(
    y_dev, predictions,
    average="macro",
    zero_division=0
)

weighted_f1 = f1_score(
    y_dev, predictions,
    average="weighted",
    zero_division=0
)

print("\n===== SVM VALIDATION RESULTS =====")
print(f"Accuracy: {accuracy:.4f}")
print(f"Macro F1: {macro_f1:.4f}")
print(f"Weighted F1: {weighted_f1:.4f}")

print("\n===== CLASSIFICATION REPORT =====")
print(classification_report(
    y_dev,
    predictions,
    labels=labels,
    zero_division=0
))

report = classification_report(
    y_dev,
    predictions,
    labels=labels,
    output_dict=True,
    zero_division=0
)

pd.DataFrame(report).transpose().to_csv(
    REPORT_DIR / "audio_svm_validation_report.csv"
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
    REPORT_DIR / "audio_svm_confusion_matrix.csv"
)

# ======================================
# 6. Save model
# ======================================

joblib.dump(
    {
        "model": model,
        "feature_columns": feature_columns,
        "labels": labels
    },
    MODEL_DIR / "audio_svm.joblib"
)

print("\nSVM model and reports saved!")
