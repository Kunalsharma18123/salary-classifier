"""
train.py — Employee Salary Classification

Based directly on the original employee_train.py:
  - Salary_Category bins: Low [0-80k), Medium [80k-140k), High [140k-200k)
  - Features: Age, Department, Job_Title, Experience_Years, Education_Level, Location
  - Dropped: Salary (target leakage), Employee_ID (identifier), Gender (protected
    attribute, excluded on purpose), Name (~9,868 unique values in this dataset —
    one-hot encoding it would add ~9,868 useless columns and can't generalize to
    any employee not in the training set, so it's dropped alongside the others)
  - ColumnTransformer: StandardScaler on numeric, OneHotEncoder on categorical
  - LogisticRegression classifier
  - 75/15/15 train/val/test split, same random_state values as the original

Change from the original: the fitted Pipeline (preprocessor + classifier) is
serialized as ONE artifact via joblib, so the Flask app doesn't need to
re-implement any encoding logic — it just calls pipeline.predict() on a
raw-feature DataFrame.

Usage:
    uv run python src/train.py
"""

from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "Employers_data.csv"
MODELS_DIR = ROOT / "models"
MODELS_DIR.mkdir(exist_ok=True)

FEATURE_COLS = [
    "Age",
    "Department",
    "Job_Title",
    "Experience_Years",
    "Education_Level",
    "Location",
]
TARGET_COL = "Salary_Category"

DROP_COLS = ["Salary", "Employee_ID", "Gender", "Name"]

SALARY_BINS = [0, 80000, 140000, 200000]
SALARY_LABELS = ["Low", "Medium", "High"]


def load_and_prepare() -> tuple[pd.DataFrame, pd.Series]:
    df = pd.read_csv(DATA_PATH)
    print(f"Loaded {DATA_PATH.name}: {df.shape[0]} rows, {df.shape[1]} columns")

    df[TARGET_COL] = pd.cut(df["Salary"], bins=SALARY_BINS, labels=SALARY_LABELS)

    df = df.drop(columns=[c for c in DROP_COLS if c in df.columns])

    X = df[FEATURE_COLS]
    y = df[TARGET_COL]

    if X.isnull().any().any():
        print("Missing counts per column:\n", X.isnull().sum())

    if y.isnull().any():
        n_missing = y.isnull().sum()
        pct = 100 * n_missing / len(y)
        print(f"Missing target values: {n_missing} ({pct:.1f}%) — "
              f"salaries fall outside the {SALARY_BINS} bins, dropping those rows")
        mask = y.notnull()
        X, y = X[mask], y[mask]

    return X, y


def build_pipeline(X: pd.DataFrame) -> Pipeline:
    numeric_cols = X.select_dtypes(include=["int64", "float64"]).columns.tolist()
    categorical_cols = X.select_dtypes(include=["object", "str", "category"]).columns.tolist()

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical_cols),
        ]
    )

    model = LogisticRegression(max_iter=1000, random_state=10)

    return Pipeline(steps=[("preprocessor", preprocessor), ("classifier", model)])


def main() -> None:
    X, y = load_and_prepare()

    pipeline = build_pipeline(X)

    # same 75/15/15 split as the original script
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.15, random_state=16
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_train, y_train, test_size=0.176, random_state=59
    )

    print(f"\nTrain: {len(X_train)}  Val: {len(X_val)}  Test: {len(X_test)}")

    print("\nTraining LogisticRegression pipeline...")
    pipeline.fit(X_train, y_train)

    y_val_pred = pipeline.predict(X_val)
    val_acc = accuracy_score(y_val, y_val_pred)
    print(f"\nValidation Accuracy: {val_acc:.2f}")
    print(classification_report(y_val, y_val_pred))

    y_test_pred = pipeline.predict(X_test)
    test_acc = accuracy_score(y_test, y_test_pred)
    print(f"Test Accuracy: {test_acc:.2f}")
    print(classification_report(y_test, y_test_pred))

    joblib.dump(pipeline, MODELS_DIR / "salary_pipeline.pkl")
    print(f"\nSaved trained pipeline to {MODELS_DIR / 'salary_pipeline.pkl'}")

if __name__ == "__main__":
    main()
