import json
from pathlib import Path
import numpy as np
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score, roc_auc_score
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

def load_and_prepare() -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    df = pd.read_csv(DATA_PATH)
    print(f"Loaded {DATA_PATH.name}: {df.shape[0]} rows, {df.shape[1]} columns")
    df[TARGET_COL] = pd.cut(df["Salary"], bins=SALARY_BINS, labels=SALARY_LABELS)
    X = df[FEATURE_COLS]
    y = df[TARGET_COL]
    mask = y.notnull()
    X, y, df_full = X[mask].copy(), y[mask].copy(), df[mask].copy()

    if y.isnull().any() or len(df) != len(df_full):
        n_missing = len(df) - len(df_full)
        pct = 100 * n_missing / len(df)
        print(f"Missing target values: {n_missing} ({pct:.1f}%) — "
              f"salaries fall outside the {SALARY_BINS} bins, dropping those rows")
    return X, y, df_full

def build_pipeline() -> Pipeline:
    numeric_cols = ["Age", "Experience_Years"]
    categorical_cols = ["Department", "Job_Title", "Education_Level", "Location"]
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical_cols),
        ]
    )
    model = LogisticRegression(max_iter=1000, random_state=10)
    return Pipeline(steps=[("preprocessor", preprocessor), ("classifier", model)])

def main() -> None:
    X, y, df_full = load_and_prepare()
    pipeline = build_pipeline()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.15, random_state=16
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_train, y_train, test_size=0.176, random_state=59
    )

    print(f"\nTrain: {len(X_train)}  Val: {len(X_val)}  Test: {len(X_test)}")
    print("\nTraining LogisticRegression pipeline...")

    pipeline.fit(X_train, y_train)

    y_test_pred = pipeline.predict(X_test)
    y_test_proba = pipeline.predict_proba(X_test)

    test_acc = accuracy_score(y_test, y_test_pred)
    test_f1 = f1_score(y_test, y_test_pred, average="weighted")
    test_roc = roc_auc_score(y_test, y_test_proba, average="macro", multi_class="ovr")

    print(f"Test Accuracy: {test_acc:.2f}")
    print(classification_report(y_test, y_test_pred))

    joblib.dump(pipeline, MODELS_DIR / "salary_pipeline.pkl")
    print(f"Saved trained pipeline to {MODELS_DIR / 'salary_pipeline.pkl'}")

    print("\nGenerating real stats for the UI dashboard...")

    total_clean = len(df_full)
    counts = df_full[TARGET_COL].value_counts()
    band_dist = {}
    for label in SALARY_LABELS:
        c = int(counts.get(label, 0))
        band_dist[label] = {"count": c, "pct": round((c / total_clean) * 100, 1)}

    avg_salaries = df_full.groupby("Department")["Salary"].mean().to_dict()

    loc_high = df_full[df_full[TARGET_COL] == 'High'].groupby('Location').size()
    loc_total = df_full.groupby('Location').size()
    loc_pct = (loc_high / loc_total * 100).sort_values(ascending=False)

    edu_high = df_full[df_full[TARGET_COL] == 'High'].groupby('Education_Level').size()
    edu_total = df_full.groupby('Education_Level').size()
    edu_pct = (edu_high / edu_total * 100).fillna(0).round(1).to_dict()
    for e in ["Bachelor", "Master", "PhD"]:
        if e not in edu_pct: edu_pct[e] = 0.0

    exec_phd = df_full[(df_full['Job_Title'] == 'Executive') & (df_full['Education_Level'] == 'PhD')]
    exec_phd_n = len(exec_phd)
    exec_phd_high_n = len(exec_phd[exec_phd[TARGET_COL] == 'High'])

    model_step = pipeline.named_steps["classifier"]
    preprocessor_step = pipeline.named_steps["preprocessor"]
    coefs = np.abs(model_step.coef_).mean(axis=0)
    feature_names = preprocessor_step.get_feature_names_out()

    feature_importance_raw = {}
    for name, coef in zip(feature_names, coefs):
        matched_base = None
        if name.startswith('num__'):
            matched_base = name.replace('num__', '')
        elif name.startswith('cat__'):
            cat_name = name.replace('cat__', '')
            for c in FEATURE_COLS:
                if cat_name.startswith(c):
                    matched_base = c
                    break
        if matched_base:
            feature_importance_raw[matched_base] = feature_importance_raw.get(matched_base, 0) + float(coef)

    total_importance = sum(feature_importance_raw.values())
    feature_importance_pct = {k: round((v / total_importance) * 100, 1) for k, v in sorted(feature_importance_raw.items(), key=lambda item: item[1], reverse=True)}

    stats_json = {
        "total_employees": total_clean,
        "mean_salary": int(df_full["Salary"].mean()),
        "median_salary": int(df_full["Salary"].median()),
        "avg_age": int(df_full["Age"].mean()),
        "avg_experience_years": round(float(df_full["Experience_Years"].mean()), 1),
        "departments": sorted(df_full["Department"].unique().tolist()),
        "avg_salary_by_department": {k: int(v) for k, v in avg_salaries.items()},
        "band_distribution": band_dist,
        "model_metrics": {
            "test_accuracy": round(float(test_acc), 3),
            "test_f1_weighted": round(float(test_f1), 3),
            "test_roc_auc_macro": round(float(test_roc), 3),
            "test_rows": len(X_test)
        },
        "feature_importance": feature_importance_pct,
        "insights": {
            "top_location_high_rate": {"location": str(loc_pct.index[0]), "pct": round(float(loc_pct.iloc[0]), 1)},
            "high_rate_by_education": edu_pct,
            "executive_phd_n": exec_phd_n,
            "executive_phd_high_rate": round((exec_phd_high_n / exec_phd_n * 100), 1) if exec_phd_n > 0 else 0
        }
    }

    with open(MODELS_DIR / "stats.json", "w") as f:
        json.dump(stats_json, f, indent=4)

    print(f"Saved real UI stats to {MODELS_DIR / 'stats.json'}")

if __name__ == "__main__":
    main()
