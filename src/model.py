"""
model.py — loads the trained Pipeline once and exposes predict().

Because train.py saves the whole sklearn Pipeline (preprocessor +
classifier) as one artifact, this file has no encoding logic of its own —
it just hands a raw-feature DataFrame to pipeline.predict(). That's the
main benefit of the ColumnTransformer/Pipeline approach over manually
saving separate encoders.
"""

from pathlib import Path

import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "models" / "salary_pipeline.pkl"

FEATURE_COLS = [
    "Age",
    "Department",
    "Job_Title",
    "Experience_Years",
    "Education_Level",
    "Location",
]


class SalaryModel:
    def __init__(self) -> None:
        self.pipeline = joblib.load(MODEL_PATH)

    def predict(self, payload: dict) -> dict:
        row = {col: payload[col] for col in FEATURE_COLS}
        X = pd.DataFrame([row])[FEATURE_COLS]

        band = self.pipeline.predict(X)[0]
        proba = self.pipeline.predict_proba(X)[0]
        classes = self.pipeline.named_steps["classifier"].classes_

        return {
            "salary_band": str(band),
            "confidence": round(float(proba.max()), 4),
            "probabilities": {
                str(cls): round(float(p), 4) for cls, p in zip(classes, proba)
            },
        }


_model: SalaryModel | None = None


def get_model() -> SalaryModel:
    global _model
    if _model is None:
        _model = SalaryModel()
    return _model
