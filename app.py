import json
import os
from pathlib import Path
from flask import Flask, jsonify, render_template, request
from src.model import get_model

app = Flask(__name__)

DEPARTMENTS = ["Engineering", "Finance", "HR", "Marketing", "Product", "Sales"]
JOB_TITLES = ["Analyst", "Engineer", "Executive", "Intern", "Manager"]
EDUCATION_LEVELS = ["Bachelor", "Master", "PhD"]
LOCATIONS = ["Austin", "Chicago", "New York", "San Francisco", "Seattle"]

REQUIRED_FIELDS = [
    "Age", "Department", "Job_Title", "Experience_Years",
    "Education_Level", "Location",
]

def load_stats():
    stats_path = Path("models/stats.json")
    if stats_path.exists():
        with open(stats_path, "r") as f:
            return json.load(f)
    return {}

APP_STATS = load_stats()

@app.route("/")
def index():
    stats = load_stats() if app.debug else APP_STATS
    return render_template(
        "index.html",
        departments=DEPARTMENTS,
        job_titles=JOB_TITLES,
        education_levels=EDUCATION_LEVELS,
        locations=LOCATIONS,
        stats=stats
    )

@app.route("/predict", methods=["POST"])
def predict():
    payload = request.get_json(silent=True) or request.form.to_dict()
    missing = [f for f in REQUIRED_FIELDS if f not in payload]
    if missing:
        return jsonify({"error": f"Missing fields: {', '.join(missing)}"}), 400
    try:
        payload["Age"] = int(payload["Age"])
        payload["Experience_Years"] = int(payload["Experience_Years"])
    except (TypeError, ValueError):
        return jsonify({"error": "Age and Experience_Years must be numeric"}), 400
    if not Path("models/salary_pipeline.pkl").exists():
        return jsonify({
            "error": "Model not found. Run `uv run python src/train.py` first."
        }), 503
    model = get_model()
    result = model.predict(payload)
    return jsonify(result)

@app.route("/healthz")
def healthz():
    return jsonify({"status": "ok"})


@app.route("/stats", methods=["GET"])
def stats():
    # Return the live dataset metrics and model insights
    return jsonify(APP_STATS)

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)
