"""
app.py  —  Flask web server for Fake Job Detection.
Run after training:
    python app.py
"""

import os
import re
import pickle
import numpy as np
import pandas as pd
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from flask import Flask, request, jsonify, render_template

nltk.download("stopwords", quiet=True)
nltk.download("punkt", quiet=True)
nltk.download("punkt_tab", quiet=True)

# ── PATHS ──────────────────────────────────────────────────────────────────
BASE_DIR        = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH      = os.path.join(BASE_DIR, "model", "model.pkl")
VECTORIZER_PATH = os.path.join(BASE_DIR, "model", "vectorizer.pkl")
DATASET_PATH    = os.path.join(BASE_DIR, "data", "fake_job_postings.csv")

app = Flask(__name__)

# ── SUSPICIOUS KEYWORDS ────────────────────────────────────────────────────
SUSPICIOUS_KEYWORDS = [
    "earn money", "work from home", "no experience needed",
    "urgent hiring", "easy money", "make money fast",
    "be your own boss", "limited positions", "apply now",
    "guaranteed income", "weekly pay", "no interview",
    "immediate start", "uncapped earnings", "multi-level",
    "data entry", "envelope stuffing", "wire transfer",
]

TEXT_COLS = ["title", "company_profile", "description", "requirements", "benefits"]


# ── TEXT HELPERS ───────────────────────────────────────────────────────────
def combine_fields(row) -> str:
    parts = []
    for col in TEXT_COLS:
        val = row.get(col, "")
        if isinstance(val, str) and val.strip():
            parts.append(val.strip())
    return " ".join(parts)


def preprocess(text: str) -> str:
    if not isinstance(text, str):
        text = ""
    text = text.lower()
    text = re.sub(r"http\S+|www\S+", " ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    stop = set(stopwords.words("english"))
    tokens = word_tokenize(text)
    return " ".join(t for t in tokens if t not in stop and len(t) > 2)


# ── LOAD MODEL ─────────────────────────────────────────────────────────────
def load_model():
    if not os.path.exists(MODEL_PATH) or not os.path.exists(VECTORIZER_PATH):
        raise FileNotFoundError(
            "Model files not found. Please run  python train.py  first."
        )
    with open(MODEL_PATH, "rb") as f:
        clf = pickle.load(f)
    with open(VECTORIZER_PATH, "rb") as f:
        vectorizer = pickle.load(f)
    print("[INFO] Model loaded successfully.")
    return clf, vectorizer


model, vectorizer = load_model()


# ── PREDICTION HELPERS ─────────────────────────────────────────────────────
def get_risk_level(confidence: float, prediction: int) -> str:
    if prediction == 0:
        return "Low"
    if confidence >= 0.85:
        return "High"
    if confidence >= 0.60:
        return "Medium"
    return "Low"


def get_explanation(raw_text: str, prediction: int, confidence: float) -> list:
    reasons = []
    text_lower = raw_text.lower()
    word_count = len(raw_text.split())

    if prediction == 1:  # Fake
        if word_count < 50:
            reasons.append("Very short description — fewer than 50 words")
        for kw in SUSPICIOUS_KEYWORDS:
            if kw in text_lower:
                reasons.append(f'Suspicious phrase detected: "{kw}"')
        if not re.search(r"\b(experience|qualification|degree|skill|education)\b", text_lower):
            reasons.append("No mention of required qualifications or skills")
        if not re.search(r"\b(salary|compensation|pay|ctc|benefits|package)\b", text_lower):
            reasons.append("No salary or compensation details provided")
        if confidence >= 0.85:
            reasons.append("High-confidence fraud signal from the model")
    else:  # Real
        if word_count >= 100:
            reasons.append(f"Detailed description ({word_count} words)")
        if re.search(r"\b(experience|qualification|degree|skill)\b", text_lower):
            reasons.append("Specifies required qualifications or skills")
        if re.search(r"\b(salary|compensation|pay|benefits)\b", text_lower):
            reasons.append("Includes compensation or benefits information")
        reasons.append("Professional language and structured format detected")

    return reasons[:4]


# ── ROUTES ─────────────────────────────────────────────────────────────────
@app.route("/")
def index():
    return render_template("index.html")


@app.route("/dashboard")
def dashboard():
    return render_template("dashboard.html")


@app.route("/predict", methods=["POST"])
def predict():
    """
    POST  { "text": "<job description>" }
    →     { "prediction", "confidence", "risk_level", "reasons" }
    """
    data = request.get_json(force=True)
    raw_text = data.get("text", "").strip()

    if not raw_text:
        return jsonify({"error": "No text provided"}), 400

    clean   = preprocess(raw_text)
    vec     = vectorizer.transform([clean])
    pred    = int(model.predict(vec)[0])
    proba   = model.predict_proba(vec)[0]
    conf    = float(np.max(proba))

    return jsonify({
        "prediction": "Fake Job" if pred == 1 else "Real Job",
        "confidence": round(conf * 100, 1),
        "risk_level": get_risk_level(conf, pred),
        "reasons":    get_explanation(raw_text, pred, conf),
    })


@app.route("/sample")
def sample():
    """Return a random posting from the dataset for demo use."""
    if not os.path.exists(DATASET_PATH):
        return jsonify({"error": "Dataset not found at data/fake_job_postings.csv"}), 404

    df = pd.read_csv(DATASET_PATH)
    for col in TEXT_COLS:
        if col in df.columns:
            df[col] = df[col].fillna("")

    row   = df.sample(1).iloc[0]
    text  = combine_fields(row)
    label = "Fake Job" if int(row.get("fraudulent", 0)) == 1 else "Real Job"
    return jsonify({"text": text, "actual_label": label})


@app.route("/dashboard-data")
def dashboard_data():
    """Aggregated stats for the dashboard charts."""
    if not os.path.exists(DATASET_PATH):
        return jsonify({"error": "Dataset not found"}), 404

    df = pd.read_csv(DATASET_PATH)
    for col in TEXT_COLS:
        if col in df.columns:
            df[col] = df[col].fillna("")

    total      = len(df)
    fake_count = int(df["fraudulent"].sum())
    real_count = total - fake_count

    all_text = " ".join(df.apply(combine_fields, axis=1)).lower()
    kw_counts = {kw: all_text.count(kw) for kw in SUSPICIOUS_KEYWORDS}
    top_kw = sorted(kw_counts.items(), key=lambda x: x[1], reverse=True)[:10]

    # Employment type breakdown (if column exists)
    emp_breakdown = []
    if "employment_type" in df.columns:
        counts = df["employment_type"].fillna("Unknown").value_counts().head(6)
        emp_breakdown = [{"type": k, "count": int(v)} for k, v in counts.items()]

    return jsonify({
        "total":         total,
        "real":          real_count,
        "fake":          fake_count,
        "fake_pct":      round(fake_count / total * 100, 1),
        "top_keywords":  [{"keyword": k, "count": c} for k, c in top_kw],
        "employment_breakdown": emp_breakdown,
    })


# ── ENTRY POINT ────────────────────────────────────────────────────────────
if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)