from flask import Flask, render_template, request, jsonify
import joblib
import pandas as pd
import re

import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix

# =========================
# CREATE APP FIRST (IMPORTANT)
# =========================
app = Flask(__name__)

# =========================
# LOAD MODEL
# =========================
model = joblib.load("model/model.pkl")
vectorizer = joblib.load("model/vectorizer.pkl")

# =========================
# LOAD DATASET
# =========================
df = pd.read_csv("data/fake_job_postings.csv")
df = df.fillna('')

# =========================
# TEXT CLEANING
# =========================
def clean_text(text):
    text = text.lower()
    text = re.sub(r'\W', ' ', text)
    text = re.sub(r'\s+', ' ', text)
    return text

# =========================
# FRAUD KEYWORDS
# =========================
fake_keywords = ["earn fast", "no experience", "urgent hiring", "quick money", "work from home"]

# =========================
# ANALYSIS FUNCTION
# =========================
def analyze_job(text):
    cleaned = clean_text(text)
    vec = vectorizer.transform([cleaned])

    prediction = model.predict(vec)[0]
    prob = model.predict_proba(vec)[0]

    confidence = round(max(prob) * 100, 2)

    # Risk level
    if confidence > 75:
        risk = "High"
    elif confidence > 50:
        risk = "Medium"
    else:
        risk = "Low"

    # Reasons
    reasons = []

    for word in fake_keywords:
        if word in cleaned:
            reasons.append(f"Contains suspicious phrase: '{word}'")

    if len(text.split()) < 50:
        reasons.append("Job description is too short")

    result = "Fake Job" if prediction == 1 else "Real Job"

    return result, confidence, risk, reasons

# =========================
# HOME
# =========================
@app.route('/')
def home():
    return render_template("index.html")

# =========================
# LOAD SAMPLE FROM DATASET
# =========================
@app.route('/sample')
def sample():
    row = df.sample(1).iloc[0]
    text = str(row['title']) + " " + str(row['description']) + " " + str(row['requirements'])
    return jsonify({"text": text})

# =========================
# PREDICTION
# =========================
@app.route('/predict', methods=['POST'])
def predict():
    text = request.form.get('job_text', '').strip()

    if text == "":
        return render_template("index.html", error="Please enter or load a job description")

    result, confidence, risk, reasons = analyze_job(text)

    return render_template("index.html",
                           prediction=result,
                           confidence=confidence,
                           risk=risk,
                           reasons=reasons,
                           user_input=text)

# =========================
# DASHBOARD
# =========================
@app.route('/dashboard')
def dashboard():

    # -------- Job Distribution --------
    counts = df['fraudulent'].value_counts()
    fake_count = int(counts.get(1, 0))
    real_count = int(counts.get(0, 0))

    # -------- PIE CHART --------
    plt.figure()
    plt.pie([real_count, fake_count],
            labels=['Real Jobs', 'Fake Jobs'],
            autopct='%1.1f%%',
            colors=['green', 'red'])
    plt.title("Job Distribution")
    plt.savefig("static/pie.png")
    plt.close()

    # -------- CONFUSION MATRIX --------
    sample_df = df.sample(1000)

    X = sample_df['title'] + " " + sample_df['description']
    y_true = sample_df['fraudulent']

    X_vec = vectorizer.transform(X)
    y_pred = model.predict(X_vec)

    cm = confusion_matrix(y_true, y_pred)

    plt.figure()
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.title("Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.savefig("static/confusion.png")
    plt.close()

    # -------- KEYWORD ANALYSIS --------
    keywords = ["earn", "money", "urgent", "free", "home"]
    keyword_counts = []

    for word in keywords:
        count = df['description'].str.contains(word, case=False).sum()
        keyword_counts.append(int(count))

    return render_template("dashboard.html",
                           fake_count=fake_count,
                           real_count=real_count,
                           keywords=keywords,
                           keyword_counts=keyword_counts)

# =========================
# RUN APP
# =========================
if __name__ == "__main__":
    app.run(debug=True)