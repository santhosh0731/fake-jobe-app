"""
train.py  —  Train and save the fake-job detection model.
Run once before starting the Flask app:
    python train.py
Outputs:
    model/model.pkl
    model/vectorizer.pkl
"""

import os
import re
import pickle
import numpy as np
import pandas as pd
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, classification_report,
)
from sklearn.utils import resample

# ── NLTK data ──────────────────────────────────────────────────────────────
nltk.download("stopwords", quiet=True)
nltk.download("punkt", quiet=True)
nltk.download("punkt_tab", quiet=True)

# ── PATHS ──────────────────────────────────────────────────────────────────
BASE_DIR      = os.path.dirname(os.path.abspath(__file__))
DATASET_PATH  = r"C:\Users\sanmu\Downloads\archive (4)\fake_job_postings.csv"
MODEL_DIR     = os.path.join(BASE_DIR, "model")
MODEL_PATH    = os.path.join(MODEL_DIR, "model.pkl")
VECTORIZER_PATH = os.path.join(MODEL_DIR, "vectorizer.pkl")

os.makedirs(MODEL_DIR, exist_ok=True)

# ── TEXT HELPERS ───────────────────────────────────────────────────────────
TEXT_COLS = ["title", "company_profile", "description", "requirements", "benefits"]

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


# ── MAIN ───────────────────────────────────────────────────────────────────
def main():
    print("=" * 55)
    print("  Fake Job Detection — Model Training")
    print("=" * 55)

    # 1. Load
    print(f"\n[1/5] Loading dataset from: {DATASET_PATH}")
    df = pd.read_csv(DATASET_PATH)
    print(f"      Rows: {len(df):,}  |  Columns: {list(df.columns)}")

    for col in TEXT_COLS:
        if col in df.columns:
            df[col] = df[col].fillna("")

    # 2. Feature engineering
    print("[2/5] Building combined text feature...")
    df["combined_text"] = df.apply(combine_fields, axis=1)
    df["clean_text"]    = df["combined_text"].apply(preprocess)

    real_n = (df["fraudulent"] == 0).sum()
    fake_n = (df["fraudulent"] == 1).sum()
    print(f"      Real: {real_n:,}  |  Fake: {fake_n:,}")

    # 3. Balance classes
    print("[3/5] Balancing classes via upsampling...")
    df_real = df[df["fraudulent"] == 0]
    df_fake = df[df["fraudulent"] == 1]
    df_fake_up = resample(df_fake, replace=True,
                          n_samples=len(df_real), random_state=42)
    df_bal = pd.concat([df_real, df_fake_up]).sample(frac=1, random_state=42)

    X = df_bal["clean_text"]
    y = df_bal["fraudulent"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"      Train: {len(X_train):,}  |  Test: {len(X_test):,}")

    # 4. TF-IDF + Random Forest
    print("[4/5] Fitting TF-IDF vectorizer...")
    vectorizer = TfidfVectorizer(
        max_features=10_000,
        ngram_range=(1, 2),
        min_df=2,
        max_df=0.95,
        sublinear_tf=True,
    )
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec  = vectorizer.transform(X_test)

    print("      Training Random Forest (200 trees)...")
    clf = RandomForestClassifier(
        n_estimators=200,
        max_depth=20,
        min_samples_split=5,
        random_state=42,
        n_jobs=-1,
        class_weight="balanced",
    )
    clf.fit(X_train_vec, y_train)

    # 5. Evaluate
    print("[5/5] Evaluation on held-out test set:")
    y_pred = clf.predict(X_test_vec)
    print(f"\n  Accuracy : {accuracy_score(y_test, y_pred):.4f}")
    print(f"  Precision: {precision_score(y_test, y_pred):.4f}")
    print(f"  Recall   : {recall_score(y_test, y_pred):.4f}")
    print(f"  F1-score : {f1_score(y_test, y_pred):.4f}")
    print(f"\n  Confusion Matrix:\n{confusion_matrix(y_test, y_pred)}")
    print(f"\n  Classification Report:\n{classification_report(y_test, y_pred, target_names=['Real','Fake'])}")

    # Save
    with open(MODEL_PATH, "wb") as f:
        pickle.dump(clf, f)
    with open(VECTORIZER_PATH, "wb") as f:
        pickle.dump(vectorizer, f)

    print(f"\n  Model saved     → {MODEL_PATH}")
    print(f"  Vectorizer saved→ {VECTORIZER_PATH}")
    print("\nDone. You can now run:  python app.py\n")


if __name__ == "__main__":
    main()