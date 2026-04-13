import pandas as pd
import numpy as np
import joblib
import re

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# =========================
# 1. Load Dataset
# =========================
print("📂 Loading dataset...")
df = pd.read_csv("data/fake_job_postings.csv")

# =========================
# 2. Data Preprocessing
# =========================
print("🧹 Cleaning data...")

# Fill missing values
df = df.fillna('')

# Combine important text columns
df['text'] = (
    df['title'] + " " +
    df['description'] + " " +
    df['requirements'] + " " +
    df['company_profile']
)

# Text cleaning function
def clean_text(text):
    text = text.lower()
    text = re.sub(r'\W', ' ', text)   # remove special characters
    text = re.sub(r'\s+', ' ', text)  # remove extra spaces
    return text

df['text'] = df['text'].apply(clean_text)

# =========================
# 3. Features & Target
# =========================
X = df['text']
y = df['fraudulent']

# =========================
# 4. Text Vectorization
# =========================
print("🔢 Converting text to numerical features...")

vectorizer = TfidfVectorizer(max_features=5000)
X_vec = vectorizer.fit_transform(X)

# =========================
# 5. Train-Test Split
# =========================
X_train, X_test, y_train, y_test = train_test_split(
    X_vec, y, test_size=0.2, random_state=42
)

# =========================
# 6. Model Training
# =========================
print("🤖 Training model...")

model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# =========================
# 7. Model Evaluation
# =========================
print("📊 Evaluating model...")

y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)

print("\n✅ Model Performance:")
print("Accuracy:", accuracy)
print("\nClassification Report:\n", classification_report(y_test, y_pred))
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))

# =========================
# 8. Save Model & Vectorizer
# =========================
print("💾 Saving model...")

joblib.dump(model, "model/model.pkl")
joblib.dump(vectorizer, "model/vectorizer.pkl")

print("\n🎉 Training completed successfully!")