"""
Trains the fake news model and saves it as fake_news_model.pkl.

Dataset: ISOT Fake and Real News (Kaggle: clmentbisaillon/fake-and-real-news-dataset)
Put Fake.csv and True.csv in the data/ folder, then run:
    venv/Scripts/python train.py
"""
import json
import re
import shutil
import time
from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from main import clean_text  # same cleaning as the app, so training and predictions match

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
MODEL_PATH = BASE_DIR / "fake_news_model.pkl"

fake = pd.read_csv(DATA_DIR / "Fake.csv")
real = pd.read_csv(DATA_DIR / "True.csv")
fake["label"] = 1
real["label"] = 0
df = pd.concat([fake, real], ignore_index=True)
print(f"loaded {len(fake)} fake + {len(real)} real = {len(df)} articles")

# every real article starts with a dateline like "WASHINGTON (Reuters) - ".
# the old model learned to spot that instead of the actual writing, so strip it
df["text"] = df["text"].astype(str).str.replace(r"^.{0,120}?\(Reuters\)\s*-\s*", "", regex=True)

df["full"] = df["title"].astype(str) + " " + df["text"].astype(str)
df = df.drop_duplicates(subset="full")
df = df[df["full"].str.strip().str.len() > 20]
print(f"after removing duplicates and empty rows: {len(df)}")

start = time.time()
df["clean"] = df["full"].apply(clean_text)
df = df[df["clean"].str.len() > 0]
print(f"cleaned text in {time.time() - start:.0f}s")

X_train, X_test, y_train, y_test = train_test_split(
    df["clean"], df["label"], test_size=0.2, random_state=42, stratify=df["label"]
)

model = Pipeline([
    ("tfidf", TfidfVectorizer()),
    ("clf", LinearSVC(C=1.0)),
])
model.fit(X_train, y_train)

pred = model.predict(X_test)
acc = accuracy_score(y_test, pred)
report = classification_report(y_test, pred, target_names=["real", "fake"], digits=4, output_dict=True)
cm = confusion_matrix(y_test, pred, labels=[0, 1])

print(f"\naccuracy: {acc:.4f}")
print(classification_report(y_test, pred, target_names=["real", "fake"], digits=4))
print("confusion matrix (rows = actual real/fake, cols = predicted real/fake):")
print(cm)

# keep the previous model just in case
if MODEL_PATH.exists():
    shutil.copy(MODEL_PATH, BASE_DIR / "fake_news_model_old.pkl")
joblib.dump(model, MODEL_PATH)

with open(BASE_DIR / "metrics.json", "w") as f:
    json.dump({
        "articles_total": int(len(df)),
        "fake": int((df["label"] == 1).sum()),
        "real": int((df["label"] == 0).sum()),
        "train_size": int(len(X_train)),
        "test_size": int(len(X_test)),
        "vocabulary": len(model.named_steps["tfidf"].vocabulary_),
        "accuracy": acc,
        "report": report,
        "confusion_matrix": cm.tolist(),
    }, f, indent=2)

print("\nsaved model to", MODEL_PATH.name, "and scores to metrics.json")
