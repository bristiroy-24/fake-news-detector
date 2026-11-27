"""
Checks the accuracy of the saved model (fake_news_model.pkl) without retraining it.

It rebuilds exactly the same 20% test set that train.py used (same cleaning,
same random seed 42), asks the saved model to predict every test article,
and compares the predictions with the real labels from the dataset.

Run:  venv/Scripts/python evaluate.py
"""
import time
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

from main import clean_text

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"

print("Dataset files:")
print("  ", DATA_DIR / "Fake.csv")
print("  ", DATA_DIR / "True.csv")

fake = pd.read_csv(DATA_DIR / "Fake.csv")
real = pd.read_csv(DATA_DIR / "True.csv")
fake["label"] = 1
real["label"] = 0
df = pd.concat([fake, real], ignore_index=True)
print(f"\nLoaded {len(fake)} fake + {len(real)} real = {len(df)} articles")

# same steps as train.py, so we get the exact same test set
df["text"] = df["text"].astype(str).str.replace(r"^.{0,120}?\(Reuters\)\s*-\s*", "", regex=True)
df["full"] = df["title"].astype(str) + " " + df["text"].astype(str)
df = df.drop_duplicates(subset="full")
df = df[df["full"].str.strip().str.len() > 20]
print(f"After removing duplicates and empty rows: {len(df)}")

print("Cleaning text (takes about a minute)...")
start = time.time()
df["clean"] = df["full"].apply(clean_text)
df = df[df["clean"].str.len() > 0]
print(f"Done in {time.time() - start:.0f}s")

X_train, X_test, y_train, y_test, idx_train, idx_test = train_test_split(
    df["clean"], df["label"], df.index, test_size=0.2, random_state=42, stratify=df["label"]
)
print(f"\nTraining set: {len(X_train)} articles (the model learned from these)")
print(f"Test set:     {len(X_test)} articles (the model has NEVER seen these)")

model = joblib.load(BASE_DIR / "fake_news_model.pkl")
pred = model.predict(X_test)

correct = int((pred == y_test.values).sum())
print(f"\nCorrect predictions: {correct} out of {len(y_test)}")
print(f"Accuracy = {correct} / {len(y_test)} = {accuracy_score(y_test, pred) * 100:.2f}%")

print("\n" + classification_report(y_test, pred, target_names=["real", "fake"], digits=4))
cm = confusion_matrix(y_test, pred, labels=[0, 1])
print("Confusion matrix:")
print(f"                 predicted real   predicted fake")
print(f"  actual real    {cm[0][0]:>14}   {cm[0][1]:>14}")
print(f"  actual fake    {cm[1][0]:>14}   {cm[1][1]:>14}")

# show a few real examples from the test set, including mistakes
print("\nSome test articles:")
test = df.loc[idx_test].assign(pred=pred)
names = {0: "REAL", 1: "FAKE"}
for _, row in pd.concat([test[test.label == test.pred].head(3), test[test.label != test.pred].head(3)]).iterrows():
    mark = "correct" if row.label == row.pred else "WRONG  "
    print(f"  [{mark}] actual {names[row.label]}, predicted {names[row.pred]}: {row.title[:70]}")
