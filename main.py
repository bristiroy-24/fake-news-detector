import re
from pathlib import Path

import joblib
import nltk
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from pydantic import BaseModel
from spacy.lang.en.stop_words import STOP_WORDS as SPACY_STOPWORDS

BASE_DIR = Path(__file__).resolve().parent


for pkg in ("stopwords", "wordnet", "omw-1.4"):
    nltk.download(pkg, quiet=True)


stop_words = set(stopwords.words("english")) | SPACY_STOPWORDS
lemmatizer = WordNetLemmatizer()

contractions = {
    "i'm": "i am", "i've": "i have", "i'll": "i will", "i'd": "i would",
    "you're": "you are", "you've": "you have", "you'll": "you will", "you'd": "you would",
    "he's": "he is", "he'll": "he will", "he'd": "he would",
    "she's": "she is", "she'll": "she will", "she'd": "she would",
    "it's": "it is", "it'll": "it will",
    "we're": "we are", "we've": "we have", "we'll": "we will", "we'd": "we would",
    "they're": "they are", "they've": "they have", "they'll": "they will", "they'd": "they would",
    "that's": "that is", "that'll": "that will", "that'd": "that would",
    "who's": "who is", "who'll": "who will", "who'd": "who would",
    "what's": "what is", "what'll": "what will", "what'd": "what would",
    "where's": "where is", "when's": "when is", "why's": "why is", "how's": "how is",
    "isn't": "is not", "aren't": "are not", "wasn't": "was not", "weren't": "were not",
    "haven't": "have not", "hasn't": "has not", "hadn't": "had not",
    "won't": "will not", "wouldn't": "would not",
    "don't": "do not", "doesn't": "does not", "didn't": "did not",
    "can't": "cannot", "couldn't": "could not", "shouldn't": "should not",
    "mightn't": "might not", "mustn't": "must not",
    "let's": "let us", "there's": "there is", "there're": "there are", "here's": "here is",
}
contraction_pattern = re.compile(r"\b(" + "|".join(map(re.escape, contractions)) + r")\b")


def clean_text(text):
    
    text = text.lower()
    
    text = text.replace("’", "'").replace("‘", "'")
    text = contraction_pattern.sub(lambda m: contractions[m.group(0)], text)
    text = re.sub(r"[-()!?@#$%&*\"'\s]+", " ", text)
    text = re.sub(r"[^a-z0-9\s]", "", text)

    words = [lemmatizer.lemmatize(w) for w in text.split() if w not in stop_words]
    return " ".join(words)


model = joblib.load(BASE_DIR / "fake_news_model.pkl")

app = FastAPI(title="Fake News Detector")
app.mount("/static", StaticFiles(directory=BASE_DIR / "static"), name="static")

# lets the page work when opened with Live Server (Go Live) or as a file
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


class NewsInput(BaseModel):
    text: str


@app.get("/", include_in_schema=False)
def home():
    # no-cache so the browser always gets the latest version of the page
    return FileResponse(BASE_DIR / "static" / "index.html", headers={"Cache-Control": "no-cache"})



@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict(news: NewsInput):
    cleaned = clean_text(news.text[:20000])
    if not cleaned:
        raise HTTPException(status_code=400, detail="Not enough text to check. Try a longer article.")

    
    label = int(model.predict([cleaned])[0])

    
    
    score = None
    if hasattr(model, "decision_function"):
        score = round(abs(float(model.decision_function([cleaned])[0])), 3)

    return {
        "prediction": "Fake News" if label == 1 else "True News",
        "score": score,
        "words_used": len(cleaned.split()),
    }
