# Fake News Detector

A small web app that tells you whether a news article looks fake or real. You paste the text (or upload a screenshot of the article) and it gives a verdict.

The model is a TF-IDF + LinearSVC pipeline trained with scikit-learn, and the backend is FastAPI.

## How it works

1. The text is cleaned the same way as during training: lowercase, expand contractions ("don't" -> "do not"), remove symbols, drop stopwords, lemmatize.
2. The cleaned text goes into the saved pipeline (`fake_news_model.pkl`), which predicts fake or real.
3. For images, OCR runs in the browser with Tesseract.js, so nothing extra has to be installed on the server. The extracted text is then sent to the same `/predict` endpoint.

## Files

```
main.py               backend: text cleaning + /predict endpoint
fake_news_model.pkl   trained model
requirements.txt
static/index.html     frontend (plain HTML/CSS/JS)
```

## Running it

Needs Python 3.10, 3.11 or 3.12 (some of the pinned packages don't have builds for 3.13 yet). I used 3.12.

```bash
python -m venv venv
venv\Scripts\activate        # on Mac/Linux: source venv/bin/activate
pip install -r requirements.txt
uvicorn main:app --reload
```

Then open http://127.0.0.1:8000

Shortcuts on Windows:
- Double-click `run.bat`. It sets up the venv the first time and opens the browser.
- In VS Code / Kiro: `Ctrl+Shift+B` runs the server (task in `.vscode/tasks.json`), or press `F5` to run it with the debugger.

The first start takes a bit longer because NLTK downloads its stopword and wordnet data.

Note: keep scikit-learn at the version in requirements.txt. The model was saved with 1.6.1 and might not load (or might behave differently) with another version.

## Training and checking the model

The dataset is the ISOT Fake and Real News dataset from Kaggle
(https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset).
Put `Fake.csv` and `True.csv` in a `data/` folder.

```bash
venv\Scripts\python train.py      # trains the model, 80/20 split, saves fake_news_model.pkl + metrics.json
venv\Scripts\python evaluate.py   # re-checks the saved model on the same test set (no retraining)
```

Current model: 98.38% accuracy on 7,821 test articles (7,694 correct).

## API

`POST /predict`

```json
{ "text": "article text here" }
```

returns

```json
{ "prediction": "Fake News", "score": 1.248, "words_used": 14 }
```

`prediction` is `"Fake News"` or `"True News"`. `score` is how far the text is from the SVM decision boundary. It's not a probability, but a bigger number means the model is more sure (the page shows under 0.5 as low confidence and above 1.5 as high). If the text is empty after cleaning you get a 400 with an error message.

There's also `GET /health`, which the page uses to show the "model online" dot.

The image tab loads Tesseract.js from a CDN, so OCR needs an internet connection (text checking works offline).

The page also keeps your last checks in the browser (localStorage) and shows a small fake/real count in the sidebar.

## Limitations

- It only looks at the words used, it doesn't fact-check anything. A real article written in a sensational style can still get flagged.
- It was trained on English news, so other languages won't work well.
- OCR quality depends a lot on the image. Blurry photos give bad text and so bad predictions.
