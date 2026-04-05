from __future__ import annotations

import sys
from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.settings import MODEL_DIR, PROCESSED_DATA_DIR

def train_sentiment():
    path = PROCESSED_DATA_DIR / "reviews_clean.csv"
    if not path.exists():
        print('reviews_clean.csv not found.')
        return
    df = pd.read_csv(path)
    X = df['review'].astype(str)
    y = df['sentiment']
    if len(df) < 2:
        print('Not enough rows for sentiment model.')
        return
    test_size = 0.2 if len(df) >= 5 else 0.5
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=42)
    pipe = Pipeline([
        ('tfidf', TfidfVectorizer(max_features=20000, ngram_range=(1,2), stop_words='english')),
        ('clf', LogisticRegression(max_iter=1000))
    ])
    pipe.fit(X_train, y_train)
    preds = pipe.predict(X_test)
    print(classification_report(y_test, preds, zero_division=0))
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipe, MODEL_DIR / 'sentiment_clf.pkl')
    print('Saved sentiment_clf.pkl')

if __name__ == '__main__':
    train_sentiment()
