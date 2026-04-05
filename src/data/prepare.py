from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.settings import PROCESSED_DATA_DIR, RAW_DATA_DIR


PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)


def prepare_movielens(ratings_file='movielens_ratings.csv', movies_file='movielens_movies.csv'):
    ratings_path = RAW_DATA_DIR / ratings_file
    movies_path = RAW_DATA_DIR / movies_file
    if not ratings_path.exists() or not movies_path.exists():
        print('MovieLens files not found in data/raw/.')
        return
    ratings = pd.read_csv(ratings_path)
    movies = pd.read_csv(movies_path)
    ratings = ratings.dropna(subset=['userId', 'movieId', 'rating'])
    movies['title'] = movies['title'].astype(str)
    ratings.to_csv(PROCESSED_DATA_DIR / 'ratings_clean.csv', index=False)
    movies.to_csv(PROCESSED_DATA_DIR / 'movies_clean.csv', index=False)
    print('Prepared movielens -> data/processed/')

def prepare_imdb_reviews(imdb_file='imdb_reviews.csv'):
    path = RAW_DATA_DIR / imdb_file
    if not path.exists():
        print('IMDb reviews file not found.')
        return
    df = pd.read_csv(path)
    df = df.dropna(subset=['review', 'sentiment'])
    df['review'] = df['review'].astype(str)
    df.to_csv(PROCESSED_DATA_DIR / 'reviews_clean.csv', index=False)
    print('Prepared imdb reviews -> data/processed/')

def prepare_youtube(youtube_file='youtube_trending.csv'):
    path = RAW_DATA_DIR / youtube_file
    if not path.exists():
        print('YouTube trending file not found.')
        return
    df = pd.read_csv(path)
    df.to_csv(PROCESSED_DATA_DIR / 'youtube_trending_clean.csv', index=False)
    print('Prepared youtube trending -> data/processed/')

if __name__ == '__main__':
    prepare_movielens()
    prepare_imdb_reviews()
    prepare_youtube()
