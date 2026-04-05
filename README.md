# StreamIQ

StreamIQ is a Streamlit-based entertainment analytics platform that brings multiple movie and media intelligence workflows into one polished local application.

The project combines a Streamlit frontend, a FastAPI backend, SQLite-based authentication, and local machine learning models so users can explore movie recommendations, review sentiment, popularity forecasting, anomaly detection, interactive charts, and natural-language assistant prompts from a single interface.

## What The Project Actually Includes

- A branded Streamlit frontend launched from `streamlit_app.py`
- A main UI layer in `src/app/streamlit_app.py`
- A FastAPI backend in `src/api/main.py`
- Local ML-backed workflows for:
  - movie recommendation
  - sentiment analysis
  - popularity prediction
  - anomaly detection
- A Smart Assistant experience in `src/app/assistant_features.py`
- An Insights dashboard with Plotly charts in `src/app/insights_features.py`
- SQLite user authentication, role handling, and persistent login sessions
- Training and smoke-test scripts under `scripts/`

## Main Capabilities

### Movie Recommendation

Suggests movies from local MovieLens-style data with support for:

- title-based recommendation
- genre-aware matching
- decade-aware prompts
- natural-language recommendation requests through the Smart Assistant

### Sentiment Analysis

Analyzes review text using a local trained sentiment model and returns:

- sentiment label
- confidence level
- confidence score when available

### Popularity Prediction

Estimates movie popularity using local model inputs such as:

- release year
- average rating
- primary genre

### Anomaly Detection

Detects unusual engagement behavior using local anomaly detection logic based on:

- like-to-view ratio
- comment-to-view ratio

### Insights / EDA Charts

Provides interactive analytics from current datasets, including:

- movie genre distribution
- movie count by decade
- ratings distribution
- top YouTube channels by views
- likes vs views chart samples

### Smart Assistant

Supports natural-language prompts for:

- recommendation requests
- sentiment analysis prompts
- popularity prediction prompts
- anomaly checks
- chart generation requests
- project summary / viva-style questions

## Tech Stack

- Python
- Streamlit
- FastAPI
- Pandas
- NumPy
- Scikit-learn
- Plotly
- Joblib
- Requests
- SQLite
- Uvicorn

## Repository Structure

```text
.
|-- streamlit_app.py
|-- README.md
|-- requirements.txt
|-- users.db
|-- data/
|   |-- raw/
|   `-- processed/
|-- models/
|   `-- trained artifacts (.pkl)
|-- scripts/
|   |-- train_all.py
|   `-- smoke_test.py
`-- src/
    |-- api/
    |   `-- main.py
    |-- app/
    |   |-- streamlit_app.py
    |   |-- assistant_features.py
    |   |-- insights_features.py
    |   |-- user_store.py
    |   |-- bg_video.py
    |   `-- assets/
    |-- data/
    |   `-- prepare.py
    |-- models/
    |   |-- sentiment.py
    |   |-- recommender.py
    |   |-- recommend_api.py
    |   |-- popularity.py
    |   `-- anomaly.py
    `-- settings.py
```

## Local Model And App Flow

The project is designed to run primarily from local processed data and local model artifacts.

General flow:

1. The Streamlit app handles login, theming, dashboards, and user interaction.
2. User actions call the FastAPI backend for prediction or recommendation endpoints.
3. The backend loads local serialized model artifacts from `models/`.
4. The frontend displays results in dashboard pages, assistant responses, or chart views.

Runtime module roles:

- `src/models/sentiment.py`
  trains the local sentiment model

- `src/models/recommender.py`
  trains the local recommendation artifact

- `src/models/recommend_api.py`
  serves movie recommendation lookup logic

- `src/models/popularity.py`
  trains the popularity prediction model

- `src/models/anomaly.py`
  trains and serves anomaly detection logic

## Datasets Expected By The Project

Place raw datasets inside `data/raw/`.

Expected files:

- `movielens_movies.csv`
- `movielens_ratings.csv`
- `imdb_reviews.csv`
- `youtube_trending.csv`

Processed datasets are generated into `data/processed/`.

The app can still run if trained artifacts already exist, but retraining needs the source datasets above.

## Setup

### 1. Create and activate a virtual environment

```powershell
python -m venv venv
venv\Scripts\activate
```

### 2. Install dependencies

```powershell
pip install -r requirements.txt
```

### 3. Optional environment variables

If you want email alerts, set:

```powershell
$env:STREAMIQ_SENDER_EMAIL="your-email@gmail.com"
$env:STREAMIQ_SENDER_APP_PASSWORD="your-app-password"
```

If these variables are not set, StreamIQ still works normally.

Optional admin overrides:

```powershell
$env:STREAMIQ_ADMIN_USERNAME="StreamIQ Admin"
$env:STREAMIQ_ADMIN_EMAIL="admin@streamiq.local"
$env:STREAMIQ_ADMIN_PASSWORD="Admin@123"
```

## Run The Project

### Start the backend

```powershell
uvicorn src.api.main:app --host 127.0.0.1 --port 8001
```

### Start the frontend

Open a second terminal and run:

```powershell
streamlit run streamlit_app.py
```

### Local URLs

- Frontend: [http://127.0.0.1:8501](http://127.0.0.1:8501)
- Backend health: [http://127.0.0.1:8001/health](http://127.0.0.1:8001/health)

## Example Prompts

- `Recommend 5 sci-fi movies from the 1990s`
- `Recommend movies like Interstellar`
- `Analyze sentiment: This movie was emotional and brilliant`
- `Predict popularity for a drama movie from 2022 with rating 4.3`
- `Detect anomaly for like ratio 0.02 and comment ratio 0.001`
- `Show me a chart of movie genres`
- `Summarize this project for viva in simple language`

## Training And Validation Scripts

### Train all local models

```powershell
python scripts/train_all.py
```

This script runs:

- dataset preparation
- sentiment model training
- recommendation model training
- popularity model training
- anomaly model training

### Run smoke test

```powershell
python scripts/smoke_test.py
```

This validates:

- API health
- sentiment prediction
- popularity prediction
- anomaly detection
- recommendation
- user authentication

## Authentication

StreamIQ includes SQLite-based authentication with:

- register and login
- admin and user roles
- block / unblock controls
- role updates
- refresh-safe session restore
- legacy plain-text password migration to hashed storage on successful login

Default admin account:

- Email: `admin@streamiq.local`
- Password: `Admin@123`

## API Endpoints

The FastAPI service includes:

- `GET /`
- `GET /health`
- `POST /predict_sentiment`
- `POST /predict_popularity`
- `POST /detect_anomaly`
- `GET /recommend`

## Screenshots

Suggested sections for repository screenshots:

- Login page
- User dashboard
- Smart Assistant page
- Insights page
- Admin dashboard

You can add screenshots later under a `media/` folder if you want the README to look even stronger on GitHub.

## Important Notes Before Pushing Publicly

- Large datasets should stay out of Git.
- Review the repository before publishing to ensure no secret values are hardcoded.
- Keep any email credentials in environment variables only.
- Re-run training or smoke tests if you want updated demo verification before submission.

## Future Improvement Ideas

- add a `.env.example`
- add unit tests for assistant parsing and API routes
- add dataset download/setup instructions
- improve recommendation ranking further
- add watchlist / favorites features
- add deployment instructions for Render or Streamlit Community Cloud
- add screenshots and badges for a stronger GitHub presentation

## Summary

In one line:

StreamIQ is a full-stack entertainment intelligence project that combines Streamlit, FastAPI, local ML models, analytics, authentication, and a smart assistant into one runnable movie analytics platform.
