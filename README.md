# 🔍 VerifyAI — Fake News Detection System

AI-powered web application that detects fake news using Machine Learning and provides evidence from trusted news sources.

## Features

- **ML Prediction** — Logistic Regression trained on 65K+ articles (92-96% accuracy)
- **Confidence Score** — Probability-based confidence percentage
- **NewsAPI Integration** — Real-time related article fetching
- **Trusted Source Filter** — BBC, Reuters, Dawn, CNN, AP News, and more
- **AI Explainability** — Shows which words influenced the prediction
- **Credibility Analysis** — Readability scoring + clickbait detection
- **Dark/Light Mode** — Toggle with persistent preference
- **Search History** — Past queries saved locally
- **Responsive Design** — Works on desktop and mobile

## Tech Stack

| Component | Technology |
|-----------|-----------|
| Backend | Python, Flask |
| ML | scikit-learn (TF-IDF + Logistic Regression) |
| NLP | NLTK |
| API | NewsAPI |
| Frontend | HTML5, CSS3, Bootstrap 5, Vanilla JS |
| Dataset | Kaggle Fake & Real News Dataset |

## Setup

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Place Dataset
Download from: https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset

Place `True.csv` and `Fake.csv` in the `data/` folder.

### 3. Train Model
```bash
python train_model.py
```

### 4. Configure API Key
Edit `.env` and add your NewsAPI key:
```
NEWS_API_KEY=your_key_here
```

### 5. Run
```bash
python app.py
```

Open http://localhost:5000

## Project Structure

```
├── app.py              # Flask application
├── train_model.py      # ML training script
├── model.pkl           # Trained model (generated)
├── vectorizer.pkl      # TF-IDF vectorizer (generated)
├── requirements.txt    # Dependencies
├── .env                # API key config
├── data/               # Dataset CSVs
├── templates/          # HTML templates
├── static/css/         # Stylesheets
├── static/js/          # Frontend JavaScript
└── utils/              # Backend utility modules
```

## License

MIT
