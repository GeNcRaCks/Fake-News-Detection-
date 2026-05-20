"""
Model Training Script
Trains a Logistic Regression classifier on the Kaggle Fake & Real News Dataset.

Usage:
    python train_model.py

Expects:
    data/True.csv  - Real news articles
    data/Fake.csv  - Fake news articles

Outputs:
    model.pkl      - Trained Logistic Regression model
    vectorizer.pkl - Fitted TF-IDF vectorizer
"""

import os
import sys
import time
import pandas as pd
import numpy as np
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from utils.preprocess import clean_text


def load_dataset():
    """Load and combine the True and Fake news CSV files."""
    data_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data')
    
    true_path = os.path.join(data_dir, 'True.csv')
    fake_path = os.path.join(data_dir, 'Fake.csv')
    
    # Check for case-insensitive file names
    if not os.path.exists(true_path):
        # Try lowercase
        true_path = os.path.join(data_dir, 'true.csv')
    if not os.path.exists(fake_path):
        fake_path = os.path.join(data_dir, 'fake.csv')
    
    if not os.path.exists(true_path):
        print("ERROR: True.csv not found in data/ folder!")
        print(f"  Looked in: {data_dir}")
        sys.exit(1)
    
    if not os.path.exists(fake_path):
        print("ERROR: Fake.csv not found in data/ folder!")
        print(f"  Looked in: {data_dir}")
        sys.exit(1)
    
    print("Loading datasets...")
    
    # Load CSVs
    df_true = pd.read_csv(true_path)
    df_fake = pd.read_csv(fake_path)
    
    print(f"  Real news articles: {len(df_true):,}")
    print(f"  Fake news articles: {len(df_fake):,}")
    
    # Add labels: 1 = REAL, 0 = FAKE
    df_true['label'] = 1
    df_fake['label'] = 0
    
    # Combine datasets
    df = pd.concat([df_true, df_fake], ignore_index=True)
    
    # Combine title + text for better prediction
    df['content'] = df['title'].fillna('') + ' ' + df['text'].fillna('')
    
    # Remove duplicates
    initial_count = len(df)
    df = df.drop_duplicates(subset=['content'])
    duplicates_removed = initial_count - len(df)
    if duplicates_removed > 0:
        print(f"  Removed {duplicates_removed:,} duplicate articles")
    
    # Remove null/empty content
    df = df[df['content'].str.strip().str.len() > 10]
    
    print(f"  Total articles after cleaning: {len(df):,}")
    
    return df


def preprocess_dataset(df):
    """Apply text preprocessing to all articles."""
    print("\nPreprocessing text (this may take a few minutes)...")
    
    total = len(df)
    cleaned_texts = []
    
    start_time = time.time()
    
    for i, text in enumerate(df['content']):
        cleaned = clean_text(text)
        cleaned_texts.append(cleaned)
        
        # Progress indicator
        if (i + 1) % 5000 == 0 or (i + 1) == total:
            elapsed = time.time() - start_time
            rate = (i + 1) / elapsed
            remaining = (total - i - 1) / rate if rate > 0 else 0
            print(f"  Processed {i + 1:,}/{total:,} articles "
                  f"({(i + 1) / total * 100:.1f}%) "
                  f"- ETA: {remaining:.0f}s")
    
    df['cleaned'] = cleaned_texts
    
    # Remove any articles that became empty after cleaning
    df = df[df['cleaned'].str.strip().str.len() > 0]
    
    elapsed = time.time() - start_time
    print(f"  Preprocessing complete in {elapsed:.1f}s")
    
    return df


def train_model(df):
    """Train TF-IDF + Logistic Regression pipeline."""
    print("\n" + "=" * 60)
    print("TRAINING MODEL")
    print("=" * 60)
    
    X = df['cleaned']
    y = df['label']
    
    # Split data (80% train, 20% test)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    print(f"\n  Training set: {len(X_train):,} articles")
    print(f"  Test set:     {len(X_test):,} articles")
    
    # TF-IDF Vectorization
    print("\n  Fitting TF-IDF Vectorizer...")
    vectorizer = TfidfVectorizer(
        max_features=50000,
        ngram_range=(1, 2),   # Unigrams + bigrams
        min_df=2,              # Ignore very rare words
        max_df=0.95,           # Ignore very common words
        sublinear_tf=True,     # Apply sublinear TF scaling
    )
    
    start_time = time.time()
    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_test_tfidf = vectorizer.transform(X_test)
    print(f"  TF-IDF complete in {time.time() - start_time:.1f}s")
    print(f"  Vocabulary size: {len(vectorizer.vocabulary_):,} features")
    
    # Train Logistic Regression
    print("\n  Training Logistic Regression...")
    model = LogisticRegression(
        C=1.0,
        max_iter=1000,
        solver='lbfgs',
        n_jobs=-1,
        random_state=42,
    )
    
    start_time = time.time()
    model.fit(X_train_tfidf, y_train)
    print(f"  Training complete in {time.time() - start_time:.1f}s")
    
    # Evaluate
    print("\n" + "=" * 60)
    print("MODEL EVALUATION")
    print("=" * 60)
    
    y_pred = model.predict(X_test_tfidf)
    accuracy = accuracy_score(y_test, y_pred)
    
    print(f"\n  Accuracy: {accuracy * 100:.2f}%")
    print(f"\n  Classification Report:")
    print("  " + "-" * 50)
    
    report = classification_report(y_test, y_pred, target_names=['FAKE', 'REAL'])
    for line in report.split('\n'):
        print(f"  {line}")
    
    print(f"\n  Confusion Matrix:")
    cm = confusion_matrix(y_test, y_pred)
    print(f"                 Predicted")
    print(f"                 FAKE    REAL")
    print(f"  Actual FAKE  [{cm[0][0]:>6}  {cm[0][1]:>6}]")
    print(f"  Actual REAL  [{cm[1][0]:>6}  {cm[1][1]:>6}]")
    
    return model, vectorizer, accuracy


def save_artifacts(model, vectorizer):
    """Save trained model and vectorizer to disk."""
    base_dir = os.path.dirname(os.path.abspath(__file__))
    
    model_path = os.path.join(base_dir, 'model.pkl')
    vectorizer_path = os.path.join(base_dir, 'vectorizer.pkl')
    
    print("\n  Saving model...")
    joblib.dump(model, model_path)
    model_size = os.path.getsize(model_path) / (1024 * 1024)
    print(f"  Saved: model.pkl ({model_size:.1f} MB)")
    
    print("  Saving vectorizer...")
    joblib.dump(vectorizer, vectorizer_path)
    vec_size = os.path.getsize(vectorizer_path) / (1024 * 1024)
    print(f"  Saved: vectorizer.pkl ({vec_size:.1f} MB)")


def main():
    """Main training pipeline."""
    print("=" * 60)
    print("  FAKE NEWS DETECTION - MODEL TRAINING")
    print("=" * 60)
    
    total_start = time.time()
    
    # Step 1: Load dataset
    df = load_dataset()
    
    # Step 2: Preprocess
    df = preprocess_dataset(df)
    
    # Step 3: Train
    model, vectorizer, accuracy = train_model(df)
    
    # Step 4: Save
    save_artifacts(model, vectorizer)
    
    total_elapsed = time.time() - total_start
    
    print("\n" + "=" * 60)
    print("  TRAINING COMPLETE!")
    print("=" * 60)
    print(f"  Total time: {total_elapsed:.1f}s ({total_elapsed / 60:.1f} min)")
    print(f"  Accuracy:   {accuracy * 100:.2f}%")
    print(f"\n  You can now run the app with: python app.py")
    print("=" * 60)


if __name__ == '__main__':
    main()
