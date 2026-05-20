"""
Prediction Engine Module
Loads trained model and vectorizer, performs predictions with explainability.
"""

import os
import joblib
import numpy as np

# Paths to saved model artifacts
_BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_MODEL_PATH = os.path.join(_BASE_DIR, 'model.pkl')
_VECTORIZER_PATH = os.path.join(_BASE_DIR, 'vectorizer.pkl')

# Singleton model instances
_model = None
_vectorizer = None


def load_model():
    """Load the trained model and vectorizer into memory (singleton)."""
    global _model, _vectorizer
    
    if _model is not None and _vectorizer is not None:
        return True
    
    if not os.path.exists(_MODEL_PATH):
        raise FileNotFoundError(
            f"Model file not found at {_MODEL_PATH}. "
            "Please run 'python train_model.py' first."
        )
    
    if not os.path.exists(_VECTORIZER_PATH):
        raise FileNotFoundError(
            f"Vectorizer file not found at {_VECTORIZER_PATH}. "
            "Please run 'python train_model.py' first."
        )
    
    _model = joblib.load(_MODEL_PATH)
    _vectorizer = joblib.load(_VECTORIZER_PATH)
    return True


def predict(cleaned_text):
    """
    Predict whether text is FAKE or REAL.
    
    Args:
        cleaned_text (str): Preprocessed text from preprocess.clean_text()
        
    Returns:
        dict: {
            'prediction': 'FAKE' or 'REAL',
            'confidence': float (0-100),
            'fake_probability': float (0-100),
            'real_probability': float (0-100),
        }
    """
    load_model()
    
    # Vectorize the text
    text_vector = _vectorizer.transform([cleaned_text])
    
    # Get raw decision score (distance from hyperplane)
    z = _model.decision_function(text_vector)[0]
    
    # Apply a temperature multiplier to make confidence sharper on short texts
    # Since Kaggle dataset has long articles, short texts yield very small z-scores
    temperature = 3.5 
    scaled_z = z * temperature
    
    # Convert back to probabilities using sigmoid
    real_prob_raw = 1 / (1 + np.exp(-scaled_z))
    fake_prob_raw = 1 - real_prob_raw
    
    prediction = 1 if z > 0 else 0
    
    fake_prob = fake_prob_raw * 100
    real_prob = real_prob_raw * 100
    
    label = "REAL" if prediction == 1 else "FAKE"
    confidence = max(fake_prob, real_prob)
    
    return {
        'prediction': label,
        'confidence': round(confidence, 1),
        'fake_probability': round(fake_prob, 1),
        'real_probability': round(real_prob, 1),
    }


def get_top_features(cleaned_text, top_n=10):
    """
    Extract the top TF-IDF features that influenced the prediction.
    
    Args:
        cleaned_text (str): Preprocessed text
        top_n (int): Number of top features to return
        
    Returns:
        dict: {
            'top_fake_words': [(word, weight), ...],
            'top_real_words': [(word, weight), ...],
        }
    """
    load_model()
    
    # Vectorize
    text_vector = _vectorizer.transform([cleaned_text])
    
    # Get feature names and model coefficients
    feature_names = _vectorizer.get_feature_names_out()
    coefficients = _model.coef_[0]
    
    # Get non-zero features in this text
    non_zero_indices = text_vector.nonzero()[1]
    
    if len(non_zero_indices) == 0:
        return {'top_fake_words': [], 'top_real_words': []}
    
    # Calculate feature contributions (tfidf_weight * model_coefficient)
    contributions = []
    for idx in non_zero_indices:
        word = feature_names[idx]
        tfidf_weight = text_vector[0, idx]
        coef = coefficients[idx]
        contribution = tfidf_weight * coef
        contributions.append((word, contribution, coef))
    
    # Sort by contribution
    contributions.sort(key=lambda x: x[1])
    
    # Negative coefficients → FAKE indicators
    # Positive coefficients → REAL indicators
    top_fake_words = [
        (word, round(abs(contrib), 4))
        for word, contrib, coef in contributions[:top_n]
        if contrib < 0
    ]
    
    top_real_words = [
        (word, round(abs(contrib), 4))
        for word, contrib, coef in contributions[-top_n:]
        if contrib > 0
    ]
    
    # Reverse so highest contribution is first
    top_real_words.reverse()
    
    return {
        'top_fake_words': top_fake_words[:top_n],
        'top_real_words': top_real_words[:top_n],
    }
