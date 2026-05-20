"""
Text Preprocessing Module
Cleans and normalizes text for ML prediction.
"""

import re
import string
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer

# Download required NLTK data (runs once)
def ensure_nltk_data():
    """Download NLTK resources if not already present."""
    resources = ['punkt', 'punkt_tab', 'stopwords', 'wordnet', 'omw-1.4']
    for resource in resources:
        try:
            nltk.data.find(f'tokenizers/{resource}' if 'punkt' in resource else f'corpora/{resource}')
        except LookupError:
            nltk.download(resource, quiet=True)

ensure_nltk_data()

# Initialize once
_lemmatizer = WordNetLemmatizer()
_stop_words = set(stopwords.words('english'))


def clean_text(text):
    """
    Full text preprocessing pipeline.
    
    Steps:
    1. Convert to lowercase
    2. Remove URLs
    3. Remove HTML tags
    4. Remove email addresses
    5. Remove special characters and punctuation
    6. Remove numbers
    7. Tokenize
    8. Remove stopwords
    9. Lemmatize
    10. Rejoin
    
    Args:
        text (str): Raw input text
        
    Returns:
        str: Cleaned text ready for vectorization
    """
    if not text or not isinstance(text, str):
        return ""
    
    # Convert to lowercase
    text = text.lower()
    
    # Remove URLs
    text = re.sub(r'https?://\S+|www\.\S+', '', text)
    
    # Remove HTML tags
    text = re.sub(r'<[^>]+>', '', text)
    
    # Remove email addresses
    text = re.sub(r'\S+@\S+', '', text)
    
    # Remove Reuters/AP news source tags (common in dataset)
    text = re.sub(r'\(reuters\)', '', text)
    text = re.sub(r'\(ap\)', '', text)
    
    # Remove special characters, punctuation, and numbers
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    
    # Remove extra whitespace
    text = re.sub(r'\s+', ' ', text).strip()
    
    # Tokenize
    tokens = word_tokenize(text)
    
    # Remove stopwords and lemmatize
    tokens = [
        _lemmatizer.lemmatize(token)
        for token in tokens
        if token not in _stop_words and len(token) > 2
    ]
    
    return ' '.join(tokens)


def extract_raw_features(text):
    """
    Extract raw text features BEFORE cleaning (for credibility analysis).
    
    Args:
        text (str): Raw input text
        
    Returns:
        dict: Raw text statistics
    """
    if not text or not isinstance(text, str):
        return {
            'char_count': 0,
            'word_count': 0,
            'sentence_count': 0,
            'caps_ratio': 0.0,
            'exclamation_count': 0,
            'question_count': 0,
            'avg_word_length': 0.0,
        }
    
    words = text.split()
    sentences = re.split(r'[.!?]+', text)
    sentences = [s.strip() for s in sentences if s.strip()]
    
    # Count uppercase letters vs total letters
    alpha_chars = [c for c in text if c.isalpha()]
    upper_chars = [c for c in alpha_chars if c.isupper()]
    caps_ratio = len(upper_chars) / max(len(alpha_chars), 1)
    
    # Average word length
    avg_word_len = sum(len(w) for w in words) / max(len(words), 1)
    
    return {
        'char_count': len(text),
        'word_count': len(words),
        'sentence_count': len(sentences),
        'caps_ratio': round(caps_ratio, 3),
        'exclamation_count': text.count('!'),
        'question_count': text.count('?'),
        'avg_word_length': round(avg_word_len, 2),
    }
