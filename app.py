"""
Fake News Detection System - Flask Application
Main entry point for the web application.
"""

import os
from flask import Flask, render_template, request, jsonify
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Import utility modules
from utils.preprocess import clean_text, extract_raw_features
from utils.predictor import predict, get_top_features, load_model
from utils.news_fetcher import fetch_articles, get_trusted_domains_list
from utils.explainer import analyze_credibility

# Initialize Flask app
app = Flask(__name__)
app.config['SECRET_KEY'] = os.urandom(24)


# ─── Try to load model at startup ───────────────────────────
try:
    load_model()
    MODEL_LOADED = True
    print("[OK] Model loaded successfully!")
except FileNotFoundError as e:
    MODEL_LOADED = False
    print(f"[WARN] Model not loaded: {e}")
    print("       Run 'python train_model.py' to train the model first.")


# ─── Routes ─────────────────────────────────────────────────

@app.route('/')
def home():
    """Serve the main page."""
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict_news():
    """
    Predict whether news is fake or real.
    
    Expects JSON: { "text": "news statement here" }
    
    Returns JSON with prediction, confidence, explanation, and articles.
    """
    try:
        # Get input text
        data = request.get_json()
        
        if not data or 'text' not in data:
            return jsonify({
                'success': False,
                'error': 'Please provide news text to analyze.',
            }), 400
        
        raw_text = data['text'].strip()
        
        if not raw_text:
            return jsonify({
                'success': False,
                'error': 'Please enter news text. The input cannot be empty.',
            }), 400
        
        if len(raw_text) < 10:
            return jsonify({
                'success': False,
                'error': 'Please enter a longer news statement (at least 10 characters).',
            }), 400
        
        # Check if model is loaded
        if not MODEL_LOADED:
            return jsonify({
                'success': False,
                'error': 'Model not loaded. Please run "python train_model.py" first.',
            }), 503
        
        # Step 1: Extract raw features (before cleaning)
        raw_features = extract_raw_features(raw_text)
        
        # Step 2: Clean text for ML prediction
        cleaned_text = clean_text(raw_text)
        
        if not cleaned_text.strip():
            return jsonify({
                'success': False,
                'error': 'Could not extract meaningful text. Please try a different input.',
            }), 400
        
        # Step 3: Get ML prediction
        prediction_result = predict(cleaned_text)
        
        # Step 4: Get top influencing features
        top_features = get_top_features(cleaned_text, top_n=8)
        
        # Step 5: Credibility analysis
        credibility = analyze_credibility(raw_text)
        
        # Step 6: Fetch related news articles
        articles_result = fetch_articles(raw_text, page_size=10)
        
        # Build response
        response = {
            'success': True,
            'prediction': prediction_result['prediction'],
            'confidence': prediction_result['confidence'],
            'fake_probability': prediction_result['fake_probability'],
            'real_probability': prediction_result['real_probability'],
            'explanation': {
                'top_fake_words': top_features['top_fake_words'],
                'top_real_words': top_features['top_real_words'],
                'readability': credibility['readability'],
                'credibility_score': credibility['credibility_score'],
                'credibility_label': credibility['credibility_label'],
                'flags': credibility['flags'],
                'clickbait': credibility['clickbait'],
            },
            'text_stats': raw_features,
            'articles': articles_result['articles'],
            'articles_count': len(articles_result['articles']),
            'trusted_articles_count': sum(
                1 for a in articles_result['articles'] if a['is_trusted']
            ),
            'search_query': articles_result['query_used'],
            'articles_error': articles_result['error'],
        }
        
        return jsonify(response)
    
    except Exception as e:
        return jsonify({
            'success': False,
            'error': f'An unexpected error occurred: {str(e)}',
        }), 500


@app.route('/health', methods=['GET'])
def health_check():
    """Health check endpoint."""
    return jsonify({
        'status': 'ok',
        'model_loaded': MODEL_LOADED,
        'trusted_sources': get_trusted_domains_list(),
    })


# ─── Run Application ───────────────────────────────────────

if __name__ == '__main__':
    port = int(os.getenv('PORT', 5000))
    debug = os.getenv('FLASK_DEBUG', 'False').lower() in ('true', '1', 'yes')
    
    print("\n" + "=" * 60)
    print("  [SEARCH] FAKE NEWS DETECTION SYSTEM")
    print("=" * 60)
    print(f"  Server:  http://localhost:{port}")
    print(f"  Debug:   {debug}")
    print(f"  Model:   {'[OK] Loaded' if MODEL_LOADED else '[X] Not loaded'}")
    print("=" * 60 + "\n")
    
    app.run(host='0.0.0.0', port=port, debug=debug)
