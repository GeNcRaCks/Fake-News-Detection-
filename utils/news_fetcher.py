"""
News Fetcher Module
Fetches related articles from NewsAPI and filters by trusted sources.
"""

import os
import requests
from dotenv import load_dotenv

load_dotenv()

NEWS_API_KEY = os.getenv('NEWS_API_KEY')
NEWS_API_URL = 'https://newsapi.org/v2/everything'

# Trusted news domains
TRUSTED_DOMAINS = [
    'bbc.com',
    'bbc.co.uk',
    'reuters.com',
    'dawn.com',
    'geo.tv',
    'arynews.tv',
    'aljazeera.com',
    'cnn.com',
    'apnews.com',
    'nytimes.com',
    'theguardian.com',
    'washingtonpost.com',
    'npr.org',
    'bbc.com',
    'abcnews.go.com',
    'nbcnews.com',
    'forbes.com',
    'bloomberg.com',
    'hindustantimes.com',
    'ndtv.com',
    'thehindu.com',
    'expresstribune.com',
    'thenews.com.pk',
]


def _extract_search_query(text, max_words=4):
    """
    Extract key phrases from user input to use as a search query.
    Takes the first meaningful words from the input.
    
    Args:
        text (str): Raw user input text
        max_words (int): Maximum words in search query
        
    Returns:
        str: Search query string
    """
    # Remove common filler words for a better search query
    filler_words = {
        'breaking', 'news', 'report', 'says', 'said', 'according',
        'sources', 'exclusive', 'urgent', 'alert', 'update', 'just',
        'the', 'a', 'an', 'is', 'are', 'was', 'were', 'has', 'have',
        'had', 'been', 'be', 'will', 'would', 'could', 'should',
        'that', 'this', 'these', 'those', 'it', 'its', 'in', 'on',
        'at', 'to', 'for', 'of', 'with', 'by', 'from', 'as', 'into',
        'not', 'no', 'but', 'or', 'and', 'if', 'then', 'than',
    }
    
    words = text.split()
    key_words = [w for w in words if w.lower().strip('.,!?;:') not in filler_words and len(w) > 2]
    
    # Take the first max_words key words
    query_words = key_words[:max_words]
    
    if not query_words:
        # Fallback to first few words of original text
        query_words = words[:max_words]
    
    # Use spaces (AND) to ensure the results are highly relevant to the specific topic
    return ' '.join(query_words)


def fetch_articles(text, page_size=10):
    """
    Fetch related news articles from NewsAPI.
    
    Args:
        text (str): Raw user input text
        page_size (int): Number of articles to request
        
    Returns:
        dict: {
            'articles': [
                {
                    'title': str,
                    'source': str,
                    'url': str,
                    'description': str,
                    'published_at': str,
                    'image_url': str or None,
                    'is_trusted': bool,
                }
            ],
            'total_results': int,
            'query_used': str,
            'error': str or None,
        }
    """
    if not NEWS_API_KEY or NEWS_API_KEY == 'your_api_key_here':
        return {
            'articles': [],
            'total_results': 0,
            'query_used': '',
            'error': 'NewsAPI key not configured. Please add your key to the .env file.',
        }
    
    search_query = _extract_search_query(text)
    
    if not search_query.strip():
        return {
            'articles': [],
            'total_results': 0,
            'query_used': '',
            'error': 'Could not extract search terms from input.',
        }
    
    try:
        params = {
            'q': search_query,
            'apiKey': NEWS_API_KEY,
            'language': 'en',
            'pageSize': page_size,
            'sortBy': 'relevancy',
        }
        
        response = requests.get(NEWS_API_URL, params=params, timeout=10)
        data = response.json()
        
        if data.get('status') != 'ok':
            error_msg = data.get('message', 'Unknown API error')
            return {
                'articles': [],
                'total_results': 0,
                'query_used': search_query,
                'error': f'NewsAPI error: {error_msg}',
            }
        
        raw_articles = data.get('articles', [])
        total_results = data.get('totalResults', 0)
        
        # Process and classify articles
        processed_articles = []
        for article in raw_articles:
            source_name = article.get('source', {}).get('name', 'Unknown')
            article_url = article.get('url', '')
            
            # Check if source is trusted
            is_trusted = _is_trusted_source(article_url, source_name)
            
            processed_articles.append({
                'title': article.get('title', 'No title'),
                'source': source_name,
                'url': article_url,
                'description': article.get('description', 'No description available.'),
                'published_at': article.get('publishedAt', ''),
                'image_url': article.get('urlToImage'),
                'is_trusted': is_trusted,
            })
        
        # Sort: trusted articles first
        processed_articles.sort(key=lambda x: (not x['is_trusted'], x['title']))
        
        return {
            'articles': processed_articles,
            'total_results': total_results,
            'query_used': search_query,
            'error': None,
        }
        
    except requests.exceptions.Timeout:
        return {
            'articles': [],
            'total_results': 0,
            'query_used': search_query,
            'error': 'NewsAPI request timed out. Please try again.',
        }
    except requests.exceptions.ConnectionError:
        return {
            'articles': [],
            'total_results': 0,
            'query_used': search_query,
            'error': 'Could not connect to NewsAPI. Check your internet connection.',
        }
    except Exception as e:
        return {
            'articles': [],
            'total_results': 0,
            'query_used': search_query,
            'error': f'Error fetching news: {str(e)}',
        }


def _is_trusted_source(url, source_name):
    """
    Check if an article comes from a trusted source.
    
    Args:
        url (str): Article URL
        source_name (str): Source name from API
        
    Returns:
        bool: True if trusted
    """
    url_lower = url.lower()
    source_lower = source_name.lower().replace(' ', '')
    
    for domain in TRUSTED_DOMAINS:
        if domain in url_lower or domain.split('.')[0] in source_lower:
            return True
    
    return False


def get_trusted_domains_list():
    """Return the list of trusted domains for display in the UI."""
    return TRUSTED_DOMAINS.copy()
