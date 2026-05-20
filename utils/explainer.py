"""
Explainer Module
Provides readability scoring, credibility analysis, and clickbait detection.
"""

import re
import math


# Common clickbait phrases
CLICKBAIT_PHRASES = [
    'you won\'t believe',
    'shocking',
    'mind blowing',
    'jaw dropping',
    'this is why',
    'what happens next',
    'doctors hate',
    'one weird trick',
    'the truth about',
    'exposed',
    'they don\'t want you to know',
    'secret revealed',
    'breaking exclusive',
    'gone wrong',
    'gone viral',
    'you need to see',
    'will shock you',
    'is dead',
    'rip ',
    'confirmed dead',
    'miracle cure',
    'big pharma',
    'mainstream media',
    'deep state',
    'wake up',
    'share before deleted',
    'banned video',
]


def calculate_readability(text):
    """
    Calculate Flesch-Kincaid readability score.
    
    Score interpretation:
    - 90-100: Very easy (5th grade)
    - 80-89: Easy (6th grade)
    - 70-79: Fairly easy (7th grade)
    - 60-69: Standard (8th-9th grade) ← Professional news
    - 50-59: Fairly difficult (10th-12th grade) ← Quality journalism
    - 30-49: Difficult (College level)
    - 0-29: Very difficult (Professional)
    
    Fake news tends to be either very easy (sensationalist) or
    deliberately complex (pseudo-scientific).
    
    Args:
        text (str): Raw text to analyze
        
    Returns:
        dict: {
            'score': float,
            'label': str,
            'description': str,
        }
    """
    if not text or len(text.strip()) < 10:
        return {
            'score': 0,
            'label': 'N/A',
            'description': 'Text too short to analyze.',
        }
    
    # Count sentences
    sentences = re.split(r'[.!?]+', text)
    sentences = [s.strip() for s in sentences if len(s.strip()) > 2]
    num_sentences = max(len(sentences), 1)
    
    # Count words
    words = text.split()
    num_words = max(len(words), 1)
    
    # Count syllables (approximate)
    num_syllables = sum(_count_syllables(word) for word in words)
    
    # Flesch Reading Ease formula
    score = 206.835 - (1.015 * (num_words / num_sentences)) - (84.6 * (num_syllables / num_words))
    
    # Clamp between 0 and 100
    score = max(0, min(100, score))
    score = round(score, 1)
    
    # Determine label
    if score >= 90:
        label = 'Very Easy'
        description = 'Elementary level writing. Unusually simple for news.'
    elif score >= 70:
        label = 'Easy'
        description = 'Simple language. Could be sensationalist content.'
    elif score >= 50:
        label = 'Standard'
        description = 'Typical professional news writing level.'
    elif score >= 30:
        label = 'Advanced'
        description = 'Complex writing. Consistent with quality journalism.'
    else:
        label = 'Very Complex'
        description = 'Highly complex language. May be academic or pseudo-scientific.'
    
    return {
        'score': score,
        'label': label,
        'description': description,
    }


def detect_clickbait(text):
    """
    Detect clickbait phrases in the text.
    
    Args:
        text (str): Raw text to analyze
        
    Returns:
        dict: {
            'is_clickbait': bool,
            'clickbait_count': int,
            'phrases_found': list of str,
        }
    """
    if not text:
        return {
            'is_clickbait': False,
            'clickbait_count': 0,
            'phrases_found': [],
        }
    
    text_lower = text.lower()
    found_phrases = []
    
    for phrase in CLICKBAIT_PHRASES:
        if phrase in text_lower:
            found_phrases.append(phrase)
    
    return {
        'is_clickbait': len(found_phrases) > 0,
        'clickbait_count': len(found_phrases),
        'phrases_found': found_phrases,
    }


def analyze_credibility(text):
    """
    Comprehensive credibility analysis of the text.
    
    Combines multiple signals:
    - Readability score
    - Clickbait detection
    - ALL CAPS usage
    - Excessive punctuation
    - Text length
    
    Args:
        text (str): Raw text to analyze
        
    Returns:
        dict: Full credibility analysis results
    """
    if not text:
        return {
            'readability': calculate_readability(''),
            'clickbait': detect_clickbait(''),
            'credibility_score': 0,
            'credibility_label': 'N/A',
            'flags': [],
        }
    
    readability = calculate_readability(text)
    clickbait = detect_clickbait(text)
    
    # Start with neutral credibility score (50/100)
    credibility = 50
    flags = []
    
    # Check ALL CAPS ratio
    alpha_chars = [c for c in text if c.isalpha()]
    upper_chars = [c for c in alpha_chars if c.isupper()]
    caps_ratio = len(upper_chars) / max(len(alpha_chars), 1)
    
    if caps_ratio > 0.5:
        credibility -= 15
        flags.append('Excessive use of ALL CAPS')
    elif caps_ratio > 0.3:
        credibility -= 8
        flags.append('High amount of capitalized text')
    else:
        credibility += 5
    
    # Check exclamation marks
    exclamation_count = text.count('!')
    if exclamation_count > 5:
        credibility -= 12
        flags.append(f'Excessive exclamation marks ({exclamation_count})')
    elif exclamation_count > 2:
        credibility -= 5
        flags.append(f'Multiple exclamation marks ({exclamation_count})')
    else:
        credibility += 3
    
    # Check clickbait
    if clickbait['is_clickbait']:
        credibility -= 10 * clickbait['clickbait_count']
        flags.append(f"Clickbait phrases detected: {', '.join(clickbait['phrases_found'][:3])}")
    else:
        credibility += 10
    
    # Check readability (professional news is typically 40-65)
    if 40 <= readability['score'] <= 65:
        credibility += 10
    elif readability['score'] > 85:
        credibility -= 8
        flags.append('Writing level unusually simple for news')
    elif readability['score'] < 20:
        credibility -= 5
        flags.append('Writing is unusually complex')
    
    # Check text length (very short texts are suspicious)
    word_count = len(text.split())
    if word_count < 20:
        credibility -= 10
        flags.append('Very short text — insufficient for reliable analysis')
    elif word_count > 100:
        credibility += 5
    
    # Clamp credibility
    credibility = max(0, min(100, credibility))
    
    # Label
    if credibility >= 70:
        label = 'High'
    elif credibility >= 45:
        label = 'Medium'
    else:
        label = 'Low'
    
    return {
        'readability': readability,
        'clickbait': clickbait,
        'credibility_score': credibility,
        'credibility_label': label,
        'flags': flags,
    }


def _count_syllables(word):
    """
    Approximate syllable count for English words.
    
    Args:
        word (str): A single word
        
    Returns:
        int: Estimated number of syllables
    """
    word = word.lower().strip('.,!?;:\'"()-')
    if not word:
        return 0
    
    # Special cases
    if len(word) <= 3:
        return 1
    
    vowels = 'aeiouy'
    count = 0
    prev_was_vowel = False
    
    for char in word:
        is_vowel = char in vowels
        if is_vowel and not prev_was_vowel:
            count += 1
        prev_was_vowel = is_vowel
    
    # Handle silent e
    if word.endswith('e'):
        count -= 1
    
    # Handle common suffixes
    if word.endswith('le') and len(word) > 2 and word[-3] not in vowels:
        count += 1
    
    return max(count, 1)
