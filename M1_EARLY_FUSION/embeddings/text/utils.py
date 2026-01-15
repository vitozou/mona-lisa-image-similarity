"""
Text Processing Utilities

Helper functions for text preprocessing and analysis.
"""

import re
from typing import List, Dict, Optional, Tuple
import logging

logger = logging.getLogger(__name__)


# Common Canadian political hashtags
CANADIAN_POLITICAL_HASHTAGS = {
    # General
    '#cdnpoli', '#canpoli', '#canada',

    # Elections
    '#elxn44', '#elxn45', '#elxn46',
    '#election2025', '#canadaelection', '#federalelection',

    # Parties
    '#lpc', '#liberal', '#liberals',
    '#cpc', '#conservative', '#conservatives',
    '#ndp', '#newdemocrats',
    '#gpc', '#greenparty', '#greens',
    '#bloc', '#blocquebecois', '#bq',
    '#ppc', '#peoplesparty',

    # Provinces
    '#ontario', '#quebec', '#bc', '#alberta',
    '#ottawa', '#toronto', '#montreal', '#vancouver',
}


def is_political_hashtag(hashtag: str) -> bool:
    """
    Check if a hashtag is a known Canadian political hashtag.

    Args:
        hashtag: Hashtag string (with or without #)

    Returns:
        True if it's a known political hashtag
    """
    if not hashtag.startswith('#'):
        hashtag = '#' + hashtag

    return hashtag.lower() in CANADIAN_POLITICAL_HASHTAGS


def extract_all_entities(text: str) -> Dict[str, List[str]]:
    """
    Extract all entities from text.

    Args:
        text: Input text

    Returns:
        Dictionary with urls, mentions, hashtags
    """
    url_pattern = re.compile(r'https?://[^\s<>"{}|\\^`\[\]]+')
    mention_pattern = re.compile(r'@\w+')
    hashtag_pattern = re.compile(r'#\w+')

    return {
        'urls': url_pattern.findall(text),
        'mentions': mention_pattern.findall(text),
        'hashtags': hashtag_pattern.findall(text)
    }


def count_tokens(text: str) -> int:
    """
    Count approximate tokens in text.

    Simple whitespace-based tokenization.

    Args:
        text: Input text

    Returns:
        Token count
    """
    if not text or not text.strip():
        return 0
    return len(text.split())


def truncate_text(text: str, max_length: int = 512) -> str:
    """
    Truncate text to maximum length while preserving word boundaries.

    Args:
        text: Input text
        max_length: Maximum character length

    Returns:
        Truncated text
    """
    if len(text) <= max_length:
        return text

    # Find last space before max_length
    truncated = text[:max_length]
    last_space = truncated.rfind(' ')

    if last_space > 0:
        return truncated[:last_space] + '...'
    else:
        return truncated + '...'


def clean_whitespace(text: str) -> str:
    """
    Clean and normalize whitespace in text.

    Args:
        text: Input text

    Returns:
        Cleaned text
    """
    if not text:
        return ''
    return ' '.join(text.split())


def calculate_text_statistics(texts: List[str]) -> Dict:
    """
    Calculate statistics about a collection of texts.

    Args:
        texts: List of text strings

    Returns:
        Dictionary with statistics
    """
    import numpy as np

    if not texts:
        return {
            'count': 0,
            'empty_count': 0,
            'avg_length': 0,
            'avg_tokens': 0,
            'max_length': 0,
            'min_length': 0
        }

    lengths = [len(t) for t in texts]
    tokens = [count_tokens(t) for t in texts]
    empty_count = sum(1 for t in texts if not t or not t.strip())

    return {
        'count': len(texts),
        'empty_count': empty_count,
        'empty_ratio': empty_count / len(texts) if texts else 0,
        'avg_length': np.mean(lengths),
        'avg_tokens': np.mean(tokens),
        'max_length': max(lengths),
        'min_length': min(lengths),
        'median_length': np.median(lengths),
        'std_length': np.std(lengths)
    }


def detect_language(text: str) -> Optional[str]:
    """
    Simple language detection for English vs French.

    Args:
        text: Input text

    Returns:
        'en' for English, 'fr' for French, None if unclear
    """
    # Simple heuristic based on common words
    english_words = {'the', 'is', 'are', 'was', 'were', 'have', 'has', 'will', 'would'}
    french_words = {'le', 'la', 'les', 'est', 'sont', 'avoir', 'sera', 'serait'}

    words = set(text.lower().split())

    english_count = len(words & english_words)
    french_count = len(words & french_words)

    if english_count > french_count:
        return 'en'
    elif french_count > english_count:
        return 'fr'
    else:
        return None


def segment_hashtag(hashtag: str) -> str:
    """
    Segment a hashtag into words.

    Example: #BlackLivesMatter -> Black Lives Matter

    Args:
        hashtag: Hashtag string

    Returns:
        Segmented string
    """
    if hashtag.startswith('#'):
        hashtag = hashtag[1:]

    # Simple camelCase/PascalCase segmentation
    result = re.sub(r'([a-z])([A-Z])', r'\1 \2', hashtag)
    result = re.sub(r'([A-Z]+)([A-Z][a-z])', r'\1 \2', result)

    return result
