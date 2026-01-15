"""
Tweet Text Preprocessor for Canadian Election Tweets

Handles preprocessing of social media text for BERTweet encoding:
- Emoji demojization (🔥 → :fire:)
- Mention normalization (@JustinTrudeau → @USER)
- URL replacement (URLs → HTTPURL)
- Hashtag preservation (#cdnpoli stays as-is)
- OCR text concatenation for meme images
"""

import re
import unicodedata
from typing import Dict, List, Optional, Tuple
import logging

try:
    import emoji
except ImportError:
    emoji = None

logger = logging.getLogger(__name__)


class TweetPreprocessor:
    """
    Preprocessing pipeline for social media text.

    Optimized for Canadian election tweets with emojis, hashtags, and memes.
    """

    # Regex patterns
    URL_PATTERN = re.compile(
        r'https?://[^\s<>"{}|\\^`\[\]]+|'
        r'www\.[^\s<>"{}|\\^`\[\]]+'
    )
    MENTION_PATTERN = re.compile(r'@\w+')
    HASHTAG_PATTERN = re.compile(r'#\w+')
    WHITESPACE_PATTERN = re.compile(r'\s+')

    def __init__(
        self,
        demojize: bool = True,
        normalize_mentions: bool = True,
        remove_urls: bool = True,
        keep_hashtags: bool = True,
        lowercase: bool = False,
        max_length: int = 128,
        meme_separator: str = " [MEME] "
    ):
        """
        Initialize tweet preprocessor.

        Args:
            demojize: Convert emojis to text descriptions (e.g., 🔥 → :fire:)
            normalize_mentions: Replace @username with @USER
            remove_urls: Replace URLs with HTTPURL token
            keep_hashtags: Keep hashtags intact (BERTweet handles them)
            lowercase: Convert to lowercase (default False for BERTweet)
            max_length: Maximum text length after preprocessing
            meme_separator: Separator between tweet text and OCR text
        """
        self.demojize = demojize
        self.normalize_mentions = normalize_mentions
        self.remove_urls = remove_urls
        self.keep_hashtags = keep_hashtags
        self.lowercase = lowercase
        self.max_length = max_length
        self.meme_separator = meme_separator

        if self.demojize and emoji is None:
            logger.warning("emoji package not installed. Emoji demojization disabled.")
            self.demojize = False

    def extract_urls(self, text: str) -> List[str]:
        """Extract all URLs from text."""
        return self.URL_PATTERN.findall(text)

    def extract_mentions(self, text: str) -> List[str]:
        """Extract all @mentions from text."""
        return self.MENTION_PATTERN.findall(text)

    def extract_hashtags(self, text: str) -> List[str]:
        """Extract all #hashtags from text."""
        return self.HASHTAG_PATTERN.findall(text)

    def _replace_urls(self, text: str) -> str:
        """Replace URLs with HTTPURL token."""
        return self.URL_PATTERN.sub('HTTPURL', text)

    def _normalize_mentions(self, text: str) -> str:
        """Replace @mentions with @USER token."""
        return self.MENTION_PATTERN.sub('@USER', text)

    def _demojize(self, text: str) -> str:
        """Convert emojis to text descriptions."""
        if emoji is None:
            return text
        return emoji.demojize(text, delimiters=(" :", ": "))

    def _normalize_unicode(self, text: str) -> str:
        """Normalize Unicode characters."""
        return unicodedata.normalize("NFC", text)

    def _normalize_whitespace(self, text: str) -> str:
        """Normalize whitespace (collapse multiple spaces)."""
        return self.WHITESPACE_PATTERN.sub(' ', text).strip()

    def preprocess(
        self,
        text: str,
        ocr_text: Optional[str] = None
    ) -> Dict:
        """
        Preprocess a single tweet text.

        Args:
            text: Original tweet text
            ocr_text: OCR-extracted text from meme images (optional)

        Returns:
            Dictionary with:
                - processed_text: Final text for encoding
                - original_text: Original text
                - extracted_urls: List of URLs found
                - extracted_mentions: List of @mentions found
                - extracted_hashtags: List of #hashtags found
                - has_ocr_text: Whether OCR text was included
        """
        if text is None:
            text = ""

        original_text = text

        # Extract entities before preprocessing
        extracted_urls = self.extract_urls(text)
        extracted_mentions = self.extract_mentions(text)
        extracted_hashtags = self.extract_hashtags(text)

        # Step 1: Normalize Unicode
        text = self._normalize_unicode(text)

        # Step 2: Replace URLs
        if self.remove_urls:
            text = self._replace_urls(text)

        # Step 3: Normalize mentions
        if self.normalize_mentions:
            text = self._normalize_mentions(text)

        # Step 4: Demojize emojis
        if self.demojize:
            text = self._demojize(text)

        # Step 5: Lowercase (if enabled)
        if self.lowercase:
            text = text.lower()

        # Step 6: Normalize whitespace
        text = self._normalize_whitespace(text)

        # Step 7: Append OCR text if available
        has_ocr_text = False
        if ocr_text and ocr_text.strip():
            # Preprocess OCR text the same way
            ocr_processed = self._normalize_unicode(ocr_text)
            if self.demojize:
                ocr_processed = self._demojize(ocr_processed)
            ocr_processed = self._normalize_whitespace(ocr_processed)

            if ocr_processed:
                text = text + self.meme_separator + ocr_processed
                has_ocr_text = True

        # Step 8: Truncate if necessary
        if len(text) > self.max_length * 10:  # Rough char limit
            text = text[:self.max_length * 10]

        return {
            'processed_text': text,
            'original_text': original_text,
            'extracted_urls': extracted_urls,
            'extracted_mentions': extracted_mentions,
            'extracted_hashtags': extracted_hashtags,
            'has_ocr_text': has_ocr_text
        }

    def preprocess_batch(
        self,
        texts: List[str],
        ocr_texts: Optional[List[Optional[str]]] = None
    ) -> List[Dict]:
        """
        Preprocess a batch of texts.

        Args:
            texts: List of tweet texts
            ocr_texts: Optional list of OCR texts (same length as texts)

        Returns:
            List of preprocessing results
        """
        if ocr_texts is None:
            ocr_texts = [None] * len(texts)

        if len(texts) != len(ocr_texts):
            raise ValueError(
                f"texts and ocr_texts must have same length: "
                f"{len(texts)} vs {len(ocr_texts)}"
            )

        results = []
        for text, ocr_text in zip(texts, ocr_texts):
            results.append(self.preprocess(text, ocr_text))

        return results

    def get_processed_texts(
        self,
        texts: List[str],
        ocr_texts: Optional[List[Optional[str]]] = None
    ) -> List[str]:
        """
        Get only the processed text strings (for encoding).

        Args:
            texts: List of tweet texts
            ocr_texts: Optional list of OCR texts

        Returns:
            List of processed text strings
        """
        results = self.preprocess_batch(texts, ocr_texts)
        return [r['processed_text'] for r in results]

    def is_empty_or_minimal(
        self,
        text: str,
        min_length: int = 3,
        min_tokens: int = 2
    ) -> bool:
        """
        Check if text is empty or too minimal for meaningful encoding.

        Args:
            text: Text to check
            min_length: Minimum character length
            min_tokens: Minimum token count

        Returns:
            True if text should be treated as "missing"
        """
        if not text or not text.strip():
            return True

        text = text.strip()

        # Check length
        if len(text) < min_length:
            return True

        # Check token count (simple whitespace split)
        tokens = text.split()
        if len(tokens) < min_tokens:
            return True

        return False
