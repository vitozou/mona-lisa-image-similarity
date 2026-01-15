"""
OCR Text Extractor for Meme Images

Extracts text overlays from meme images using OCR.
Supports Tesseract and EasyOCR backends.
"""

import logging
from pathlib import Path
from typing import Dict, List, Optional, Union
import json

try:
    from PIL import Image
    import numpy as np
except ImportError:
    Image = None
    np = None

try:
    import pytesseract
except ImportError:
    pytesseract = None

try:
    import easyocr
except ImportError:
    easyocr = None

logger = logging.getLogger(__name__)


class MemeOCRExtractor:
    """
    Extract text from meme images using OCR.

    Optimized for political memes with bold text overlays.
    """

    def __init__(
        self,
        engine: str = 'tesseract',
        languages: List[str] = None,
        min_confidence: float = 0.5,
        preprocess_image: bool = True,
        cache_dir: Optional[Union[str, Path]] = None
    ):
        """
        Initialize OCR extractor.

        Args:
            engine: OCR engine to use ('tesseract' or 'easyocr')
            languages: List of language codes (default: ['en'])
            min_confidence: Minimum confidence threshold (0-1)
            preprocess_image: Whether to preprocess images for better OCR
            cache_dir: Optional directory to cache OCR results
        """
        self.engine = engine.lower()
        self.languages = languages or ['en']
        self.min_confidence = min_confidence
        self.preprocess_image = preprocess_image
        self.cache_dir = Path(cache_dir) if cache_dir else None

        if self.cache_dir:
            self.cache_dir.mkdir(parents=True, exist_ok=True)

        # Initialize OCR engine
        self._reader = None
        self._init_engine()

    def _init_engine(self):
        """Initialize the selected OCR engine."""
        if self.engine == 'tesseract':
            if pytesseract is None:
                raise ImportError(
                    "pytesseract not installed. "
                    "Install with: pip install pytesseract"
                )
            # Test if Tesseract binary is available
            try:
                pytesseract.get_tesseract_version()
            except pytesseract.TesseractNotFoundError:
                raise RuntimeError(
                    "Tesseract-OCR not found. Please install:\n"
                    "- Windows: https://github.com/UB-Mannheim/tesseract/wiki\n"
                    "- Linux: sudo apt install tesseract-ocr\n"
                    "- Mac: brew install tesseract"
                )
            logger.info("Tesseract OCR engine initialized")

        elif self.engine == 'easyocr':
            if easyocr is None:
                raise ImportError(
                    "easyocr not installed. "
                    "Install with: pip install easyocr"
                )
            self._reader = easyocr.Reader(self.languages, gpu=True)
            logger.info(f"EasyOCR engine initialized with languages: {self.languages}")

        else:
            raise ValueError(f"Unknown OCR engine: {self.engine}")

    def _get_cache_path(self, image_path: str) -> Path:
        """Get cache file path for an image."""
        if not self.cache_dir:
            return None
        # Use hash of image path as cache key
        import hashlib
        path_hash = hashlib.md5(str(image_path).encode()).hexdigest()
        return self.cache_dir / f"{path_hash}.json"

    def _load_from_cache(self, image_path: str) -> Optional[str]:
        """Load OCR result from cache."""
        cache_path = self._get_cache_path(image_path)
        if cache_path and cache_path.exists():
            try:
                with open(cache_path, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    return data.get('text')
            except Exception as e:
                logger.warning(f"Failed to load cache for {image_path}: {e}")
        return None

    def _save_to_cache(self, image_path: str, text: Optional[str]):
        """Save OCR result to cache."""
        cache_path = self._get_cache_path(image_path)
        if cache_path:
            try:
                with open(cache_path, 'w', encoding='utf-8') as f:
                    json.dump({'text': text, 'image_path': str(image_path)}, f)
            except Exception as e:
                logger.warning(f"Failed to save cache for {image_path}: {e}")

    def _preprocess_image(self, image: 'Image.Image') -> 'Image.Image':
        """
        Preprocess image for better OCR results.

        Applies:
        - Grayscale conversion
        - Resize if too small
        - Contrast enhancement
        """
        if Image is None or np is None:
            return image

        # Convert to grayscale
        if image.mode != 'L':
            image = image.convert('L')

        # Resize if too small
        width, height = image.size
        if width < 300 or height < 300:
            scale = max(300 / width, 300 / height)
            new_size = (int(width * scale), int(height * scale))
            image = image.resize(new_size, Image.Resampling.LANCZOS)

        # Convert to numpy for processing
        img_array = np.array(image)

        # Apply adaptive thresholding for better text detection
        # Simple approach: increase contrast
        img_array = np.clip(img_array * 1.2, 0, 255).astype(np.uint8)

        return Image.fromarray(img_array)

    def _extract_tesseract(self, image: 'Image.Image') -> Optional[str]:
        """Extract text using Tesseract."""
        try:
            # Get text with confidence data
            data = pytesseract.image_to_data(
                image,
                lang='+'.join(self.languages),
                output_type=pytesseract.Output.DICT
            )

            # Filter by confidence
            text_parts = []
            for i, conf in enumerate(data['conf']):
                if conf != -1 and conf >= self.min_confidence * 100:
                    text = data['text'][i].strip()
                    if text:
                        text_parts.append(text)

            result = ' '.join(text_parts)
            return result if result.strip() else None

        except Exception as e:
            logger.warning(f"Tesseract extraction failed: {e}")
            return None

    def _extract_easyocr(self, image: 'Image.Image') -> Optional[str]:
        """Extract text using EasyOCR."""
        try:
            # Convert PIL Image to numpy array
            img_array = np.array(image)

            # Run OCR
            results = self._reader.readtext(img_array)

            # Filter by confidence and collect text
            text_parts = []
            for bbox, text, conf in results:
                if conf >= self.min_confidence:
                    text_parts.append(text.strip())

            result = ' '.join(text_parts)
            return result if result.strip() else None

        except Exception as e:
            logger.warning(f"EasyOCR extraction failed: {e}")
            return None

    def extract_text(self, image_path: Union[str, Path]) -> Optional[str]:
        """
        Extract text from a single image.

        Args:
            image_path: Path to the image file

        Returns:
            Extracted text or None if no text detected
        """
        image_path = str(image_path)

        # Check cache first
        cached = self._load_from_cache(image_path)
        if cached is not None:
            return cached

        try:
            # Load image
            image = Image.open(image_path).convert('RGB')

            # Preprocess if enabled
            if self.preprocess_image:
                image = self._preprocess_image(image)

            # Extract text based on engine
            if self.engine == 'tesseract':
                text = self._extract_tesseract(image)
            elif self.engine == 'easyocr':
                text = self._extract_easyocr(image)
            else:
                text = None

            # Save to cache
            self._save_to_cache(image_path, text)

            return text

        except Exception as e:
            logger.warning(f"Failed to process image {image_path}: {e}")
            return None

    def extract_batch(
        self,
        image_paths: List[Union[str, Path]],
        show_progress: bool = True
    ) -> Dict[str, Optional[str]]:
        """
        Extract text from multiple images.

        Args:
            image_paths: List of image paths
            show_progress: Whether to show progress bar

        Returns:
            Dictionary mapping image_path -> extracted_text
        """
        results = {}

        if show_progress:
            try:
                from tqdm import tqdm
                iterator = tqdm(image_paths, desc="OCR extraction")
            except ImportError:
                iterator = image_paths
        else:
            iterator = image_paths

        for image_path in iterator:
            text = self.extract_text(image_path)
            results[str(image_path)] = text

        # Log summary
        total = len(results)
        with_text = sum(1 for v in results.values() if v)
        logger.info(f"OCR extraction complete: {with_text}/{total} images had text")

        return results

    def clear_cache(self):
        """Clear all cached OCR results."""
        if self.cache_dir and self.cache_dir.exists():
            for cache_file in self.cache_dir.glob("*.json"):
                cache_file.unlink()
            logger.info(f"Cleared OCR cache at {self.cache_dir}")
