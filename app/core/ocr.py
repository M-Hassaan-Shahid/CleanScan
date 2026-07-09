"""OCR wrapper: easyocr tuned for mixed Urdu + English documents.

easyocr's 'ur' model shares the Arabic-script recognizer and can be
loaded jointly with 'en', which is exactly the mixed-content case
(CNIC, utility bills, bank forms). The reader is loaded lazily and
cached — model download happens once, on first use.
"""
from dataclasses import dataclass
from typing import Protocol

import numpy as np

LANGUAGE_SETS = {
    "urdu_english": ["ur", "en"],
    "english": ["en"],
    "urdu": ["ur"],
}


@dataclass
class Word:
    text: str
    # Bounding box corners in pixel coords: [[x,y] x4], TL TR BR BL.
    box: list[list[float]]
    confidence: float


class OCREngine(Protocol):
    def read(self, image_bgr: np.ndarray) -> list[Word]: ...


class MockOCR:
    """Deterministic engine for tests and --no-ocr paths."""

    def __init__(self, words: list[Word] | None = None) -> None:
        self.words = words or []

    def read(self, image_bgr: np.ndarray) -> list[Word]:
        return self.words


class EasyOCR:
    _readers: dict[str, object] = {}  # language-set cache, shared per process

    def __init__(self, language_set: str = "urdu_english") -> None:
        if language_set not in LANGUAGE_SETS:
            raise ValueError(
                f"Unknown language set '{language_set}'. Use one of {sorted(LANGUAGE_SETS)}."
            )
        self.language_set = language_set

    def _reader(self):
        if self.language_set not in self._readers:
            import easyocr

            self._readers[self.language_set] = easyocr.Reader(
                LANGUAGE_SETS[self.language_set], gpu=False, verbose=False
            )
        return self._readers[self.language_set]

    def read(self, image_bgr: np.ndarray) -> list[Word]:
        results = self._reader().readtext(image_bgr)
        words: list[Word] = []
        for box, text, confidence in results:
            if not text.strip() or confidence < 0.2:
                continue
            words.append(Word(
                text=text.strip(),
                box=[[float(x), float(y)] for x, y in box],
                confidence=float(confidence),
            ))
        return words
