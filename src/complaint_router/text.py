"""Text cleaning shared by training and the API, so both see identical input."""

import re

_MASK = re.compile(r"\bx{2,}\b(?:[/-]x{2,}\b)*(?:[/-]\d{2,4}\b)?")
_AMOUNT = re.compile(r"\{?\$\s?[\d,]+(?:\.\d+)?\}?")
_NUMBER = re.compile(r"\d+")
_SPACE = re.compile(r"\s+")


def clean_text(text: str) -> str:
    """Lowercase, drop the dataset's XXXX privacy masks and generalise numbers."""
    text = text.lower()
    text = _MASK.sub(" ", text)
    text = _AMOUNT.sub(" amounttoken ", text)
    text = _NUMBER.sub(" ", text)
    return _SPACE.sub(" ", text).strip()
