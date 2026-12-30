"""Normalise extracted text before chunking."""
import re
import unicodedata


def clean_text(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)  # e.g. turns ligatures into plain letters
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\u00ad]", "", text)
    text = re.sub(r"(?<=[a-z])-\n(?=[a-z])", "", text)  # rejoin words split across lines
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r" ?\n ?", "\n", text)
    text = re.sub(r"(?<!\n)\n(?!\n)", " ", text)  # single line breaks are layout only
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()
