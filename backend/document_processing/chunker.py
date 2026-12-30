"""Sliding-window chunking with overlap, written from scratch."""

SEPARATORS = ("\n\n", ". ", "? ", "! ", " ")


def split_text(text: str, size: int = 800, overlap: int = 150) -> list[str]:
    if size < 100 or not 0 <= overlap < size // 2:
        raise ValueError("size must be at least 100 and overlap less than half of size")
    chunks, start = [], 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            # Prefer to cut at a paragraph, then a sentence, then a space.
            for separator in SEPARATORS:
                cut = text.rfind(separator, start + size // 2, end)
                if cut != -1:
                    end = cut + len(separator)
                    break
        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)
        if end == len(text):
            break
        start = end - overlap
        space = text.find(" ", start, end)
        if overlap and space != -1:
            start = space + 1  # do not begin in the middle of a word
    return chunks
