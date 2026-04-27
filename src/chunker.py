from typing import Any, Dict, List


def _chunk_words(words: List[str], chunk_size: int, overlap: int) -> List[List[str]]:
    if chunk_size <= 0:
        raise ValueError("chunk_size must be > 0")
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")

    step = chunk_size - overlap
    chunks: List[List[str]] = []

    for start in range(0, len(words), step):
        window = words[start : start + chunk_size]
        if not window:
            break
        chunks.append(window)

    return chunks


def chunk_standard(
    standard: Dict[str, Any],
    chunk_size: int = 400,
    overlap: int = 80,
    min_words: int = 30,
) -> List[Dict[str, Any]]:
    """Create dual chunks: one title chunk and multiple overlapping content chunks."""
    sid = str(standard.get("standard_id", "")).strip()
    title = str(standard.get("title", "")).strip()
    year = str(standard.get("year", "")).strip()
    content = str(standard.get("content", "")).strip()

    if not sid:
        return []

    chunks: List[Dict[str, Any]] = []

    title_text = f"{sid} {title}".strip()
    if year:
        title_text = f"{title_text} ({year})".strip()

    chunks.append(
        {
            "text": title_text,
            "standard_id": sid,
            "title": title,
            "year": year,
            "chunk_type": "title",
            "chunk_index": 0,
        }
    )

    words = content.split()
    windows = _chunk_words(words, chunk_size=chunk_size, overlap=overlap)

    content_index = 1
    for window in windows:
        if len(window) < min_words:
            continue

        payload = " ".join(window)
        text = f"{sid} {title}: {payload}".strip()

        chunks.append(
            {
                "text": text,
                "standard_id": sid,
                "title": title,
                "year": year,
                "chunk_type": "content",
                "chunk_index": content_index,
            }
        )
        content_index += 1

    return chunks


def build_chunks(standards: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    all_chunks: List[Dict[str, Any]] = []
    for standard in standards:
        all_chunks.extend(chunk_standard(standard))
    return all_chunks
