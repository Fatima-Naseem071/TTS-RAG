"""Section-aware chunking for academic TTS papers."""
from __future__ import annotations

import re

SECTION_KEYWORDS = [
    "abstract", "introduction", "related work", "background",
    "literature review", "methodology", "method", "methods",
    "proposed method", "proposed approach", "approach", "system",
    "model", "architecture", "network", "framework",
    "experiment", "experiments", "experimental setup", "experimental results",
    "evaluation", "results", "result", "analysis", "discussion",
    "conclusion", "conclusions", "future work", "acknowledgment",
    "acknowledgements", "references", "appendix",
]

_SECTION_RE = re.compile(
    r"^(?:\d+\.?\d*\.?\s+)?(" + "|".join(re.escape(k) for k in SECTION_KEYWORDS) + r")\s*$",
    re.IGNORECASE,
)


def _is_section_heading(line: str) -> bool:
    stripped = line.strip()
    if not stripped or len(stripped) > 80:
        return False
    return bool(_SECTION_RE.match(stripped))


def _section_name(line: str) -> str:
    stripped = line.strip().lower()
    cleaned = re.sub(r"^\d+\.?\d*\.?\s*", "", stripped).strip()
    return cleaned or "body"


def _approx_tokens(text: str) -> int:
    return max(1, int(len(text.split()) * 1.3))


def _split_by_tokens(text: str, chunk_size: int, overlap: int) -> list[str]:
    words = text.split()
    if not words:
        return []
    words_per_chunk = max(1, int(chunk_size / 1.3))
    words_overlap = max(0, int(overlap / 1.3))
    chunks, start = [], 0
    while start < len(words):
        end = min(start + words_per_chunk, len(words))
        chunks.append(" ".join(words[start:end]))
        if end >= len(words):
            break
        start = end - words_overlap
    return chunks


def chunk_document(
    full_text: str,
    paper_title: str,
    year: str,
    authors: str,
    chunk_size: int = 512,
    overlap: int = 50,
) -> list[dict]:
    """
    Section-aware chunking.

    Returns list of dicts with keys:
        chunk_id, text, paper_title, section, year, authors, chunk_index, language
    """
    lines = full_text.split("\n")

    # --- Split text into sections ---
    sections: list[dict] = []
    current_section = "body"
    current_lines: list[str] = []

    for line in lines:
        if _is_section_heading(line):
            if current_lines:
                sections.append({"section": current_section, "text": "\n".join(current_lines).strip()})
            current_section = _section_name(line)
            current_lines = []
        else:
            current_lines.append(line)

    if current_lines:
        sections.append({"section": current_section, "text": "\n".join(current_lines).strip()})

    # --- Chunk each section ---
    all_chunks: list[dict] = []
    chunk_idx = 0

    for sec in sections:
        sec_text = sec["text"]
        if not sec_text.strip():
            continue

        if _approx_tokens(sec_text) <= chunk_size:
            sub_chunks = [sec_text]
        else:
            sub_chunks = _split_by_tokens(sec_text, chunk_size, overlap)

        for sub in sub_chunks:
            if not sub.strip():
                continue
            safe_title = re.sub(r"[^\w]", "_", paper_title)[:40]
            all_chunks.append(
                {
                    "chunk_id": f"{safe_title}_{chunk_idx}",
                    "text": sub,
                    "paper_title": paper_title,
                    "section": sec["section"],
                    "year": year or "",
                    "authors": authors or "",
                    "chunk_index": chunk_idx,
                    "language": "en",
                }
            )
            chunk_idx += 1

    return all_chunks
