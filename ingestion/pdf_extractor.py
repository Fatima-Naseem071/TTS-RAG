"""PDF text and table extraction using PyMuPDF (text) and pdfplumber (tables)."""
from __future__ import annotations

import re
from pathlib import Path
from typing import Optional

import fitz  # PyMuPDF
import pdfplumber


def _extract_year_from_text(text: str) -> Optional[str]:
    years = re.findall(r'\b(20[0-2]\d)\b', text)
    return years[0] if years else None


def _looks_like_author(text: str) -> bool:
    """Rough check: short name-like strings with commas or 'and' are authors, not titles."""
    if len(text) > 80:
        return False
    # Typical author patterns: "Yi Ren, John Smith", "A. Liu and B. Wang"
    words = text.split()
    if len(words) <= 4 and re.search(r"\b(and|&|,)\b", text, re.IGNORECASE):
        return True
    return False


_NON_TITLE_RE = re.compile(
    r"(arxiv|doi:|cover page|advance publication|preprint|submitted to|under review|"
    r"proceedings of|journal of|transactions on|conference on|workshop on|ISSN|ISBN|"
    r"©|copyright|all rights reserved|license|creative commons|received:|accepted:|"
    r"published online|volume \d|issue \d|pages \d|\.edu|\.com|\.org|@|"
    r"see discussions|researchgate|hal-\d|hal id:|"
    r"research article|original article|review article|letter to the editor|"
    r"center for|politecnico|university of|université|"
    r"citation:|not peer-reviewed|peer reviewed|"
    r"\d{1,2}[-–]\d{1,2} \w+ 20\d\d|"  # conference date ranges like "20-25 June 2022"
    r"submitted on|submitted to|under submission|"
    r"dept\.|department of|school of|faculty of|"
    r"contents lists available|elsevier|springer|wiley|"
    r"master'?s (thesis|degree)|bachelor'?s|phd thesis)",
    re.IGNORECASE,
)


def _has_non_latin_majority(text: str) -> bool:
    """True if more than 30% of alphabetic chars are non-Latin (e.g. Korean, Arabic)."""
    alpha = [c for c in text if c.isalpha()]
    if not alpha:
        return False
    non_latin = sum(1 for c in alpha if ord(c) > 0x024F)
    return (non_latin / len(alpha)) > 0.30


def _is_garbled(text: str) -> bool:
    """Detect fragmented/garbled extraction — too many short uppercase-only tokens."""
    words = text.split()
    if len(words) < 4:
        return False
    # Short all-caps tokens are font-encoding artifacts
    short_caps = sum(1 for w in words if len(w) <= 5 and w.isupper())
    return (short_caps / len(words)) > 0.30


def _is_plain_text_title(text: str) -> bool:
    """Looser validity check for plain text (no font-encoding artifacts)."""
    if not text or len(text) < 8:
        return False
    if _NON_TITLE_RE.search(text):
        return False
    if len(text.split()) < 2:
        return False
    if _has_non_latin_majority(text):
        return False
    # Reject obvious author-line patterns like "Yi Ren1?, Chenxu Hu..."
    if re.search(r"\d\?|@|\{\w", text):
        return False
    # Reject journal-header patterns: "Journal Name 8 (2024) 100096"
    if re.search(r"\(\d{4}\)\s+\d{4,}", text):
        return False
    return True


def _extract_title_from_text(full_text: str) -> str:
    """Last-resort: scan first 30 non-empty lines for a valid title-like line.

    Plain text from PyMuPDF doesn't have font-encoding artifacts so we skip
    the _is_garbled check here — it would wrongly reject ALL-CAPS paper titles.
    """
    lines = [l.strip() for l in full_text.split("\n") if l.strip()][:30]
    for line in lines:
        if _is_plain_text_title(line) and 15 < len(line) < 200:
            return line
    return ""


def _is_valid_title(text: str) -> bool:
    """Return False for obvious non-title strings."""
    if not text or len(text) < 8:
        return False
    if _NON_TITLE_RE.search(text):
        return False
    if _looks_like_author(text):
        return False
    if _is_garbled(text):
        return False
    # Must contain at least 2 words
    if len(text.split()) < 2:
        return False
    return True


def _extract_title_from_first_page(page: fitz.Page) -> str:
    """
    Heuristic: collect all text spans from the first page, sorted by font size
    descending. Walk through size groups (largest first) and return the first
    candidate that looks like a genuine paper title.
    """
    blocks = page.get_text("dict").get("blocks", [])

    # (y_pos, font_size, text)
    spans: list[tuple[float, float, str]] = []
    for block in blocks:
        if block.get("type") != 0:
            continue
        for line in block.get("lines", []):
            y = line.get("bbox", [0, 0, 0, 0])[1]
            for span in line.get("spans", []):
                text = span.get("text", "").strip()
                size = span.get("size", 0)
                if text and size > 8 and len(text) > 2:
                    spans.append((y, size, text))

    if not spans:
        return ""

    # Restrict to top 60% of the page
    page_h = page.rect.height
    top_spans = [(y, sz, t) for y, sz, t in spans if y < page_h * 0.6] or spans

    # Sort by font size descending, then y position ascending
    top_spans.sort(key=lambda x: (-x[1], x[0]))

    # Walk through distinct font sizes (largest first) and try to build a title
    seen_sizes: list[float] = []
    for _, sz, _ in top_spans:
        if not any(abs(sz - s) < 0.5 for s in seen_sizes):
            seen_sizes.append(sz)

    for target_size in seen_sizes[:5]:  # check up to 5 largest sizes
        threshold = target_size * 0.9
        group = [t for _, sz, t in top_spans if sz >= threshold]
        candidate = " ".join(group).strip()
        # Try with just this size group
        single = " ".join(t for _, sz, t in top_spans if abs(sz - target_size) < 0.5)
        for text in [candidate, single]:
            if _is_valid_title(text):
                # Truncate at 200 chars
                return text[:200]

    return ""


def extract_pdf_text(pdf_path: str) -> dict:
    """
    Extract full text and metadata from a PDF using PyMuPDF.

    Returns dict with keys: paper_title, year, authors, full_text, source_file.
    """
    path = Path(pdf_path)
    doc = fitz.open(str(path))

    meta = doc.metadata or {}

    # --- Full text (needed for plain-text title fallback) ---
    full_text_parts = []
    for page in doc:
        full_text_parts.append(page.get_text())
    full_text = "\n".join(full_text_parts)

    # --- Paper title (4-tier priority) ---
    # 1. Plain-text scan (most reliable for ALL-CAPS and normal academic titles)
    paper_title = _extract_title_from_text(full_text)

    # 2. Visual font-size extraction (good for mixed-case titles with clear headings)
    if not paper_title and len(doc) > 0:
        paper_title = _extract_title_from_first_page(doc[0])

    # 3. Metadata title (often incorrect in academic PDFs — last content resort)
    if not paper_title:
        meta_title = meta.get("title", "").strip()
        if meta_title and len(meta_title) > 5 and not _looks_like_author(meta_title) and not _is_garbled(meta_title):
            paper_title = meta_title

    # 4. Clean filename as last resort
    if not paper_title:
        paper_title = path.stem.replace("_", " ").replace("-", " ")

    # --- Year ---
    year: Optional[str] = None
    for field in ("creationDate", "modDate"):
        date_str = meta.get(field, "")
        if date_str:
            m = re.search(r"(20[0-2]\d)", date_str)
            if m:
                year = m.group()
                break
    if not year and len(doc) > 0:
        year = _extract_year_from_text(doc[0].get_text())

    # --- Authors ---
    authors = meta.get("author", "").strip()

    doc.close()

    return {
        "paper_title": paper_title,
        "year": year or "",
        "authors": authors,
        "full_text": full_text,
        "source_file": path.name,
    }


def _clean_column_name(raw: str, idx: int) -> str:
    name = str(raw).strip() if raw else f"col_{idx}"
    name = re.sub(r"\s+", "_", name)
    name = re.sub(r"[^\w]", "_", name)
    name = name.strip("_") or f"col_{idx}"
    return name[:60]  # cap length


# ---------------------------------------------------------------------------
# TTS metric name normalizer
# Maps common variations → single standard name so analytics can group them
# ---------------------------------------------------------------------------

_METRIC_MAP = [
    # MOS family
    (re.compile(r"^(nat(uralness)?[_\s]?)?mos([_\s]?(score|n|p|s|q|nat|sim|quality|naturalness|prosody))?$", re.IGNORECASE), "MOS"),
    (re.compile(r"^mean[_\s]?opinion[_\s]?score$", re.IGNORECASE), "MOS"),
    (re.compile(r"^[ns]mos$", re.IGNORECASE), "MOS"),
    (re.compile(r"^cmos$", re.IGNORECASE), "CMOS"),
    (re.compile(r"^dmos$", re.IGNORECASE), "DMOS"),
    (re.compile(r"^pmos$", re.IGNORECASE), "MOS"),
    (re.compile(r"^smos$", re.IGNORECASE), "Speaker_Sim_MOS"),
    # WER
    (re.compile(r"^wer$", re.IGNORECASE), "WER"),
    (re.compile(r"^word[_\s]?error[_\s]?rate$", re.IGNORECASE), "WER"),
    # CER
    (re.compile(r"^cer$", re.IGNORECASE), "CER"),
    (re.compile(r"^char(acter)?[_\s]?error[_\s]?rate$", re.IGNORECASE), "CER"),
    # STOI
    (re.compile(r"^stoi$", re.IGNORECASE), "STOI"),
    (re.compile(r"^short[_\s]?time[_\s]?obj(ective)?[_\s]?intel(ligibility)?$", re.IGNORECASE), "STOI"),
    # PESQ
    (re.compile(r"^pesq$", re.IGNORECASE), "PESQ"),
    (re.compile(r"^perceptual[_\s]?eval(uation)?([_\s]?of[_\s]?speech[_\s]?quality)?$", re.IGNORECASE), "PESQ"),
    # MCD
    (re.compile(r"^mcd([_\s]?d?b)?$", re.IGNORECASE), "MCD"),
    (re.compile(r"^mel[_\s]?cepstr(al)?[_\s]?dist(ortion)?$", re.IGNORECASE), "MCD"),
    # RTF
    (re.compile(r"^rtf$", re.IGNORECASE), "RTF"),
    (re.compile(r"^real[_\s]?time[_\s]?factor$", re.IGNORECASE), "RTF"),
    # F0 / Pitch
    (re.compile(r"^f0([_\s]?rmse)?$", re.IGNORECASE), "F0_RMSE"),
    (re.compile(r"^pitch([_\s]?(error|rmse))?$", re.IGNORECASE), "Pitch_Error"),
    # FFE
    (re.compile(r"^ffe$", re.IGNORECASE), "FFE"),
    # V/UV error
    (re.compile(r"^v[_]?uv([_\s]?error)?$", re.IGNORECASE), "VUV_Error"),
    # SSIM
    (re.compile(r"^ssim$", re.IGNORECASE), "SSIM"),
    # Parameters / model size
    (re.compile(r"^(num[_\s]?|#\s*)?param(eter)?s?$", re.IGNORECASE), "Params_M"),
    (re.compile(r"^model[_\s]?size$", re.IGNORECASE), "Params_M"),
    # Speaker similarity (cosine / embedding)
    (re.compile(r"^(spk[_\s]?|speaker[_\s]?)?sim(ilarity)?$", re.IGNORECASE), "Speaker_Sim"),
    (re.compile(r"^cosine[_\s]?sim(ilarity)?$", re.IGNORECASE), "Speaker_Sim"),
    # Intelligibility
    (re.compile(r"^intel(ligibility)?$", re.IGNORECASE), "Intelligibility"),
    # Hours / data size
    (re.compile(r"^(training[_\s]?)?hours?$", re.IGNORECASE), "Hours"),
    # EER (speaker verification)
    (re.compile(r"^eer$", re.IGNORECASE), "EER"),
]


def _normalize_metric_name(name: str) -> str:
    """Return a standard TTS metric name if recognised, else return name unchanged."""
    for pattern, standard in _METRIC_MAP:
        if pattern.match(name):
            return standard
    return name


def extract_tables_from_pdf(pdf_path: str, paper_title: str, year: str) -> list[dict]:
    """
    Extract tables from a PDF using pdfplumber.

    Each returned dict has:
        columns  : list[str]   — column names (already includes metadata cols)
        rows     : list[dict]  — each row is {col: value, ..., paper_title, year, page_number}
        paper_title, page_number
    """
    tables: list[dict] = []

    try:
        with pdfplumber.open(pdf_path) as pdf:
            for page_num, page in enumerate(pdf.pages, 1):
                raw_tables = page.extract_tables() or []
                for raw_table in raw_tables:
                    if not raw_table or len(raw_table) < 2:
                        continue

                    header_row = raw_table[0]
                    data_rows = raw_table[1:]

                    if not any(h for h in header_row if h):
                        # First row is blank — try second row as header
                        if len(raw_table) < 3:
                            continue
                        header_row = raw_table[1]
                        data_rows = raw_table[2:]
                        if not any(h for h in header_row if h):
                            continue

                    # If header row still has blank cells, fill them from next data row
                    if any(not h for h in header_row) and data_rows:
                        header_row = [
                            h if h else data_rows[0][i] if i < len(data_rows[0]) else f"col_{i}"
                            for i, h in enumerate(header_row)
                        ]

                    clean_headers = [
                        _normalize_metric_name(_clean_column_name(h, i))
                        for i, h in enumerate(header_row)
                    ]
                    # Deduplicate header names (normalization can collapse distinct cols to same name)
                    seen: dict[str, int] = {}
                    deduped: list[str] = []
                    for h in clean_headers:
                        if h in seen:
                            seen[h] += 1
                            deduped.append(f"{h}_{seen[h]}")
                        else:
                            seen[h] = 0
                            deduped.append(h)
                    clean_headers = deduped

                    rows: list[dict] = []
                    for row in data_rows:
                        if not any(cell for cell in row if cell):
                            continue
                        row_data: dict = {}
                        for col, cell in zip(clean_headers, row):
                            row_data[col] = str(cell).strip() if cell is not None else ""
                        row_data["paper_title"] = paper_title
                        row_data["year"] = year or ""
                        row_data["page_number"] = str(page_num)
                        rows.append(row_data)

                    if rows:
                        all_cols = clean_headers + ["paper_title", "year", "page_number"]
                        tables.append(
                            {
                                "columns": all_cols,
                                "rows": rows,
                                "paper_title": paper_title,
                                "page_number": page_num,
                            }
                        )
    except Exception as exc:
        print(f"  [WARNING] Table extraction failed for {pdf_path}: {exc}")

    return tables
