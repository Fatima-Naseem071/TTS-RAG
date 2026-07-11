"""
Scan PDFs for metric mentions in running text, auto-merge into curated_metrics.csv.

Standalone usage:
  python scripts/extract_text_metrics.py                  # scan all PDFs, auto-merge new hits
  python scripts/extract_text_metrics.py --only-new       # skip PDFs already scanned
  python scripts/extract_text_metrics.py --no-auto-merge  # write candidates only, don't merge

Called from ingest.py automatically with --only-new + auto-merge.
"""
from __future__ import annotations

import argparse
import csv
import re
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")

try:
    import pandas as pd
    import pdfplumber
except ImportError as e:
    sys.exit(f"Missing dependency: {e}. Run: pip install pdfplumber pandas")

BASE_DIR   = Path(__file__).resolve().parent.parent
PAPERS_DIR = BASE_DIR.parent / "All_TTS_Papers"
CURATED    = BASE_DIR / "data" / "curated_metrics.csv"
CANDIDATES = BASE_DIR / "data" / "text_extracted_metrics.csv"

# ---------------------------------------------------------------------------
# Metric patterns + range guards
# ---------------------------------------------------------------------------
_PATTERNS = [
    ("UTMOS",   re.compile(r"\bUTMOS\b[^\d]{0,10}([\d]+\.[\d]+)", re.I)),
    ("DMOS",    re.compile(r"\bDMOS\b[^\d]{0,10}([-\d]+\.[\d]+)", re.I)),
    ("CMOS",    re.compile(r"\bCMOS\b[^\d]{0,10}([-\d]+\.[\d]+)", re.I)),
    ("nMOS",    re.compile(r"\bnMOS\b[^\d]{0,10}([\d]+\.[\d]+)", re.I)),
    ("sMOS",    re.compile(r"\bsMOS\b[^\d]{0,10}([\d]+\.[\d]+)", re.I)),
    ("MOS",     re.compile(r"(?<![UDCns])\bMOS\b[^\d\-]{0,15}([\d]+\.[\d]+)", re.I)),
    ("WER",     re.compile(r"\bWER\b[^\d]{0,10}([\d]+\.?[\d]*)[\s]*%?", re.I)),
    ("CER",     re.compile(r"\bCER\b[^\d]{0,10}([\d]+\.?[\d]*)[\s]*%?", re.I)),
    ("STOI",    re.compile(r"\bSTOI\b[^\d]{0,10}(0\.[\d]+)", re.I)),
    ("PESQ",    re.compile(r"\bPESQ\b[^\d]{0,10}([\d]+\.[\d]+)", re.I)),
    ("MCD",     re.compile(r"\bMCD(?:-DTW)?\b[^\d]{0,15}([\d]+\.[\d]+)", re.I)),
    ("RTF",     re.compile(r"\bRTF\b[^\d]{0,10}([\d]+\.[\d]+)", re.I)),
]

_RANGES = {
    "MOS":   (1.0,  5.1),
    "UTMOS": (1.0,  5.1),
    "DMOS":  (-3.0, 3.0),
    "CMOS":  (-3.0, 3.0),
    "nMOS":  (1.0,  5.1),
    "sMOS":  (1.0,  5.1),
    "WER":   (0.1,  100.0),   # exclude 0.0 — often a correlation coeff
    "CER":   (0.1,  100.0),
    "STOI":  (0.3,  1.01),    # exclude very low values that are likely correlations
    "PESQ":  (1.0,  4.6),     # tighten: exclude near-zero correlation values
    "MCD":   (0.5,  30.0),
    "RTF":   (0.0,  20.0),
}

# Columns in curated_metrics.csv that map to detected metrics
_CURATED_METRIC_COLS = {"MOS", "WER", "CER", "STOI", "PESQ", "MCD"}
# UTMOS → MOS column, DMOS/CMOS/nMOS/sMOS → MOS column, RTF → skip
_METRIC_TO_COL = {
    "MOS":   "MOS",
    "UTMOS": "MOS",
    "nMOS":  "MOS",
    "sMOS":  "MOS",
    "DMOS":  "MOS",
    "CMOS":  "MOS",
    "WER":   "WER",
    "CER":   "CER",
    "STOI":  "STOI",
    "PESQ":  "PESQ",
    "MCD":   "MCD",
    "RTF":   None,   # not in curated schema — skip auto-merge
}

# Known TTS model names for context extraction
_MODEL_RE = re.compile(
    r"\b(FastSpeech\s*2?|Tacotron\s*2?|VITS\s*2?|WaveNet|WaveGlow|WaveRNN|"
    r"HiFi.?GAN|MelGAN|TransformerTTS|Transformer.?TTS|Glow.?TTS|JETS|"
    r"NaturalSpeech\s*[23]?|YourTTS|XTTS|Bark|MMS|CosyVoice\s*[23]?|"
    r"F5.?TTS|E2\s*TTS|Spark.?TTS|MaskGCT|VoiceCraft|PortaSpeech|"
    r"Grad.?TTS|DiffTTS|EfficientTTS|SpeedySpeech|Matcha.?TTS|StyleTTS\s*2?|"
    r"Tortoise|OpenVoice|ParlerTTS|VoiceBox|Kokoro|Orpheus|DC.?TTS|"
    r"ITAcotron|RobuTrans|FLY.?TTS|s.?Transformer|MultiSpeech|Emo.?VITS|"
    r"Deep\s*Voice\s*[123]?|Char2Wav|Tacotron|ClariNet|WaveFlow)\b",
    re.I,
)
_PROPOSED_RE = re.compile(
    r"\b(our\s+(model|system|approach|method)|proposed\s+(model|system|method)|"
    r"we\s+(achieve|obtain|report|present)|the\s+proposed)\b",
    re.I,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _truncate_at_references(text: str) -> str:
    """Stop scanning at the References / Bibliography section."""
    m = re.search(
        r"\n\s{0,4}(References|Bibliography|REFERENCES|BIBLIOGRAPHY|"
        r"6\.\s*References|7\.\s*References)\s*\n",
        text,
    )
    return text[: m.start()] if m else text


def _extract_title_year(pdf_path: Path) -> tuple[str, str]:
    """Try PDF metadata first, then heuristic scan of first page."""
    try:
        with pdfplumber.open(str(pdf_path)) as doc:
            meta = doc.metadata or {}
            title = (meta.get("Title") or "").strip()
            # pdfplumber returns first-page text for heuristic fallback
            first = doc.pages[0].extract_text() or "" if doc.pages else ""
    except Exception:
        title, first = "", ""

    if not title or len(title) < 8:
        # heuristic: first long-ish non-trivial line
        for line in first.splitlines()[:30]:
            line = line.strip()
            if 10 < len(line) < 200 and not re.match(
                r"(abstract|introduction|submitted|arxiv|preprint|anonymous|proceedings)", line, re.I
            ):
                title = line
                break
    title = title or pdf_path.stem.replace("_", " ")[:120]

    year_m = re.search(r"\b(19[89]\d|20[012]\d)\b", first[:2000])
    year = year_m.group(1) if year_m else ""
    return title, year


def _infer_model(context: str) -> str:
    m = _MODEL_RE.search(context)
    if m:
        return m.group(0).strip()
    if _PROPOSED_RE.search(context):
        return "Proposed"
    return "auto"


def _scan_text(text: str) -> list[dict]:
    text = _truncate_at_references(text)
    hits: list[dict] = []
    for metric, pat in _PATTERNS:
        lo, hi = _RANGES.get(metric, (float("-inf"), float("inf")))
        for m in pat.finditer(text):
            try:
                val = float(m.group(1))
            except (ValueError, IndexError):
                continue
            if not (lo <= val <= hi):
                continue
            start = max(0, m.start() - 120)
            end   = min(len(text), m.end() + 120)
            ctx   = text[start:end].replace("\n", " ").strip()
            hits.append({"metric": metric, "value": val,
                         "context": ctx, "model": _infer_model(ctx)})
    return hits


def _already_scanned(pdf_name: str) -> bool:
    if not CANDIDATES.exists():
        return False
    with open(CANDIDATES, encoding="utf-8") as f:
        return any(row.get("pdf_file") == pdf_name for row in csv.DictReader(f))


def _already_in_curated(df: "pd.DataFrame", paper_title: str, col: str, value: float) -> bool:
    if df.empty or col not in df.columns:
        return False
    mask = df["paper_title"].str.lower() == paper_title.lower()
    numeric = pd.to_numeric(df.loc[mask, col], errors="coerce")
    return bool((numeric - value).abs().lt(0.02).any())


# ---------------------------------------------------------------------------
# Core pipeline
# ---------------------------------------------------------------------------

def extract_and_merge(
    pdf_folder: str | Path | None = None,
    only_new: bool = True,
    auto_merge: bool = True,
    verbose: bool = True,
) -> int:
    """
    Scan PDFs for metric mentions, auto-merge clean hits into curated_metrics.csv.
    Returns number of rows added to curated_metrics.csv.
    """
    folder = Path(pdf_folder) if pdf_folder else PAPERS_DIR
    if not folder.exists():
        if verbose:
            print(f"  [WARN] Papers folder not found: {folder}")
        return 0

    pdfs = sorted(folder.glob("*.pdf"))
    if only_new:
        pdfs = [p for p in pdfs if not _already_scanned(p.name)]
    if not pdfs:
        if verbose:
            print("  No new PDFs to scan for metrics.")
        return 0

    if verbose:
        print(f"  Scanning {len(pdfs)} PDF(s) for metrics…")

    # Load curated CSV for dedup checks
    curated_df = pd.read_csv(CURATED) if CURATED.exists() else pd.DataFrame()

    new_candidates: list[dict] = []
    merged_count = 0

    for pdf in pdfs:
        title, year = _extract_title_year(pdf)
        try:
            with pdfplumber.open(str(pdf)) as doc:
                pages_text = []
                for page in doc.pages[:15]:
                    t = page.extract_text()
                    if t:
                        pages_text.append(t)
                full_text = "\n".join(pages_text)
        except Exception as e:
            if verbose:
                print(f"    [SKIP] {pdf.name}: {e}")
            continue

        hits = _scan_text(full_text)

        # Deduplicate within this PDF: one row per (metric, rounded_value)
        seen: set[tuple] = set()
        unique_hits: list[dict] = []
        for h in hits:
            key = (h["metric"], round(h["value"], 2))
            if key not in seen:
                seen.add(key)
                unique_hits.append(h)

        for h in unique_hits:
            new_candidates.append({
                "pdf_file":   pdf.name,
                "title_hint": title[:120],
                "year":       year,
                "metric":     h["metric"],
                "value":      h["value"],
                "model":      h["model"],
                "context":    h["context"][:300],
            })

        if verbose and unique_hits:
            print(f"    {pdf.name[:55]}: {len(unique_hits)} hit(s)")

    # Append to candidates CSV (acts as scan log)
    if new_candidates:
        write_header = not CANDIDATES.exists()
        with open(CANDIDATES, "a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(
                f,
                fieldnames=["pdf_file","title_hint","year","metric","value","model","context"],
            )
            if write_header:
                w.writeheader()
            w.writerows(new_candidates)

    # Auto-merge into curated_metrics.csv
    if auto_merge and new_candidates:
        curated_cols = ["paper_title", "year", "model_name",
                        "MOS", "WER", "CER", "STOI", "PESQ", "MCD", "notes"]

        rows_to_add: list[dict] = []
        for c in new_candidates:
            col = _METRIC_TO_COL.get(c["metric"])
            if col is None:
                continue  # RTF etc — not in curated schema
            val = c["value"]
            title = c["title_hint"]

            if _already_in_curated(curated_df, title, col, val):
                continue

            row = {k: "" for k in curated_cols}
            row["paper_title"] = title
            row["year"]        = c["year"]
            row["model_name"]  = c["model"]
            row["notes"]       = f"auto-extracted ({c['metric']})"
            row[col]           = val

            # Track in local df to avoid same-run duplicates
            new_row_df = pd.DataFrame([row])
            curated_df = pd.concat([curated_df, new_row_df], ignore_index=True)

            rows_to_add.append(row)

        if rows_to_add:
            write_header = not CURATED.exists()
            with open(CURATED, "a", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=curated_cols)
                if write_header:
                    w.writeheader()
                w.writerows(rows_to_add)
            merged_count = len(rows_to_add)
            if verbose:
                print(f"  Auto-merged {merged_count} new metric row(s) into curated_metrics.csv")
        else:
            if verbose:
                print("  No new metrics to merge (all already present).")

    return merged_count


# ---------------------------------------------------------------------------
# Standalone CLI
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Extract TTS metrics from PDF text")
    parser.add_argument("--folder", default=str(PAPERS_DIR), help="PDF folder path")
    parser.add_argument("--only-new", action="store_true", default=False,
                        help="Skip PDFs already scanned")
    parser.add_argument("--no-auto-merge", action="store_true", default=False,
                        help="Write candidates file only; do not update curated_metrics.csv")
    args = parser.parse_args()

    added = extract_and_merge(
        pdf_folder=args.folder,
        only_new=args.only_new,
        auto_merge=not args.no_auto_merge,
        verbose=True,
    )
    print(f"\nDone. Candidates log: {CANDIDATES}")
    if not args.no_auto_merge:
        print(f"Rows added to curated_metrics.csv: {added}")


if __name__ == "__main__":
    main()
