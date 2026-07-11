"""
PDF ingestion pipeline.

Processes all PDFs in the configured folder:
  1. Extract text (PyMuPDF) and tables (pdfplumber)
  2. Section-aware chunking
  3. Embed chunks with paraphrase-multilingual-MiniLM-L3-v2
  4. Store chunks in ChromaDB and tables in SQLite
  5. Train XGBoost predictive model on extracted table data
"""

import argparse
import os
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR))

DEFAULT_PDF_FOLDER = os.getenv("PDF_FOLDER", r"./papers")


def ingest(pdf_folder: str, chunk_size: int = 512, overlap: int = 50,
           skip_metrics: bool = False) -> None:
    from ingestion.chunker import chunk_document
    from ingestion.embedder import embed_texts
    from ingestion.indexer import index_chunks, store_tables
    from ingestion.pdf_extractor import extract_pdf_text, extract_tables_from_pdf

    folder = Path(pdf_folder)
    if not folder.exists():
        print(f"[ERROR] PDF folder not found: {folder}")
        sys.exit(1)

    pdf_files = list(folder.glob("*.pdf"))
    if not pdf_files:
        print(f"[ERROR] No PDF files found in: {folder}")
        sys.exit(1)

    print(f"\n{'='*60}")
    print(f"TTS RAG Ingestion Pipeline")
    print(f"{'='*60}")
    print(f"Found {len(pdf_files)} PDF files in: {folder}\n")

    # Pre-load embedding model once
    from ingestion.embedder import get_model
    get_model()

    total_chunks = 0
    total_tables = 0
    errors: list[str] = []

    for i, pdf_path in enumerate(pdf_files, 1):
        print(f"[{i}/{len(pdf_files)}] Processing: {pdf_path.name}")

        # --- Text extraction ---
        try:
            meta = extract_pdf_text(str(pdf_path))
        except Exception as exc:
            print(f"  [ERROR] Text extraction failed: {exc}")
            errors.append(f"{pdf_path.name}: text extraction — {exc}")
            continue

        paper_title = meta["paper_title"]
        year = meta["year"]
        authors = meta["authors"]
        full_text = meta["full_text"]

        print(f"  Title : {paper_title}")
        print(f"  Year  : {year or 'unknown'}")

        # --- Table extraction ---
        try:
            tables = extract_tables_from_pdf(str(pdf_path), paper_title, year)
            if tables:
                store_tables(tables)
                total_tables += len(tables)
        except Exception as exc:
            print(f"  [WARNING] Table storage failed: {exc}")
            errors.append(f"{pdf_path.name}: table storage — {exc}")

        # --- Chunking ---
        try:
            chunks = chunk_document(full_text, paper_title, year, authors, chunk_size, overlap)
        except Exception as exc:
            print(f"  [ERROR] Chunking failed: {exc}")
            errors.append(f"{pdf_path.name}: chunking — {exc}")
            continue

        if not chunks:
            print("  [WARNING] No chunks produced — skipping.")
            continue

        print(f"  Chunks: {len(chunks)}")

        # --- Embedding + indexing ---
        try:
            texts = [c["text"] for c in chunks]
            embeddings = embed_texts(texts)
            index_chunks(chunks, embeddings)
            total_chunks += len(chunks)
        except Exception as exc:
            print(f"  [ERROR] Embedding/indexing failed: {exc}")
            errors.append(f"{pdf_path.name}: embedding — {exc}")
            continue

        print(f"  [OK] Done\n")

    # --- Extract metrics from PDF text and auto-merge into curated_metrics.csv ---
    if not skip_metrics:
        print("\nExtracting metrics from PDF text…")
        try:
            from scripts.extract_text_metrics import extract_and_merge
            extract_and_merge(pdf_folder=pdf_folder, only_new=True,
                              auto_merge=True, verbose=True)
        except Exception as exc:
            print(f"  [WARNING] Metric extraction failed: {exc}")

    # --- Train predictive model on collected table data ---
    print("Training XGBoost predictive model on extracted table data…")
    try:
        from agents.predictive import train_model
        result = train_model()
        if "error" in result:
            print(f"  [WARNING] Model training: {result['error']}")
        else:
            print(f"  [OK] Model trained: target={result['target_col']}  R2={result['r2_score']}")
    except Exception as exc:
        print(f"  [WARNING] Model training failed: {exc}")

    # --- Summary ---
    print(f"\n{'='*60}")
    print(f"Ingestion Complete")
    print(f"  PDFs processed : {len(pdf_files) - len(errors)}/{len(pdf_files)}")
    print(f"  Total chunks   : {total_chunks}")
    print(f"  Total tables   : {total_tables}")
    if errors:
        print(f"  Errors ({len(errors)}):")
        for e in errors:
            print(f"    - {e}")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="TTS RAG PDF Ingestion Pipeline")
    parser.add_argument(
        "--folder",
        default=DEFAULT_PDF_FOLDER,
        help="Path to folder containing TTS PDF papers",
    )
    parser.add_argument("--chunk-size", type=int, default=512)
    parser.add_argument("--overlap", type=int, default=50)
    parser.add_argument("--skip-metrics", action="store_true",
                        help="Skip automatic text metric extraction")
    args = parser.parse_args()

    ingest(args.folder, args.chunk_size, args.overlap, args.skip_metrics)
