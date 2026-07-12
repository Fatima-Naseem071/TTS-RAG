# Research RAG — Multilingual Multi-Agent Research Paper Assistant

An on-premise, fully-offline RAG system for querying any corpus of research papers. Built for TTS (Text-to-Speech) papers but works with any domain — set one env var and the whole system adapts. Supports English and Urdu, multi-agent routing, an analytics dashboard with curated benchmark metrics, and XGBoost-based performance prediction.

The LLM can run **locally** (CPU, slower) or on a **free Google Colab GPU** (recommended for demos) while all data stays on your machine.

---

## Demo Screenshot

> Chat, Analytics Dashboard (curated MOS/WER/CER/STOI/PESQ charts), bilingual support (EN + اردو)

---

## Architecture

```
PDF Corpus (TTS Research Papers)
  └─► Ingestion Pipeline
        ├─► PyMuPDF         — full text extraction
        ├─► pdfplumber      — table extraction → SQLite
        ├─► Chunker         — section-aware, 512 tokens / 50 overlap
        ├─► MiniLM Embedder — paraphrase-multilingual-MiniLM-L12-v2 (384-dim)
        ├─► ChromaDB        — vector store (cosine similarity)
        └─► Text Metric Extractor — scans PDF text for MOS/WER/CER/STOI/PESQ/MCD
                                    auto-merges into data/curated_metrics.csv

User Query (English / اردو)
  └─► LangGraph Multi-Agent Graph
        ├─► Router Agent      — langdetect + keyword shortcuts + LLM fallback
        │     ├─ greeting     → friendly reply (no LLM call)
        │     ├─ out_of_scope → polite refusal (EN / UR)
        │     ├─ rag          → Retrieval Agent
        │     ├─ analytics    → Analytics Agent
        │     └─ predictive   → Predictive Agent
        ├─► Retrieval Agent   — true hybrid: full-corpus BM25 + ChromaDB cosine, merged with RRF (k=60), top 7
        ├─► Analytics Agent   — reads curated_metrics.csv → Plotly charts
        ├─► Predictive Agent  — XGBoost trained on SQLite table data
        └─► Response Agent    — Ollama LLM (responds in query language, no preamble)

FastAPI (port 8000)  ──►  Streamlit (port 8501)
  /chat                    Tab 1: Chat  (RTL for Urdu)
  /analytics/charts        Tab 2: Analytics Dashboard
  /predict
  /ingest
```

### LLM Options

| Mode | Model | Speed | Setup |
|---|---|---|---|
| **Local CPU** | `llama3.2:1b` (1.3 GB, Q4_0) | ~30–60 s/query | Install Ollama, `ollama pull llama3.2:1b` |
| **Colab GPU** *(recommended)* | `qwen2.5:14b` (8.2 GB) on T4 GPU | ~5–8 s/query | Run `TTS_RAG_Colab_LLM.ipynb`, paste tunnel URL |

---

## Project Structure

```
TTS-RAG-App/
├── agents/
│   ├── router.py          # Language detection + keyword + LLM intent classification
│   ├── retrieval.py       # Hybrid cosine + BM25 search
│   ├── analytics.py       # Reads curated_metrics.csv → Plotly charts
│   ├── predictive.py      # XGBoost train + inference
│   ├── response.py        # Ollama LLM response generation
│   ├── out_of_scope.py    # Greeting + bilingual refusal handler
│   └── graph.py           # LangGraph StateGraph orchestration
├── api/
│   └── main.py            # FastAPI endpoints
├── frontend/
│   └── app.py             # Streamlit UI (2 tabs, RTL support)
├── ingestion/
│   ├── pdf_extractor.py   # PyMuPDF text + pdfplumber tables
│   ├── chunker.py         # Section-aware chunking
│   ├── embedder.py        # paraphrase-multilingual-MiniLM-L12-v2
│   └── indexer.py         # ChromaDB + SQLite storage
├── prompts/
│   └── templates.py       # All LLM prompt templates (OLLAMA_BASE_URL / OLLAMA_MODEL / DOMAIN)
├── scripts/
│   └── extract_text_metrics.py  # Scans PDF text for metrics, merges into CSV
├── data/
│   ├── curated_metrics.csv      # Manually verified + auto-extracted benchmark metrics
│   ├── text_extracted_metrics.csv  # Scan log (tracks processed PDFs)
│   ├── chroma_db/               # Persistent vector store (created on ingest)
│   └── papers.db                # SQLite — extracted tables (created on ingest)
├── models/
│   └── xgboost_model.pkl        # Trained predictive model (created on ingest)
├── TTS_RAG_Colab_LLM.ipynb      # Colab notebook — runs LLM on free GPU
├── COLAB_SETUP_GUIDE.txt        # Step-by-step Colab guide
├── ingest.py                    # Main ingestion script
└── requirements.txt
```

---

## Prerequisites

| Requirement | Notes |
|---|---|
| Python 3.10+ | Tested on 3.10.11 |
| Ollama *(local mode only)* | [ollama.com/download](https://ollama.com/download) |
| PDF files | Place TTS research paper PDFs in a folder of your choice |

---

## Setup

### 1. Clone & create virtual environment

```bash
git clone https://github.com/Fatima-Naseem071/Research-RAG.git
cd Research-RAG
python -m venv venv
```

```powershell
# Windows
.\venv\Scripts\Activate.ps1
```

```bash
# macOS / Linux
source venv/bin/activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

> The embedding model (`paraphrase-multilingual-MiniLM-L12-v2`) downloads automatically on first run and is cached locally — no internet needed after that.

### 3. Set your PDF folder path

Set the `PDF_FOLDER` env var before running — no source files need editing:

```powershell
# Windows
$env:PDF_FOLDER = "C:\path\to\your\papers"
```

```bash
# macOS / Linux
export PDF_FOLDER="/path/to/your/papers"
```

The default if unset is `./papers` (a `papers/` folder next to the project root).

### 4. Choose your LLM mode

#### Option A — Local (CPU, no internet needed after setup)

```bash
# Install Ollama from https://ollama.com/download, then:
ollama pull llama3.2:1b
```

#### Option B — Google Colab GPU (recommended for demos, ~5s responses)

See [Colab Setup](#colab-gpu-setup-recommended) section below.

---

## Running the System

### Step 1 — Ingest PDFs

```powershell
python ingest.py
```

This processes all PDFs, builds ChromaDB + SQLite, extracts text metrics into `data/curated_metrics.csv`, and trains the XGBoost model. Expected time: 5–20 minutes depending on corpus size and hardware.

To skip the text metric extraction step:
```powershell
python ingest.py --skip-metrics
```

### Step 2 — Start FastAPI backend

**Local Ollama:**
```powershell
uvicorn api.main:app --host 0.0.0.0 --port 8000
```

**Colab GPU (paste your tunnel URL first):**
```powershell
$env:OLLAMA_BASE_URL = "https://YOUR-TUNNEL-URL.trycloudflare.com"
$env:OLLAMA_MODEL    = "qwen2.5:14b"
$env:PDF_FOLDER      = "C:\path\to\your\papers"
$env:DOMAIN          = "TTS (Text-to-Speech)"   # change for other domains
uvicorn api.main:app --host 0.0.0.0 --port 8000
```

### Step 3 — Start Streamlit frontend (new terminal)

```powershell
streamlit run frontend/app.py --server.port 8501
```

Open **http://localhost:8501**

---

## Colab GPU Setup (Recommended)

Runs `qwen2.5:14b` on a free T4 GPU. All your data stays local — only LLM inference moves to Colab.

```
YOUR MACHINE                    GOOGLE COLAB (free T4 GPU)
─────────────────               ─────────────────────────
FastAPI   ──── internet ────►  Ollama + qwen2.5:14b
Streamlit
ChromaDB
SQLite
Your PDFs
```

**Every session:**

1. Go to [colab.research.google.com](https://colab.research.google.com), upload `TTS_RAG_Colab_LLM.ipynb`
2. **Runtime → Change runtime type → T4 GPU → Save** ← don't skip this
3. Run cells top to bottom. Cell 5 prints:
   ```
   YOUR URL IS: https://some-words.trycloudflare.com
   ```
4. On your machine, set the env var and start FastAPI (Step 2 above)
5. Leave Cell 6 (keep-alive) running — don't close the tab

Full guide: see `COLAB_SETUP_GUIDE.txt`

**Supported models (all fit on free Colab T4):**
| Model | Size | Notes |
|---|---|---|
| `qwen2.5:14b` | 8.2 GB | **Recommended** — strongest on English/technical academic text |
| `llama3.1:8b` | 4.7 GB | Better Urdu output, good general quality |
| `mistral-nemo:12b` | 7.1 GB | Strong instruction following |
| `gemma2:9b` | 5.4 GB | Google model, solid quality |
| `llama3.2:3b` | 2.0 GB | Fastest, less accurate |

To change model, edit `MODEL = 'qwen2.5:14b'` in Cell 1 of the notebook and update `$env:OLLAMA_MODEL` accordingly.

---

## Usage

### Chat Tab

Ask in **English** or **اردو** — the system detects language automatically and replies in the same language. Urdu renders right-to-left.

```
What is the architecture of FastSpeech 2?
FastSpeech 2 کا آرکیٹیکچر کیا ہے؟
Which model achieves the best MOS score?
How does VITS differ from Tacotron 2?
What datasets were used in F5-TTS training?
Predict WER for a Transformer TTS with 6 attention heads
```

Sources (paper titles + sections) are shown as citation pills below each answer.

### Analytics Dashboard Tab

Auto-generated charts from `data/curated_metrics.csv`:
- MOS, WER, CER, STOI, PESQ, MCD comparisons across models
- Year-wise MOS trend (2017 → present)
- Summary table of all benchmarked models

---

## API Endpoints

| Method | Path | Description |
|---|---|---|
| GET | `/health` | Status, chunk count, table count |
| POST | `/chat` | Main query endpoint |
| GET | `/analytics/charts` | Plotly chart JSON |
| GET | `/analytics/data` | Raw aggregated data |
| POST | `/predict` | XGBoost inference |
| GET | `/model-info` | Predictive model metadata |
| POST | `/train` | Retrain XGBoost |
| POST | `/ingest` | Trigger background ingestion |

---

## Tech Stack

| Component | Technology |
|---|---|
| LLM | Ollama — `llama3.2:1b` (local CPU) or `qwen2.5:14b` (Colab T4, recommended) |
| Embeddings | `paraphrase-multilingual-MiniLM-L12-v2` (sentence-transformers) |
| Vector DB | ChromaDB (cosine similarity, persistent) |
| Table DB | SQLite (dynamic schema via `table_registry`) |
| Agent Framework | LangGraph `StateGraph` |
| Backend | FastAPI + Uvicorn |
| Frontend | Streamlit (RTL CSS for Urdu) |
| PDF Parsing | PyMuPDF (text) + pdfplumber (tables) |
| Search | True hybrid: full-corpus BM25 + ChromaDB cosine merged with RRF (k=60), top 7 (`rank_bm25`) |
| ML | XGBoost + scikit-learn StandardScaler |
| Language Detection | `langdetect` |
| Tunnel (Colab) | Cloudflare `trycloudflare.com` (free, no account) |

---

## Troubleshooting

**"Connection refused" on port 11434 (local mode)**
```bash
ollama serve   # start Ollama manually
```

**Slow responses on local CPU**
- Expected: 30–60 s per query on CPU
- Fix: use Colab GPU (see above) — drops to ~5–8 s with qwen2.5:14b

**Colab session expired**
- Re-run Cells 2–6 in the notebook (30 s — model is cached)
- Cell 5 prints a **new** URL — update `$env:OLLAMA_BASE_URL` and restart uvicorn

**No charts in Analytics tab**
- `data/curated_metrics.csv` must exist — it's included in this repo
- Run `python scripts/extract_text_metrics.py --auto-merge` to re-extract from PDFs

**"No module named X"**
```bash
pip install -r requirements.txt
```

---

## Multilingual Notes

- `paraphrase-multilingual-MiniLM-L12-v2` enables cross-lingual retrieval — an Urdu query can retrieve relevant English paper content
- `langdetect` identifies query language; LLM is instructed to respond in the same language without announcing it
- Urdu text is rendered RTL in the chat UI via `direction:rtl` CSS
- Out-of-scope replies and greeting responses are available in both EN and UR

---

## Adding New Papers

1. Drop PDF(s) into your TTS papers folder
2. Re-run ingestion:
   ```bash
   python ingest.py
   ```
   New papers are processed; previously indexed papers are skipped (ChromaDB deduplicates by ID).
   Text metrics are only extracted from new PDFs (`--only-new` is the default).

---

## License

MIT
