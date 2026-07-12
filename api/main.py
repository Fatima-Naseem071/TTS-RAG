"""FastAPI backend for the TTS RAG multi-agent system."""
from __future__ import annotations

import asyncio
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from fastapi import BackgroundTasks, FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

# ---------------------------------------------------------------------------
app = FastAPI(title="TTS RAG API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

_executor = ThreadPoolExecutor(max_workers=4)

BASE_DIR = Path(__file__).resolve().parent.parent
PDF_FOLDER = os.getenv("PDF_FOLDER", str(BASE_DIR / "papers"))


# ---------------------------------------------------------------------------
# Pydantic models
# ---------------------------------------------------------------------------

class ChatRequest(BaseModel):
    query: str
    session_id: str = "default"


class ChatResponse(BaseModel):
    response: str
    intent: str
    language: str
    sources: list[dict] = []


class PredictRequest(BaseModel):
    features: dict[str, float]
    target_col: str | None = None


class PredictResponse(BaseModel):
    prediction: float
    target_col: str
    features_used: dict
    r2_score: float


class TrainRequest(BaseModel):
    target_col: str | None = None


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _run_sync(fn, *args):
    loop = asyncio.get_event_loop()
    return loop.run_in_executor(_executor, fn, *args)


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@app.get("/health")
async def health():
    from ingestion.indexer import get_chroma_count, get_sqlite_table_count
    ollama_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    return {
        "status": "ok",
        "chroma_chunks": get_chroma_count(),
        "sqlite_tables": get_sqlite_table_count(),
        "ollama_model": os.getenv("OLLAMA_MODEL", "llama3.2:1b"),
        "ollama_url": ollama_url,
        "ollama_mode": "Colab GPU" if "trycloudflare" in ollama_url else "local",
    }


@app.post("/chat", response_model=ChatResponse)
async def chat(req: ChatRequest):
    from agents.graph import run_query

    def _run():
        return run_query(req.query, req.session_id)

    try:
        result = await _run_sync(_run)
        return ChatResponse(
            response=result["response"],
            intent=result["intent"],
            language=result["language"],
            sources=result["sources"],
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.get("/analytics/charts")
async def analytics_charts():
    from agents.analytics import generate_charts

    def _run():
        return generate_charts()

    try:
        charts = await _run_sync(_run)
        return {"charts": charts}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.get("/analytics/data")
async def analytics_data():
    from agents.analytics import run_analytics

    def _run():
        r = run_analytics()
        return {k: v for k, v in r.items() if k != "_dataframe"}

    try:
        return await _run_sync(_run)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/predict", response_model=PredictResponse)
async def predict_endpoint(req: PredictRequest):
    from agents.predictive import predict

    def _run():
        return predict(req.features)

    try:
        result = await _run_sync(_run)
        if "error" in result:
            raise HTTPException(status_code=400, detail=result["error"])
        return PredictResponse(
            prediction=result["prediction"],
            target_col=result["target_col"],
            features_used=result["features_used"],
            r2_score=result.get("r2_score", 0),
        )
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.get("/model-info")
async def model_info():
    from agents.predictive import get_model_info

    info = get_model_info()
    if info is None:
        return {"available": False, "message": "No trained model found. Run ingestion first."}
    return {"available": True, **info}


@app.get("/schema")
async def schema_info():
    from agents.analytics import get_schema_info

    return {"tables": get_schema_info()}


@app.post("/train")
async def train_model(req: TrainRequest):
    from agents.predictive import train_model as _train

    def _run():
        return _train(req.target_col)

    try:
        result = await _run_sync(_run)
        if "error" in result:
            raise HTTPException(status_code=400, detail=result["error"])
        return result
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/ingest")
async def ingest(background_tasks: BackgroundTasks):
    """Trigger PDF ingestion in the background."""
    import sys
    sys.path.insert(0, str(BASE_DIR))

    def _run_ingestion():
        import subprocess
        subprocess.run(
            ["python", str(BASE_DIR / "ingest.py"), "--folder", PDF_FOLDER],
            cwd=str(BASE_DIR),
        )

    background_tasks.add_task(_run_ingestion)
    return {"status": "ingestion started in background", "folder": PDF_FOLDER}


# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("api.main:app", host="0.0.0.0", port=8000, reload=True)
