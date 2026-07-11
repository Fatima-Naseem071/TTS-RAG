"""Predictive agent: XGBoost model trained on extracted table data."""
from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

import sqlite3

BASE_DIR = Path(__file__).resolve().parent.parent
SQLITE_PATH = BASE_DIR / "data" / "papers.db"


def _load_sqlite_data() -> pd.DataFrame:
    """Load all extracted table data from SQLite into one DataFrame."""
    if not SQLITE_PATH.exists():
        return pd.DataFrame()
    try:
        conn = sqlite3.connect(str(SQLITE_PATH))
        reg = pd.read_sql("SELECT table_name, paper_title, year FROM table_registry", conn)
        frames = []
        for _, row in reg.iterrows():
            try:
                df = pd.read_sql(f'SELECT * FROM "{row["table_name"]}"', conn)
                df["paper_title"] = row["paper_title"]
                df["year"] = row["year"]
                frames.append(df)
            except Exception:
                continue
        conn.close()
        return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    except Exception:
        return pd.DataFrame()


def _numeric_cols(df: pd.DataFrame) -> list[str]:
    """Return columns that are mostly numeric."""
    meta = {"paper_title", "year", "page_number"}
    cols = []
    for c in df.columns:
        if c in meta:
            continue
        numeric = pd.to_numeric(df[c], errors="coerce")
        if numeric.notna().sum() >= 3:
            cols.append(c)
    return cols
MODEL_PATH = BASE_DIR / "models" / "xgboost_model.pkl"
META_COLS = {"paper_title", "year", "page_number"}


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def train_model(target_col: str | None = None) -> dict:
    """
    Train XGBoost on whatever numeric columns exist in the extracted tables.

    If target_col is None, the last numeric column is used as the target.
    Saves model + metadata to models/xgboost_model.pkl.
    """
    df = _load_sqlite_data()
    if df.empty:
        return {"error": "No data available. Run ingestion first."}

    num_cols = _numeric_cols(df)
    for c in num_cols:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    # Remove columns that are almost entirely NaN
    num_cols = [c for c in num_cols if df[c].notna().sum() >= 3]

    if len(num_cols) < 2:
        return {"error": "Need at least 2 numeric columns to train a model."}

    if target_col is None or target_col not in num_cols:
        target_col = num_cols[-1]

    feature_cols = [c for c in num_cols if c != target_col]

    X = df[feature_cols].fillna(df[feature_cols].mean())
    y = df[target_col].fillna(df[target_col].mean())

    valid_mask = y.notna()
    X, y = X[valid_mask], y[valid_mask]

    if len(X) < 5:
        return {"error": "Insufficient rows for training (need ≥ 5)."}

    test_size = min(0.2, 2 / len(X))
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=42)

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    model = xgb.XGBRegressor(
        n_estimators=100,
        learning_rate=0.1,
        max_depth=3,
        subsample=0.8,
        random_state=42,
        verbosity=0,
    )
    model.fit(X_train_s, y_train)

    r2 = float(model.score(X_test_s, y_test)) if len(X_test) > 0 else 0.0

    feature_means: dict[str, float] = {c: float(X[c].mean()) for c in feature_cols}
    feature_importances: dict[str, float] = dict(
        zip(feature_cols, model.feature_importances_.tolist())
    )

    payload = {
        "model": model,
        "scaler": scaler,
        "feature_cols": feature_cols,
        "target_col": target_col,
        "r2_score": r2,
        "feature_means": feature_means,
        "feature_importances": feature_importances,
    }

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(MODEL_PATH, "wb") as f:
        pickle.dump(payload, f)

    print(f"  XGBoost trained: target={target_col}, R²={r2:.3f}, features={feature_cols}")
    return {
        "target_col": target_col,
        "feature_cols": feature_cols,
        "r2_score": round(r2, 4),
        "n_rows": int(len(X)),
        "trained": True,
    }


# ---------------------------------------------------------------------------
# Inference
# ---------------------------------------------------------------------------

def get_model_info() -> dict | None:
    """Return model metadata without loading the sklearn model object."""
    if not MODEL_PATH.exists():
        return None
    try:
        with open(MODEL_PATH, "rb") as f:
            payload = pickle.load(f)
        return {
            "target_col": payload["target_col"],
            "feature_cols": payload["feature_cols"],
            "r2_score": payload.get("r2_score", 0),
            "feature_means": payload.get("feature_means", {}),
            "feature_importances": payload.get("feature_importances", {}),
        }
    except Exception:
        return None


def predict(features: dict[str, Any]) -> dict:
    """
    Run inference with the saved XGBoost model.

    features: {col_name: numeric_value, ...}
              Missing features are filled with training-set mean values.
    """
    if not MODEL_PATH.exists():
        return {"error": "No model found. Run ingestion (which trains the model) first."}

    with open(MODEL_PATH, "rb") as f:
        payload = pickle.load(f)

    model: xgb.XGBRegressor = payload["model"]
    scaler: StandardScaler = payload["scaler"]
    feature_cols: list[str] = payload["feature_cols"]
    feature_means: dict[str, float] = payload.get("feature_means", {})

    row: dict[str, float] = {}
    for col in feature_cols:
        if col in features:
            try:
                row[col] = float(features[col])
            except (ValueError, TypeError):
                row[col] = feature_means.get(col, 0.0)
        else:
            row[col] = feature_means.get(col, 0.0)

    X = pd.DataFrame([row])[feature_cols]
    X_s = scaler.transform(X)
    prediction = float(model.predict(X_s)[0])

    return {
        "prediction": round(prediction, 4),
        "target_col": payload["target_col"],
        "features_used": row,
        "r2_score": payload.get("r2_score", 0),
    }


def predict_from_text_query(query: str) -> dict:
    """
    Best-effort: extract feature values from natural language query via Ollama,
    then run prediction. Falls back to mean-value prediction if extraction fails.
    """
    info = get_model_info()
    if info is None:
        return {"error": "Model not trained. Run ingestion first."}

    feature_cols: list[str] = info["feature_cols"]
    feature_means: dict[str, float] = info.get("feature_means", {})

    # Try to extract feature values from query with LLM
    extracted: dict[str, Any] = {}
    try:
        from agents.response import _client
        from prompts.templates import FEATURE_EXTRACT_SYSTEM_PROMPT, FEATURE_EXTRACT_USER_PROMPT, OLLAMA_MODEL

        sys_prompt = FEATURE_EXTRACT_SYSTEM_PROMPT.format(feature_names=", ".join(feature_cols))
        user_msg = FEATURE_EXTRACT_USER_PROMPT.format(query=query)
        resp = _client.chat(
            model=OLLAMA_MODEL,
            messages=[
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": user_msg},
            ],
            options={"temperature": 0},
        )
        raw = resp.message.content if hasattr(resp, "message") else resp["message"]["content"]
        # Extract JSON from the response
        import re
        json_match = re.search(r"\{.*?\}", raw, re.DOTALL)
        if json_match:
            extracted = json.loads(json_match.group())
    except Exception as exc:
        print(f"[Predictive] Feature extraction failed: {exc}")

    # Merge with means
    features: dict[str, Any] = {**feature_means, **extracted}
    result = predict(features)
    result["extracted_from_query"] = extracted
    return result
