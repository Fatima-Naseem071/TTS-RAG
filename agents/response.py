"""Response agent: format and deliver LLM responses via Ollama."""
from __future__ import annotations

import json

import ollama

from prompts.templates import (
    ANALYTICS_SYSTEM_PROMPT,
    ANALYTICS_USER_PROMPT,
    OLLAMA_BASE_URL,
    OLLAMA_MODEL,
    PREDICTIVE_SYSTEM_PROMPT,
    PREDICTIVE_USER_PROMPT,
    RAG_SYSTEM_PROMPT,
    RAG_USER_PROMPT,
)

_client = ollama.Client(host=OLLAMA_BASE_URL)


def _call_ollama(system_prompt: str, user_prompt: str, temperature: float = 0.7) -> str:
    """Low-level Ollama call with unified response extraction."""
    resp = _client.chat(
        model=OLLAMA_MODEL,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        options={"temperature": temperature},
    )
    if hasattr(resp, "message"):
        return resp.message.content
    return resp["message"]["content"]


def generate_rag_response(query: str, chunks: list[dict], language: str) -> str:
    if not chunks:
        no_context = (
            "کوئی متعلقہ مواد نہیں ملا۔ براہ کرم مزید تفصیل سے پوچھیں۔"
            if language == "ur"
            else "No relevant content found in the research papers. Please refine your question."
        )
        return no_context

    context_parts = []
    for c in chunks:
        meta = c.get("metadata", {})
        title = meta.get("paper_title", "Unknown Paper")
        section = meta.get("section", "")
        header = f"[Paper: {title}" + (f" | Section: {section}]" if section else "]")
        context_parts.append(f"{header}\n{c['text']}")

    context = "\n\n---\n\n".join(context_parts)
    system = RAG_SYSTEM_PROMPT.format(context=context)
    user = RAG_USER_PROMPT.format(query=query)

    try:
        return _call_ollama(system, user, temperature=0.7)
    except Exception as exc:
        return f"[LLM error: {exc}]"


def generate_analytics_response(query: str, analytics_result: dict, language: str) -> str:
    if "error" in analytics_result:
        return analytics_result["error"]

    # Build a human-readable summary (without the raw DataFrame)
    summary = {k: v for k, v in analytics_result.items() if k != "_dataframe"}
    data_str = json.dumps(summary, ensure_ascii=False, indent=2)[:3000]

    system = ANALYTICS_SYSTEM_PROMPT.format(analytics_data=data_str)
    user = ANALYTICS_USER_PROMPT.format(query=query)

    try:
        return _call_ollama(system, user, temperature=0.5)
    except Exception as exc:
        return f"[LLM error: {exc}]"


def generate_predictive_response(query: str, predictive_result: dict, language: str) -> str:
    if "error" in predictive_result:
        return predictive_result["error"]

    data_str = json.dumps(predictive_result, ensure_ascii=False, indent=2)
    system = PREDICTIVE_SYSTEM_PROMPT.format(prediction_data=data_str)
    user = PREDICTIVE_USER_PROMPT.format(query=query)

    try:
        return _call_ollama(system, user, temperature=0.5)
    except Exception as exc:
        return f"[LLM error: {exc}]"
