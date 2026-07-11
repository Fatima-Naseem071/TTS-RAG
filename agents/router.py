"""Router agent: language detection and intent classification."""
from __future__ import annotations

import re

from langdetect import detect, DetectorFactory
from langdetect.lang_detect_exception import LangDetectException

import ollama

from prompts.templates import OLLAMA_BASE_URL, OLLAMA_MODEL, ROUTER_SYSTEM_PROMPT, ROUTER_USER_PROMPT

_client = ollama.Client(host=OLLAMA_BASE_URL)

DetectorFactory.seed = 0  # Reproducible language detection

VALID_INTENTS = {"rag", "analytics", "predictive", "out_of_scope"}

# Keyword shortcuts — fast path before hitting the LLM
# Analytics only fires on explicit chart/viz/trend requests or cross-paper comparisons.
# Metric names (MOS, WER, etc.) are intentionally excluded — single-paper questions
# like "what MOS does paper X report?" must go to RAG, not analytics.
# The LLM router handles the subtle analytics vs RAG distinction for metric queries.
_ANALYTICS_KW = re.compile(
    r"\b(chart|plot|graph|dashboard|visuali|trend|statistic|average|mean|compar|"
    r"موازنہ|رجحان|اوسط)\b",
    re.IGNORECASE,
)
_PREDICTIVE_KW = re.compile(
    r"\b(predict|forecast|estimate|what.?would|what.?if|expected|پیش.?گوئی|اندازہ)\b",
    re.IGNORECASE,
)
_OOS_KW = re.compile(
    r"\b(weather|recipe|cooking|sport|movie|game|bitcoin|crypto|stock price|"
    r"موسم|کھانا|کھیل)\b",
    re.IGNORECASE,
)

# Greetings — return out_of_scope instantly, never touch the LLM
_GREETING_RE = re.compile(
    r"^\s*(hi|hello|hey|hiya|howdy|greetings|sup|yo|salaam|salam|سلام|ہیلو|ہے|"
    r"good\s*(morning|afternoon|evening|day|night)|"
    r"how\s*are\s*you|how\s*r\s*u|what'?s\s*up|whats\s*up)\s*[!?.،]*\s*$",
    re.IGNORECASE,
)


def detect_language(text: str) -> str:
    """Return 'ur' for Urdu queries, 'en' for everything else.
    langdetect is unreliable on short/technical text and misidentifies
    English as Dutch, Spanish, etc. Since the app only supports EN + UR,
    we only trust the detection when it says Urdu."""
    try:
        return "ur" if detect(text) == "ur" else "en"
    except LangDetectException:
        return "en"


def _keyword_intent(query: str) -> str | None:
    """Fast keyword-based classification. Returns None when ambiguous."""
    # Greetings — never hit the LLM
    if _GREETING_RE.match(query):
        return "out_of_scope"
    if _OOS_KW.search(query):
        return "out_of_scope"
    if _PREDICTIVE_KW.search(query):
        return "predictive"
    if _ANALYTICS_KW.search(query):
        return "analytics"
    return None


def classify_intent(query: str, language: str) -> str:  # noqa: ARG001
    """Classify query intent using keyword shortcuts then Ollama fallback."""
    # Fast keyword path
    kw_result = _keyword_intent(query)
    if kw_result is not None:
        return kw_result

    # LLM classification fallback
    try:
        user_msg = ROUTER_USER_PROMPT.format(query=query)
        resp = _client.chat(
            model=OLLAMA_MODEL,
            messages=[
                {"role": "system", "content": ROUTER_SYSTEM_PROMPT},
                {"role": "user", "content": user_msg},
            ],
            options={"temperature": 0},
        )
        raw = (
            resp.message.content
            if hasattr(resp, "message")
            else resp["message"]["content"]
        )
        for label in VALID_INTENTS:
            if label in raw.lower():
                return label
    except Exception as exc:
        print(f"[Router] LLM classification failed: {exc}")

    return "rag"  # safe default
