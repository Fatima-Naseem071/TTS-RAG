"""Out-of-scope response handler."""

import re

from prompts.templates import OUT_OF_SCOPE_EN, OUT_OF_SCOPE_UR

_GREETING_RE = re.compile(
    r"^\s*(hi|hello|hey|hiya|howdy|greetings|sup|yo|salaam|salam|سلام|ہیلو|ہے|"
    r"good\s*(morning|afternoon|evening|day|night)|"
    r"how\s*are\s*you|how\s*r\s*u|what'?s\s*up|whats\s*up)\s*[!?.،]*\s*$",
    re.IGNORECASE,
)

_GREETING_EN = "Hello! I'm your TTS research assistant. Ask me about paper content, model comparisons, performance metrics, or predictions."
_GREETING_UR = "السلام علیکم! میں آپ کا ٹی ٹی ایس تحقیقی معاون ہوں۔ مقالات، ماڈلز، میٹرکس یا پیش گوئیوں کے بارے میں پوچھیں۔"


def get_out_of_scope_response(language: str, query: str = "") -> str:
    if _GREETING_RE.match(query):
        return _GREETING_UR if language == "ur" else _GREETING_EN
    if language == "ur":
        return OUT_OF_SCOPE_UR
    return OUT_OF_SCOPE_EN
