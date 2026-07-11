"""Streamlit frontend for the TTS RAG multi-agent system."""

import os
import re
import time

import plotly.graph_objects as go
import requests
import streamlit as st

API_BASE = "http://localhost:8000"

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="TTS Research Assistant",
    page_icon="🔊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Global CSS — includes RTL support for Urdu
# ---------------------------------------------------------------------------
st.markdown(
    """
<style>
/* General */
body { font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif; }

/* Chat bubbles */
.user-bubble {
    background: #2196F3;
    color: white;
    padding: 10px 14px;
    border-radius: 16px 16px 4px 16px;
    margin: 6px 0;
    max-width: 80%;
    margin-left: auto;
    text-align: right;
}
.bot-bubble {
    background: #F0F2F6;
    color: #111;
    padding: 10px 14px;
    border-radius: 16px 16px 16px 4px;
    margin: 6px 0;
    max-width: 85%;
}
/* RTL bubble for Urdu */
.rtl {
    direction: rtl;
    text-align: right;
    font-family: 'Noto Nastaliq Urdu', 'Arial Unicode MS', Arial, sans-serif;
}
.source-pill {
    display: inline-block;
    background: #E3F2FD;
    color: #1565C0;
    border-radius: 12px;
    padding: 2px 8px;
    margin: 2px;
    font-size: 0.75em;
}
.intent-badge {
    display: inline-block;
    padding: 2px 8px;
    border-radius: 10px;
    font-size: 0.7em;
    font-weight: bold;
    margin-left: 6px;
}
.badge-rag { background:#C8E6C9; color:#1B5E20; }
.badge-analytics { background:#FFE0B2; color:#E65100; }
.badge-predictive { background:#E1BEE7; color:#4A148C; }
.badge-out_of_scope { background:#FFCDD2; color:#B71C1C; }
</style>
""",
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _has_urdu(text: str) -> bool:
    return bool(re.search(r"[؀-ۿݐ-ݿ]", text))


def _render_bubble(text: str, role: str = "bot") -> None:
    rtl_class = "rtl" if _has_urdu(text) else ""
    cls = "user-bubble" if role == "user" else "bot-bubble"
    st.markdown(
        f'<div class="{cls} {rtl_class}">{text}</div>',
        unsafe_allow_html=True,
    )


def _badge(intent: str) -> str:
    label = intent.replace("_", " ").title()
    cls = f"badge-{intent}"
    return f'<span class="intent-badge {cls}">{label}</span>'


def _source_pills(sources: list[dict]) -> str:
    unique = {s.get("paper_title", "?") for s in sources}
    pills = "".join(f'<span class="source-pill">📄 {t}</span>' for t in unique)
    return f"<div style='margin-top:4px'>{pills}</div>" if pills else ""


def _api(path: str, method: str = "GET", payload: dict | None = None, timeout: int = 120):
    url = f"{API_BASE}{path}"
    try:
        if method == "POST":
            r = requests.post(url, json=payload, timeout=timeout)
        else:
            r = requests.get(url, timeout=timeout)
        r.raise_for_status()
        return r.json(), None
    except requests.exceptions.ConnectionError:
        return None, "Cannot connect to the backend. Make sure `uvicorn api.main:app` is running."
    except Exception as exc:
        return None, str(exc)


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    _domain = os.getenv("DOMAIN", "TTS (Text-to-Speech)")
    st.title("🔊 Research RAG")
    st.markdown(f"**{_domain}**")
    st.markdown("*On-premise · Multilingual · Multi-agent*")
    st.divider()

    # Health check
    health, err = _api("/health")
    if health:
        st.metric("Chroma Chunks", health.get("chroma_chunks", 0))
        st.metric("SQLite Tables", health.get("sqlite_tables", 0))
        if health.get("chroma_chunks", 0) == 0:
            st.warning("⚠️ No documents indexed yet. Run ingestion first.")
    else:
        st.error(f"Backend offline: {err}")

    st.divider()
    if st.button("🔄 Run Ingestion", use_container_width=True):
        resp, err = _api("/ingest", method="POST", payload={})
        if err:
            st.error(err)
        else:
            st.success("Ingestion started in background. Refresh after a few minutes.")

    st.divider()
    st.caption("Supported languages: 🇺🇸 English  |  🇵🇰 اردو")
    _model = os.getenv("OLLAMA_MODEL", "llama3.2:1b")
    _url   = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    _mode  = "Colab GPU" if "trycloudflare" in _url else "local"
    st.caption(f"LLM: {_model} ({_mode})")
    st.caption("Embeddings: paraphrase-multilingual-MiniLM-L12-v2")


# ---------------------------------------------------------------------------
# Main tabs
# ---------------------------------------------------------------------------
tab_chat, tab_analytics = st.tabs(
    ["💬 Chat", "📊 Analytics Dashboard"]
)


# ===========================================================================
# TAB 1 — CHAT
# ===========================================================================
with tab_chat:
    st.header("Research Chat")
    st.markdown(
        "Ask anything about TTS research papers in **English** or **اردو**."
    )

    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "session_id" not in st.session_state:
        import uuid
        st.session_state.session_id = str(uuid.uuid4())[:8]

    # Display history
    for msg in st.session_state.messages:
        role = msg["role"]
        text = msg["text"]
        intent = msg.get("intent", "")
        sources = msg.get("sources", [])

        if role == "user":
            _render_bubble(text, role="user")
        else:
            badge_html = _badge(intent) if intent else ""
            pills_html = _source_pills(sources)
            rtl_class = "rtl" if _has_urdu(text) else ""
            st.markdown(
                f'<div class="bot-bubble {rtl_class}">{text}'
                f"{badge_html}{pills_html}</div>",
                unsafe_allow_html=True,
            )

    # Input
    with st.form("chat_form", clear_on_submit=True):
        cols = st.columns([5, 1])
        with cols[0]:
            user_input = st.text_input(
                "Your question / آپ کا سوال",
                placeholder="e.g. What is the architecture of FastSpeech 2?",
                label_visibility="collapsed",
            )
        with cols[1]:
            submitted = st.form_submit_button("Send ➤", use_container_width=True)

    if submitted and user_input.strip():
        st.session_state.messages.append({"role": "user", "text": user_input})
        _render_bubble(user_input, role="user")

        with st.spinner("Thinking…"):
            data, err = _api(
                "/chat",
                method="POST",
                payload={"query": user_input, "session_id": st.session_state.session_id},
                timeout=180,
            )

        if err:
            bot_text = f"Error: {err}"
            intent = "error"
            sources = []
        else:
            bot_text = data.get("response", "No response.")
            intent = data.get("intent", "")
            sources = data.get("sources", [])

        st.session_state.messages.append(
            {"role": "bot", "text": bot_text, "intent": intent, "sources": sources}
        )
        st.rerun()


# ===========================================================================
# TAB 2 — ANALYTICS DASHBOARD
# ===========================================================================
with tab_analytics:
    st.header("Analytics Dashboard")
    st.markdown("Auto-generated visualizations from extracted paper tables.")

    if st.button("🔃 Refresh Charts", key="refresh_charts"):
        st.cache_data.clear()

    @st.cache_data(ttl=300)
    def _fetch_charts():
        return _api("/analytics/charts", timeout=60)

    charts_data, charts_err = _fetch_charts()

    if charts_err:
        st.error(f"Could not load charts: {charts_err}")
    elif not charts_data:
        st.info("No chart data available. Make sure the backend is running.")
    else:
        charts = charts_data.get("charts", {})
        if not charts or "error" in charts:
            st.info(charts.get("error", "No charts generated yet.") if charts else "No charts generated yet.")
        else:
            # Curated metric bar charts (one per metric)
            metric_charts = {k: v for k, v in charts.items() if k.startswith("curated_") and k.endswith("_by_paper")}
            trend_charts = {k: v for k, v in charts.items() if k.endswith("_year_trend")}
            table_charts = {k: v for k, v in charts.items() if k.endswith("_summary_table") or k.endswith("table")}

            if metric_charts:
                st.subheader("📊 Metric Comparison by Paper / Model")
                for key, fig_dict in metric_charts.items():
                    st.plotly_chart(go.Figure(fig_dict), use_container_width=True, key=f"mc_{key}")

            if trend_charts:
                st.subheader("📈 Year-wise Trends")
                for key, fig_dict in trend_charts.items():
                    st.plotly_chart(go.Figure(fig_dict), use_container_width=True, key=f"yt_{key}")

            if table_charts:
                st.subheader("📋 Summary Table")
                for key, fig_dict in table_charts.items():
                    st.plotly_chart(go.Figure(fig_dict), use_container_width=True, key=f"tb_{key}")

    # Raw data expander
    with st.expander("🗂️ View Raw Analytics Data"):
        raw, raw_err = _api("/analytics/data", timeout=30)
        if raw_err:
            st.error(raw_err)
        elif raw:
            if "error" in raw:
                st.warning(raw["error"])
            else:
                import pandas as pd
                col1, col2, col3 = st.columns(3)
                col1.metric("Total Records", raw.get("total_records", 0))
                col2.metric("Papers", len(raw.get("papers", [])))
                col3.metric("Numeric Columns", len(raw.get("numeric_columns", [])))

                if raw.get("paper_stats"):
                    st.markdown("**Per-Paper Averages**")
                    st.dataframe(pd.DataFrame(raw["paper_stats"]), use_container_width=True)

                if raw.get("year_trends"):
                    st.markdown("**Year Trends**")
                    st.dataframe(pd.DataFrame(raw["year_trends"]), use_container_width=True)

