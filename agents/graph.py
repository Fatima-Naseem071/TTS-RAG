"""LangGraph multi-agent orchestration."""
from __future__ import annotations

from typing import Any, Optional

from langgraph.graph import END, START, StateGraph
from typing_extensions import TypedDict

from agents.analytics import run_analytics
from agents.out_of_scope import get_out_of_scope_response
from agents.predictive import predict_from_text_query
from agents.response import (
    generate_analytics_response,
    generate_predictive_response,
    generate_rag_response,
)
from agents.retrieval import hybrid_search
from agents.router import classify_intent, detect_language


# ---------------------------------------------------------------------------
# Graph State
# ---------------------------------------------------------------------------

class GraphState(TypedDict, total=False):
    query: str
    session_id: str
    detected_language: str
    intent: str
    retrieved_chunks: list[dict[str, Any]]
    analytics_result: dict[str, Any]
    predictive_result: dict[str, Any]
    response: str
    sources: list[dict[str, Any]]
    error: Optional[str]


# ---------------------------------------------------------------------------
# Node functions
# ---------------------------------------------------------------------------

def router_node(state: GraphState) -> GraphState:
    query = state["query"]
    language = detect_language(query)
    intent = classify_intent(query, language)
    print(f"[Router] lang={language}  intent={intent}")
    return {**state, "detected_language": language, "intent": intent}


def retrieval_node(state: GraphState) -> GraphState:
    chunks = hybrid_search(state["query"], n_results=5)
    sources = [
        {
            "paper_title": c["metadata"].get("paper_title", "Unknown"),
            "section": c["metadata"].get("section", ""),
            "score": round(c.get("score", 0), 4),
        }
        for c in chunks
    ]
    return {**state, "retrieved_chunks": chunks, "sources": sources}


def analytics_node(state: GraphState) -> GraphState:
    result = run_analytics(state["query"])
    return {**state, "analytics_result": result}


def predictive_node(state: GraphState) -> GraphState:
    result = predict_from_text_query(state["query"])
    return {**state, "predictive_result": result}


def response_node(state: GraphState) -> GraphState:
    intent = state.get("intent", "rag")
    language = state.get("detected_language", "en")
    query = state["query"]

    if intent == "rag":
        text = generate_rag_response(query, state.get("retrieved_chunks", []), language)
    elif intent == "analytics":
        text = generate_analytics_response(query, state.get("analytics_result", {}), language)
    elif intent == "predictive":
        text = generate_predictive_response(query, state.get("predictive_result", {}), language)
    else:
        text = get_out_of_scope_response(language, query)

    return {**state, "response": text}


def out_of_scope_node(state: GraphState) -> GraphState:
    language = state.get("detected_language", "en")
    query = state.get("query", "")
    return {**state, "response": get_out_of_scope_response(language, query)}


# ---------------------------------------------------------------------------
# Routing logic
# ---------------------------------------------------------------------------

def _route_by_intent(state: GraphState) -> str:
    return {
        "rag": "retrieval",
        "analytics": "analytics",
        "predictive": "predictive",
    }.get(state.get("intent", ""), "out_of_scope")


# ---------------------------------------------------------------------------
# Graph construction
# ---------------------------------------------------------------------------

def build_graph():
    g = StateGraph(GraphState)

    g.add_node("router", router_node)
    g.add_node("retrieval", retrieval_node)
    g.add_node("analytics", analytics_node)
    g.add_node("predictive", predictive_node)
    g.add_node("response", response_node)
    g.add_node("out_of_scope", out_of_scope_node)

    g.add_edge(START, "router")
    g.add_conditional_edges(
        "router",
        _route_by_intent,
        {
            "retrieval": "retrieval",
            "analytics": "analytics",
            "predictive": "predictive",
            "out_of_scope": "out_of_scope",
        },
    )
    g.add_edge("retrieval", "response")
    g.add_edge("analytics", "response")
    g.add_edge("predictive", "response")
    g.add_edge("response", END)
    g.add_edge("out_of_scope", END)

    return g.compile()


_graph = None


def get_graph():
    global _graph
    if _graph is None:
        _graph = build_graph()
    return _graph


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def run_query(query: str, session_id: str = "default") -> dict:
    """Run a query through the full multi-agent graph."""
    graph = get_graph()
    initial_state: GraphState = {
        "query": query,
        "session_id": session_id,
        "retrieved_chunks": [],
        "sources": [],
    }
    try:
        final_state = graph.invoke(initial_state)
        return {
            "response": final_state.get("response", ""),
            "intent": final_state.get("intent", ""),
            "language": final_state.get("detected_language", "en"),
            "sources": final_state.get("sources", []),
        }
    except Exception as exc:
        return {
            "response": f"System error: {exc}",
            "intent": "error",
            "language": "en",
            "sources": [],
        }
