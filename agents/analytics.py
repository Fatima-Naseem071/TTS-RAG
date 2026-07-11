"""Analytics agent: curated CSV (primary) + auto-extracted SQLite (secondary)."""
from __future__ import annotations

import json
import math
import re
import sqlite3
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

BASE_DIR = Path(__file__).resolve().parent.parent
SQLITE_PATH = BASE_DIR / "data" / "papers.db"
CURATED_PATH = BASE_DIR / "data" / "curated_metrics.csv"

META_COLS = {"paper_title", "year", "page_number"}

# Metrics from the curated CSV that we know are meaningful
CURATED_METRICS = ["MOS", "WER", "CER", "STOI", "PESQ", "MCD"]


# ---------------------------------------------------------------------------
# Curated CSV loader (primary data source for charts)
# ---------------------------------------------------------------------------

def load_curated_metrics() -> pd.DataFrame:
    """Load the manually curated metrics CSV."""
    if not CURATED_PATH.exists():
        return pd.DataFrame()
    try:
        df = pd.read_csv(CURATED_PATH)
        df["year"] = df["year"].astype(str)
        return df
    except Exception:
        return pd.DataFrame()


def _short_title(title: str, max_len: int = 40) -> str:
    """Truncate paper title for chart labels."""
    return title if len(title) <= max_len else title[:max_len - 1] + "…"


def _curated_charts() -> dict:
    """Generate charts from the curated CSV — clean, named, meaningful."""
    df = load_curated_metrics()
    if df.empty:
        return {}

    df["short_title"] = df["paper_title"].apply(_short_title)
    charts: dict = {}

    for metric in CURATED_METRICS:
        if metric not in df.columns:
            continue
        col_data = pd.to_numeric(df[metric], errors="coerce")
        valid = df[col_data.notna()].copy()
        valid[metric] = col_data[col_data.notna()]

        if len(valid) < 2:
            continue

        # Bar chart: metric by paper/model
        label = valid["model_name"] + " (" + valid["short_title"] + ")" if "model_name" in valid.columns else valid["short_title"]
        valid = valid.copy()
        valid["label"] = label

        fig = px.bar(
            valid,
            x="label",
            y=metric,
            title=f"{metric} by Paper / Model",
            labels={"label": "Paper / Model", metric: metric},
            color=metric,
            color_continuous_scale="Blues",
            text=metric,
        )
        fig.update_traces(texttemplate="%{text:.2f}", textposition="outside")
        fig.update_layout(xaxis_tickangle=-35, height=480, showlegend=False)
        charts[f"curated_{metric}_by_paper"] = _fig_to_json(fig)

    # Year trend for MOS (most common metric)
    if "MOS" in df.columns and "year" in df.columns:
        mos_data = df[["year", "MOS"]].copy()
        mos_data["MOS"] = pd.to_numeric(mos_data["MOS"], errors="coerce")
        mos_data = mos_data.dropna(subset=["MOS"])
        year_avg = mos_data.groupby("year")["MOS"].mean().reset_index()
        if len(year_avg) >= 2:
            fig = px.line(
                year_avg,
                x="year",
                y="MOS",
                title="Average MOS Over Years",
                markers=True,
            )
            fig.update_layout(height=400)
            charts["curated_MOS_year_trend"] = _fig_to_json(fig)

    # Summary table of all curated metrics
    display_cols = ["paper_title", "model_name", "year"] + [m for m in CURATED_METRICS if m in df.columns]
    display_cols = [c for c in display_cols if c in df.columns]
    summary = df[display_cols].copy()
    for m in CURATED_METRICS:
        if m in summary.columns:
            summary[m] = pd.to_numeric(summary[m], errors="coerce").round(3)

    fig = go.Figure(data=[go.Table(
        header=dict(
            values=list(summary.columns),
            fill_color="royalblue",
            font=dict(color="white", size=12),
            align="left",
        ),
        cells=dict(
            values=[summary[c].tolist() for c in summary.columns],
            fill_color="lavender",
            align="left",
        ),
    )])
    fig.update_layout(title="Curated Metrics Summary Table")
    charts["curated_summary_table"] = _fig_to_json(fig)

    return charts


# ---------------------------------------------------------------------------
# Schema discovery (SQLite — kept for /schema endpoint)
# ---------------------------------------------------------------------------

def get_schema_info() -> dict:
    if not SQLITE_PATH.exists():
        return {}
    try:
        conn = sqlite3.connect(str(SQLITE_PATH))
        cursor = conn.cursor()
        cursor.execute(
            "SELECT table_name, paper_title, year, page_number, columns_json "
            "FROM table_registry"
        )
        rows = cursor.fetchall()
        conn.close()
        return {
            r[0]: {
                "paper_title": r[1],
                "year": r[2],
                "page_number": r[3],
                "columns": json.loads(r[4]) if r[4] else [],
            }
            for r in rows
        }
    except Exception:
        return {}


# ---------------------------------------------------------------------------
# Sanitization helpers
# ---------------------------------------------------------------------------

def _sanitize(obj):
    if isinstance(obj, dict):
        return {k: _sanitize(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize(v) for v in obj]
    if isinstance(obj, float) and (math.isnan(obj) or math.isinf(obj)):
        return None
    return obj


def _fig_to_json(fig: go.Figure) -> dict:
    return json.loads(fig.to_json())


# ---------------------------------------------------------------------------
# run_analytics — used by the /analytics/data endpoint and chat agent
# ---------------------------------------------------------------------------

def run_analytics(query: str = "") -> dict:  # noqa: ARG001
    """Return analytics summary. Curated CSV is primary; SQLite is supplementary."""
    curated = load_curated_metrics()

    result: dict = {}

    if not curated.empty:
        result["source"] = "curated"
        result["total_records"] = len(curated)
        result["papers"] = curated["paper_title"].dropna().unique().tolist()
        result["numeric_columns"] = CURATED_METRICS

        # Per-paper stats from curated CSV
        metric_cols = [m for m in CURATED_METRICS if m in curated.columns]
        if metric_cols:
            for m in metric_cols:
                curated[m] = pd.to_numeric(curated[m], errors="coerce")
            agg = curated.groupby("paper_title")[metric_cols].mean().round(4).reset_index()
            result["paper_stats"] = _sanitize(agg.to_dict("records"))

            year_df = curated[curated["year"].str.match(r"20\d{2}", na=False)]
            if not year_df.empty:
                agg_y = year_df.groupby("year")[metric_cols].mean().round(4).reset_index()
                result["year_trends"] = _sanitize(agg_y.to_dict("records"))
    else:
        result["error"] = (
            "No curated metrics found. Add rows to data/curated_metrics.csv "
            "and restart the backend."
        )

    return result


# ---------------------------------------------------------------------------
# generate_charts — used by /analytics/charts endpoint
# ---------------------------------------------------------------------------

def generate_charts() -> dict:
    """Generate charts: curated CSV first, SQLite fallback."""
    charts = _curated_charts()

    if not charts:
        return {"error": "No curated data. Populate data/curated_metrics.csv and restart."}

    return charts
