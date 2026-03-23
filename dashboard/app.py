"""
Lightweight web dashboard (Streamlit) for observability.
Shows active agents, cure hypotheses, confidence scores, recent reports.
Optional: manual trigger for new agent creation or synthetic data generation.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

# Add project root
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import streamlit as st

st.set_page_config(page_title="Aging Cure Agents", layout="wide")
st.title("Aging Cure AI Agent System – Dashboard")

# Load knowledge and metrics from disk (read-only view)
data_dir = ROOT / "data"
knowledge_path = ROOT / "data" / "general_knowledge.json"
metrics = {}

if knowledge_path.exists():
    try:
        with open(knowledge_path, encoding="utf-8") as f:
            knowledge = json.load(f)
        cures = knowledge.get("cures", [])[-20:]
        ideas = knowledge.get("ideas", [])[-20:]
    except Exception:
        cures = []
        ideas = []
else:
    cures = []
    ideas = []

# Metrics from prometheus_metrics module
try:
    from src.utils.prometheus_metrics import get_metrics
    metrics = get_metrics()
except Exception:
    metrics = {"reports_processed_total": 0, "cure_findings_total": 0, "agents_active": 0}

col1, col2, col3 = st.columns(3)
with col1:
    st.metric("Reports processed", metrics.get("reports_processed_total", 0))
with col2:
    st.metric("Cure findings", metrics.get("cure_findings_total", 0))
with col3:
    st.metric("Agents active", metrics.get("agents_active", 0))

st.subheader("Recent cure hypotheses (from General Knowledge)")
if cures:
    for c in reversed(cures[-10:]):
        conf = c.get("confidence", 0)
        st.write(f"- **{c.get('intervention', 'N/A')}** (confidence: {conf:.2f}) – {c.get('source', '')}")
else:
    st.info("No cure findings yet. Run the agent system to populate.")

st.subheader("Recent ideas")
if ideas:
    for i in ideas[-5:]:
        idea = i.get("idea", i) if isinstance(i, dict) else str(i)
        st.write(f"- {idea[:200]}...")
else:
    st.info("No ideas yet.")

st.subheader("Manual actions (optional)")
st.caption("These trigger endpoints if the system exposes an API; otherwise use CLI.")
if st.button("Trigger new agent request (placeholder)"):
    st.info("In production, this would call the General Agent to request a new simulation agent.")
if st.button("Trigger synthetic data generation (placeholder)"):
    st.info("In production, this would trigger synthetic simulation payload generation.")

st.subheader("Structured logs (Loki/ES)")
st.caption("Set logging.json_format: true in config and ship logs to Loki or Elasticsearch for long-term retention.")
st.code("""
# Example: promtail scrape config for Loki
- job_name: agent-system
  static_configs:
    - targets: [localhost]
  pipeline_stages:
    - json:
        expressions:
          level: level
          message: message
          correlation_id: correlation_id
""", language="yaml")
