from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from aml_prototype.data import generate_synthetic_dataset, load_elliptic_dataset
from aml_prototype.detector import analyze_transaction_network, extract_case_paths
from aml_prototype.visuals import build_focus_subgraph, plot_subgraph


st.set_page_config(page_title="FIU Blockchain AML Prototype", layout="wide")
st.title("FIU Suspicious Blockchain Network Detector")
st.caption("Graph analytics, explainable rules, and temporal change detection for laundering-style transaction networks.")


@st.cache_data(show_spinner=False)
def load_dataset(mode: str, data_dir: str | None):
    if mode == "Elliptic CSV folder":
        return load_elliptic_dataset(data_dir)
    return generate_synthetic_dataset()


mode = st.sidebar.radio("Dataset Mode", ["Synthetic demo", "Elliptic CSV folder"])
data_dir = None
if mode == "Elliptic CSV folder":
    data_dir = st.sidebar.text_input(
        "Elliptic data folder",
        value=str(Path.cwd()),
        help="Folder containing elliptic_txs_features.csv, elliptic_txs_edgelist.csv, and elliptic_txs_classes.csv",
    )

dataset = load_dataset(mode, data_dir)
result = analyze_transaction_network(dataset.nodes, dataset.edges, dataset.metadata)

col1, col2, col3, col4 = st.columns(4)
col1.metric("Transactions", f"{result.metadata['node_count']:,}")
col2.metric("Flows", f"{result.metadata['edge_count']:,}")
col3.metric("High-Risk Nodes", f"{result.metadata['high_risk_nodes']:,}")
col4.metric("Peak Risk", f"{result.metadata['max_risk_score']:.2f}")

st.subheader("Top Suspicious Transactions")
display_cols = ["tx_id", "label", "time_step", "risk_score", "risk_level", "split_score", "layering_score", "entry_exit_score", "change_score", "explanation"]
st.dataframe(result.nodes[display_cols].head(20), use_container_width=True)

left, right = st.columns([1.1, 1.2])

with left:
    st.subheader("Risk Across Time")
    st.line_chart(result.time_scores.set_index("time_step")[["change_score"]], height=260)

    st.subheader("High-Risk Breakdown")
    risk_counts = result.nodes["risk_level"].astype(str).value_counts().rename_axis("risk_level").reset_index(name="count")
    st.bar_chart(risk_counts.set_index("risk_level"))

with right:
    st.subheader("Investigation Notes")
    st.markdown(
        """
        - `Split score` captures unusual fan-out and fragmentation behavior.
        - `Layering score` highlights repeated movement through connected pass-through nodes.
        - `Entry/exit score` surfaces suspicious inflows and fast cash-out structures.
        - `Change score` adapts the paper's evolving-graph idea to flag abrupt time-step shifts.
        """
    )

st.subheader("Network Drill-Down")
focus_node = st.selectbox("Focus node", result.nodes["tx_id"].head(20).tolist())
depth = st.slider("Traversal depth", min_value=1, max_value=3, value=2)
subgraph = build_focus_subgraph(result.graph, focus_node, depth=depth)
st.plotly_chart(plot_subgraph(subgraph, result.nodes), use_container_width=True)

st.subheader("Sample Trace Paths")
trace_candidates = result.nodes.head(6)["tx_id"].tolist()
paths = extract_case_paths(result.graph, trace_candidates, limit=6)
if paths:
    for path in paths:
        st.code(" -> ".join(path), language="text")
else:
    st.info("No suspicious trace path was found in the selected graph slice.")

st.subheader("Business Value")
st.markdown(
    """
    - Prioritizes analyst time by ranking suspicious transaction networks instead of isolated transactions.
    - Improves explainability with explicit indicators and natural-language reasons.
    - Supports hackathon realism: works with a synthetic case and scales conceptually to Elliptic-style graph data.
    """
)
