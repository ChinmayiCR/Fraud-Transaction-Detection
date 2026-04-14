from __future__ import annotations

from dataclasses import dataclass

import networkx as nx
import numpy as np
import pandas as pd

try:
    from sklearn.ensemble import IsolationForest
except Exception:  # pragma: no cover
    IsolationForest = None


@dataclass
class DetectionResult:
    nodes: pd.DataFrame
    time_scores: pd.DataFrame
    graph: nx.DiGraph
    metadata: dict


def _safe_series(values: pd.Series) -> pd.Series:
    return values.fillna(0.0).astype(float)


def _minmax(series: pd.Series) -> pd.Series:
    series = _safe_series(series)
    low = float(series.min())
    high = float(series.max())
    if np.isclose(low, high):
        return pd.Series(np.zeros(len(series)), index=series.index)
    return (series - low) / (high - low)


def _build_graph(nodes: pd.DataFrame, edges: pd.DataFrame) -> nx.DiGraph:
    graph = nx.DiGraph()
    for row in nodes.itertuples(index=False):
        graph.add_node(row.tx_id, **row._asdict())
    for row in edges.itertuples(index=False):
        graph.add_edge(row.source, row.target)
    return graph


def _compute_change_scores(nodes: pd.DataFrame, feature_columns: list[str]) -> pd.DataFrame:
    grouped = nodes.groupby("time_step")
    summary = grouped[feature_columns].mean(numeric_only=True)
    if summary.empty:
        return pd.DataFrame(columns=["time_step", "change_score"])

    projection_weights = np.linspace(1.0, 2.0, num=summary.shape[1], dtype=float)
    projected = summary.to_numpy() @ projection_weights
    rolling_mean = pd.Series(projected, index=summary.index).rolling(window=3, min_periods=1).mean()
    rolling_std = pd.Series(projected, index=summary.index).rolling(window=3, min_periods=1).std().fillna(0.0)
    z_shift = (pd.Series(projected, index=summary.index) - rolling_mean).abs() / (rolling_std + 1e-6)
    time_scores = pd.DataFrame(
        {
            "time_step": summary.index,
            "projected_graph_signal": projected,
            "change_score": _minmax(z_shift),
        }
    )
    return time_scores


def analyze_transaction_network(nodes: pd.DataFrame, edges: pd.DataFrame, metadata: dict) -> DetectionResult:
    nodes = nodes.copy()
    edges = edges.copy()
    graph = _build_graph(nodes, edges)

    nodes["in_degree"] = nodes["tx_id"].map(dict(graph.in_degree())).fillna(0).astype(int)
    nodes["out_degree"] = nodes["tx_id"].map(dict(graph.out_degree())).fillna(0).astype(int)
    undirected = graph.to_undirected()
    nodes["degree_centrality"] = nodes["tx_id"].map(nx.degree_centrality(undirected)).fillna(0.0)
    nodes["pagerank"] = nodes["tx_id"].map(nx.pagerank(graph, alpha=0.85) if graph.number_of_nodes() else {}).fillna(0.0)
    nodes["component_size"] = 1

    component_lookup = {}
    for component in nx.weakly_connected_components(graph):
        size = len(component)
        for node in component:
            component_lookup[node] = size
    nodes["component_size"] = nodes["tx_id"].map(component_lookup).fillna(1).astype(int)

    nodes["fan_out_ratio"] = nodes["out_degree"] / (nodes["in_degree"] + 1.0)
    nodes["pass_through_ratio"] = np.minimum(nodes["in_degree"], nodes["out_degree"]) / (
        np.maximum(nodes["in_degree"], nodes["out_degree"]) + 1.0
    )
    nodes["entry_signal"] = ((nodes["in_degree"] <= 1) & (nodes["out_degree"] >= 3)).astype(int)
    nodes["exit_signal"] = ((nodes["out_degree"] <= 1) & (nodes["in_degree"] >= 3)).astype(int)

    numeric_cols = [col for col in nodes.columns if col.startswith("f_")]
    if "f_2" not in nodes.columns:
        nodes["f_2"] = 0.0
        numeric_cols.append("f_2")
    if "f_5" not in nodes.columns:
        nodes["f_5"] = nodes["out_degree"]
        numeric_cols.append("f_5")

    nodes["split_score"] = 0.65 * _minmax(nodes["fan_out_ratio"]) + 0.35 * _minmax(nodes["out_degree"])
    nodes["layering_score"] = (
        0.45 * _minmax(nodes["pass_through_ratio"])
        + 0.35 * _minmax(nodes["component_size"])
        + 0.20 * _minmax(nodes["pagerank"])
    )
    nodes["entry_exit_score"] = (
        0.4 * _minmax(nodes["entry_signal"])
        + 0.4 * _minmax(nodes["exit_signal"])
        + 0.2 * _minmax(nodes["degree_centrality"])
    )

    anomaly_features = nodes[
        ["in_degree", "out_degree", "fan_out_ratio", "pass_through_ratio", "degree_centrality", "component_size", "f_2"]
    ].astype(float)
    if IsolationForest is not None and len(nodes) >= 10:
        detector = IsolationForest(n_estimators=200, contamination=0.12, random_state=42)
        detector.fit(anomaly_features)
        anomaly_raw = -detector.score_samples(anomaly_features)
        nodes["burst_score"] = _minmax(pd.Series(anomaly_raw, index=nodes.index))
    else:
        nodes["burst_score"] = _minmax(nodes["out_degree"] + nodes["component_size"])

    time_feature_candidates = ["in_degree", "out_degree", "degree_centrality", "pagerank", "f_2", "split_score", "layering_score"]
    time_scores = _compute_change_scores(nodes, [col for col in time_feature_candidates if col in nodes.columns])
    change_lookup = dict(zip(time_scores["time_step"], time_scores["change_score"]))
    nodes["change_score"] = nodes["time_step"].map(change_lookup).fillna(0.0)

    label_bonus = nodes["label"].map({"illicit": 0.25, "unknown": 0.05, "licit": 0.0}).fillna(0.0)
    nodes["risk_score"] = (
        0.28 * nodes["split_score"]
        + 0.24 * nodes["layering_score"]
        + 0.18 * nodes["entry_exit_score"]
        + 0.16 * nodes["burst_score"]
        + 0.09 * nodes["change_score"]
        + 0.05 * label_bonus
    )
    nodes["risk_score"] = nodes["risk_score"].clip(0.0, 1.0)

    nodes["risk_level"] = pd.cut(
        nodes["risk_score"],
        bins=[-0.001, 0.30, 0.55, 1.0],
        labels=["Low", "Medium", "High"],
    )

    nodes["explanation"] = nodes.apply(_build_explanation, axis=1)
    metadata = {
        **metadata,
        "high_risk_nodes": int((nodes["risk_level"] == "High").sum()),
        "max_risk_score": float(nodes["risk_score"].max()) if not nodes.empty else 0.0,
    }
    return DetectionResult(nodes=nodes.sort_values("risk_score", ascending=False), time_scores=time_scores, graph=graph, metadata=metadata)


def _build_explanation(row: pd.Series) -> str:
    reasons: list[str] = []
    if row["split_score"] >= 0.65:
        reasons.append("high fan-out suggests fund splitting")
    if row["layering_score"] >= 0.60:
        reasons.append("position in a repeated pass-through chain suggests layering")
    if row["entry_exit_score"] >= 0.60:
        reasons.append("entry/exit structure looks inconsistent with simple organic flow")
    if row["burst_score"] >= 0.60:
        reasons.append("node behavior is anomalous relative to peers")
    if row["change_score"] >= 0.60:
        reasons.append("time-step activity changed sharply from recent history")
    if not reasons:
        reasons.append("no single red flag dominates, but composite indicators remain elevated")
    return "; ".join(reasons)


def extract_case_paths(graph: nx.DiGraph, suspicious_nodes: list[str], limit: int = 5) -> list[list[str]]:
    paths: list[list[str]] = []
    for source in suspicious_nodes[:limit]:
        for target in suspicious_nodes[:limit]:
            if source == target:
                continue
            try:
                for path in nx.all_simple_paths(graph, source=source, target=target, cutoff=5):
                    paths.append(path)
                    if len(paths) >= limit:
                        return paths
            except (nx.NetworkXNoPath, nx.NodeNotFound):
                continue
    return paths
