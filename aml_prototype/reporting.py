from __future__ import annotations

from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd

from aml_prototype.data import generate_powerbi_synthetic_dataset, load_elliptic2_component_dataset, load_elliptic_dataset
from aml_prototype.detector import analyze_transaction_network
from aml_prototype.graphsage import (
    GraphSAGEConfig,
    fit_component_graphsage_pipeline,
    fit_elliptic_graphsage_pipeline,
    load_graphsage_checkpoint,
    score_component_subgraphs,
    score_elliptic_transactions,
)


def _safe_quantile(series: pd.Series, q: float, default: float = 0.0) -> float:
    clean = pd.to_numeric(series, errors="coerce").dropna()
    if clean.empty:
        return default
    return float(clean.quantile(q))


def _component_map(graph: nx.DiGraph) -> dict[str, int]:
    mapping: dict[str, int] = {}
    for idx, component in enumerate(nx.weakly_connected_components(graph), start=1):
        for node in component:
            mapping[str(node)] = idx
    return mapping


def _build_transactions_sheet(scored_nodes: pd.DataFrame, graph: nx.DiGraph) -> pd.DataFrame:
    nodes = scored_nodes.copy()
    nodes["tx_id"] = nodes["tx_id"].astype(str)
    nodes["component_id"] = nodes["tx_id"].map(_component_map(graph))

    time_counts = nodes["time_step"].value_counts()
    value_proxy_col = "f_2" if "f_2" in nodes.columns else None
    value_proxy = nodes[value_proxy_col] if value_proxy_col else pd.Series(np.zeros(len(nodes)), index=nodes.index)
    high_value_cutoff = _safe_quantile(value_proxy, 0.95)
    spike_cutoff = _safe_quantile(nodes["out_degree"] + nodes["in_degree"], 0.95)

    component_risk = nodes.groupby("component_id")["risk_score"].mean().rename("customer_level_risk_score")
    nodes = nodes.merge(component_risk, on="component_id", how="left")

    nodes["payment_rail"] = "Blockchain"
    nodes["monitoring_framework"] = "Structured blockchain transaction monitoring"
    nodes["real_time_monitoring_flag"] = 1
    nodes["transaction_window_volume"] = nodes["time_step"].map(time_counts).fillna(0).astype(int)
    nodes["duplicate_counterparty_flag"] = ((nodes["in_degree"] > 1) & (nodes["out_degree"] > 1)).astype(int)
    nodes["unusual_payment_flag"] = ((nodes["burst_score"] >= 0.6) | (nodes["change_score"] >= 0.6)).astype(int)
    nodes["high_risk_behavior_flag"] = ((nodes["risk_score"] >= 0.55) | (nodes["ai_illicit_probability"] >= 0.65)).astype(int)

    nodes["transaction_threshold_flag"] = (value_proxy >= high_value_cutoff).astype(int)
    nodes["rapid_transaction_flag"] = ((nodes["out_degree"] + nodes["in_degree"]) >= spike_cutoff).astype(int)
    nodes["customer_review_flag"] = (
        nodes["transaction_threshold_flag"] |
        nodes["rapid_transaction_flag"] |
        nodes["high_risk_behavior_flag"]
    ).astype(int)
    nodes["geographic_risk_filter"] = "Unavailable in Elliptic on-chain dataset"
    nodes["measurable_risk_policy_status"] = np.where(nodes["customer_review_flag"] == 1, "Escalate", "Monitor")

    nodes["unusual_spending_detection"] = nodes["ai_flagged_suspicious"]
    nodes["transaction_spike_flag"] = ((nodes["change_score"] >= 0.6) | (nodes["burst_score"] >= 0.7)).astype(int)
    nodes["failed_payment_pattern_alert"] = "Not observable from Elliptic transaction graph"
    nodes["predictive_risk_flag"] = (nodes["ai_illicit_probability"] >= 0.65).astype(int)
    nodes["ai_model_name"] = "GraphSAGE_AML"

    columns = [
        "tx_id",
        "component_id",
        "time_step",
        "label",
        "payment_rail",
        "monitoring_framework",
        "real_time_monitoring_flag",
        "transaction_window_volume",
        "duplicate_counterparty_flag",
        "unusual_payment_flag",
        "high_risk_behavior_flag",
        "transaction_threshold_flag",
        "rapid_transaction_flag",
        "customer_level_risk_score",
        "customer_review_flag",
        "geographic_risk_filter",
        "measurable_risk_policy_status",
        "unusual_spending_detection",
        "transaction_spike_flag",
        "failed_payment_pattern_alert",
        "predictive_risk_flag",
        "ai_model_name",
        "ai_illicit_probability",
        "ai_risk_level",
        "risk_score",
        "risk_level",
        "split_score",
        "layering_score",
        "entry_exit_score",
        "burst_score",
        "change_score",
        "in_degree",
        "out_degree",
        "pagerank",
        "component_size",
        "explanation",
    ]
    return nodes[columns].sort_values(["ai_illicit_probability", "risk_score"], ascending=[False, False]).reset_index(drop=True)


def _build_summary_sheet(transactions: pd.DataFrame) -> pd.DataFrame:
    total = len(transactions)
    return pd.DataFrame(
        [
            {"metric": "Transactions monitored", "value": total},
            {"metric": "AI high-risk alerts", "value": int((transactions["ai_risk_level"] == "High").sum())},
            {"metric": "Rule-based high-risk alerts", "value": int((transactions["risk_level"] == "High").sum())},
            {"metric": "Transactions routed for review", "value": int(transactions["customer_review_flag"].sum())},
            {"metric": "Spike alerts", "value": int(transactions["transaction_spike_flag"].sum())},
            {"metric": "High-value threshold alerts", "value": int(transactions["transaction_threshold_flag"].sum())},
            {"metric": "Average AI illicit probability", "value": float(transactions["ai_illicit_probability"].mean())},
            {"metric": "Average composite risk score", "value": float(transactions["risk_score"].mean())},
        ]
    )


def _build_ai_alerts_sheet(transactions: pd.DataFrame) -> pd.DataFrame:
    return transactions[
        [
            "tx_id",
            "time_step",
            "label",
            "ai_illicit_probability",
            "ai_risk_level",
            "risk_score",
            "risk_level",
            "transaction_spike_flag",
            "unusual_spending_detection",
            "predictive_risk_flag",
            "explanation",
        ]
    ].head(500)


def _build_network_cases_sheet(transactions: pd.DataFrame) -> pd.DataFrame:
    grouped = (
        transactions.groupby("component_id")
        .agg(
            transaction_count=("tx_id", "count"),
            avg_ai_illicit_probability=("ai_illicit_probability", "mean"),
            avg_risk_score=("risk_score", "mean"),
            high_risk_nodes=("risk_level", lambda values: int((values == "High").sum())),
            ai_high_risk_nodes=("ai_risk_level", lambda values: int((values == "High").sum())),
            review_flags=("customer_review_flag", "sum"),
        )
        .reset_index()
        .sort_values(["avg_ai_illicit_probability", "avg_risk_score"], ascending=[False, False])
    )
    grouped["case_priority"] = pd.cut(
        grouped["avg_ai_illicit_probability"],
        bins=[-0.001, 0.35, 0.65, 1.0],
        labels=["Low", "Medium", "High"],
    ).astype(str)
    return grouped.head(1000)


def _build_dictionary_sheet() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {"field": "payment_rail", "description": "Transaction rail monitored by the dashboard. Elliptic data is blockchain-only."},
            {"field": "transaction_threshold_flag", "description": "Rule-based alert triggered when a transaction's feature proxy is in the top 5% of the monitored dataset."},
            {"field": "rapid_transaction_flag", "description": "Rule-based alert for high local transaction velocity using graph degree and time-step activity."},
            {"field": "customer_level_risk_score", "description": "Component-level average risk score used as a proxy for customer or entity-level exposure."},
            {"field": "geographic_risk_filter", "description": "Reference field for Power BI. Geographic attribution is not available in the Elliptic dataset."},
            {"field": "ai_illicit_probability", "description": "GraphSAGE probability that the local transaction ego-network resembles illicit behavior."},
            {"field": "ai_risk_level", "description": "Power BI-friendly banding of the GraphSAGE probability."},
            {"field": "risk_score", "description": "Composite rule-based blockchain network risk score from the prototype detector."},
            {"field": "failed_payment_pattern_alert", "description": "Placeholder governance field. Failed payment attempts are not directly observable in this blockchain dataset."},
        ]
    )


def _build_elliptic2_node_frame(training: dict) -> pd.DataFrame:
    nodes = training["nodes_reduced"].copy()
    node_id_col = training["node_id_col"]
    node_comp_col = training["node_comp_col"]
    label_col = training["label_col"]
    component_scores = score_component_subgraphs(
        model=training["model"],
        device=training["device"],
        nodes=training["nodes_reduced"],
        edges=training["edges_reduced"],
        connected_components=training["connected_components_reduced"],
        features=training["features"],
        node_ids=training["node_ids"],
        node_id_col=node_id_col,
        comp_col=training["comp_col"],
        node_comp_col=node_comp_col,
        label_col=label_col,
    )
    component_scores["component_id"] = component_scores["component_id"].astype(str)
    nodes["component_id"] = nodes[node_comp_col].astype(str)
    nodes = nodes.merge(component_scores, on="component_id", how="left")
    nodes["tx_id"] = nodes[node_id_col].astype(str)
    nodes["time_step"] = 0
    nodes["label"] = nodes["component_id"].map(
        dict(zip(
            training["connected_components_reduced"][training["comp_col"]].astype(str),
            training["connected_components_reduced"][label_col].map({0: "licit", 1: "suspicious"}),
        ))
    ).fillna("unknown")
    return nodes


def _minmax_series(series: pd.Series) -> pd.Series:
    clean = pd.to_numeric(series, errors="coerce").fillna(0.0).astype(float)
    lower = float(clean.min())
    upper = float(clean.max())
    if np.isclose(lower, upper):
        return pd.Series(np.zeros(len(clean)), index=clean.index)
    return (clean - lower) / (upper - lower)


def build_powerbi_workbook(
    data_dir: str | Path,
    output_path: str | Path,
    dataset_type: str = "elliptic",
    num_hops: int = 1,
    pca_dims: int = 32,
    epochs: int = 10,
    batch_size: int = 64,
    licit_ratio: int = 10,
) -> dict:
    config = GraphSAGEConfig(
        dataset_path=str(data_dir),
        num_hops=num_hops,
        pca_dims=pca_dims,
        epochs=epochs,
        batch_size=batch_size,
        licit_ratio=licit_ratio,
    )

    if dataset_type == "elliptic2":
        dataset = load_elliptic2_component_dataset(data_dir)
        training = fit_component_graphsage_pipeline(dataset.nodes, dataset.edges, dataset.connected_components, config)
        scored_base = _build_elliptic2_node_frame(training)
        detector_nodes = scored_base.copy()
        detector_edges = training["edges_reduced"].copy()
        detector_nodes["tx_id"] = detector_nodes["tx_id"].astype(str)
        detector_edges.columns = ["source", "target"]
        detector_edges["source"] = detector_edges["source"].astype(str)
        detector_edges["target"] = detector_edges["target"].astype(str)
        rule_result = analyze_transaction_network(detector_nodes, detector_edges, dataset.metadata)
        rule_result.nodes["tx_id"] = rule_result.nodes["tx_id"].astype(str)
        ai_scores = scored_base[["tx_id", "ai_illicit_probability", "ai_prediction", "ai_flagged_suspicious", "ai_risk_level"]].copy()
    else:
        dataset = load_elliptic_dataset(data_dir)
        training = fit_elliptic_graphsage_pipeline(dataset.nodes, dataset.edges, config)
        rule_result = analyze_transaction_network(training["nodes_full"], training["edges_full"], dataset.metadata)
        ai_scores = score_elliptic_transactions(
            model=training["model"],
            device=training["device"],
            nodes=training["nodes_full"],
            edges=training["edges_full"],
            features=training["features"],
            node_ids=training["node_ids"],
            num_hops=num_hops,
            batch_size=batch_size,
        )
        rule_result.nodes["tx_id"] = rule_result.nodes["tx_id"].astype(str)
        ai_scores["tx_id"] = ai_scores["tx_id"].astype(str)

    scored_nodes = rule_result.nodes.merge(ai_scores, on="tx_id", how="left")
    scored_nodes["ai_illicit_probability"] = scored_nodes["ai_illicit_probability"].fillna(0.0)
    scored_nodes["ai_prediction"] = scored_nodes["ai_prediction"].fillna(0).astype(int)
    scored_nodes["ai_flagged_suspicious"] = scored_nodes["ai_flagged_suspicious"].fillna(0).astype(int)
    scored_nodes["ai_risk_level"] = scored_nodes["ai_risk_level"].fillna("Low")

    transactions = _build_transactions_sheet(scored_nodes, rule_result.graph)
    workbook = {
        "Transactions": transactions,
        "Risk_Summary": _build_summary_sheet(transactions),
        "AI_Alerts": _build_ai_alerts_sheet(transactions),
        "Network_Cases": _build_network_cases_sheet(transactions),
        "Data_Dictionary": _build_dictionary_sheet(),
    }

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(output_path) as writer:
        for sheet_name, frame in workbook.items():
            frame.to_excel(writer, sheet_name=sheet_name, index=False)

    return {
        "output_path": str(output_path),
        "training_metrics": training["metrics"],
        "training_elapsed_seconds": training["elapsed_seconds"],
        "rows_exported": int(len(transactions)),
        "sheets": list(workbook.keys()),
    }


def _build_synthetic_classification_sheet(transactions: pd.DataFrame) -> pd.DataFrame:
    return transactions[
        [
            "tx_id",
            "component_id",
            "timestamp",
            "sender_account",
            "receiver_account",
            "amount",
            "transaction_type",
            "ai_illicit_probability",
            "model_category",
            "suspicious_flag",
            "risk_band",
            "behavior_band",
            "composite_risk_score",
            "fraud_feature_score",
            "explanation",
        ]
    ].sort_values(["ai_illicit_probability", "composite_risk_score"], ascending=[False, False]).reset_index(drop=True)


def _build_synthetic_component_sheet(transactions: pd.DataFrame) -> pd.DataFrame:
    return (
        transactions.groupby("component_id")
        .agg(
            transaction_count=("tx_id", "count"),
            avg_amount=("amount", "mean"),
            avg_ai_probability=("ai_illicit_probability", "mean"),
            suspicious_transactions=("suspicious_flag", lambda values: int((values == "Suspicious").sum())),
            high_risk_transactions=("risk_band", lambda values: int((values == "High Risk").sum())),
            unusual_behaviour_transactions=("behavior_band", lambda values: int((values == "Unusual Behaviour").sum())),
            avg_cluster_size=("cluster_size", "mean"),
            avg_connection_density=("connection_density", "mean"),
        )
        .reset_index()
        .sort_values(["avg_ai_probability", "high_risk_transactions"], ascending=[False, False])
    )


def _build_synthetic_summary_sheet(transactions: pd.DataFrame, model_path: str) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {"metric": "Transactions generated", "value": int(len(transactions))},
            {"metric": "Suspicious transactions", "value": int((transactions["suspicious_flag"] == "Suspicious").sum())},
            {"metric": "High-risk transactions", "value": int((transactions["risk_band"] == "High Risk").sum())},
            {"metric": "Unusual behaviour transactions", "value": int((transactions["behavior_band"] == "Unusual Behaviour").sum())},
            {"metric": "Average AI illicit probability", "value": float(transactions["ai_illicit_probability"].mean())},
            {"metric": "Average composite risk score", "value": float(transactions["composite_risk_score"].mean())},
            {"metric": "Model checkpoint", "value": Path(model_path).name},
            {"metric": "Components scored", "value": int(transactions["component_id"].nunique())},
        ]
    )


def _build_synthetic_dictionary_sheet() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {"field": "in_degree", "description": "Incoming graph connections for each transaction node in the synthetic flow graph."},
            {"field": "out_degree", "description": "Outgoing graph connections for each transaction node in the synthetic flow graph."},
            {"field": "average_transaction_amount", "description": "Sender-level historical average transaction amount."},
            {"field": "maximum_transaction_amount", "description": "Sender-level historical maximum transaction amount."},
            {"field": "average_time_gap_between_transactions", "description": "Average number of minutes between a sender's transactions."},
            {"field": "number_of_unique_destination_wallets", "description": "Count of distinct receivers seen from the sender account."},
            {"field": "cluster_size", "description": "Number of synthetic transactions in the connected transaction cluster."},
            {"field": "connection_density", "description": "Directed edge density inside the component used for network risk context."},
            {"field": "hop_count", "description": "Breadth-first hop distance from the first transaction in the connected component."},
            {"field": "time_since_last_transaction", "description": "Minutes since the sender's previous transaction."},
            {"field": "spending_deviation_score", "description": "Normalized deviation of the amount from the sender's past behavior."},
            {"field": "velocity_score", "description": "Normalized velocity indicator based on recent activity concentration."},
            {"field": "geo_anomaly_score", "description": "Synthetic geographic anomaly indicator for cross-border or unusual routing."},
            {"field": "ai_illicit_probability", "description": "GraphSAGE checkpoint probability assigned at the synthetic component level and mapped to transactions."},
            {"field": "suspicious_flag", "description": "Business label: Suspicious or Not Suspicious."},
            {"field": "risk_band", "description": "Business label: High Risk or Low Risk."},
            {"field": "behavior_band", "description": "Business label: Unusual Behaviour or Normal Behaviour."},
        ]
    )


def build_synthetic_powerbi_workbook(
    output_path: str | Path,
    model_path: str | Path,
    num_transactions: int = 50,
    seed: int = 42,
) -> dict:
    synthetic = generate_powerbi_synthetic_dataset(num_transactions=num_transactions, seed=seed)
    transactions = synthetic.transactions.copy()
    nodes = synthetic.nodes.copy()
    edges = synthetic.edges.copy()
    connected_components = synthetic.connected_components.copy()

    model, device, architecture = load_graphsage_checkpoint(model_path)
    expected_input_dim = architecture["input_dim"]
    if expected_input_dim != 1:
        raise ValueError(f"Synthetic workbook generator expects a 1-D checkpoint input, found {expected_input_dim}.")

    component_labels = connected_components.rename(columns={"component_label": "label"})
    scores = score_component_subgraphs(
        model=model,
        device=device,
        nodes=nodes,
        edges=edges,
        connected_components=component_labels,
        features=nodes[["model_input_feature"]].to_numpy(dtype=np.float32),
        node_ids=nodes["tx_id"].to_numpy(),
        node_id_col="tx_id",
        comp_col="component_id",
        node_comp_col="component_id",
        label_col="label",
    )

    transactions = transactions.merge(
        scores[["component_id", "ai_illicit_probability", "ai_prediction", "ai_flagged_suspicious", "ai_risk_level"]],
        on="component_id",
        how="left",
    )
    transactions["ai_relative_risk"] = _minmax_series(transactions["ai_illicit_probability"])
    transactions["model_category"] = np.where(transactions["ai_relative_risk"] >= 0.75, "Checkpoint flagged", "Checkpoint clear")
    transactions["composite_risk_score"] = (
        0.45 * transactions["ai_relative_risk"].fillna(0.0)
        + 0.30 * transactions["fraud_feature_score"].fillna(0.0)
        + 0.10 * _minmax_series(transactions["velocity_score"])
        + 0.10 * _minmax_series(transactions["spending_deviation_score"])
        + 0.05 * _minmax_series(transactions["geo_anomaly_score"])
    ).clip(0.0, 1.0)
    transactions["suspicious_flag"] = np.where(
        (transactions["ai_relative_risk"] >= 0.75) | (transactions["composite_risk_score"] >= 0.58),
        "Suspicious",
        "Not Suspicious",
    )
    transactions["risk_band"] = np.where(
        (transactions["ai_relative_risk"] >= 0.85) | (transactions["composite_risk_score"] >= 0.68),
        "High Risk",
        "Low Risk",
    )
    transactions["behavior_band"] = np.where(
        (transactions["velocity_score"] >= 0.55)
        | (transactions["spending_deviation_score"] >= 0.50)
        | (transactions["geo_anomaly_score"] >= 0.55),
        "Unusual Behaviour",
        "Normal Behaviour",
    )
    transactions["explanation"] = np.select(
        [
            transactions["risk_band"] == "High Risk",
            transactions["behavior_band"] == "Unusual Behaviour",
        ],
        [
            "High checkpoint probability or elevated composite risk across graph and behavioral features.",
            "Behavioral indicators deviated from the sender baseline or routing profile.",
        ],
        default="Activity remains within expected synthetic monitoring thresholds.",
    )

    combined = transactions[
        [
            "tx_id",
            "timestamp",
            "sender_account",
            "receiver_account",
            "amount",
            "transaction_type",
            "time_since_last_transaction",
            "spending_deviation_score",
            "velocity_score",
            "geo_anomaly_score",
            "in_degree",
            "out_degree",
            "average_transaction_amount",
            "maximum_transaction_amount",
            "average_time_gap_between_transactions",
            "number_of_unique_destination_wallets",
            "cluster_size",
            "connection_density",
            "hop_count",
            "fraud_feature_score",
            "ai_illicit_probability",
            "suspicious_flag",
            "risk_band",
            "behavior_band",
            "model_category",
            "composite_risk_score",
            "explanation",
            "component_id",
            "label",
        ]
    ].sort_values(["timestamp", "tx_id"]).reset_index(drop=True)

    workbook = {
        "Transactions": combined,
        "Classification_Output": _build_synthetic_classification_sheet(combined),
        "Risk_Summary": _build_synthetic_summary_sheet(combined, str(model_path)),
        "Network_Components": _build_synthetic_component_sheet(combined),
        "Data_Dictionary": _build_synthetic_dictionary_sheet(),
    }

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(output_path, engine="openpyxl") as writer:
        for sheet_name, frame in workbook.items():
            frame.to_excel(writer, sheet_name=sheet_name, index=False)

    return {
        "output_path": str(output_path),
        "rows_exported": int(len(combined)),
        "sheets": list(workbook.keys()),
        "model_path": str(model_path),
        "model_architecture": architecture,
    }
