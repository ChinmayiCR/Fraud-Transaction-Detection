from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


@dataclass
class TransactionDataset:
    nodes: pd.DataFrame
    edges: pd.DataFrame
    metadata: dict


@dataclass
class ComponentDataset:
    nodes: pd.DataFrame
    edges: pd.DataFrame
    connected_components: pd.DataFrame
    metadata: dict


@dataclass
class SyntheticWorkbookDataset:
    transactions: pd.DataFrame
    nodes: pd.DataFrame
    edges: pd.DataFrame
    connected_components: pd.DataFrame
    metadata: dict


ELLIPTIC_FILES = {
    "features": "elliptic_txs_features.csv",
    "edges": "elliptic_txs_edgelist.csv",
    "classes": "elliptic_txs_classes.csv",
}

ELLIPTIC2_FILES = {
    "nodes": "nodes.csv",
    "edges": "edges.csv",
    "connected_components": "connected_components.csv",
}


def load_elliptic_dataset(data_dir: str | Path) -> TransactionDataset:
    data_path = Path(data_dir)
    missing = [name for name in ELLIPTIC_FILES.values() if not (data_path / name).exists()]
    if missing:
        raise FileNotFoundError(
            "Missing Elliptic CSV files: "
            + ", ".join(missing)
            + f" in {data_path}"
        )

    raw_features = pd.read_csv(data_path / ELLIPTIC_FILES["features"], header=None)
    raw_classes = pd.read_csv(data_path / ELLIPTIC_FILES["classes"])
    raw_edges = pd.read_csv(data_path / ELLIPTIC_FILES["edges"])

    feature_columns = ["tx_id", "time_step"] + [f"f_{idx}" for idx in range(2, raw_features.shape[1])]
    raw_features.columns = feature_columns

    label_map = {"1": "illicit", "2": "licit", "unknown": "unknown", 1: "illicit", 2: "licit"}
    raw_classes = raw_classes.rename(columns={"txId": "tx_id", "class": "label"})
    raw_classes["label"] = raw_classes["label"].map(label_map).fillna("unknown")

    raw_edges = raw_edges.rename(columns={"txId1": "source", "txId2": "target"})

    nodes = raw_features.merge(raw_classes, on="tx_id", how="left")
    nodes["label"] = nodes["label"].fillna("unknown")

    metadata = {
        "dataset_name": "Elliptic transaction dataset",
        "source_type": "elliptic",
        "node_count": int(len(nodes)),
        "edge_count": int(len(raw_edges)),
        "time_steps": int(nodes["time_step"].nunique()),
    }
    return TransactionDataset(nodes=nodes, edges=raw_edges, metadata=metadata)


def load_elliptic2_component_dataset(data_dir: str | Path) -> ComponentDataset:
    data_path = Path(data_dir)
    missing = [name for name in ELLIPTIC2_FILES.values() if not (data_path / name).exists()]
    if missing:
        raise FileNotFoundError(
            "Missing Elliptic2 CSV files: "
            + ", ".join(missing)
            + f" in {data_path}"
        )

    nodes = pd.read_csv(data_path / ELLIPTIC2_FILES["nodes"])
    edges = pd.read_csv(data_path / ELLIPTIC2_FILES["edges"])
    connected_components = pd.read_csv(data_path / ELLIPTIC2_FILES["connected_components"])

    metadata = {
        "dataset_name": "Elliptic2 component dataset",
        "source_type": "elliptic2",
        "node_count": int(len(nodes)),
        "edge_count": int(len(edges)),
        "component_count": int(len(connected_components)),
    }
    return ComponentDataset(nodes=nodes, edges=edges, connected_components=connected_components, metadata=metadata)


def generate_synthetic_dataset(seed: int = 7) -> TransactionDataset:
    rng = np.random.default_rng(seed)

    tx_rows: list[dict] = []
    edge_rows: list[dict] = []

    def add_node(tx_id: str, time_step: int, label: str, amount: float, fee: float, in_count: int, out_count: int):
        tx_rows.append(
            {
                "tx_id": tx_id,
                "time_step": time_step,
                "f_2": amount,
                "f_3": fee,
                "f_4": in_count,
                "f_5": out_count,
                "f_6": amount / max(in_count, 1),
                "f_7": amount / max(out_count, 1),
                "label": label,
            }
        )

    def add_edge(source: str, target: str):
        edge_rows.append({"source": source, "target": target})

    for idx in range(18):
        tx_id = f"N{idx:03d}"
        time_step = int(rng.integers(1, 7))
        amount = float(rng.normal(90, 18))
        fee = float(abs(rng.normal(0.7, 0.15)))
        add_node(
            tx_id=tx_id,
            time_step=time_step,
            label="licit",
            amount=max(amount, 10.0),
            fee=max(fee, 0.05),
            in_count=int(rng.integers(1, 3)),
            out_count=int(rng.integers(1, 3)),
        )

    for idx in range(17):
        add_edge(f"N{idx:03d}", f"N{idx + 1:03d}")

    add_node("SPLIT_IN", 8, "unknown", 900.0, 1.5, 1, 6)
    split_targets = []
    for idx in range(6):
        tx_id = f"SPLIT_{idx}"
        split_targets.append(tx_id)
        add_node(tx_id, 8, "unknown", 145.0 + idx, 0.4, 1, 1)
        add_edge("SPLIT_IN", tx_id)

    add_node("LAYER_A", 9, "unknown", 850.0, 0.9, 6, 1)
    add_node("LAYER_B", 10, "unknown", 835.0, 0.9, 1, 1)
    add_node("LAYER_C", 11, "unknown", 820.0, 0.9, 1, 1)
    add_node("EXIT_X", 12, "illicit", 800.0, 1.2, 1, 4)
    add_node("EXIT_Y", 12, "illicit", 790.0, 1.1, 1, 4)

    for tx_id in split_targets:
        add_edge(tx_id, "LAYER_A")
    add_edge("LAYER_A", "LAYER_B")
    add_edge("LAYER_B", "LAYER_C")
    add_edge("LAYER_C", "EXIT_X")
    add_edge("LAYER_C", "EXIT_Y")

    for idx in range(4):
        cash_id = f"CASH_{idx}"
        add_node(cash_id, 12, "unknown", 190.0 + idx * 5, 0.6, 1, 0)
        add_edge("EXIT_X", cash_id)
        add_edge("EXIT_Y", cash_id)

    nodes = pd.DataFrame(tx_rows)
    edges = pd.DataFrame(edge_rows)
    metadata = {
        "dataset_name": "Synthetic FIU demo",
        "source_type": "synthetic",
        "node_count": int(len(nodes)),
        "edge_count": int(len(edges)),
        "time_steps": int(nodes["time_step"].nunique()),
        "scenario": "fund splitting -> layering -> exit",
    }
    return TransactionDataset(nodes=nodes, edges=edges, metadata=metadata)


def generate_powerbi_synthetic_dataset(num_transactions: int = 50, seed: int = 42) -> SyntheticWorkbookDataset:
    if num_transactions != 50:
        raise ValueError("This workbook generator is currently configured for exactly 50 synthetic transactions.")

    rng = np.random.default_rng(seed)
    base_time = pd.Timestamp("2026-04-01 08:00:00")
    tx_rows: list[dict] = []
    edge_rows: list[dict] = []
    component_rows: list[dict] = []
    sender_last_seen: dict[str, pd.Timestamp] = {}
    sender_amount_history: dict[str, list[float]] = {}
    sender_receiver_history: dict[str, set[str]] = {}

    normal_types = ["deposit", "transfer", "payment", "withdrawal"]
    suspicious_types = ["deposit", "transfer", "transfer", "swap", "withdrawal"]

    component_specs = [
        {"component_id": "C01", "pattern": "normal", "size": 5, "geo_bias": 0.10},
        {"component_id": "C02", "pattern": "normal", "size": 5, "geo_bias": 0.12},
        {"component_id": "C03", "pattern": "normal", "size": 5, "geo_bias": 0.14},
        {"component_id": "C04", "pattern": "normal", "size": 5, "geo_bias": 0.16},
        {"component_id": "C05", "pattern": "normal", "size": 5, "geo_bias": 0.18},
        {"component_id": "C06", "pattern": "normal", "size": 5, "geo_bias": 0.20},
        {"component_id": "C07", "pattern": "suspicious", "size": 10, "geo_bias": 0.78},
        {"component_id": "C08", "pattern": "suspicious", "size": 10, "geo_bias": 0.85},
    ]

    def add_transaction(
        tx_id: str,
        component_id: str,
        timestamp: pd.Timestamp,
        sender: str,
        receiver: str,
        amount: float,
        tx_type: str,
        geo_score: float,
        label: str,
    ) -> None:
        history = sender_amount_history.get(sender, [])
        mean_amount = float(np.mean(history)) if history else amount
        std_amount = float(np.std(history)) if history else max(amount * 0.1, 1.0)
        spending_deviation = min(abs(amount - mean_amount) / max(std_amount, 1.0), 5.0) / 5.0

        last_seen = sender_last_seen.get(sender)
        time_since_last = float((timestamp - last_seen).total_seconds() / 60.0) if last_seen is not None else 1440.0
        txs_last_day = sum(1 for value in history[-6:] if value is not None) + 1
        velocity_score = min(txs_last_day / max(time_since_last / 60.0, 1.0), 5.0) / 5.0

        tx_rows.append(
            {
                "tx_id": tx_id,
                "component_id": component_id,
                "timestamp": timestamp,
                "sender_account": sender,
                "receiver_account": receiver,
                "amount": round(float(amount), 2),
                "transaction_type": tx_type,
                "time_since_last_transaction": round(time_since_last, 2),
                "spending_deviation_score": round(float(spending_deviation), 4),
                "velocity_score": round(float(velocity_score), 4),
                "geo_anomaly_score": round(float(geo_score), 4),
                "label": label,
            }
        )

        sender_last_seen[sender] = timestamp
        sender_amount_history.setdefault(sender, []).append(float(amount))
        sender_receiver_history.setdefault(sender, set()).add(receiver)

    tx_counter = 1
    for spec_index, spec in enumerate(component_specs):
        component_id = spec["component_id"]
        pattern = spec["pattern"]
        size = spec["size"]
        is_suspicious = pattern == "suspicious"

        if not is_suspicious:
            accounts = [f"{component_id}_W{idx:02d}" for idx in range(size + 1)]
            timestamp = base_time + pd.Timedelta(days=spec_index)
            previous_tx_id = None
            for idx in range(size):
                amount = float(rng.normal(185 + spec_index * 12, 28))
                tx_id = f"TX{tx_counter:03d}"
                tx_counter += 1
                add_transaction(
                    tx_id=tx_id,
                    component_id=component_id,
                    timestamp=timestamp,
                    sender=accounts[idx],
                    receiver=accounts[idx + 1],
                    amount=max(amount, 35.0),
                    tx_type=normal_types[idx % len(normal_types)],
                    geo_score=min(spec["geo_bias"] + rng.uniform(0.0, 0.08), 0.35),
                    label="licit",
                )
                if previous_tx_id is not None:
                    edge_rows.append({"source": previous_tx_id, "target": tx_id})
                previous_tx_id = tx_id
                timestamp += pd.Timedelta(hours=int(rng.integers(8, 28)))
        else:
            hub = f"{component_id}_HUB"
            layers = [f"{component_id}_L{idx}" for idx in range(1, 4)]
            cashouts = [f"{component_id}_C{idx}" for idx in range(1, 3)]
            source_wallet = f"{component_id}_SRC"
            sink_wallet = f"{component_id}_SINK"
            timeline = [
                (source_wallet, hub, 9800.0),
                (hub, layers[0], 3200.0),
                (hub, layers[1], 3150.0),
                (hub, layers[2], 3100.0),
                (layers[0], cashouts[0], 3000.0),
                (layers[1], cashouts[0], 2960.0),
                (layers[2], cashouts[1], 2925.0),
                (cashouts[0], sink_wallet, 2880.0),
                (cashouts[1], sink_wallet, 2860.0),
                (sink_wallet, f"{component_id}_EXT", 2840.0),
            ]
            timestamp = base_time + pd.Timedelta(days=spec_index, hours=2)
            tx_ids: list[str] = []
            for idx, (sender, receiver, amount) in enumerate(timeline):
                tx_id = f"TX{tx_counter:03d}"
                tx_counter += 1
                tx_ids.append(tx_id)
                add_transaction(
                    tx_id=tx_id,
                    component_id=component_id,
                    timestamp=timestamp,
                    sender=sender,
                    receiver=receiver,
                    amount=amount + float(rng.normal(0, 25)),
                    tx_type=suspicious_types[idx % len(suspicious_types)],
                    geo_score=min(spec["geo_bias"] + rng.uniform(0.05, 0.18), 0.99),
                    label="suspicious",
                )
                timestamp += pd.Timedelta(minutes=int(rng.integers(3, 18)))

            edge_rows.extend(
                [
                    {"source": tx_ids[0], "target": tx_ids[1]},
                    {"source": tx_ids[0], "target": tx_ids[2]},
                    {"source": tx_ids[0], "target": tx_ids[3]},
                    {"source": tx_ids[1], "target": tx_ids[4]},
                    {"source": tx_ids[2], "target": tx_ids[5]},
                    {"source": tx_ids[3], "target": tx_ids[6]},
                    {"source": tx_ids[4], "target": tx_ids[7]},
                    {"source": tx_ids[5], "target": tx_ids[7]},
                    {"source": tx_ids[6], "target": tx_ids[8]},
                    {"source": tx_ids[7], "target": tx_ids[9]},
                    {"source": tx_ids[8], "target": tx_ids[9]},
                ]
            )

        component_rows.append(
            {
                "component_id": component_id,
                "component_label": 1 if is_suspicious else 0,
                "pattern": pattern,
            }
        )

    transactions = pd.DataFrame(tx_rows).sort_values("timestamp").reset_index(drop=True)
    edges = pd.DataFrame(edge_rows)
    connected_components = pd.DataFrame(component_rows)

    graph = pd.DataFrame({"tx_id": transactions["tx_id"]})
    in_degree = edges["target"].value_counts()
    out_degree = edges["source"].value_counts()
    graph["in_degree"] = graph["tx_id"].map(in_degree).fillna(0).astype(int)
    graph["out_degree"] = graph["tx_id"].map(out_degree).fillna(0).astype(int)
    transactions = transactions.merge(graph, on="tx_id", how="left")

    sender_stats = (
        transactions.groupby("sender_account")
        .agg(
            average_transaction_amount=("amount", "mean"),
            maximum_transaction_amount=("amount", "max"),
            average_time_gap_between_transactions=("time_since_last_transaction", "mean"),
            number_of_unique_destination_wallets=("receiver_account", "nunique"),
        )
        .reset_index()
    )
    transactions = transactions.merge(sender_stats, on="sender_account", how="left")

    component_size = transactions.groupby("component_id")["tx_id"].count().rename("cluster_size")
    edge_component = (
        edges.merge(transactions[["tx_id", "component_id"]], left_on="source", right_on="tx_id", how="left")
        .drop(columns=["tx_id"])
    )
    density_rows = []
    for component_id, size in component_size.items():
        component_edges = int((edge_component["component_id"] == component_id).sum())
        possible = max(size * (size - 1), 1)
        density_rows.append(
            {
                "component_id": component_id,
                "cluster_size": int(size),
                "connection_density": component_edges / possible,
            }
        )
    density = pd.DataFrame(density_rows)
    transactions = transactions.merge(density, on="component_id", how="left")

    hop_rows = []
    for component_id, component_frame in transactions.groupby("component_id"):
        local_tx_ids = component_frame.sort_values("timestamp")["tx_id"].tolist()
        root = local_tx_ids[0]
        adjacency: dict[str, list[str]] = {}
        for row in edges.itertuples(index=False):
            adjacency.setdefault(str(row.source), []).append(str(row.target))
        hop_lookup = {root: 0}
        queue = [root]
        while queue:
            current = queue.pop(0)
            for neighbor in adjacency.get(current, []):
                if neighbor in hop_lookup:
                    continue
                hop_lookup[neighbor] = hop_lookup[current] + 1
                queue.append(neighbor)
        for tx_id in local_tx_ids:
            hop_rows.append({"tx_id": tx_id, "hop_count": hop_lookup.get(tx_id, 0)})
    hops = pd.DataFrame(hop_rows)
    transactions = transactions.merge(hops, on="tx_id", how="left")

    component_amount_mean = transactions.groupby("component_id")["amount"].transform("mean")
    component_amount_std = transactions.groupby("component_id")["amount"].transform("std").fillna(1.0)
    transactions["fraud_feature_score"] = (
        0.14 * (transactions["time_since_last_transaction"].rsub(transactions["time_since_last_transaction"].max()) / max(transactions["time_since_last_transaction"].max(), 1.0))
        + 0.14 * (transactions["spending_deviation_score"])
        + 0.12 * (transactions["velocity_score"])
        + 0.12 * (transactions["geo_anomaly_score"])
        + 0.08 * (transactions["average_transaction_amount"] / max(float(transactions["average_transaction_amount"].max()), 1.0))
        + 0.10 * (transactions["maximum_transaction_amount"] / max(float(transactions["maximum_transaction_amount"].max()), 1.0))
        + 0.10 * (transactions["number_of_unique_destination_wallets"] / max(float(transactions["number_of_unique_destination_wallets"].max()), 1.0))
        + 0.08 * (transactions["cluster_size"] / max(float(transactions["cluster_size"].max()), 1.0))
        + 0.06 * (transactions["connection_density"] / max(float(transactions["connection_density"].max()), 1.0))
        + 0.06 * (transactions["hop_count"] / max(float(transactions["hop_count"].max()), 1.0))
    ).clip(0.0, 1.0)
    transactions["amount_zscore"] = ((transactions["amount"] - component_amount_mean).abs() / component_amount_std).round(4)

    nodes = transactions[
        [
            "tx_id",
            "component_id",
            "fraud_feature_score",
            "in_degree",
            "out_degree",
            "average_transaction_amount",
            "maximum_transaction_amount",
            "average_time_gap_between_transactions",
            "number_of_unique_destination_wallets",
            "cluster_size",
            "connection_density",
            "hop_count",
            "time_since_last_transaction",
            "spending_deviation_score",
            "velocity_score",
            "geo_anomaly_score",
        ]
    ].copy()
    nodes["model_input_feature"] = nodes["fraud_feature_score"].astype(float)

    metadata = {
        "dataset_name": "Synthetic transaction workbook dataset",
        "source_type": "synthetic_powerbi",
        "node_count": int(len(nodes)),
        "edge_count": int(len(edges)),
        "component_count": int(len(connected_components)),
        "suspicious_components": int(connected_components["component_label"].sum()),
    }
    return SyntheticWorkbookDataset(
        transactions=transactions,
        nodes=nodes,
        edges=edges,
        connected_components=connected_components,
        metadata=metadata,
    )
