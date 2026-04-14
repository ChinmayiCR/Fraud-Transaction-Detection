from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from pathlib import Path
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.metrics import average_precision_score, classification_report, confusion_matrix, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch_geometric.data import Data
    from torch_geometric.loader import DataLoader as PyGDataLoader
    from torch_geometric.nn import SAGEConv, global_max_pool, global_mean_pool
except Exception:  # pragma: no cover
    torch = None
    nn = None
    F = None
    Data = None
    PyGDataLoader = None
    SAGEConv = None
    global_max_pool = None
    global_mean_pool = None

warnings.filterwarnings("ignore")

NNModuleBase = nn.Module if nn is not None else object


@dataclass
class GraphSAGEConfig:
    dataset_path: str
    pca_dims: int = 32
    licit_ratio: int = 10
    num_hops: int = 1
    random_seed: int = 42
    batch_size: int = 64
    epochs: int = 30
    learning_rate: float = 1e-3
    hidden_dim: int = 64
    num_layers: int = 2
    dropout: float = 0.3
    train_ratio: float = 0.7
    val_ratio: float = 0.15
    model_output: str = "graphsage_aml.pt"


def _require_torch_stack() -> None:
    if torch is None or Data is None or PyGDataLoader is None or SAGEConv is None:
        raise ImportError(
            "GraphSAGE training requires torch and torch_geometric. "
            "Install the PyTorch + PyG stack before running train_graphsage.py."
        )


def _find_component_column(frame: pd.DataFrame) -> str:
    for column in frame.columns:
        lowered = column.lower()
        if "component" in lowered or "subgraph" in lowered:
            return column
    for column in frame.columns:
        lowered = column.lower()
        if "comp" in lowered:
            return column
    return frame.columns[1]


def _find_label_column(frame: pd.DataFrame) -> str:
    for column in frame.columns:
        lowered = column.lower()
        if "label" in lowered or "class" in lowered or "illicit" in lowered or "suspicious" in lowered:
            return column
    raise ValueError("Could not infer the connected-components label column.")


def _map_binary_labels(series: pd.Series) -> pd.Series:
    mapping = {
        "licit": 0,
        "suspicious": 1,
        "illicit": 1,
        "2": 0,
        "0": 0,
        "1": 1,
        2: 0,
        0: 0,
        1: 1,
        False: 0,
        True: 1,
    }
    mapped = series.map(mapping)
    if mapped.isna().any():
        numeric = pd.to_numeric(series, errors="coerce")
        mapped = mapped.fillna(numeric)
    if mapped.isna().any():
        raise ValueError("Connected-components labels must be convertible to binary 0/1 values.")
    return mapped.astype(int)


def reduce_component_dataset(
    nodes: pd.DataFrame,
    edges: pd.DataFrame,
    connected_components: pd.DataFrame,
    licit_ratio: int = 10,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, str, str, str, str]:
    label_col = _find_label_column(connected_components)
    comp_col = _find_component_column(connected_components)
    node_id_col = nodes.columns[0]
    node_comp_col = _find_component_column(nodes)

    cc = connected_components.copy()
    cc[label_col] = _map_binary_labels(cc[label_col])

    suspicious = cc[cc[label_col] == 1]
    licit = cc[cc[label_col] == 0]
    licit_keep = min(len(licit), max(len(suspicious), 1) * licit_ratio)
    licit_sampled = licit.sample(n=licit_keep, random_state=seed) if licit_keep > 0 else licit.iloc[0:0]
    cc_reduced = pd.concat([suspicious, licit_sampled], ignore_index=True)

    kept_components = set(cc_reduced[comp_col].tolist())
    nodes_reduced = nodes[nodes[node_comp_col].isin(kept_components)].copy().reset_index(drop=True)

    kept_node_ids = set(nodes_reduced[node_id_col].tolist())
    src_col, dst_col = edges.columns[0], edges.columns[1]
    edges_reduced = edges[
        edges[src_col].isin(kept_node_ids) & edges[dst_col].isin(kept_node_ids)
    ].copy().reset_index(drop=True)

    return nodes_reduced, edges_reduced, cc_reduced, node_id_col, comp_col, node_comp_col, label_col


def prepare_elliptic_dataset_for_graphsage(
    nodes: pd.DataFrame,
    edges: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    labeled_nodes = nodes[nodes["label"].isin(["licit", "illicit"])].copy().reset_index(drop=True)
    return nodes.copy().reset_index(drop=True), edges.copy().reset_index(drop=True), labeled_nodes


def compress_node_features(nodes: pd.DataFrame, node_id_col: str, node_comp_col: str, pca_dims: int) -> tuple[np.ndarray, np.ndarray, dict]:
    non_feature_columns = {node_id_col, node_comp_col}
    feature_columns = [
        column for column in nodes.columns
        if column not in non_feature_columns and pd.api.types.is_numeric_dtype(nodes[column])
    ]

    if not feature_columns:
        matrix = np.ones((len(nodes), 1), dtype=np.float32)
        details = {"feature_count": 0, "pca_dims": 1, "variance_explained": None}
        return matrix, nodes[node_id_col].to_numpy(), details

    raw = nodes[feature_columns].fillna(0).to_numpy(dtype=np.float32)
    scaled = StandardScaler().fit_transform(raw)
    actual_dims = min(pca_dims, scaled.shape[1], scaled.shape[0])
    pca = PCA(n_components=actual_dims, random_state=42)
    compressed = pca.fit_transform(scaled).astype(np.float32)
    details = {
        "feature_count": len(feature_columns),
        "pca_dims": actual_dims,
        "variance_explained": float(pca.explained_variance_ratio_.sum()),
    }
    return compressed, nodes[node_id_col].to_numpy(), details


def compress_transaction_features(nodes: pd.DataFrame, pca_dims: int) -> tuple[np.ndarray, np.ndarray, dict]:
    feature_columns = [column for column in nodes.columns if column.startswith("f_")]
    if not feature_columns:
        matrix = np.ones((len(nodes), 1), dtype=np.float32)
        details = {"feature_count": 0, "pca_dims": 1, "variance_explained": None}
        return matrix, nodes["tx_id"].to_numpy(), details

    raw = nodes[feature_columns].fillna(0).to_numpy(dtype=np.float32)
    scaled = StandardScaler().fit_transform(raw)
    actual_dims = min(pca_dims, scaled.shape[1], scaled.shape[0])
    pca = PCA(n_components=actual_dims, random_state=42)
    compressed = pca.fit_transform(scaled).astype(np.float32)
    details = {
        "feature_count": len(feature_columns),
        "pca_dims": actual_dims,
        "variance_explained": float(pca.explained_variance_ratio_.sum()),
    }
    return compressed, nodes["tx_id"].to_numpy(), details


def build_subgraph_dataset(
    nodes: pd.DataFrame,
    edges: pd.DataFrame,
    connected_components: pd.DataFrame,
    features: np.ndarray,
    node_ids: np.ndarray,
    node_id_col: str,
    comp_col: str,
    node_comp_col: str,
    label_col: str,
):
    _require_torch_stack()

    node_to_feature = {node_ids[idx]: features[idx] for idx in range(len(node_ids))}
    node_to_component = dict(zip(nodes[node_id_col], nodes[node_comp_col]))

    src_col, dst_col = edges.columns[0], edges.columns[1]
    component_edges: dict[object, list[tuple[object, object]]] = {}
    for source, target in zip(edges[src_col], edges[dst_col]):
        comp_value = node_to_component.get(source)
        if comp_value is None:
            continue
        component_edges.setdefault(comp_value, []).append((source, target))

    component_nodes: dict[object, list[object]] = {}
    for node_id, comp_value in node_to_component.items():
        component_nodes.setdefault(comp_value, []).append(node_id)

    labels = dict(zip(connected_components[comp_col], connected_components[label_col]))
    graph_list = []
    for component_id, label in labels.items():
        members = component_nodes.get(component_id, [])
        if not members:
            continue
        local_index = {node_id: idx for idx, node_id in enumerate(members)}
        x = np.stack([node_to_feature[node_id] for node_id in members])
        local_edges = component_edges.get(component_id, [])
        if local_edges:
            src_local = [local_index[src] for src, dst in local_edges if src in local_index and dst in local_index]
            dst_local = [local_index[dst] for src, dst in local_edges if src in local_index and dst in local_index]
            edge_index = torch.tensor([src_local, dst_local], dtype=torch.long)
        else:
            edge_index = torch.zeros((2, 0), dtype=torch.long)
        graph_list.append(
            Data(
                x=torch.tensor(x, dtype=torch.float32),
                edge_index=edge_index,
                y=torch.tensor([int(label)], dtype=torch.long),
                num_nodes=len(members),
                component_id=component_id,
            )
        )
    return graph_list


def _build_undirected_adjacency(edges: pd.DataFrame) -> dict[object, set[object]]:
    adjacency: dict[object, set[object]] = {}
    for source, target in zip(edges.iloc[:, 0], edges.iloc[:, 1]):
        adjacency.setdefault(source, set()).add(target)
        adjacency.setdefault(target, set()).add(source)
    return adjacency


def _build_directed_adjacency(edges: pd.DataFrame) -> dict[object, list[object]]:
    adjacency: dict[object, list[object]] = {}
    for source, target in zip(edges.iloc[:, 0], edges.iloc[:, 1]):
        adjacency.setdefault(source, []).append(target)
    return adjacency


def _ego_nodes(seed_id: object, adjacency: dict[object, set[object]], hops: int) -> list[object]:
    seen = {seed_id}
    queue = deque([(seed_id, 0)])
    ordered = [seed_id]
    while queue:
        node_id, depth = queue.popleft()
        if depth >= hops:
            continue
        for neighbor in adjacency.get(node_id, set()):
            if neighbor in seen:
                continue
            seen.add(neighbor)
            ordered.append(neighbor)
            queue.append((neighbor, depth + 1))
    return ordered


def build_elliptic_ego_graph_dataset(
    nodes: pd.DataFrame,
    edges: pd.DataFrame,
    seeds: pd.DataFrame,
    features: np.ndarray,
    node_ids: np.ndarray,
    num_hops: int,
):
    _require_torch_stack()

    node_to_feature = {node_ids[idx]: features[idx] for idx in range(len(node_ids))}
    adjacency = _build_undirected_adjacency(edges[["source", "target"]])
    outgoing = _build_directed_adjacency(edges[["source", "target"]])

    graph_list = []
    for row in seeds.itertuples(index=False):
        members = [node_id for node_id in _ego_nodes(row.tx_id, adjacency, num_hops) if node_id in node_to_feature]
        if not members:
            continue
        local_index = {node_id: idx for idx, node_id in enumerate(members)}
        member_set = set(members)
        x = np.stack([node_to_feature[node_id] for node_id in members])
        src_local = []
        dst_local = []
        for source in members:
            for target in outgoing.get(source, []):
                if target in member_set:
                    src_local.append(local_index[source])
                    dst_local.append(local_index[target])
        edge_index = (
            torch.tensor([src_local, dst_local], dtype=torch.long)
            if src_local
            else torch.zeros((2, 0), dtype=torch.long)
        )
        label = 1 if row.label == "illicit" else 0
        graph_list.append(
            Data(
                x=torch.tensor(x, dtype=torch.float32),
                edge_index=edge_index,
                y=torch.tensor([label], dtype=torch.long),
                num_nodes=len(members),
                tx_id=row.tx_id,
            )
        )
    return graph_list


class GraphSAGEAML(NNModuleBase):
    def __init__(self, in_dim: int, hidden_dim: int = 64, num_layers: int = 2, dropout: float = 0.3, num_classes: int = 2):
        _require_torch_stack()
        super().__init__()
        self.dropout = dropout
        self.convs = nn.ModuleList()
        self.batch_norms = nn.ModuleList()

        self.convs.append(SAGEConv(in_dim, hidden_dim))
        self.batch_norms.append(nn.BatchNorm1d(hidden_dim))
        for _ in range(num_layers - 1):
            self.convs.append(SAGEConv(hidden_dim, hidden_dim))
            self.batch_norms.append(nn.BatchNorm1d(hidden_dim))

        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x, edge_index, batch):
        for conv, norm in zip(self.convs, self.batch_norms):
            x = conv(x, edge_index)
            x = norm(x)
            x = F.relu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)

        pooled = torch.cat([global_mean_pool(x, batch), global_max_pool(x, batch)], dim=1)
        return self.classifier(pooled)


def infer_graphsage_checkpoint_architecture(state_dict: dict) -> dict:
    conv_weight_keys = sorted(
        key for key in state_dict
        if key.startswith("convs.") and key.endswith("lin_l.weight")
    )
    if not conv_weight_keys:
        raise ValueError("Checkpoint does not look like a GraphSAGEAML state dict.")

    input_dim = int(state_dict[conv_weight_keys[0]].shape[1])
    hidden_dim = int(state_dict[conv_weight_keys[0]].shape[0])
    num_layers = len(conv_weight_keys)
    classifier_out = int(state_dict["classifier.3.weight"].shape[0])
    return {
        "input_dim": input_dim,
        "hidden_dim": hidden_dim,
        "num_layers": num_layers,
        "num_classes": classifier_out,
    }


def load_graphsage_checkpoint(model_path: str | Path, device=None):
    _require_torch_stack()

    target_device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    raw_state = torch.load(model_path, map_location=target_device)
    if not isinstance(raw_state, dict):
        raise ValueError("Expected a raw state dict checkpoint.")

    architecture = infer_graphsage_checkpoint_architecture(raw_state)
    model = GraphSAGEAML(
        in_dim=architecture["input_dim"],
        hidden_dim=architecture["hidden_dim"],
        num_layers=architecture["num_layers"],
        num_classes=architecture["num_classes"],
    ).to(target_device)
    model.load_state_dict(raw_state)
    model.eval()
    return model, target_device, architecture


def _train_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0
    for batch in loader:
        batch = batch.to(device)
        optimizer.zero_grad()
        logits = model(batch.x, batch.edge_index, batch.batch)
        loss = criterion(logits, batch.y)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * batch.num_graphs
        correct += (logits.argmax(dim=1) == batch.y).sum().item()
        total += batch.num_graphs
    return total_loss / max(total, 1), correct / max(total, 1)


@torch.no_grad() if torch is not None else (lambda fn: fn)
def _evaluate(model, loader, device):
    model.eval()
    predictions = []
    probabilities = []
    labels = []
    for batch in loader:
        batch = batch.to(device)
        logits = model(batch.x, batch.edge_index, batch.batch)
        probs = F.softmax(logits, dim=1)[:, 1].cpu().numpy()
        predictions.extend(logits.argmax(dim=1).cpu().numpy())
        probabilities.extend(probs)
        labels.extend(batch.y.cpu().numpy())
    return np.asarray(predictions), np.asarray(probabilities), np.asarray(labels)


@torch.no_grad() if torch is not None else (lambda fn: fn)
def _predict_graphs(model, loader, device):
    model.eval()
    tx_ids = []
    probabilities = []
    predictions = []
    for batch in loader:
        batch = batch.to(device)
        logits = model(batch.x, batch.edge_index, batch.batch)
        probs = F.softmax(logits, dim=1)[:, 1].cpu().numpy()
        preds = logits.argmax(dim=1).cpu().numpy()
        raw_tx_ids = getattr(batch, "tx_id", [])
        tx_ids.extend([str(value) for value in raw_tx_ids])
        probabilities.extend(probs.tolist())
        predictions.extend(preds.tolist())
    return pd.DataFrame(
        {
            "tx_id": tx_ids,
            "ai_illicit_probability": probabilities,
            "ai_prediction": predictions,
        }
    )


@torch.no_grad() if torch is not None else (lambda fn: fn)
def _predict_component_graphs(model, loader, device):
    model.eval()
    component_ids = []
    probabilities = []
    predictions = []
    for batch in loader:
        batch = batch.to(device)
        logits = model(batch.x, batch.edge_index, batch.batch)
        probs = F.softmax(logits, dim=1)[:, 1].cpu().numpy()
        preds = logits.argmax(dim=1).cpu().numpy()
        raw_component_ids = getattr(batch, "component_id", [])
        component_ids.extend([str(value) for value in raw_component_ids])
        probabilities.extend(probs.tolist())
        predictions.extend(preds.tolist())
    return pd.DataFrame(
        {
            "component_id": component_ids,
            "ai_illicit_probability": probabilities,
            "ai_prediction": predictions,
        }
    )


def fit_elliptic_graphsage_pipeline(nodes: pd.DataFrame, edges: pd.DataFrame, config: GraphSAGEConfig):
    _require_torch_stack()

    torch.manual_seed(config.random_seed)
    np.random.seed(config.random_seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    nodes_r, edges_r, seeds = prepare_elliptic_dataset_for_graphsage(nodes=nodes, edges=edges)
    features, node_ids, feature_details = compress_transaction_features(nodes_r, pca_dims=config.pca_dims)
    dataset = build_elliptic_ego_graph_dataset(
        nodes=nodes_r,
        edges=edges_r,
        seeds=seeds,
        features=features,
        node_ids=node_ids,
        num_hops=config.num_hops,
    )
    if len(dataset) < 4:
        raise ValueError("Elliptic dataset is too small to train GraphSAGE.")

    labels = [int(graph.y.item()) for graph in dataset]
    if len(set(labels)) < 2:
        raise ValueError("Elliptic dataset contains only one labeled class.")

    train_graphs, temp_graphs = train_test_split(
        dataset,
        test_size=1 - config.train_ratio,
        random_state=config.random_seed,
        stratify=labels,
    )
    temp_labels = [int(graph.y.item()) for graph in temp_graphs]
    val_graphs, test_graphs = train_test_split(
        temp_graphs,
        test_size=0.5,
        random_state=config.random_seed,
        stratify=temp_labels,
    )

    train_loader = PyGDataLoader(train_graphs, batch_size=config.batch_size, shuffle=True, num_workers=0)
    val_loader = PyGDataLoader(val_graphs, batch_size=config.batch_size, shuffle=False, num_workers=0)
    test_loader = PyGDataLoader(test_graphs, batch_size=config.batch_size, shuffle=False, num_workers=0)

    train_labels = np.asarray([graph.y.item() for graph in train_graphs])
    suspicious_count = int(train_labels.sum())
    licit_count = int(len(train_labels) - suspicious_count)
    suspicious_weight = licit_count / max(suspicious_count, 1)
    class_weights = torch.tensor([1.0, suspicious_weight], dtype=torch.float32, device=device)

    model = GraphSAGEAML(
        in_dim=dataset[0].x.shape[1],
        hidden_dim=config.hidden_dim,
        num_layers=config.num_layers,
        dropout=config.dropout,
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", patience=5, factor=0.5)

    best_auc = -1.0
    best_state = None
    history = []
    started = time.time()
    for epoch in range(1, config.epochs + 1):
        train_loss, train_acc = _train_epoch(model, train_loader, optimizer, criterion, device)
        _, val_probs, val_labels = _evaluate(model, val_loader, device)
        val_auc = roc_auc_score(val_labels, val_probs)
        val_pr = average_precision_score(val_labels, val_probs)
        scheduler.step(val_auc)
        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "train_acc": train_acc,
                "val_auc": float(val_auc),
                "val_pr": float(val_pr),
            }
        )
        if val_auc > best_auc:
            best_auc = float(val_auc)
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}

    if best_state is None:
        raise RuntimeError("Training completed without producing a checkpoint.")

    model.load_state_dict(best_state)
    test_preds, test_probs, test_labels = _evaluate(model, test_loader, device)
    metrics = {
        "roc_auc": float(roc_auc_score(test_labels, test_probs)),
        "pr_auc": float(average_precision_score(test_labels, test_probs)),
        "classification_report": classification_report(
            test_labels,
            test_preds,
            target_names=["Licit", "Illicit"],
            digits=4,
        ),
        "confusion_matrix": confusion_matrix(test_labels, test_preds).tolist(),
    }
    return {
        "model": model,
        "device": device,
        "nodes_full": nodes_r,
        "edges_full": edges_r,
        "seed_graphs": seeds,
        "features": features,
        "node_ids": node_ids,
        "feature_details": feature_details,
        "history": history,
        "metrics": metrics,
        "splits": {
            "train": len(train_graphs),
            "val": len(val_graphs),
            "test": len(test_graphs),
        },
        "elapsed_seconds": float(time.time() - started),
    }


def fit_component_graphsage_pipeline(
    nodes: pd.DataFrame,
    edges: pd.DataFrame,
    connected_components: pd.DataFrame,
    config: GraphSAGEConfig,
):
    _require_torch_stack()

    torch.manual_seed(config.random_seed)
    np.random.seed(config.random_seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    started = time.time()

    nodes_r, edges_r, cc_r, node_id_col, comp_col, node_comp_col, label_col = reduce_component_dataset(
        nodes=nodes,
        edges=edges,
        connected_components=connected_components,
        licit_ratio=config.licit_ratio,
        seed=config.random_seed,
    )
    features, node_ids, feature_details = compress_node_features(
        nodes=nodes_r,
        node_id_col=node_id_col,
        node_comp_col=node_comp_col,
        pca_dims=config.pca_dims,
    )
    dataset = build_subgraph_dataset(
        nodes=nodes_r,
        edges=edges_r,
        connected_components=cc_r,
        features=features,
        node_ids=node_ids,
        node_id_col=node_id_col,
        comp_col=comp_col,
        node_comp_col=node_comp_col,
        label_col=label_col,
    )
    if len(dataset) < 4:
        raise ValueError("Reduced Elliptic2 dataset is too small to train GraphSAGE.")
    labels = [int(graph.y.item()) for graph in dataset]
    if len(set(labels)) < 2:
        raise ValueError("Reduced Elliptic2 dataset contains only one class after sampling.")

    train_graphs, temp_graphs = train_test_split(
        dataset,
        test_size=1 - config.train_ratio,
        random_state=config.random_seed,
        stratify=labels,
    )
    temp_labels = [int(graph.y.item()) for graph in temp_graphs]
    val_graphs, test_graphs = train_test_split(
        temp_graphs,
        test_size=0.5,
        random_state=config.random_seed,
        stratify=temp_labels,
    )

    train_loader = PyGDataLoader(train_graphs, batch_size=config.batch_size, shuffle=True, num_workers=0)
    val_loader = PyGDataLoader(val_graphs, batch_size=config.batch_size, shuffle=False, num_workers=0)
    test_loader = PyGDataLoader(test_graphs, batch_size=config.batch_size, shuffle=False, num_workers=0)

    train_labels = np.asarray([graph.y.item() for graph in train_graphs])
    suspicious_count = int(train_labels.sum())
    licit_count = int(len(train_labels) - suspicious_count)
    suspicious_weight = licit_count / max(suspicious_count, 1)
    class_weights = torch.tensor([1.0, suspicious_weight], dtype=torch.float32, device=device)

    model = GraphSAGEAML(
        in_dim=dataset[0].x.shape[1],
        hidden_dim=config.hidden_dim,
        num_layers=config.num_layers,
        dropout=config.dropout,
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", patience=5, factor=0.5)

    best_auc = -1.0
    best_state = None
    history = []
    for epoch in range(1, config.epochs + 1):
        train_loss, train_acc = _train_epoch(model, train_loader, optimizer, criterion, device)
        _, val_probs, val_labels = _evaluate(model, val_loader, device)
        val_auc = roc_auc_score(val_labels, val_probs)
        val_pr = average_precision_score(val_labels, val_probs)
        scheduler.step(val_auc)
        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "train_acc": train_acc,
                "val_auc": float(val_auc),
                "val_pr": float(val_pr),
            }
        )
        if val_auc > best_auc:
            best_auc = float(val_auc)
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}

    if best_state is None:
        raise RuntimeError("Training completed without producing a checkpoint.")

    model.load_state_dict(best_state)
    test_preds, test_probs, test_labels = _evaluate(model, test_loader, device)
    metrics = {
        "roc_auc": float(roc_auc_score(test_labels, test_probs)),
        "pr_auc": float(average_precision_score(test_labels, test_probs)),
        "classification_report": classification_report(
            test_labels,
            test_preds,
            target_names=["Licit", "Suspicious"],
            digits=4,
        ),
        "confusion_matrix": confusion_matrix(test_labels, test_preds).tolist(),
    }
    return {
        "model": model,
        "device": device,
        "nodes_reduced": nodes_r,
        "edges_reduced": edges_r,
        "connected_components_reduced": cc_r,
        "features": features,
        "node_ids": node_ids,
        "node_id_col": node_id_col,
        "comp_col": comp_col,
        "node_comp_col": node_comp_col,
        "label_col": label_col,
        "feature_details": feature_details,
        "history": history,
        "metrics": metrics,
        "splits": {
            "train": len(train_graphs),
            "val": len(val_graphs),
            "test": len(test_graphs),
        },
        "elapsed_seconds": float(time.time() - started),
    }


def score_elliptic_transactions(
    model,
    device,
    nodes: pd.DataFrame,
    edges: pd.DataFrame,
    features: np.ndarray,
    node_ids: np.ndarray,
    num_hops: int,
    batch_size: int = 128,
) -> pd.DataFrame:
    _require_torch_stack()

    seeds = nodes[["tx_id", "label"]].copy()
    graphs = build_elliptic_ego_graph_dataset(
        nodes=nodes,
        edges=edges,
        seeds=seeds,
        features=features,
        node_ids=node_ids,
        num_hops=num_hops,
    )
    loader = PyGDataLoader(graphs, batch_size=batch_size, shuffle=False, num_workers=0)
    predictions = _predict_graphs(model, loader, device)
    predictions["ai_flagged_suspicious"] = (predictions["ai_illicit_probability"] >= 0.5).astype(int)
    predictions["ai_risk_level"] = pd.cut(
        predictions["ai_illicit_probability"],
        bins=[-0.001, 0.35, 0.65, 1.0],
        labels=["Low", "Medium", "High"],
    ).astype(str)
    return predictions


def score_component_subgraphs(
    model,
    device,
    nodes: pd.DataFrame,
    edges: pd.DataFrame,
    connected_components: pd.DataFrame,
    features: np.ndarray,
    node_ids: np.ndarray,
    node_id_col: str,
    comp_col: str,
    node_comp_col: str,
    label_col: str,
    batch_size: int = 128,
) -> pd.DataFrame:
    _require_torch_stack()

    graphs = build_subgraph_dataset(
        nodes=nodes,
        edges=edges,
        connected_components=connected_components,
        features=features,
        node_ids=node_ids,
        node_id_col=node_id_col,
        comp_col=comp_col,
        node_comp_col=node_comp_col,
        label_col=label_col,
    )
    loader = PyGDataLoader(graphs, batch_size=batch_size, shuffle=False, num_workers=0)
    predictions = _predict_component_graphs(model, loader, device)
    predictions["ai_flagged_suspicious"] = (predictions["ai_illicit_probability"] >= 0.5).astype(int)
    predictions["ai_risk_level"] = pd.cut(
        predictions["ai_illicit_probability"],
        bins=[-0.001, 0.35, 0.65, 1.0],
        labels=["Low", "Medium", "High"],
    ).astype(str)
    return predictions


def train_graphsage_model(nodes: pd.DataFrame, edges: pd.DataFrame, connected_components: pd.DataFrame, config: GraphSAGEConfig) -> dict:
    fitted = fit_component_graphsage_pipeline(nodes, edges, connected_components, config)
    output_path = Path(config.model_output)
    torch.save({key: value.detach().cpu().clone() for key, value in fitted["model"].state_dict().items()}, output_path)
    return {
        "device": str(fitted["device"]),
        "feature_details": fitted["feature_details"],
        "reduction": {
            "nodes_kept": int(len(fitted["nodes_reduced"])),
            "edges_kept": int(len(fitted["edges_reduced"])),
            "components_kept": int(len(fitted["connected_components_reduced"])),
            "suspicious_components": int((fitted["connected_components_reduced"][fitted["label_col"]] == 1).sum()),
            "licit_components": int((fitted["connected_components_reduced"][fitted["label_col"]] == 0).sum()),
            "licit_ratio": config.licit_ratio,
        },
        "splits": fitted["splits"],
        "model": {
            "input_dim": int(fitted["features"].shape[1]),
            "hidden_dim": config.hidden_dim,
            "num_layers": config.num_layers,
            "dropout": config.dropout,
            "params": int(sum(parameter.numel() for parameter in fitted["model"].parameters())),
            "output_path": str(output_path),
        },
        "history": fitted["history"],
        "metrics": fitted["metrics"],
        "elapsed_seconds": fitted["elapsed_seconds"],
    }


def train_elliptic_graphsage_model(nodes: pd.DataFrame, edges: pd.DataFrame, config: GraphSAGEConfig) -> dict:
    _require_torch_stack()

    torch.manual_seed(config.random_seed)
    np.random.seed(config.random_seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    started = time.time()

    nodes_r, edges_r, seeds = prepare_elliptic_dataset_for_graphsage(nodes=nodes, edges=edges)
    features, node_ids, feature_details = compress_transaction_features(nodes_r, pca_dims=config.pca_dims)
    dataset = build_elliptic_ego_graph_dataset(
        nodes=nodes_r,
        edges=edges_r,
        seeds=seeds,
        features=features,
        node_ids=node_ids,
        num_hops=config.num_hops,
    )
    if len(dataset) < 4:
        raise ValueError("Elliptic dataset is too small to train GraphSAGE.")

    labels = [int(graph.y.item()) for graph in dataset]
    if len(set(labels)) < 2:
        raise ValueError("Elliptic dataset contains only one labeled class.")

    train_graphs, temp_graphs = train_test_split(
        dataset,
        test_size=1 - config.train_ratio,
        random_state=config.random_seed,
        stratify=labels,
    )
    temp_labels = [int(graph.y.item()) for graph in temp_graphs]
    val_graphs, test_graphs = train_test_split(
        temp_graphs,
        test_size=0.5,
        random_state=config.random_seed,
        stratify=temp_labels,
    )

    train_loader = PyGDataLoader(train_graphs, batch_size=config.batch_size, shuffle=True, num_workers=0)
    val_loader = PyGDataLoader(val_graphs, batch_size=config.batch_size, shuffle=False, num_workers=0)
    test_loader = PyGDataLoader(test_graphs, batch_size=config.batch_size, shuffle=False, num_workers=0)

    train_labels = np.asarray([graph.y.item() for graph in train_graphs])
    suspicious_count = int(train_labels.sum())
    licit_count = int(len(train_labels) - suspicious_count)
    suspicious_weight = licit_count / max(suspicious_count, 1)
    class_weights = torch.tensor([1.0, suspicious_weight], dtype=torch.float32, device=device)

    model = GraphSAGEAML(
        in_dim=dataset[0].x.shape[1],
        hidden_dim=config.hidden_dim,
        num_layers=config.num_layers,
        dropout=config.dropout,
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", patience=5, factor=0.5)

    best_auc = -1.0
    best_state = None
    history = []
    for epoch in range(1, config.epochs + 1):
        train_loss, train_acc = _train_epoch(model, train_loader, optimizer, criterion, device)
        _, val_probs, val_labels = _evaluate(model, val_loader, device)
        val_auc = roc_auc_score(val_labels, val_probs)
        val_pr = average_precision_score(val_labels, val_probs)
        scheduler.step(val_auc)
        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "train_acc": train_acc,
                "val_auc": float(val_auc),
                "val_pr": float(val_pr),
            }
        )
        if val_auc > best_auc:
            best_auc = float(val_auc)
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}

    if best_state is None:
        raise RuntimeError("Training completed without producing a checkpoint.")

    model.load_state_dict(best_state)
    test_preds, test_probs, test_labels = _evaluate(model, test_loader, device)
    metrics = {
        "roc_auc": float(roc_auc_score(test_labels, test_probs)),
        "pr_auc": float(average_precision_score(test_labels, test_probs)),
        "classification_report": classification_report(
            test_labels,
            test_preds,
            target_names=["Licit", "Illicit"],
            digits=4,
        ),
        "confusion_matrix": confusion_matrix(test_labels, test_preds).tolist(),
    }

    output_path = Path(config.model_output)
    torch.save(best_state, output_path)
    return {
        "device": str(device),
        "feature_details": feature_details,
        "reduction": {
            "nodes_kept": int(len(nodes_r)),
            "edges_kept": int(len(edges_r)),
            "seed_graphs": int(len(seeds)),
            "illicit_seed_graphs": int((seeds["label"] == "illicit").sum()),
            "licit_seed_graphs": int((seeds["label"] == "licit").sum()),
            "num_hops": config.num_hops,
        },
        "splits": {
            "train": len(train_graphs),
            "val": len(val_graphs),
            "test": len(test_graphs),
        },
        "model": {
            "input_dim": int(dataset[0].x.shape[1]),
            "hidden_dim": config.hidden_dim,
            "num_layers": config.num_layers,
            "dropout": config.dropout,
            "params": int(sum(parameter.numel() for parameter in model.parameters())),
            "output_path": str(output_path),
        },
        "history": history,
        "metrics": metrics,
        "elapsed_seconds": float(time.time() - started),
    }
