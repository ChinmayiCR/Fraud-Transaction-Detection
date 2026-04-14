from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create a compact Elliptic dataset subset")
    parser.add_argument("--data-dir", required=True, help="Folder containing the original Elliptic CSV files")
    parser.add_argument("--output-dir", required=True, help="Folder where the compact CSVs will be written")
    parser.add_argument(
        "--mode",
        choices=["labeled", "time", "neighborhood", "hybrid"],
        default="hybrid",
        help="Subset strategy",
    )
    parser.add_argument(
        "--time-steps",
        default="",
        help="Comma-separated time steps to keep, for example: 1,2,3,4,5",
    )
    parser.add_argument(
        "--seed-ids-file",
        default="",
        help="Optional text file with one tx_id per line to use as seed nodes for neighborhood mode",
    )
    parser.add_argument(
        "--neighbor-hops",
        type=int,
        default=1,
        help="Number of edge-expansion hops for neighborhood mode",
    )
    return parser.parse_args()


def load_raw(data_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    features = pd.read_csv(data_dir / "elliptic_txs_features.csv", header=None)
    classes = pd.read_csv(data_dir / "elliptic_txs_classes.csv")
    edges = pd.read_csv(data_dir / "elliptic_txs_edgelist.csv")

    features.columns = ["tx_id", "time_step"] + [f"f_{i}" for i in range(2, features.shape[1])]
    classes = classes.rename(columns={"txId": "tx_id", "class": "label"})
    edges = edges.rename(columns={"txId1": "source", "txId2": "target"})
    return features, classes, edges


def parse_time_steps(raw: str) -> set[int]:
    if not raw.strip():
        return set()
    return {int(value.strip()) for value in raw.split(",") if value.strip()}


def load_seed_ids(classes: pd.DataFrame, seed_ids_file: str) -> set[str]:
    if seed_ids_file:
        with open(seed_ids_file, "r", encoding="utf-8") as handle:
            return {line.strip() for line in handle if line.strip()}
    illicit_mask = classes["label"].astype(str) == "1"
    return set(classes.loc[illicit_mask, "tx_id"].astype(str))


def expand_neighborhood(seed_ids: set[str], edges: pd.DataFrame, hops: int) -> set[str]:
    current = set(seed_ids)
    all_ids = set(seed_ids)
    for _ in range(max(hops, 0)):
        touched = edges[(edges["source"].isin(current)) | (edges["target"].isin(current))]
        current = set(touched["source"].astype(str)).union(set(touched["target"].astype(str)))
        all_ids.update(current)
    return all_ids


def build_subset(
    features: pd.DataFrame,
    classes: pd.DataFrame,
    edges: pd.DataFrame,
    mode: str,
    time_steps: set[int],
    seed_ids_file: str,
    neighbor_hops: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    candidate_ids = set(features["tx_id"].astype(str))

    if mode == "labeled":
        labeled_ids = set(classes.loc[classes["label"].astype(str) != "unknown", "tx_id"].astype(str))
        candidate_ids &= labeled_ids

    elif mode == "time":
        if not time_steps:
            raise ValueError("--time-steps is required for time mode")
        candidate_ids &= set(features.loc[features["time_step"].isin(time_steps), "tx_id"].astype(str))

    elif mode == "neighborhood":
        seeds = load_seed_ids(classes, seed_ids_file)
        candidate_ids &= expand_neighborhood(seeds, edges, neighbor_hops)

    elif mode == "hybrid":
        if not time_steps:
            time_steps = {1, 2, 3, 4, 5}
        seeds = load_seed_ids(classes, seed_ids_file)
        neighborhood_ids = expand_neighborhood(seeds, edges, neighbor_hops)
        time_ids = set(features.loc[features["time_step"].isin(time_steps), "tx_id"].astype(str))
        labeled_ids = set(classes.loc[classes["label"].astype(str) != "unknown", "tx_id"].astype(str))
        candidate_ids &= neighborhood_ids.union(labeled_ids.intersection(time_ids))

    subset_features = features[features["tx_id"].astype(str).isin(candidate_ids)].copy()
    subset_classes = classes[classes["tx_id"].astype(str).isin(candidate_ids)].copy()
    subset_edges = edges[
        edges["source"].astype(str).isin(candidate_ids) & edges["target"].astype(str).isin(candidate_ids)
    ].copy()

    return subset_features, subset_classes, subset_edges


def main() -> None:
    args = parse_args()
    data_dir = Path(args.data_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    features, classes, edges = load_raw(data_dir)
    subset_features, subset_classes, subset_edges = build_subset(
        features=features,
        classes=classes,
        edges=edges,
        mode=args.mode,
        time_steps=parse_time_steps(args.time_steps),
        seed_ids_file=args.seed_ids_file,
        neighbor_hops=args.neighbor_hops,
    )

    subset_features.to_csv(output_dir / "elliptic_txs_features.csv", header=False, index=False)
    subset_classes.to_csv(output_dir / "elliptic_txs_classes.csv", index=False)
    subset_edges.to_csv(output_dir / "elliptic_txs_edgelist.csv", index=False)

    print(f"Mode: {args.mode}")
    print(f"Output directory: {output_dir}")
    print(f"Transactions kept: {len(subset_features):,}")
    print(f"Edges kept: {len(subset_edges):,}")
    print(f"Time steps kept: {subset_features['time_step'].nunique():,}")


if __name__ == "__main__":
    main()
