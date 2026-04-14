from __future__ import annotations

import argparse

from aml_prototype.data import generate_synthetic_dataset, load_elliptic_dataset
from aml_prototype.detector import analyze_transaction_network, extract_case_paths


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Blockchain AML prototype runner")
    parser.add_argument("--mode", choices=["synthetic", "elliptic"], default="synthetic")
    parser.add_argument("--data-dir", help="Folder containing Elliptic CSV files")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.mode == "elliptic":
        if not args.data_dir:
            raise SystemExit("--data-dir is required in elliptic mode")
        dataset = load_elliptic_dataset(args.data_dir)
    else:
        dataset = generate_synthetic_dataset()

    result = analyze_transaction_network(dataset.nodes, dataset.edges, dataset.metadata)
    top_nodes = result.nodes[["tx_id", "label", "risk_score", "risk_level", "explanation"]].head(10)
    suspicious_ids = result.nodes.head(5)["tx_id"].tolist()
    paths = extract_case_paths(result.graph, suspicious_ids, limit=5)

    print(f"Dataset: {result.metadata['dataset_name']}")
    print(f"Nodes: {result.metadata['node_count']}  Edges: {result.metadata['edge_count']}")
    print(f"High-risk nodes: {result.metadata['high_risk_nodes']}")
    print("\nTop suspicious transactions:")
    print(top_nodes.to_string(index=False))
    print("\nHigh-risk time steps:")
    print(result.time_scores.sort_values("change_score", ascending=False).head(5).to_string(index=False))
    print("\nSample trace paths:")
    if paths:
        for path in paths:
            print(" -> ".join(path))
    else:
        print("No suspicious paths found in the current sample.")


if __name__ == "__main__":
    main()
