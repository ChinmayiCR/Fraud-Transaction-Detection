from __future__ import annotations

import argparse

from aml_prototype.data import load_elliptic2_component_dataset, load_elliptic_dataset
from aml_prototype.graphsage import GraphSAGEConfig, train_elliptic_graphsage_model, train_graphsage_model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a lightweight GraphSAGE model on Elliptic or Elliptic2")
    parser.add_argument("--dataset-type", choices=["elliptic", "elliptic2"], default="elliptic")
    parser.add_argument(
        "--data-dir",
        required=True,
        help="Dataset folder. For elliptic: elliptic_txs_*.csv. For elliptic2: nodes.csv, edges.csv, connected_components.csv",
    )
    parser.add_argument("--pca-dims", type=int, default=32)
    parser.add_argument("--licit-ratio", type=int, default=10)
    parser.add_argument("--num-hops", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--num-layers", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--model-output", default="graphsage_aml.pt")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = GraphSAGEConfig(
        dataset_path=args.data_dir,
        pca_dims=args.pca_dims,
        licit_ratio=args.licit_ratio,
        num_hops=args.num_hops,
        batch_size=args.batch_size,
        epochs=args.epochs,
        learning_rate=args.lr,
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        dropout=args.dropout,
        model_output=args.model_output,
    )
    if args.dataset_type == "elliptic2":
        dataset = load_elliptic2_component_dataset(args.data_dir)
        results = train_graphsage_model(
            nodes=dataset.nodes,
            edges=dataset.edges,
            connected_components=dataset.connected_components,
            config=config,
        )
    else:
        dataset = load_elliptic_dataset(args.data_dir)
        results = train_elliptic_graphsage_model(
            nodes=dataset.nodes,
            edges=dataset.edges,
            config=config,
        )

    print("\n" + "=" * 60)
    title = "Elliptic2 – Reduced GraphSAGE AML Detector" if args.dataset_type == "elliptic2" else "Elliptic – GraphSAGE AML Detector"
    print(f"  {title}")
    print("=" * 60)
    print(f"Device: {results['device']}")
    node_label = "Reduced nodes" if args.dataset_type == "elliptic2" else "Nodes used"
    edge_label = "Reduced edges" if args.dataset_type == "elliptic2" else "Edges used"
    print(f"{node_label}: {results['reduction']['nodes_kept']:,}")
    print(f"{edge_label}: {results['reduction']['edges_kept']:,}")
    if args.dataset_type == "elliptic2":
        print(
            f"Reduced components: suspicious={results['reduction']['suspicious_components']:,} "
            f"licit={results['reduction']['licit_components']:,} "
            f"ratio={results['reduction']['licit_ratio']}:1"
        )
    else:
        print(
            f"Seed ego-graphs: illicit={results['reduction']['illicit_seed_graphs']:,} "
            f"licit={results['reduction']['licit_seed_graphs']:,} "
            f"hops={results['reduction']['num_hops']}"
        )
    variance = results["feature_details"]["variance_explained"]
    if variance is None:
        print("PCA: identity fallback (no numeric node features)")
    else:
        print(
            f"PCA: {results['feature_details']['feature_count']} -> "
            f"{results['feature_details']['pca_dims']} dims "
            f"({variance * 100:.1f}% variance)"
        )
    print(
        f"Model: input_dim={results['model']['input_dim']} "
        f"hidden={results['model']['hidden_dim']} "
        f"layers={results['model']['num_layers']} "
        f"params={results['model']['params']:,}"
    )
    print(
        f"Split sizes: train={results['splits']['train']:,} "
        f"val={results['splits']['val']:,} "
        f"test={results['splits']['test']:,}"
    )
    print(f"Test ROC-AUC: {results['metrics']['roc_auc']:.4f}")
    print(f"Test PR-AUC:  {results['metrics']['pr_auc']:.4f}")
    matrix = results["metrics"]["confusion_matrix"]
    print(f"Confusion matrix: TN={matrix[0][0]} FP={matrix[0][1]} FN={matrix[1][0]} TP={matrix[1][1]}")
    print("\nClassification report:")
    print(results["metrics"]["classification_report"])
    print(f"Saved model: {results['model']['output_path']}")
    print(f"Elapsed: {results['elapsed_seconds']:.0f}s")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    main()
