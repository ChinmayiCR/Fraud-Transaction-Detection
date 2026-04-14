from __future__ import annotations

import argparse

from aml_prototype.reporting import build_powerbi_workbook


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export a Power BI workbook for blockchain monitoring")
    parser.add_argument("--dataset-type", choices=["elliptic", "elliptic2"], default="elliptic")
    parser.add_argument("--data-dir", required=True, help="Dataset folder")
    parser.add_argument("--output", default="outputs/powerbi_blockchain_monitoring.xlsx", help="Output .xlsx workbook path")
    parser.add_argument("--licit-ratio", type=int, default=10)
    parser.add_argument("--num-hops", type=int, default=1)
    parser.add_argument("--pca-dims", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=64)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = build_powerbi_workbook(
        data_dir=args.data_dir,
        output_path=args.output,
        dataset_type=args.dataset_type,
        licit_ratio=args.licit_ratio,
        num_hops=args.num_hops,
        pca_dims=args.pca_dims,
        epochs=args.epochs,
        batch_size=args.batch_size,
    )
    print(f"Workbook: {result['output_path']}")
    print(f"Rows exported: {result['rows_exported']:,}")
    print(f"Sheets: {', '.join(result['sheets'])}")
    print(f"Training ROC-AUC: {result['training_metrics']['roc_auc']:.4f}")
    print(f"Training PR-AUC: {result['training_metrics']['pr_auc']:.4f}")
    print(f"Elapsed: {result['training_elapsed_seconds']:.0f}s")


if __name__ == "__main__":
    main()
