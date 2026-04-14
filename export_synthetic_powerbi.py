from __future__ import annotations

import argparse

from aml_prototype.reporting import build_synthetic_powerbi_workbook


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export a synthetic Power BI workbook using a saved GraphSAGE checkpoint")
    parser.add_argument("--model-path", default="graphsage_elliptic2.pt", help="GraphSAGE checkpoint to load")
    parser.add_argument("--output", default="outputs/powerbi_synthetic_transactions.xlsx", help="Output .xlsx workbook path")
    parser.add_argument("--num-transactions", type=int, default=50, help="Number of synthetic transactions to generate")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducible synthetic data")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = build_synthetic_powerbi_workbook(
        output_path=args.output,
        model_path=args.model_path,
        num_transactions=args.num_transactions,
        seed=args.seed,
    )
    print(f"Workbook: {result['output_path']}")
    print(f"Rows exported: {result['rows_exported']}")
    print(f"Sheets: {', '.join(result['sheets'])}")
    architecture = result["model_architecture"]
    print(
        "Checkpoint architecture: "
        f"input_dim={architecture['input_dim']} "
        f"hidden_dim={architecture['hidden_dim']} "
        f"num_layers={architecture['num_layers']}"
    )


if __name__ == "__main__":
    main()
