"""
Summarize k-fold results: mean/std and best fold.
"""

import argparse
import json
from pathlib import Path
from statistics import mean, pstdev


def load_results(results_path: Path) -> dict:
    with open(results_path, "r") as fh:
        return json.load(fh)


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize k-fold results.")
    parser.add_argument("--runs_root", required=True, help="Root folder containing fold_XX subfolders.")
    parser.add_argument("--metric", default="balanced_accuracy",
                        choices=["accuracy", "balanced_accuracy"],
                        help="Metric used to pick best fold.")
    args = parser.parse_args()

    runs_root = Path(args.runs_root)
    fold_dirs = sorted([p for p in runs_root.iterdir() if p.is_dir() and p.name.startswith("fold_")])
    if not fold_dirs:
        raise FileNotFoundError(f"No fold directories found in {runs_root}")

    rows = []
    for fold_dir in fold_dirs:
        results_path = fold_dir / "eval" / "results_eval.json"
        if not results_path.exists():
            print(f"[WARN] Missing: {results_path}")
            continue
        metrics = load_results(results_path)
        rows.append({
            "fold": fold_dir.name,
            "accuracy": metrics.get("accuracy"),
            "balanced_accuracy": metrics.get("balanced_accuracy"),
        })

    if not rows:
        raise FileNotFoundError("No results_eval.json files found.")

    accs = [r["accuracy"] for r in rows]
    bals = [r["balanced_accuracy"] for r in rows]
    best = max(rows, key=lambda r: r[args.metric])

    print("K-fold summary")
    print(f"  folds: {len(rows)}")
    print(f"  accuracy mean: {mean(accs):.4f}  std: {pstdev(accs):.4f}")
    print(f"  balanced_accuracy mean: {mean(bals):.4f}  std: {pstdev(bals):.4f}")
    print(f"  best fold by {args.metric}: {best['fold']} ({best[args.metric]:.4f})")


if __name__ == "__main__":
    main()
