"""
Run training + evaluation for all k-fold splits and summarize metrics.
"""

import argparse
import json
import subprocess
from pathlib import Path


def run_cmd(cmd: list[str]) -> None:
    print("[CMD]", " ".join(cmd))
    subprocess.run(cmd, check=True)


def load_metrics(results_path: Path) -> dict:
    with open(results_path, "r") as fh:
        return json.load(fh)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run k-fold training/eval and average metrics.")
    parser.add_argument("--splits_root", required=True, help="Root folder containing fold_XX subfolders.")
    parser.add_argument("--runs_root", default="runs_kfold", help="Output runs root.")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--num_frames", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--num_workers", type=int, default=6)
    parser.add_argument("--use_class_weights", action="store_true")
    parser.add_argument("--hf_model_id", default="facebook/timesformer-base-finetuned-k400")
    parser.add_argument("--freeze_backbone", action="store_true")
    parser.add_argument("--freeze_epochs", type=int, default=3)
    parser.add_argument("--unfreeze_last_blocks", type=int, default=4)
    parser.add_argument("--threshold_mode", choices=["argmax", "fixed", "auto"], default="auto")
    parser.add_argument("--auto_metric", choices=["balanced_accuracy", "f1_dementia", "recall_dementia"],
                        default="balanced_accuracy")
    parser.add_argument("--threshold", type=float, default=0.5)
    args = parser.parse_args()

    splits_root = Path(args.splits_root)
    runs_root = Path(args.runs_root)
    runs_root.mkdir(parents=True, exist_ok=True)

    fold_dirs = sorted([p for p in splits_root.iterdir() if p.is_dir() and p.name.startswith("fold_")])
    if not fold_dirs:
        raise FileNotFoundError(f"No fold directories found in {splits_root}")

    metrics = []
    for fold_dir in fold_dirs:
        fold_name = fold_dir.name
        out_dir = runs_root / fold_name
        out_dir.mkdir(parents=True, exist_ok=True)

        train_cmd = [
            "python", "train.py",
            "--splits_dir", str(fold_dir),
            "--output_dir", str(out_dir),
            "--epochs", str(args.epochs),
            "--batch_size", str(args.batch_size),
            "--num_frames", str(args.num_frames),
            "--lr", str(args.lr),
            "--num_workers", str(args.num_workers),
            "--hf_model_id", args.hf_model_id,
        ]
        if args.use_class_weights:
            train_cmd.append("--use_class_weights")
        if args.freeze_backbone:
            train_cmd.append("--freeze_backbone")
            train_cmd.extend(["--freeze_epochs", str(args.freeze_epochs)])
            train_cmd.extend(["--unfreeze_last_blocks", str(args.unfreeze_last_blocks)])

        run_cmd(train_cmd)

        eval_cmd = [
            "python", "evaluate.py",
            "--checkpoint", str(out_dir / "best_model.pt"),
            "--splits_dir", str(fold_dir),
            "--output_dir", str(out_dir / "eval"),
            "--batch_size", str(args.batch_size),
            "--num_frames", str(args.num_frames),
            "--num_workers", str(args.num_workers),
            "--hf_model_id", args.hf_model_id,
            "--threshold_mode", args.threshold_mode,
            "--auto_metric", args.auto_metric,
            "--threshold", str(args.threshold),
        ]
        run_cmd(eval_cmd)

        results_path = out_dir / "eval" / "results_eval.json"
        metrics.append(load_metrics(results_path))

    accs = [m["accuracy"] for m in metrics]
    bals = [m["balanced_accuracy"] for m in metrics]
    mean_acc = sum(accs) / len(accs)
    mean_bal = sum(bals) / len(bals)

    print("\nK-fold summary")
    print("  folds:", len(metrics))
    print("  accuracy mean:", round(mean_acc, 4))
    print("  balanced_accuracy mean:", round(mean_bal, 4))


if __name__ == "__main__":
    main()
