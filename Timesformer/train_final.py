"""
Train a final model on all data (train+val), then evaluate on a holdout test if provided.
"""

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Train final model on full data.")
    parser.add_argument("--splits_dir", required=True,
                        help="Folder containing train.json/val.json/test.json.")
    parser.add_argument("--output_dir", required=True)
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
    parser.add_argument("--threshold_mode", choices=["argmax", "fixed", "auto"], default="argmax")
    parser.add_argument("--auto_metric", choices=["balanced_accuracy", "f1_dementia", "recall_dementia"],
                        default="balanced_accuracy")
    parser.add_argument("--threshold", type=float, default=0.5)
    args = parser.parse_args()

    splits_dir = Path(args.splits_dir)
    train_json = splits_dir / "train.json"
    val_json = splits_dir / "val.json"
    test_json = splits_dir / "test.json"

    if not train_json.exists() or not val_json.exists():
        raise FileNotFoundError("train.json and val.json are required.")

    merged_dir = splits_dir / "_final"
    merged_dir.mkdir(parents=True, exist_ok=True)

    train_data = json.load(open(train_json))
    val_data = json.load(open(val_json))
    merged_train = train_data + val_data

    with open(merged_dir / "train.json", "w") as fh:
        json.dump(merged_train, fh, indent=2)
    with open(merged_dir / "val.json", "w") as fh:
        json.dump(val_data, fh, indent=2)
    if test_json.exists():
        with open(merged_dir / "test.json", "w") as fh:
            json.dump(json.load(open(test_json)), fh, indent=2)

    train_cmd = [
        "python", "train.py",
        "--splits_dir", str(merged_dir),
        "--output_dir", str(args.output_dir),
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

    print("[CMD]", " ".join(train_cmd))
    import subprocess
    subprocess.run(train_cmd, check=True)

    if test_json.exists():
        eval_cmd = [
            "python", "evaluate.py",
            "--checkpoint", str(Path(args.output_dir) / "best_model.pt"),
            "--splits_dir", str(merged_dir),
            "--output_dir", str(Path(args.output_dir) / "eval"),
            "--batch_size", str(args.batch_size),
            "--num_frames", str(args.num_frames),
            "--num_workers", str(args.num_workers),
            "--hf_model_id", args.hf_model_id,
            "--threshold_mode", args.threshold_mode,
            "--auto_metric", args.auto_metric,
            "--threshold", str(args.threshold),
        ]
        print("[CMD]", " ".join(eval_cmd))
        subprocess.run(eval_cmd, check=True)


if __name__ == "__main__":
    main()
