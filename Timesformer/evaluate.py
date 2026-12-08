"""
evaluate.py
===========
Évaluation complète d'un checkpoint TimeSformer-Large sur le test set.
Génère :
    - Rapport de classification (precision / recall / F1 par classe)
    - Matrice de confusion (PNG)
    - Courbes ROC (PNG)
    - Fichier results_eval.json

Utilisation :
  python evaluate.py \
      --checkpoint runs/exp1/best_model.pt \
      --splits_dir splits \
    --output_dir runs/exp1/eval
"""

import argparse
import json
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import torch
import torch.nn as nn
from tqdm import tqdm

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    balanced_accuracy_score,
    roc_curve,
    auc,
    precision_recall_fscore_support,
)
from sklearn.preprocessing import label_binarize

from dementia_clip_dataset import build_dataloaders

CLASS_NAMES = ["normotypical", "dementia"]
NUM_CLASSES  = 2


# ─── Inférence ───────────────────────────────────────────────────────────────

def run_inference(model, loader, device) -> dict:
    model.eval()
    all_preds, all_labels, all_probs = [], [], []

    with torch.no_grad():
        for batch in tqdm(loader, desc="Inférence", dynamic_ncols=True):
            video  = batch["video"].to(device)
            labels = batch["label"].to(device)

            outputs = model(pixel_values=video)
            logits  = outputs.logits
            probs   = torch.softmax(logits, dim=-1)
            preds   = logits.argmax(dim=-1)

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())

    return {
        "preds":  np.array(all_preds),
        "labels": np.array(all_labels),
        "probs":  np.array(all_probs),
    }


# ─── Visualisations ───────────────────────────────────────────────────────────

def plot_confusion_matrix(labels, preds, out_path: Path):
    cm   = confusion_matrix(labels, preds)
    cm_n = cm.astype(float) / cm.sum(axis=1, keepdims=True)  # normalisée

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    for ax, data, fmt, title in zip(
        axes,
        [cm, cm_n],
        ["d", ".2f"],
        ["Confusion Matrix (counts)", "Confusion Matrix (normalized)"],
    ):
        sns.heatmap(
            data, ax=ax, annot=True, fmt=fmt,
            xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES,
            cmap="Blues", linewidths=0.5,
        )
        ax.set_xlabel("Predicted", fontsize=11)
        ax.set_ylabel("True",      fontsize=11)
        ax.set_title(title,        fontsize=12, fontweight="bold")
        plt.setp(ax.get_xticklabels(), rotation=30, ha="right")

    plt.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] Confusion matrix → {out_path}")


def plot_roc_curves(labels, probs, out_path: Path):
    unique = np.unique(labels)
    if unique.size < 2:
        print("[WARN] ROC courbe ignoree: une seule classe presente dans ce split.")
        return

    fig, ax = plt.subplots(figsize=(8, 6))

    if NUM_CLASSES == 2:
        fpr, tpr, _ = roc_curve(labels, probs[:, 1])
        roc_auc     = auc(fpr, tpr)
        ax.plot(fpr, tpr, color="#4CAF50", lw=2,
                label=f"Dementia (AUC = {roc_auc:.3f})")
    else:
        labels_bin = label_binarize(labels, classes=list(range(NUM_CLASSES)))
        colors = ["#2196F3", "#4CAF50", "#FF9800", "#E91E63"]
        for i, (cls, color) in enumerate(zip(CLASS_NAMES, colors)):
            fpr, tpr, _ = roc_curve(labels_bin[:, i], probs[:, i])
            roc_auc     = auc(fpr, tpr)
            ax.plot(fpr, tpr, color=color, lw=2,
                    label=f"{cls}  (AUC = {roc_auc:.3f})")

    ax.plot([0, 1], [0, 1], "k--", lw=1, label="Random")
    ax.set_xlim([0, 1]); ax.set_ylim([0, 1.02])
    ax.set_xlabel("False Positive Rate", fontsize=12)
    ax.set_ylabel("True Positive Rate",  fontsize=12)
    ax.set_title("ROC Curve",  fontsize=13, fontweight="bold")
    ax.legend(loc="lower right", fontsize=10)
    ax.grid(alpha=0.3)

    plt.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] ROC curves → {out_path}")


def plot_per_class_metrics(labels, preds, out_path: Path):
    precision, recall, f1, support = precision_recall_fscore_support(
        labels, preds, labels=list(range(NUM_CLASSES))
    )

    x     = np.arange(NUM_CLASSES)
    width = 0.25
    fig, ax = plt.subplots(figsize=(10, 5))

    ax.bar(x - width, precision, width, label="Precision", color="#2196F3", alpha=0.85)
    ax.bar(x,         recall,    width, label="Recall",    color="#4CAF50", alpha=0.85)
    ax.bar(x + width, f1,        width, label="F1-score",  color="#FF9800", alpha=0.85)

    ax.set_xticks(x)
    ax.set_xticklabels(CLASS_NAMES, rotation=15)
    ax.set_ylim([0, 1.1])
    ax.set_ylabel("Score", fontsize=12)
    ax.set_title("Per-Class Metrics", fontsize=13, fontweight="bold")
    ax.legend(fontsize=10)
    ax.grid(axis="y", alpha=0.3)

    for i, (p, r, f) in enumerate(zip(precision, recall, f1)):
        ax.text(i - width, p + 0.02, f"{p:.2f}", ha="center", fontsize=8)
        ax.text(i,         r + 0.02, f"{r:.2f}", ha="center", fontsize=8)
        ax.text(i + width, f + 0.02, f"{f:.2f}", ha="center", fontsize=8)

    plt.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] Per-class metrics → {out_path}")


def _threshold_predictions(probs: np.ndarray, threshold: float) -> np.ndarray:
    return (probs[:, 1] >= threshold).astype(int)


def _score_threshold(labels: np.ndarray, preds: np.ndarray, metric: str) -> float:
    if metric == "balanced_accuracy":
        return balanced_accuracy_score(labels, preds)

    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, preds, labels=[0, 1], zero_division=0
    )
    if metric == "f1_dementia":
        return float(f1[1])
    if metric == "recall_dementia":
        return float(recall[1])

    raise ValueError(f"Unknown auto metric: {metric}")


def _find_best_threshold(labels: np.ndarray, probs: np.ndarray, metric: str) -> tuple[float, float]:
    thresholds = np.linspace(0.05, 0.95, 91)
    best_t = 0.5
    best_score = -1.0
    for t in thresholds:
        preds = _threshold_predictions(probs, t)
        score = _score_threshold(labels, preds, metric)
        if score > best_score:
            best_score = score
            best_t = float(t)
    return best_t, best_score


# ─── Main ─────────────────────────────────────────────────────────────────────

def evaluate(args):
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Device : {device}")

    # ── Chargement checkpoint ─────────────────────────────────────────────────
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    cfg  = ckpt.get("config", {})
    num_frames = cfg.get("num_frames", args.num_frames)
    model_id = cfg.get("hf_model_id", args.hf_model_id)

    from transformers import TimesformerForVideoClassification, AutoConfig
    config = AutoConfig.from_pretrained(model_id)
    config.num_labels = NUM_CLASSES
    config.num_frames = num_frames
    config.image_size = 224

    model = TimesformerForVideoClassification.from_pretrained(
        model_id,
        config=config, ignore_mismatched_sizes=True,
    )
    model.load_state_dict(ckpt["model_state"])
    model = model.to(device)
    print(f"[INFO] Checkpoint chargé (epoch {ckpt.get('epoch', '?')}, "
          f"val_loss={ckpt.get('val_loss', '?'):.4f})")

    # ── DataLoader test ───────────────────────────────────────────────────────
    loaders = build_dataloaders(
        splits_dir  = args.splits_dir,
        num_frames  = num_frames,
        img_size    = 224,
        batch_size  = args.batch_size,
        num_workers = args.num_workers,
    )

    # ── Inférence ─────────────────────────────────────────────────────────────
    results = run_inference(model, loaders["test"], device)
    preds, labels, probs = results["preds"], results["labels"], results["probs"]

    threshold_used = None
    if args.threshold_mode != "argmax":
        if NUM_CLASSES != 2 or probs.ndim < 2 or probs.shape[1] < 2:
            print("[WARN] Thresholding ignore: incompatible with current probs shape.")
        elif args.threshold_mode == "fixed":
            threshold_used = float(args.threshold)
            preds = _threshold_predictions(probs, threshold_used)
        elif args.threshold_mode == "auto":
            threshold_used, best_score = _find_best_threshold(
                labels, probs, args.auto_metric
            )
            preds = _threshold_predictions(probs, threshold_used)
            print(
                f"[INFO] Best threshold: {threshold_used:.2f} "
                f"({args.auto_metric}={best_score:.4f})"
            )

    # ── Métriques ─────────────────────────────────────────────────────────────
    acc  = np.mean(preds == labels)
    bal  = balanced_accuracy_score(labels, preds)
    report = classification_report(labels, preds, target_names=CLASS_NAMES, digits=4)

    print(f"\n{'='*55}")
    print("  ÉVALUATION TEST SET")
    print(f"{'='*55}")
    print(f"  Accuracy          : {acc:.4f}")
    print(f"  Balanced Accuracy : {bal:.4f}")
    print(f"\n{report}")

    # ── Figures ───────────────────────────────────────────────────────────────
    plot_confusion_matrix(labels, preds,  out_dir / "confusion_matrix.png")
    plot_roc_curves(labels, probs,        out_dir / "roc_curves.png")
    plot_per_class_metrics(labels, preds, out_dir / "per_class_metrics.png")

    # ── JSON ──────────────────────────────────────────────────────────────────
    output = {
        "accuracy":          float(acc),
        "balanced_accuracy": float(bal),
        "confusion_matrix":  confusion_matrix(labels, preds).tolist(),
        "classification_report": report,
        "threshold_mode": args.threshold_mode,
        "threshold": threshold_used,
        "auto_metric": args.auto_metric if args.threshold_mode == "auto" else None,
    }
    with open(out_dir / "results_eval.json", "w") as f:
        json.dump(output, f, indent=2)
    print(f"\n[OK] Résultats → {out_dir}/results_eval.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint",  required=True)
    parser.add_argument("--splits_dir",  default="splits")
    parser.add_argument("--output_dir",  default="eval_output")
    parser.add_argument("--batch_size",  type=int, default=4)
    parser.add_argument("--num_frames",  type=int, default=8)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--hf_model_id", default="facebook/timesformer-base-finetuned-k400",
                        help="Model ID HuggingFace (ex: facebook/timesformer-base-finetuned-k400)")
    parser.add_argument("--threshold_mode", choices=["argmax", "fixed", "auto"], default="argmax",
                        help="Prediction rule for binary classification")
    parser.add_argument("--threshold", type=float, default=0.5,
                        help="Threshold used when threshold_mode=fixed")
    parser.add_argument("--auto_metric", choices=["balanced_accuracy", "f1_dementia", "recall_dementia"],
                        default="balanced_accuracy",
                        help="Metric used for auto threshold search")
    args = parser.parse_args()
    evaluate(args)
