"""
train.py
========
Entraînement TimeSformer-Large (patch 16, Kinetics-400) sur le dataset
de dementia — 2 classes (normotypical / dementia).

Utilisation :
  python train.py \
      --splits_dir splits \
      --output_dir runs/exp1 \
      --epochs 30 \
      --batch_size 4 \
      --lr 1e-4

Dépendances (à installer au préalable) :
  pip install torch torchvision timesformer-pytorch einops
  pip install scikit-learn matplotlib seaborn tensorboard tqdm

Poids Kinetics-400 :
    Le script télécharge automatiquement depuis HuggingFace Hub :
        facebook/timesformer-base-finetuned-k400
  Ou depuis le dépôt officiel via torch.hub si HF n'est pas disponible.
"""

import argparse
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    balanced_accuracy_score,
)

from dementia_clip_dataset import build_dataloaders

# ─── Constantes ──────────────────────────────────────────────────────────────
CLASS_NAMES = ["normotypical", "dementia"]
NUM_CLASSES  = 2


# ─── Chargement du modèle ─────────────────────────────────────────────────────

def load_timesformer_large(num_classes: int, num_frames: int = 8, model_id: str = "facebook/timesformer-base-finetuned-k400") -> nn.Module:
    """
    Charge TimeSformer-Large depuis HuggingFace Transformers.
    Remplace la tête de classification pour num_classes sorties.
    """
    try:
        from transformers import AutoConfig
        from transformers import TimesformerForVideoClassification

        print(f"[INFO] Chargement TimeSformer depuis HuggingFace: {model_id}")
        config = AutoConfig.from_pretrained(model_id)
        config.num_labels   = num_classes
        config.num_frames   = num_frames
        config.image_size   = 224

        model = TimesformerForVideoClassification.from_pretrained(
            model_id,
            config          = config,
            ignore_mismatched_sizes = True,
        )
        return model

    except Exception as e:
        print(f"[WARN] HuggingFace échoué ({e}). Tentative via timesformer-pytorch...")
        return _load_timesformer_pytorch(num_classes, num_frames)


def _load_timesformer_pytorch(num_classes: int, num_frames: int) -> nn.Module:
    """
    Fallback : utilise le package 'timesformer-pytorch' (Lucidrains).
    Attention : pas de poids Kinetics préchargés dans ce package ;
    il faut charger manuellement les poids .pyth de Facebook.
    """
    from timesformer_pytorch import TimeSformer

    model = TimeSformer(
        dim             = 512,
        image_size      = 224,
        patch_size      = 16,
        num_frames      = num_frames,
        num_classes     = num_classes,
        depth           = 24,       # Large
        heads           = 16,
        dim_head        = 64,
        attn_dropout    = 0.1,
        ff_dropout      = 0.1,
    )
    return model


def _load_hf_model(num_classes, num_frames, model_id: str):
    """Import conditionnel pour éviter les erreurs si HF non dispo."""
    from transformers import TimesformerForVideoClassification, AutoConfig
    config = AutoConfig.from_pretrained(model_id)
    config.num_labels = num_classes
    config.num_frames = num_frames
    config.image_size = 224
    model = TimesformerForVideoClassification.from_pretrained(
        model_id,
        config=config,
        ignore_mismatched_sizes=True,
    )
    return model


# ─── Helpers entraînement ────────────────────────────────────────────────────

class AverageMeter:
    def __init__(self):
        self.reset()

    def reset(self):
        self.val = self.avg = self.sum = self.count = 0

    def update(self, val, n=1):
        self.val   = val
        self.sum  += val * n
        self.count += n
        self.avg   = self.sum / self.count


def _get_block_list(model: nn.Module) -> nn.Module | None:
    candidates = [
        ("timesformer", "encoder", "layer"),
        ("timesformer", "encoder", "layers"),
        ("vit", "encoder", "layer"),
        ("vit", "encoder", "layers"),
        ("model", "encoder", "layer"),
        ("model", "encoder", "layers"),
        ("base_model", "encoder", "layer"),
        ("base_model", "encoder", "layers"),
        ("timesformer", "blocks"),
        ("vit", "blocks"),
        ("model", "blocks"),
        ("base_model", "blocks"),
    ]
    for path in candidates:
        obj = model
        found = True
        for attr in path:
            if not hasattr(obj, attr):
                found = False
                break
            obj = getattr(obj, attr)
        if found and isinstance(obj, nn.ModuleList):
            return obj
    return None


def _freeze_backbone(model: nn.Module) -> None:
    for name, param in model.named_parameters():
        param.requires_grad = "classifier" in name


def _unfreeze_last_blocks(model: nn.Module, num_blocks: int) -> None:
    blocks = _get_block_list(model)
    if blocks is None:
        print("[WARN] Impossible de localiser les blocks; degel complet du backbone.")
        for name, param in model.named_parameters():
            if "classifier" not in name:
                param.requires_grad = True
        return

    for block in blocks[-num_blocks:]:
        for param in block.parameters():
            param.requires_grad = True


def run_epoch(
    model, loader, criterion, optimizer, device,
    is_train: bool, epoch: int, writer: SummaryWriter, global_step: list
) -> dict:
    model.train() if is_train else model.eval()

    loss_meter = AverageMeter()
    all_preds, all_labels = [], []

    pbar = tqdm(loader, desc=f"{'Train' if is_train else 'Val':5s} E{epoch:03d}",
                leave=False, dynamic_ncols=True)

    ctx = torch.enable_grad() if is_train else torch.no_grad()
    with ctx:
        for batch in pbar:
            video  = batch["video"].to(device, non_blocking=True)  # [B,C,T,H,W]
            labels = batch["label"].to(device, non_blocking=True)

            # ── Forward ──────────────────────────────────────────────────────
            # HuggingFace TimeSformerForVideoClassification
            outputs = model(pixel_values=video, labels=labels)
            loss    = outputs.loss
            logits  = outputs.logits

            if is_train:
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                global_step[0] += 1
                writer.add_scalar("train/loss_step", loss.item(), global_step[0])

            preds = logits.argmax(dim=-1).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(labels.cpu().numpy())
            loss_meter.update(loss.item(), video.size(0))
            pbar.set_postfix(loss=f"{loss_meter.avg:.4f}")

    acc = np.mean(np.array(all_preds) == np.array(all_labels))
    bal = balanced_accuracy_score(all_labels, all_preds)

    return {
        "loss": loss_meter.avg,
        "acc":  acc,
        "balanced_acc": bal,
        "preds":  all_preds,
        "labels": all_labels,
    }


def plot_loss_curve(out_dir: Path, epochs: list[int], train_losses: list[float], val_losses: list[float]) -> None:
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(epochs, train_losses, label="train", color="#1f77b4", linewidth=2)
    ax.plot(epochs, val_losses, label="val", color="#ff7f0e", linewidth=2)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_title("Loss per Epoch")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "loss_curve.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


# ─── Entraînement principal ───────────────────────────────────────────────────

def train(args):
    # ── Répertoire de sortie ──────────────────────────────────────────────────
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    writer  = SummaryWriter(log_dir=str(out_dir / "tb_logs"))

    # ── Device ───────────────────────────────────────────────────────────────
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Device : {device}")
    if device.type == "cuda":
        print(f"[INFO] GPU : {torch.cuda.get_device_name(0)}  "
              f"VRAM : {torch.cuda.get_device_properties(0).total_memory // 1e9:.1f} GB")

    # ── Données ───────────────────────────────────────────────────────────────
    loaders = build_dataloaders(
        splits_dir  = args.splits_dir,
        num_frames  = args.num_frames,
        img_size    = 224,
        batch_size  = args.batch_size,
        num_workers = args.num_workers,
        temporal_jitter_max = args.temporal_jitter_max,
        temporal_drop_prob  = args.temporal_drop_prob,
        temporal_min_keep   = args.temporal_min_keep,
    )

    # ── Modèle ────────────────────────────────────────────────────────────────
    model = _load_hf_model(NUM_CLASSES, args.num_frames, args.hf_model_id)

    # Gradient checkpointing pour économiser la VRAM
    if args.gradient_checkpointing:
        model.gradient_checkpointing_enable()
        print("[INFO] Gradient checkpointing activé.")

    model = model.to(device)

    # ── Optimiseur & Scheduler ───────────────────────────────────────────────
    # LR différenciée : backbone (fine-tune lent) + tête (apprentissage rapide)
    backbone_params = [p for n, p in model.named_parameters()
                       if "classifier" not in n]
    head_params     = [p for n, p in model.named_parameters()
                       if "classifier" in n]

    optimizer = AdamW([
        {"params": backbone_params, "lr": args.lr * 0.1},
        {"params": head_params,     "lr": args.lr},
    ], weight_decay=args.weight_decay)

    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)
    if args.use_class_weights:
        labels = [s["label"] for s in loaders["train"].dataset.samples]
        counts = np.bincount(labels, minlength=NUM_CLASSES)
        weights = counts.sum() / np.maximum(counts, 1)
        weights = torch.tensor(weights, dtype=torch.float32, device=device)
        print(f"[INFO] Class weights: {weights.tolist()}")
        criterion = nn.CrossEntropyLoss(weight=weights, label_smoothing=0.1)
    else:
        criterion = nn.CrossEntropyLoss(label_smoothing=0.1)

    # ── Early stopping ────────────────────────────────────────────────────────
    best_val_loss   = float("inf")
    patience_count  = 0
    best_ckpt_path  = out_dir / "best_model.pt"
    unfreeze_done   = False
    plateau_wait    = 0
    plateau_best    = None

    global_step = [0]
    history     = {"train": [], "val": []}
    epochs_hist = []
    train_losses = []
    val_losses = []

    # ── Boucle d'entraînement ─────────────────────────────────────────────────
    print(f"\n{'='*60}")
    print(f"  TimeSformer-Large | {NUM_CLASSES} classes | {args.epochs} epochs")
    print(f"  batch={args.batch_size}  frames={args.num_frames}  lr={args.lr}")
    print(f"{'='*60}\n")

    if args.freeze_backbone:
        _freeze_backbone(model)
        print(f"[INFO] Backbone gele pour {args.freeze_epochs} epochs.")
        if args.unfreeze_strategy == "epoch" and args.freeze_epochs <= 0:
            _unfreeze_last_blocks(model, args.unfreeze_last_blocks)
            unfreeze_done = True
            print(f"[INFO] Degel immediat des {args.unfreeze_last_blocks} derniers blocks.")

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()

        unfreeze_triggered = False
        if (
            args.freeze_backbone
            and args.unfreeze_strategy == "epoch"
            and args.freeze_epochs > 0
            and epoch == args.freeze_epochs + 1
        ):
            _unfreeze_last_blocks(model, args.unfreeze_last_blocks)
            unfreeze_done = True
            unfreeze_triggered = True
            print(f"[INFO] Degel des {args.unfreeze_last_blocks} derniers blocks.")

        train_metrics = run_epoch(
            model, loaders["train"], criterion, optimizer, device,
            is_train=True, epoch=epoch, writer=writer, global_step=global_step,
        )
        val_metrics = run_epoch(
            model, loaders["val"], criterion, optimizer, device,
            is_train=False, epoch=epoch, writer=writer, global_step=global_step,
        )

        scheduler.step()

        # ── Logging ──────────────────────────────────────────────────────────
        for phase, m in [("train", train_metrics), ("val", val_metrics)]:
            writer.add_scalar(f"{phase}/loss_epoch",     m["loss"],         epoch)
            writer.add_scalar(f"{phase}/acc_epoch",      m["acc"],          epoch)
            writer.add_scalar(f"{phase}/balanced_acc",   m["balanced_acc"], epoch)
            history[phase].append(m)

        epochs_hist.append(epoch)
        train_losses.append(train_metrics["loss"])
        val_losses.append(val_metrics["loss"])
        if not args.no_plot_loss:
            plot_loss_curve(out_dir, epochs_hist, train_losses, val_losses)

        elapsed = time.time() - t0
        print(
            f"Epoch {epoch:03d}/{args.epochs:03d}  "
            f"| train loss={train_metrics['loss']:.4f}  acc={train_metrics['acc']:.3f}  "
            f"| val loss={val_metrics['loss']:.4f}  acc={val_metrics['acc']:.3f}  "
            f"bal_acc={val_metrics['balanced_acc']:.3f}  "
            f"| {elapsed:.0f}s"
        )

        if (
            args.freeze_backbone
            and args.unfreeze_strategy == "plateau"
            and not unfreeze_done
            and epoch >= max(1, args.freeze_epochs)
        ):
            if args.unfreeze_metric == "val_loss":
                metric_value = val_metrics["loss"]
                improved = (
                    plateau_best is None
                    or metric_value < plateau_best - args.unfreeze_min_delta
                )
            else:
                metric_value = val_metrics["balanced_acc"]
                improved = (
                    plateau_best is None
                    or metric_value > plateau_best + args.unfreeze_min_delta
                )

            if improved:
                plateau_best = metric_value
                plateau_wait = 0
            else:
                plateau_wait += 1
                if plateau_wait >= args.unfreeze_patience:
                    _unfreeze_last_blocks(model, args.unfreeze_last_blocks)
                    unfreeze_done = True
                    unfreeze_triggered = True
                    print(
                        f"[INFO] Plateau detecte ({args.unfreeze_metric}). "
                        f"Degel des {args.unfreeze_last_blocks} derniers blocks."
                    )

        # ── Checkpoint ───────────────────────────────────────────────────────
        if val_metrics["loss"] < best_val_loss:
            best_val_loss = val_metrics["loss"]
            patience_count = 0
            torch.save(
                {
                    "epoch":       epoch,
                    "model_state": model.state_dict(),
                    "optim_state": optimizer.state_dict(),
                    "val_loss":    best_val_loss,
                    "val_acc":     val_metrics["acc"],
                    "config":      vars(args),
                },
                best_ckpt_path,
            )
            print(f"  ✓ Meilleur modèle sauvegardé (val_loss={best_val_loss:.4f})")
        else:
            patience_count += 1

        if unfreeze_triggered:
            patience_count = 0
            best_val_loss = val_metrics["loss"]
        elif patience_count >= args.patience:
            print(f"\n[INFO] Early stopping déclenché (patience={args.patience}).")
            break

    # ── Évaluation finale sur test set ───────────────────────────────────────
    print("\n[INFO] Chargement du meilleur checkpoint pour évaluation test...")
    ckpt = torch.load(best_ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state"])

    test_metrics = run_epoch(
        model, loaders["test"], criterion, optimizer, device,
        is_train=False, epoch=0, writer=writer, global_step=global_step,
    )

    report = classification_report(
        test_metrics["labels"], test_metrics["preds"],
        target_names=CLASS_NAMES, digits=4,
    )
    cm = confusion_matrix(test_metrics["labels"], test_metrics["preds"])

    print(f"\n{'='*60}")
    print("  RÉSULTATS FINAUX — TEST SET")
    print(f"{'='*60}")
    print(f"  Accuracy         : {test_metrics['acc']:.4f}")
    print(f"  Balanced Accuracy: {test_metrics['balanced_acc']:.4f}")
    print(f"\n{report}")
    print("  Matrice de confusion :")
    print(cm)

    # ── Sauvegarde résultats ──────────────────────────────────────────────────
    results = {
        "test_acc":          test_metrics["acc"],
        "test_balanced_acc": test_metrics["balanced_acc"],
        "confusion_matrix":  cm.tolist(),
        "classification_report": report,
        "history":           history,
    }
    with open(out_dir / "results.json", "w") as f:
        json.dump(
            {k: v for k, v in results.items() if k != "history"},
            f, indent=2
        )

    writer.close()
    print(f"\n[INFO] Logs TensorBoard : tensorboard --logdir {out_dir}/tb_logs")
    print(f"[INFO] Checkpoint best  : {best_ckpt_path}")


# ─── CLI ─────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Entraînement TimeSformer-Large — Dementia (binaire)"
    )
    parser.add_argument("--splits_dir",   default="splits",  help="Dossier des JSON de splits")
    parser.add_argument("--output_dir",   default="runs/exp1")
    parser.add_argument("--epochs",       type=int,   default=30)
    parser.add_argument("--batch_size",   type=int,   default=4,
                        help="Réduire à 2 si OOM sur GPU <16 GB")
    parser.add_argument("--num_frames",   type=int,   default=8)
    parser.add_argument("--lr",           type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--patience",     type=int,   default=7,
                        help="Patience pour l'early stopping")
    parser.add_argument("--num_workers",  type=int,   default=4)
    parser.add_argument("--temporal_jitter_max", type=int, default=2,
                        help="Decalage max (frames) pour le jitter temporel (train uniquement)")
    parser.add_argument("--temporal_drop_prob", type=float, default=0.15,
                        help="Probabilite de drop de frame (train uniquement)")
    parser.add_argument("--temporal_min_keep", type=int, default=6,
                        help="Minimum de frames conservees apres drop (train uniquement)")
    parser.add_argument("--gradient_checkpointing", action="store_true",
                        help="Activer gradient checkpointing (économise VRAM)")
    parser.add_argument("--use_class_weights", action="store_true",
                        help="Activer class weights pour dataset desequilibre")
    parser.add_argument("--no_plot_loss", action="store_true",
                        help="Desactiver la generation du graphe de loss")
    parser.add_argument("--hf_model_id", default="facebook/timesformer-base-finetuned-k400",
                        help="Model ID HuggingFace (ex: facebook/timesformer-base-finetuned-k400)")
    parser.add_argument("--freeze_backbone", action="store_true",
                        help="Geler tout sauf la tete de classification")
    parser.add_argument("--freeze_epochs", type=int, default=3,
                        help="Nombre d'epochs de gel avant degel partiel")
    parser.add_argument("--unfreeze_last_blocks", type=int, default=4,
                        help="Nombre de derniers blocks a degeler")
    parser.add_argument("--unfreeze_strategy", choices=["epoch", "plateau"], default="plateau",
                        help="Strategie de degel: epoch fixe ou plateau de validation")
    parser.add_argument("--unfreeze_metric", choices=["val_loss", "balanced_acc"], default="val_loss",
                        help="Metrique pour detecter le plateau (si unfreeze_strategy=plateau)")
    parser.add_argument("--unfreeze_patience", type=int, default=2,
                        help="Nombre d'epochs sans progression avant degel")
    parser.add_argument("--unfreeze_min_delta", type=float, default=0.0,
                        help="Seuil minimum d'amelioration pour reinitialiser le plateau")

    args = parser.parse_args()
    train(args)
