"""
dementia_clip_dataset.py
========================
Dataset PyTorch pour la classification binaire dementia / normotypical.
Compatible avec TimeSformer (entrée : T frames × C × H × W).

Chaque dossier de clip (10 frames) = 1 échantillon.
TimeSformer-Large attend 8 frames par défaut ; on échantillonne selon T.
"""

import json
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms


# ─── Transformations ────────────────────────────────────────────────────────

def build_transforms(split: str, img_size: int = 224) -> transforms.Compose:
    """
    Retourne les transformations adaptées au split.
    TimeSformer-Large : img_size = 224 (patch 16 → 14×14 patches).
    """
    mean = [0.45, 0.45, 0.45]   # Kinetics-400 stats
    std  = [0.225, 0.225, 0.225]

    if split == "train":
        return transforms.Compose([
            transforms.RandomResizedCrop(img_size, scale=(0.8, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(brightness=0.3, contrast=0.3,
                                   saturation=0.2, hue=0.05),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ])
    else:  # val / test
        return transforms.Compose([
            transforms.Resize(int(img_size * 1.143)),   # 256 pour 224
            transforms.CenterCrop(img_size),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ])


# ─── Dataset ────────────────────────────────────────────────────────────────

class DementiaClipDataset(Dataset):
    """
    Args:
        json_path  : chemin vers train.json / val.json / test.json
        split      : 'train' | 'val' | 'test'  (pour les augmentations)
        num_frames : nombre de frames à passer au modèle (8 recommandé pour TimeSformer-L)
        img_size   : résolution spatiale (224 pour TimeSformer-Large)
        sampling   : 'uniform'  → frames équidistantes
                     'random'   → sous-ensemble aléatoire (train uniquement)
        jitter_max : decalage max (frames) appliqué aux indices (train uniquement)
        drop_prob  : probabilité de suppression d'une frame (train uniquement)
        min_keep   : minimum de frames conservées après drop (train uniquement)
    """

    NUM_CLASSES = 2
    CLASS_NAMES = ["normotypical", "dementia"]

    def __init__(
        self,
        json_path: str | Path,
        split: str = "train",
        num_frames: int = 8,
        img_size: int = 224,
        sampling: str = "uniform",
        jitter_max: int = 0,
        drop_prob: float = 0.0,
        min_keep: int | None = None,
    ):
        self.split      = split
        self.num_frames = num_frames
        self.sampling   = sampling if split == "train" else "uniform"
        self.transform  = build_transforms(split, img_size)
        self.jitter_max = jitter_max if split == "train" else 0
        self.drop_prob  = drop_prob if split == "train" else 0.0
        if min_keep is None:
            min_keep = max(1, num_frames - 2)
        self.min_keep = max(1, min(num_frames, min_keep))

        with open(json_path) as f:
            self.samples = json.load(f)

    # ── helpers ──────────────────────────────────────────────────────────────

    def _sample_frame_indices(self, total: int) -> list[int]:
        """Retourne num_frames indices dans [0, total)."""
        if total <= 1:
            return [0] * self.num_frames

        if self.sampling == "random" and total >= self.num_frames:
            indices = sorted(random.sample(range(total), self.num_frames))
        else:
            # Uniform sampling (avec répétition si total < num_frames)
            if self.num_frames == 1:
                indices = [0]
            else:
                indices = [
                    int(round(i * (total - 1) / (self.num_frames - 1)))
                    for i in range(self.num_frames)
                ]

        if self.jitter_max > 0:
            jittered = []
            for idx in indices:
                offset = random.randint(-self.jitter_max, self.jitter_max)
                jittered.append(min(max(idx + offset, 0), total - 1))
            indices = jittered

        if self.drop_prob > 0.0:
            kept = [idx for idx in indices if random.random() >= self.drop_prob]
            if len(kept) < self.min_keep:
                pool = indices[:]
                random.shuffle(pool)
                for idx in pool:
                    if len(kept) >= self.min_keep:
                        break
                    if idx not in kept:
                        kept.append(idx)
            if not kept:
                kept = indices[:]
            if len(kept) < self.num_frames:
                kept.extend(random.choice(kept) for _ in range(self.num_frames - len(kept)))
            elif len(kept) > self.num_frames:
                kept = random.sample(kept, self.num_frames)
            indices = kept

        indices = sorted(indices)
        return indices

    def _load_frame(self, path: str) -> torch.Tensor:
        img = Image.open(path).convert("RGB")
        return self.transform(img)

    # ── PyTorch interface ─────────────────────────────────────────────────────

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict:
        sample  = self.samples[idx]
        clip_dir = Path(sample["clip_path"])
        frames = sorted(clip_dir.glob("frame_*.png"))
        if not frames:
            raise FileNotFoundError(f"No frames found in clip: {clip_dir}")
        indices = self._sample_frame_indices(len(frames))

        video = torch.stack([self._load_frame(str(frames[i])) for i in indices])
        # video : [T, C, H, W]  → TimeSformer attend [T, C, H, W]

        return {
            "video":    video,                          # [C, T, H, W]
            "label":    torch.tensor(sample["label"], dtype=torch.long),
            "video_id": sample["video_id"],
            "clip":     sample["clip_path"],
        }


# ─── DataLoaders ─────────────────────────────────────────────────────────────

def build_dataloaders(
    splits_dir: str | Path = "splits",
    num_frames: int = 8,
    img_size: int = 224,
    batch_size: int = 4,
    num_workers: int = 4,
    temporal_jitter_max: int = 0,
    temporal_drop_prob: float = 0.0,
    temporal_min_keep: int | None = None,
) -> dict[str, DataLoader]:
    """
    Retourne un dict {'train': ..., 'val': ..., 'test': ...}.
    batch_size=4 est conservateur pour TimeSformer-Large sur GPU 16 GB.
    Réduire à 2 si OOM, ou activer gradient_checkpointing dans train.py.
    """
    splits_dir = Path(splits_dir)
    loaders = {}

    for split in ("train", "val", "test"):
        json_path = splits_dir / f"{split}.json"
        if not json_path.exists():
            print(f"[WARN] {json_path} introuvable — split ignoré.")
            continue

        dataset = DementiaClipDataset(
            json_path  = json_path,
            split      = split,
            num_frames = num_frames,
            img_size   = img_size,
            sampling   = "random" if split == "train" else "uniform",
            jitter_max = temporal_jitter_max,
            drop_prob  = temporal_drop_prob,
            min_keep   = temporal_min_keep,
        )

        loaders[split] = DataLoader(
            dataset,
            batch_size  = batch_size,
            shuffle     = (split == "train"),
            num_workers = num_workers,
            pin_memory  = True,
            drop_last   = (split == "train"),
        )
        print(f"[OK] {split:5s} DataLoader : {len(dataset):4d} clips, "
              f"batch_size={batch_size}")

    return loaders


# ─── Vérification rapide ─────────────────────────────────────────────────────
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--splits_dir", default="splits")
    parser.add_argument("--num_frames", type=int, default=8)
    args = parser.parse_args()

    loaders = build_dataloaders(args.splits_dir, num_frames=args.num_frames)
    for split, loader in loaders.items():
        batch = next(iter(loader))
        v, l = batch["video"], batch["label"]
        print(f"[{split}] video shape : {v.shape}  labels : {l.tolist()}")
