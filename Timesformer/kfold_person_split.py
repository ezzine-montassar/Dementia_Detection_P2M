"""
K-fold splits by person for dementia classification.

Creates per-fold train/val/test JSON files:
  out_dir/fold_01/train.json
  out_dir/fold_01/val.json
  out_dir/fold_01/test.json

Test split: one fold of persons per class.
Train/val: remaining persons, with val_ratio split at person level.
"""

import argparse
import csv
import json
import random
from collections import defaultdict
from pathlib import Path


CLASS_MAP = {"D": 1, "N": 0}
CLASS_NAMES = {0: "normotypical", 1: "dementia"}


def load_person_map(csv_path: Path, video_id_col: str, person_id_col: str) -> dict[str, str]:
    mapping: dict[str, str] = {}
    with open(csv_path, newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            video_id = str(row.get(video_id_col, "")).strip()
            person_id = str(row.get(person_id_col, "")).strip()
            if video_id and person_id:
                mapping[video_id] = person_id
    return mapping


def discover_clips(root: Path, person_map: dict[str, str]) -> dict[str, dict]:
    clips_by_person: dict[str, dict] = {}

    for class_name, label_int in CLASS_MAP.items():
        class_dir = root / class_name
        if not class_dir.exists():
            print(f"[WARN] Class folder not found: {class_dir}")
            continue

        for frame_path in sorted(class_dir.rglob("frame_0001.png")):
            clip_dir = frame_path.parent
            rel = clip_dir.relative_to(class_dir)
            video_id = rel.parts[0]
            person_id = person_map.get(video_id, video_id)

            key = f"{class_name}/{person_id}"
            if key not in clips_by_person:
                clips_by_person[key] = {
                    "label": label_int,
                    "class_name": CLASS_NAMES[label_int],
                    "person_id": person_id,
                    "video_ids": set(),
                    "clips": [],
                }
            clips_by_person[key]["video_ids"].add(video_id)
            clips_by_person[key]["clips"].append(str(clip_dir))

    return clips_by_person


def split_persons(person_keys: list[str], k: int, seed: int) -> list[list[str]]:
    rng = random.Random(seed)
    keys = person_keys.copy()
    rng.shuffle(keys)

    folds: list[list[str]] = [[] for _ in range(k)]
    for idx, key in enumerate(keys):
        folds[idx % k].append(key)
    return folds


def build_split(clips_by_person: dict, person_keys: list[str]) -> list[dict]:
    split = []
    for key in person_keys:
        meta = clips_by_person[key]
        for clip_path in meta["clips"]:
            split.append({
                "clip_path": clip_path,
                "label": meta["label"],
                "video_id": Path(clip_path).parts[-4],
                "class_name": meta["class_name"],
                "person_id": meta["person_id"],
            })
    return split


def write_json(path: Path, data: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as fh:
        json.dump(data, fh, indent=2)


def stats(split: list[dict]) -> tuple[dict, dict]:
    class_counts = defaultdict(int)
    person_counts = defaultdict(set)
    for item in split:
        class_counts[item["class_name"]] += 1
        person_counts[item["class_name"]].add(item["person_id"])
    return dict(class_counts), {k: len(v) for k, v in person_counts.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description="K-fold splits by person.")
    parser.add_argument("--root", required=True)
    parser.add_argument("--persons_csv", required=True)
    parser.add_argument("--video_id_col", default="id")
    parser.add_argument("--person_id_col", default="person_id")
    parser.add_argument("--k", type=int, default=4)
    parser.add_argument("--val_ratio", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out_dir", default="splits_kfold")
    args = parser.parse_args()

    root = Path(args.root)
    if not root.exists():
        raise FileNotFoundError(f"Dataset root not found: {root}")

    csv_path = Path(args.persons_csv)
    if not csv_path.exists():
        raise FileNotFoundError(f"Persons CSV not found: {csv_path}")

    person_map = load_person_map(csv_path, args.video_id_col, args.person_id_col)
    clips_by_person = discover_clips(root, person_map)

    by_class = defaultdict(list)
    for key, meta in clips_by_person.items():
        by_class[meta["label"]].append(key)

    folds_by_class = {
        label: split_persons(keys, args.k, args.seed + label)
        for label, keys in by_class.items()
    }

    out_root = Path(args.out_dir)
    for fold_idx in range(args.k):
        test_keys = []
        trainval_keys = []
        for label, folds in folds_by_class.items():
            test_keys.extend(folds[fold_idx])
            for i, fkeys in enumerate(folds):
                if i != fold_idx:
                    trainval_keys.extend(fkeys)

        rng = random.Random(args.seed + fold_idx)
        rng.shuffle(trainval_keys)
        n_val = max(1, int(len(trainval_keys) * args.val_ratio))
        val_keys = trainval_keys[:n_val]
        train_keys = trainval_keys[n_val:]

        train_split = build_split(clips_by_person, train_keys)
        val_split = build_split(clips_by_person, val_keys)
        test_split = build_split(clips_by_person, test_keys)

        fold_dir = out_root / f"fold_{fold_idx + 1:02d}"
        write_json(fold_dir / "train.json", train_split)
        write_json(fold_dir / "val.json", val_split)
        write_json(fold_dir / "test.json", test_split)

        train_stats = stats(train_split)
        val_stats = stats(val_split)
        test_stats = stats(test_split)
        print(f"\nFold {fold_idx + 1:02d}")
        print("  train clips:", train_stats[0], "people:", train_stats[1])
        print("  val   clips:", val_stats[0], "people:", val_stats[1])
        print("  test  clips:", test_stats[0], "people:", test_stats[1])


if __name__ == "__main__":
    main()
