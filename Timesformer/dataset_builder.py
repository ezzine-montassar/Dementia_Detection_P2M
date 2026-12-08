"""
dataset_builder.py
==================
Builds stratified train / val / test splits (70 / 20 / 10) for the
dementia binary classification task.

Expected folder structure (output of face_crop_resize.py):
    seperated_dataset_224/
        D/                  <- Dementia
            <video_id>/
                <segment>/
                    <seq>/
                        <clip>/
                            frame_0001.png ... frame_0010.png
        N/                  <- Normotypical
            ...

Each clip folder (containing 10 frames) = 1 sample.

Split strategy
--------------
- Stratified at PERSON level (when person_id is provided) to prevent leakage.
    Clips from the same person NEVER appear in two different splits.
- Both classes are represented in the same proportions in each split
  at the CLIP level (not just video level), achieved via interleaved
  sorting by clip count before assigning to splits.
- Reproducible via fixed seed.

Output: splits/train.json, splits/val.json, splits/test.json
Each JSON is a list of dicts: {clip_path, label (0|1), video_id, class_name, person_id}
"""

import argparse
import csv
import json
import random
from collections import defaultdict
from pathlib import Path


CLASS_MAP = {"D": 1, "N": 0}   # D=Dementia=1, N=Normotypical=0
CLASS_NAMES = {0: "normotypical", 1: "dementia"}


# ── Discover all clips ────────────────────────────────────────────────────────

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
    """
    Returns {group_key: meta_dict}
    meta_dict = {label, class_name, person_id, video_ids: set, clips: [...]}
    """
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


# ── Stratified video-level split (clip-count-aware) ──────────────────────────

def stratified_split(
    clips_by_person: dict,
    train_ratio: float = 0.70,
    val_ratio: float = 0.20,
    seed: int = 42,
) -> tuple[list, list, list]:
    """
    Splits at person level, stratified by class.

    FIX vs naive version: within each class, videos are sorted by clip count
    and then interleaved (round-robin) across splits so that heavy and light
    videos are distributed evenly.  This prevents one split from accidentally
    receiving all the large dementia videos and ending up with a very different
    D:N clip ratio than the other splits.

    Returns (train_clips, val_clips, test_clips) — each a flat list of clip dicts.
    """
    rng = random.Random(seed)

    # Group video keys by class
    by_class: dict[int, list[str]] = defaultdict(list)
    for key, meta in clips_by_person.items():
        by_class[meta["label"]].append(key)

    train_clips, val_clips, test_clips = [], [], []

    for label_int, video_keys in by_class.items():
        # Shuffle first (for randomness), then sort by clip count so that
        # large and small videos alternate when we assign to splits.
        shuffled = video_keys.copy()
        rng.shuffle(shuffled)

        # Sort descending by clip count so we interleave heavy→light
        shuffled.sort(key=lambda k: len(clips_by_person[k]["clips"]), reverse=True)

        n = len(shuffled)
        n_train = round(n * train_ratio)   # round instead of int to reduce rounding bias
        n_val   = round(n * val_ratio)
        # test gets the remainder

        # Interleave: instead of slicing contiguously (which groups all heavy
        # videos together in train), distribute round-robin across train/val/test
        # proportionally.  Concretely: assign each video to a "bucket" based on
        # its rank so that consecutive ranks go to different splits.
        bucket_sizes = [n_train, n_val, n - n_train - n_val]   # train, val, test
        buckets: list[list[str]] = [[], [], []]
        targets = bucket_sizes[:]
        filled  = [0, 0, 0]
        for vid_key in shuffled:
            # Pick the split that is most "under-filled" relative to its target
            best = max(
                range(3),
                key=lambda s: (targets[s] - filled[s]) / max(1, targets[s])
            )
            buckets[best].append(vid_key)
            filled[best] += 1

        for split_vids, split_list in zip(buckets, [train_clips, val_clips, test_clips]):
            for vid_key in split_vids:
                meta = clips_by_person[vid_key]
                for clip_path in meta["clips"]:
                    split_list.append({
                        "clip_path":  clip_path,
                        "label":      meta["label"],
                        "video_id":   Path(clip_path).parts[-4],
                        "class_name": meta["class_name"],
                        "person_id":  meta["person_id"],
                    })

    # Shuffle within each split so classes are interleaved
    rng.shuffle(train_clips)
    rng.shuffle(val_clips)
    rng.shuffle(test_clips)

    return train_clips, val_clips, test_clips


# ── Stats ─────────────────────────────────────────────────────────────────────

def print_stats(train, val, test, clips_by_person):
    total_clips  = len(train) + len(val) + len(test)
    total_people = len(clips_by_person)

    def class_counts(split):
        counts = defaultdict(int)
        for s in split:
            counts[s["class_name"]] += 1
        return counts

    def person_counts(split):
        people = defaultdict(set)
        for s in split:
            people[s["class_name"]].add(s["person_id"])
        return {k: len(v) for k, v in people.items()}

    classes = ["normotypical", "dementia"]

    print(f"\n{'='*70}")
    print(f"  DATASET SPLIT SUMMARY")
    print(f"{'='*70}")
    print(f"  Total clips  : {total_clips}")
    print(f"  Total people : {total_people}")
    print()

    header = f"  {'Split':<8} {'Total clips':>12}"
    for cls in classes:
        header += f"  {cls+' clips':>20}  {cls+' people':>16}"
    print(header)
    print("  " + "-" * (len(header) - 2))

    for split_name, split_data in [("train", train), ("val", val), ("test", test)]:
        cc = class_counts(split_data)
        pc = person_counts(split_data)
        row = f"  {split_name:<8} {len(split_data):>12}"
        for cls in classes:
            clips_n = cc.get(cls, 0)
            people_n  = pc.get(cls, 0)
            pct     = 100 * clips_n / max(1, len(split_data))
            row += f"  {clips_n:>10} ({pct:4.1f}%)  {people_n:>14}"
        print(row)

    print(f"{'='*70}\n")

    # Class balance report
    print("  Class balance (D:N clip ratio per split):")
    all_ok = True
    for split_name, split_data in [("train", train), ("val", val), ("test", test)]:
        cc = class_counts(split_data)
        n0 = cc.get("normotypical", 0)
        n1 = cc.get("dementia", 0)
        ratio = n1 / max(1, n0)
        flag = " ← WARNING: imbalanced!" if ratio < 0.6 or ratio > 1.7 else " ✓"
        if "WARNING" in flag:
            all_ok = False
        print(f"    [{split_name}] D:N = {n1}:{n0}  ratio = {ratio:.2f}{flag}")

    if all_ok:
        print("\n  All splits have consistent class balance. ✓")
    else:
        print("\n  [!] Some splits are imbalanced — consider using --seed with a")
        print("      different value, or applying class weights / oversampling.")
    print()


# ── Save ─────────────────────────────────────────────────────────────────────

def save_splits(train, val, test, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, data in [("train", train), ("val", val), ("test", test)]:
        path = out_dir / f"{name}.json"
        with open(path, "w") as f:
            json.dump(data, f, indent=2)
        print(f"[OK] Saved {path}  ({len(data)} clips)")


# ── CLI ───────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Build stratified train/val/test splits for dementia classification."
    )
    parser.add_argument(
        "--root", required=True,
        help="Path to seperated_dataset_224/ folder (contains D/ and N/ subfolders)."
    )
    parser.add_argument(
        "--persons_csv",
        default="",
        help="CSV containing person_id and video id columns (optional).",
    )
    parser.add_argument("--video_id_col", default="id")
    parser.add_argument("--person_id_col", default="person_id")
    parser.add_argument("--out_dir",      default="splits",  help="Output folder for JSON splits.")
    parser.add_argument("--train_ratio",  type=float, default=0.70)
    parser.add_argument("--val_ratio",    type=float, default=0.20)
    parser.add_argument("--seed",         type=int,   default=42)
    args = parser.parse_args()

    root = Path(args.root)
    if not root.exists():
        raise FileNotFoundError(f"Dataset root not found: {root}")

    print(f"[*] Scanning clips in: {root}")
    person_map: dict[str, str] = {}
    if args.persons_csv:
        csv_path = Path(args.persons_csv)
        if not csv_path.exists():
            raise FileNotFoundError(f"Persons CSV not found: {csv_path}")
        person_map = load_person_map(csv_path, args.video_id_col, args.person_id_col)
        print(f"[*] Loaded {len(person_map)} person mappings from {csv_path}")

    clips_by_person = discover_clips(root, person_map)

    total_clips = sum(len(v["clips"]) for v in clips_by_person.values())
    print(f"[*] Found {len(clips_by_person)} people, {total_clips} clips total")

    # Warn if classes are inherently unbalanced at the dataset level
    by_class_clips: dict[str, int] = defaultdict(int)
    for meta in clips_by_person.values():
        by_class_clips[meta["class_name"]] += len(meta["clips"])
    n_d = by_class_clips["dementia"]
    n_n = by_class_clips["normotypical"]
    overall_ratio = n_d / max(1, n_n)
    print(f"[*] Dataset-level D:N clip ratio = {n_d}:{n_n} = {overall_ratio:.2f}")
    if overall_ratio > 1.7 or overall_ratio < 0.6:
        print(f"[!] Dataset is inherently imbalanced (ratio={overall_ratio:.2f}).")
        print(f"    Consider using class weights or oversampling during training.")

    train, val, test = stratified_split(
        clips_by_person,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        seed=args.seed,
    )

    print_stats(train, val, test, clips_by_person)
    save_splits(train, val, test, Path(args.out_dir))


if __name__ == "__main__":
    main()
