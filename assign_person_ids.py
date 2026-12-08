"""
Assign a conservative person_id by matching dominant faces across videos.

Workflow:
- Resolve each CSV row to a downloaded video file by row index.
- Sample frames, detect faces, and build embeddings with InsightFace.
- Pick the dominant face per video (largest/most frequent cluster).
- Cluster videos into people using a strict cosine similarity threshold.

Output:
- Writes a new CSV with a person_id column.
"""

from __future__ import annotations

import argparse
import glob
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

try:
    import cv2
except ImportError as exc:  # pragma: no cover
    raise SystemExit("[ERROR] opencv-python is required. Install it first.") from exc

try:
    from insightface.app import FaceAnalysis
except ImportError as exc:  # pragma: no cover
    raise SystemExit("[ERROR] insightface is required. Install it first.") from exc


def _resolve_video_path(videos_root: Path, label: str, row_num: int) -> Optional[Path]:
    folder = videos_root / label
    pattern = str(folder / f"*row{row_num:03d}*.mp4")
    matches = glob.glob(pattern)
    if not matches:
        return None
    # If multiple matches, pick the largest file (usually bestvideo merge).
    matches.sort(key=lambda p: os.path.getsize(p), reverse=True)
    return Path(matches[0])


def _cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b))


def _normalize(vec: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(vec)
    if norm == 0:
        return vec
    return vec / norm


def _cluster_embeddings(
    embeddings: List[np.ndarray],
    *,
    threshold: float,
) -> Tuple[List[np.ndarray], List[int]]:
    centroids: List[np.ndarray] = []
    counts: List[int] = []

    for emb in embeddings:
        if not centroids:
            centroids.append(emb)
            counts.append(1)
            continue
        sims = [_cosine_sim(emb, c) for c in centroids]
        best_idx = int(np.argmax(sims))
        if sims[best_idx] >= threshold:
            counts[best_idx] += 1
            # Update centroid conservatively (running mean).
            centroids[best_idx] = _normalize(
                (centroids[best_idx] * (counts[best_idx] - 1) + emb) / counts[best_idx]
            )
        else:
            centroids.append(emb)
            counts.append(1)

    return centroids, counts


def _dominant_face_embedding(
    app: FaceAnalysis,
    video_path: Path,
    *,
    frame_step: int,
    within_threshold: float,
    max_frames: int,
    sample_seconds: float,
) -> Optional[np.ndarray]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return None

    fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    if fps > 0 and total_frames > 0 and sample_seconds > 0:
        # Sample a careful window around the middle to avoid intros/outros.
        mid = total_frames // 2
        half_window = int((sample_seconds * fps) / 2)
        start_frame = max(0, mid - half_window)
        end_frame = min(total_frames - 1, mid + half_window)
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
    else:
        start_frame = 0
        end_frame = total_frames - 1 if total_frames > 0 else 0

    embeddings: List[np.ndarray] = []
    frame_idx = 0
    processed = 0

    while processed < max_frames:
        ok, frame = cap.read()
        if not ok:
            break
        if frame_idx + start_frame > end_frame:
            break
        if frame_idx % frame_step != 0:
            frame_idx += 1
            continue

        faces = app.get(frame)
        if faces:
            # Choose the largest face in the frame.
            best_face = max(
                faces,
                key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]),
            )
            if getattr(best_face, "embedding", None) is not None:
                embeddings.append(_normalize(best_face.embedding.astype(np.float32)))

        frame_idx += 1
        processed += 1

    cap.release()

    if not embeddings:
        return None

    centroids, counts = _cluster_embeddings(embeddings, threshold=within_threshold)
    dominant_idx = int(np.argmax(counts))
    return centroids[dominant_idx]


def _assign_people(
    video_embeddings: Dict[int, np.ndarray],
    *,
    match_threshold: float,
    margin: float,
) -> Dict[int, str]:
    persons: List[Dict[str, object]] = []
    assignments: Dict[int, str] = {}

    for row_num, emb in video_embeddings.items():
        if not persons:
            person_id = f"P{len(persons) + 1:03d}"
            persons.append({"id": person_id, "centroid": emb, "count": 1})
            assignments[row_num] = person_id
            continue

        sims = [
            _cosine_sim(emb, person["centroid"])  # type: ignore[index]
            for person in persons
        ]
        best_idx = int(np.argmax(sims))
        best_sim = sims[best_idx]
        second_best = sorted(sims, reverse=True)[1] if len(sims) > 1 else -1.0

        if best_sim >= match_threshold and (best_sim - second_best) >= margin:
            person = persons[best_idx]
            person["count"] = int(person["count"]) + 1
            count = int(person["count"])
            person["centroid"] = _normalize(
                (person["centroid"] * (count - 1) + emb) / count  # type: ignore[operator]
            )
            assignments[row_num] = str(person["id"])
        else:
            person_id = f"P{len(persons) + 1:03d}"
            persons.append({"id": person_id, "centroid": emb, "count": 1})
            assignments[row_num] = person_id

    return assignments


def main() -> None:
    parser = argparse.ArgumentParser(description="Assign person IDs using InsightFace.")
    parser.add_argument("--csv", default="YTDemtalk_filtred.csv", help="Input CSV")
    parser.add_argument(
        "--videos-root",
        default="downloaded_videos",
        help="Root folder containing class subfolders",
    )
    parser.add_argument(
        "--output",
        default="YTDemtalk_filtred_with_person.csv",
        help="Output CSV path",
    )
    parser.add_argument("--frame-step", type=int, default=15)
    parser.add_argument("--max-frames", type=int, default=200)
    parser.add_argument(
        "--sample-seconds",
        type=float,
        default=30.0,
        help="Seconds to sample around the video midpoint (0 = full video).",
    )
    parser.add_argument(
        "--within-threshold",
        type=float,
        default=0.70,
        help="Clustering threshold within a video (dominant face)",
    )
    parser.add_argument(
        "--match-threshold",
        type=float,
        default=0.60,
        help="Cross-video match threshold (higher = stricter)",
    )
    parser.add_argument(
        "--margin",
        type=float,
        default=0.05,
        help="Min gap to second-best match to accept a merge",
    )
    parser.add_argument(
        "--progress-every",
        type=int,
        default=10,
        help="Print progress every N videos (0 disables).",
    )
    args = parser.parse_args()

    csv_path = Path(args.csv)
    videos_root = Path(args.videos_root)
    output_path = Path(args.output)

    df = pd.read_csv(csv_path)
    total = len(df)
    print(f"[INFO] Scanning {total} videos for dominant faces…", flush=True)

    app = FaceAnalysis(name="buffalo_l", providers=["CPUExecutionProvider"])
    app.prepare(ctx_id=0, det_size=(640, 640))

    video_embeddings: Dict[int, np.ndarray] = {}
    missing_videos: List[int] = []
    no_face: List[int] = []

    for idx, row in df.iterrows():
        row_num = idx + 1  # 1-based row index used by download_videos.py
        label = str(row["label"]).strip().lower()
        video_path = _resolve_video_path(videos_root, label, row_num)
        if args.progress_every and (idx % args.progress_every == 0 or idx == total - 1):
            print(
                f"[PROGRESS] {idx + 1}/{total} | row {row_num} | label={label}",
                flush=True,
            )
        if video_path is None:
            missing_videos.append(row_num)
            continue

        emb = _dominant_face_embedding(
            app,
            video_path,
            frame_step=args.frame_step,
            within_threshold=args.within_threshold,
            max_frames=args.max_frames,
            sample_seconds=args.sample_seconds,
        )
        if emb is None:
            no_face.append(row_num)
            continue

        video_embeddings[row_num] = emb

    assignments = _assign_people(
        video_embeddings,
        match_threshold=args.match_threshold,
        margin=args.margin,
    )

    person_ids: List[str] = []
    for idx in range(len(df)):
        row_num = idx + 1
        person_ids.append(assignments.get(row_num, ""))

    df.insert(len(df.columns), "person_id", person_ids)
    df.to_csv(output_path, index=False)

    print(f"[OK] Wrote {output_path}")
    if missing_videos:
        print(f"[WARN] Missing video files for rows: {missing_videos}")
    if no_face:
        print(f"[WARN] No face detected for rows: {no_face}")


if __name__ == "__main__":
    main()
