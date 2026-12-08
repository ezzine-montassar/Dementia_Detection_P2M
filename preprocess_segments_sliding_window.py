"""
Two-pass micro-expression preprocessing pipeline for Alzheimer's research.

Overview
1. Pass 1 (localization):
   - Read Excel segments from D/N sheets.
   - Map rows to local videos by class order.
   - Run MediaPipe Face Mesh per frame.
   - Compute nose-normalized expressive motion scores.
   - Detect spike regions and convert them into candidate sequences.
2. Pass 2 (targeted extraction):
   - Select sequences with strict class balance and storage constraints.
   - Enforce per-video diversity cap.
   - Extract 10-frame clips with stride 3 only from selected sequences.
   - Save lossless PNG frames.

Output layout
Parent folder:
    seperated_dataset
Inside parent:
    [Type]/[video_id]/[num_segment]/[sequence_id]/[num_clip]/frame_0001.png

Failure policy
- Tier 1: NO_FACE is logged to failed_items.csv and audited for bias.
- Tier 2: zero-yield segments go to low-priority fallback pool.
- Tier 3: missing file/read mapping errors raise immediately.

How to use
1. Install dependencies:
   pip install opencv-python mediapipe pandas openpyxl numpy tqdm
2. Prepare inputs:
   - Excel file (default: segments_visage.xlsx)
   - Video root with class folders:
     downloaded_videos/dementia
     downloaded_videos/normotypical
3. Run:
   python preprocess_segments_sliding_window.py

Examples
- Default run:
  python preprocess_segments_sliding_window.py

- Custom paths:
  python preprocess_segments_sliding_window.py --excel segments_visage.xlsx \
      --video-dir downloaded_videos --output-dir seperated_dataset

- Quick dry-run:
  python preprocess_segments_sliding_window.py --limit-per-type 1 --dry-run

- Single-sheet test workbook (for D and N both on Feuil1):
  python preprocess_segments_sliding_window.py --excel test_segment.xlsx \
      --video-dir test_video --output-dir test_output \
      --sheet-d Feuil1 --sheet-n Feuil1 --limit-per-type 1 --dry-run

CLI options
--excel PATH
    Excel metadata path. Fallback: if segments_visage.xlsx is missing,
    segmants_visage.xlsx is tried automatically.
    Default: segments_visage.xlsx

--video-dir PATH
    Root folder containing class subfolders dementia/ and normotypical/.
    Default: downloaded_videos

--output-dir PATH
    Output root. Script always writes under a parent folder named
    seperated_dataset (appended if missing).
    Default: seperated_dataset

--sheet-d NAME
    Sheet name for class D rows.
    Default: D

--sheet-n NAME
    Sheet name for class N rows.
    Default: N

--window-size INT
    Clip length in frames. This pipeline enforces 10.
    Default: 10

--stride INT
    Sliding step in frames. This pipeline enforces 3.
    Default: 3

--buffer-frames INT
    Frames added before/after spike runs during sequence localization.
    Default: 5

--k FLOAT
    MAD multiplier in threshold: T = median(S) + k * MAD(S).
    Default: 2.5

--max-clips-per-class INT
    Hard cap of selected clips per class before extraction.
    Default: 10000

--max-storage-gb FLOAT
    Global storage budget used to derive class clip limits.
    Default: 300.0

--max-clips-per-video INT
    Per-video diversity cap in selected clips.
    If 0, computed at runtime as ceil(20% of target_clips_per_class).
    Default: 0

--landmark-sample-step INT
    Process every Nth frame in pass 1 to reduce compute.
    1 means all frames.
    Default: 1

--min-seq-frames INT
    Minimum localized sequence length to be considered.
    Default: 10

--fps FLOAT
    FPS used for time-to-frame conversion from Excel timestamps.
    Default: 29.97

--limit-per-type INT
    Debug limit for number of Excel rows per class.
    0 means all rows.
    Default: 0

--use-openface
    Enable OpenFace asymmetry score as the primary ranking key.
    Default: disabled

--openface-csv PATH
    CSV path containing AU asymmetry scores used with --use-openface.
    Optional when --openface-dir is provided.
    Default: empty

--openface-dir PATH
    Folder containing OpenFace per-video CSV files.
    Asymmetry is computed from mirrored landmark geometry per frame.
    Optional when --openface-csv is provided.
    Default: empty

--dry-run
    Run pass 1, budgeting, and selection without writing clips.
    Default: disabled

--verbose
    Print additional runtime diagnostics.
    Default: disabled
"""

from __future__ import annotations

import argparse
import math
import re
from collections import defaultdict, deque
from dataclasses import dataclass
from pathlib import Path
from statistics import median
from typing import Dict, Iterable, List, Optional, Set, Tuple

import cv2
import mediapipe as mp
import numpy as np
import pandas as pd
from tqdm import tqdm


SEGMENT_SPLIT_RE = re.compile(r"\s*[\-\u2013\u2014]\s*")
ROW_TOKEN_RE = re.compile(r"row(\d+)", re.IGNORECASE)
FORMAT_TOKEN_RE = re.compile(r"\.f(\d+)$", re.IGNORECASE)

# Explicit, reproducible expressive landmark groups (MediaPipe 468 mesh).
MOUTH_LANDMARKS = [
    13,
    14,
    61,
    78,
    80,
    81,
    82,
    84,
    87,
    88,
    91,
    95,
    146,
    178,
    181,
    185,
    191,
    267,
    269,
    270,
    291,
    308,
    310,
    311,
    312,
    314,
    317,
    318,
    321,
    324,
    375,
    402,
    405,
    409,
    415,
]
EYE_LANDMARKS = [
    33,
    133,
    159,
    145,
    153,
    144,
    362,
    263,
    386,
    374,
    380,
    373,
]
BROW_LANDMARKS = [46, 52, 55, 65, 70, 105, 107, 276, 282, 285, 295, 300, 334, 336]
EXPRESSIVE_LANDMARKS = sorted(set(MOUTH_LANDMARKS + EYE_LANDMARKS + BROW_LANDMARKS))
NOSE_TIP_INDEX = 1

# Pass2 crop settings.
CROP_MARGIN_FRAC = 0.30
CROP_SUBTITLE_FRAC = 0.10
MIN_FACE_FRAMES = 3

# Pairs from the 68-point OpenFace landmark set used for mirror asymmetry.
OPENFACE_MIRROR_PAIRS: List[Tuple[int, int]] = [
    (0, 16),
    (1, 15),
    (2, 14),
    (3, 13),
    (4, 12),
    (5, 11),
    (6, 10),
    (7, 9),
    (17, 26),
    (18, 25),
    (19, 24),
    (20, 23),
    (21, 22),
    (31, 35),
    (32, 34),
    (36, 45),
    (37, 44),
    (38, 43),
    (39, 42),
    (40, 47),
    (41, 46),
    (48, 54),
    (49, 53),
    (50, 52),
    (59, 55),
    (58, 56),
    (60, 64),
    (61, 63),
    (67, 65),
]


@dataclass
class FailureRecord:
    type_label: str
    video_id: str
    video_path: str
    excel_row: str
    segment_index: str
    reason: str
    extra: str = ""


@dataclass
class SegmentWorkItem:
    type_label: str
    excel_row: int
    row_index_within_sheet: int
    video_id: str
    video_path: Path
    segment_index: int
    segment_text: str
    start_frame: int
    end_frame: int


@dataclass
class SequenceCandidate:
    type_label: str
    video_id: str
    video_path: Path
    excel_row: int
    segment_index: int
    sequence_id: int
    seq_start: int
    seq_end: int
    seq_len: int
    peak_score: float
    mean_score: float
    shape_score: int
    au_asymmetry_score: float
    clip_yield: int


@dataclass
class OpenFaceTrack:
    frames: np.ndarray
    scores: np.ndarray


@dataclass
class OpenFaceData:
    summary_scores: Dict[Tuple[str, int, int, int], float]
    frame_tracks: Dict[str, OpenFaceTrack]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Two-pass micro-expression preprocessing")
    parser.add_argument("--excel", default="segments_visage.xlsx")
    parser.add_argument("--video-dir", default="downloaded_videos")
    parser.add_argument("--output-dir", default="seperated_dataset")
    parser.add_argument("--sheet-d", default="D")
    parser.add_argument("--sheet-n", default="N")
    parser.add_argument("--window-size", type=int, default=10)
    parser.add_argument("--stride", type=int, default=3)
    parser.add_argument("--buffer-frames", type=int, default=5)
    parser.add_argument("--k", type=float, default=2.5, help="MAD multiplier")
    parser.add_argument("--max-clips-per-class", type=int, default=10000)
    parser.add_argument("--max-storage-gb", type=float, default=300.0)
    parser.add_argument(
        "--max-clips-per-video",
        type=int,
        default=0,
        help="0 means auto = ceil(20%% of target_clips_per_class)",
    )
    parser.add_argument("--landmark-sample-step", type=int, default=1)
    parser.add_argument("--min-seq-frames", type=int, default=10)
    parser.add_argument("--fps", type=float, default=29.97)
    parser.add_argument("--limit-per-type", type=int, default=0)
    parser.add_argument("--use-openface", action="store_true")
    parser.add_argument("--openface-csv", default="")
    parser.add_argument("--openface-dir", default="")
    parser.add_argument(
        "--landmark-model",
        default="models/face_landmarker.task",
        help="Path to MediaPipe Face Landmarker task model.",
    )
    parser.add_argument(
        "--selected-manifest",
        default="selected_sequences.csv",
        help="Path to selected_sequences.csv for resume extraction.",
    )
    parser.add_argument(
        "--resume-extract",
        action="store_true",
        help="Skip pass1/selection and only extract using --selected-manifest.",
    )
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    if args.window_size != 10:
        raise ValueError("window-size is fixed to 10 for this pipeline")
    if args.stride != 3:
        raise ValueError("stride is fixed to 3 for this pipeline")
    if args.max_clips_per_class <= 0:
        raise ValueError("max-clips-per-class must be > 0")
    if args.max_storage_gb <= 0:
        raise ValueError("max-storage-gb must be > 0")
    if args.k <= 0:
        raise ValueError("k must be > 0")
    if args.landmark_sample_step <= 0:
        raise ValueError("landmark-sample-step must be > 0")
    if args.min_seq_frames <= 0:
        raise ValueError("min-seq-frames must be > 0")
    if args.use_openface and not args.openface_csv and not args.openface_dir:
        raise ValueError("--use-openface requires --openface-csv and/or --openface-dir")


def resolve_excel_path(path_str: str) -> Path:
    path = Path(path_str)
    if path.exists():
        return path
    if path.name == "segments_visage.xlsx":
        fallback = path.with_name("segmants_visage.xlsx")
        if fallback.exists():
            return fallback
    raise FileNotFoundError(f"Excel metadata file not found: {path}")


def to_seconds(token: str) -> float:
    token = token.strip()
    if not token:
        raise ValueError("empty time token")
    if ":" not in token:
        return float(token)
    parts = token.split(":")
    value = 0.0
    for part in parts:
        value = value * 60.0 + float(part)
    return value


def parse_segment(segment_text: str) -> Tuple[float, float]:
    pieces = SEGMENT_SPLIT_RE.split(str(segment_text).strip(), maxsplit=1)
    if len(pieces) != 2:
        raise ValueError(f"invalid segment format: {segment_text}")
    start = to_seconds(pieces[0])
    end = to_seconds(pieces[1])
    if end <= start:
        raise ValueError(f"segment end <= start: {segment_text}")
    return start, end


def sanitize_name(value: str, fallback: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", str(value).strip())
    cleaned = cleaned.strip("._")
    return cleaned or fallback


def pick_best_mp4(paths: Iterable[Path]) -> Path:
    candidates = list(paths)

    def rank(path: Path) -> Tuple[int, int, str]:
        stem = path.stem
        fmt_match = FORMAT_TOKEN_RE.search(stem)
        if fmt_match:
            return (0, int(fmt_match.group(1)), path.name)
        return (1, -1, path.name)

    return sorted(candidates, key=rank, reverse=True)[0]


def build_ordered_video_list(class_dir: Path) -> List[Path]:
    grouped: Dict[int, List[Path]] = defaultdict(list)
    if not class_dir.exists():
        return []
    for path in class_dir.glob("*.mp4"):
        token = ROW_TOKEN_RE.search(path.stem)
        if token is None:
            continue
        grouped[int(token.group(1))].append(path)
    return [pick_best_mp4(grouped[row]) for row in sorted(grouped.keys())]


def _canonical_sheet_key(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(name).strip().lower())


def resolve_sheet_name(workbook: Dict[str, pd.DataFrame], requested: str, type_label: str) -> str:
    if requested in workbook:
        return requested
    key_to_actual = {_canonical_sheet_key(k): k for k in workbook.keys()}
    req_key = _canonical_sheet_key(requested)
    if req_key in key_to_actual:
        return key_to_actual[req_key]
    aliases = ["d", "dementia", "demence", "dem"] if type_label == "D" else ["n", "normotypical", "normal", "control", "normo"]
    for alias in aliases:
        alias_key = _canonical_sheet_key(alias)
        if alias_key in key_to_actual:
            return key_to_actual[alias_key]
    raise ValueError(f"Could not resolve sheet for type '{type_label}'. Available sheets: {list(workbook.keys())}")


def clip_yield(seq_len: int, window_size: int = 10, stride: int = 3) -> int:
    if seq_len < window_size:
        return 0
    return ((seq_len - window_size) // stride) + 1


def moving_average(values: List[float], window: int = 5) -> List[float]:
    if not values:
        return values
    arr = np.asarray(values, dtype=np.float32)
    kernel = np.ones(window, dtype=np.float32)
    sums = np.convolve(arr, kernel, mode="same")
    counts = np.convolve(np.ones_like(arr), kernel, mode="same")
    return (sums / counts).astype(np.float32).tolist()


def robust_threshold(values: List[float], k: float) -> float:
    m = median(values)
    mad = median([abs(v - m) for v in values])
    return m + (k * mad)


def collect_spike_runs(scores: List[float], threshold: float) -> List[Tuple[int, int]]:
    runs: List[Tuple[int, int]] = []
    run_start: Optional[int] = None
    for idx, score in enumerate(scores):
        if score > threshold:
            if run_start is None:
                run_start = idx
        elif run_start is not None:
            runs.append((run_start, idx - 1))
            run_start = None
    if run_start is not None:
        runs.append((run_start, len(scores) - 1))
    return runs


def compute_shape_score(local_scores: List[float]) -> int:
    if not local_scores:
        return 0
    peak = max(local_scores)
    if peak <= 0:
        return 0
    peak_idx = int(np.argmax(local_scores))
    n = len(local_scores)
    lo = int(0.2 * (n - 1))
    hi = int(0.8 * (n - 1))
    peak_ok = lo <= peak_idx <= hi
    edge_thr = 0.5 * peak
    onset_ok = local_scores[0] < edge_thr
    offset_ok = local_scores[-1] < edge_thr
    return 1 if (peak_ok and onset_ok and offset_ok) else 0


def frame_landmark_array(lms: List[object]) -> np.ndarray:
    arr = np.zeros((len(lms), 3), dtype=np.float32)
    for idx, lm in enumerate(lms):
        arr[idx, 0] = lm.x
        arr[idx, 1] = lm.y
        arr[idx, 2] = lm.z
    return arr


def no_face_failure_rate(no_face_by_video: Dict[Tuple[str, str], int], frame_counts_by_video: Dict[Tuple[str, str], int]) -> Dict[Tuple[str, str], float]:
    rates: Dict[Tuple[str, str], float] = {}
    for key, total in frame_counts_by_video.items():
        if total <= 0:
            rates[key] = 0.0
        else:
            rates[key] = no_face_by_video.get(key, 0) / float(total)
    return rates


def estimate_bytes_per_frame(
    videos_by_class: Dict[str, List[Path]],
    output_root: Path,
    sample_frames: int = 20,
    max_videos: int = 5,
) -> int:
    candidates: List[Path] = []
    d_list = videos_by_class.get("D", [])
    n_list = videos_by_class.get("N", [])
    interleave = []
    max_len = max(len(d_list), len(n_list))
    for i in range(max_len):
        if i < len(d_list):
            interleave.append(d_list[i])
        if i < len(n_list):
            interleave.append(n_list[i])
    candidates = interleave[:max_videos]
    if not candidates:
        raise RuntimeError("Cannot estimate storage: no videos available")

    sizes: List[int] = []
    per_video = max(1, math.ceil(sample_frames / len(candidates)))
    for video_path in candidates:
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            continue
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total <= 0:
            cap.release()
            continue
        points = sorted(np.linspace(0, max(0, total - 1), num=per_video, dtype=int).tolist())
        current_pos = 0
        for idx in points:
            idx = int(idx)
            if idx < current_pos:
                cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
                current_pos = idx
            elif idx > current_pos:
                skip = idx - current_pos
                for _ in range(skip):
                    if not cap.grab():
                        break
                current_pos = idx
            ok, frame = cap.read()
            if not ok or frame is None:
                continue
            current_pos += 1
            ok_enc, enc = cv2.imencode(".png", frame)
            if ok_enc:
                sizes.append(int(enc.size))
            if len(sizes) >= sample_frames:
                break
        cap.release()
        if len(sizes) >= sample_frames:
            break

    if not sizes:
        raise RuntimeError("Could not estimate PNG size from sample frames")
    q75 = int(np.percentile(np.array(sizes), 75))
    return max(q75, 1)


def _canonical_openface_key(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(value).strip().lower())


def _openface_video_keys(video_id: str, video_path: Path) -> List[str]:
    keys = [
        _canonical_openface_key(video_id),
        _canonical_openface_key(video_path.stem),
        _canonical_openface_key(video_path.name),
    ]
    return [k for k in keys if k]


def load_openface_scores(csv_path: str) -> Dict[Tuple[str, int, int, int], float]:
    if not csv_path:
        return {}
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"OpenFace CSV not found: {path}")
    df = pd.read_csv(path)
    required = {"video_id", "segment_index", "seq_start", "seq_end", "au_asymmetry_score"}
    if not required.issubset(set(df.columns)):
        raise ValueError(f"OpenFace CSV missing required columns: {required}")
    scores: Dict[Tuple[str, int, int, int], float] = {}
    for _, row in df.iterrows():
        key = (
            str(row["video_id"]),
            int(row["segment_index"]),
            int(row["seq_start"]),
            int(row["seq_end"]),
        )
        scores[key] = float(row["au_asymmetry_score"])
    return scores


def _openface_required_columns() -> Set[str]:
    cols: Set[str] = {"frame", "x_30", "x_36", "y_36", "x_45", "y_45"}
    for left_idx, right_idx in OPENFACE_MIRROR_PAIRS:
        cols.add(f"x_{left_idx}")
        cols.add(f"y_{left_idx}")
        cols.add(f"x_{right_idx}")
        cols.add(f"y_{right_idx}")
    return cols


def _build_openface_track(df: pd.DataFrame) -> Optional[OpenFaceTrack]:
    df = df.copy()
    df.columns = [str(col).strip() for col in df.columns]
    required = _openface_required_columns()
    if not required.issubset(set(df.columns)):
        return None

    center_x = pd.to_numeric(df["x_30"], errors="coerce").to_numpy(dtype=np.float32)
    x36 = pd.to_numeric(df["x_36"], errors="coerce").to_numpy(dtype=np.float32)
    y36 = pd.to_numeric(df["y_36"], errors="coerce").to_numpy(dtype=np.float32)
    x45 = pd.to_numeric(df["x_45"], errors="coerce").to_numpy(dtype=np.float32)
    y45 = pd.to_numeric(df["y_45"], errors="coerce").to_numpy(dtype=np.float32)

    eye_dist = np.sqrt((x36 - x45) ** 2 + (y36 - y45) ** 2)
    eye_dist = np.where(eye_dist > 1e-6, eye_dist, np.nan)

    pair_dists: List[np.ndarray] = []
    for left_idx, right_idx in OPENFACE_MIRROR_PAIRS:
        xl = pd.to_numeric(df[f"x_{left_idx}"], errors="coerce").to_numpy(dtype=np.float32)
        yl = pd.to_numeric(df[f"y_{left_idx}"], errors="coerce").to_numpy(dtype=np.float32)
        xr = pd.to_numeric(df[f"x_{right_idx}"], errors="coerce").to_numpy(dtype=np.float32)
        yr = pd.to_numeric(df[f"y_{right_idx}"], errors="coerce").to_numpy(dtype=np.float32)

        mirrored_xr = (2.0 * center_x) - xr
        dx = xl - mirrored_xr
        dy = yl - yr
        pair_dists.append(np.sqrt(dx * dx + dy * dy))

    stack = np.stack(pair_dists, axis=1)
    asym = np.nanmedian(stack, axis=1) / eye_dist
    asym = np.where(np.isfinite(asym), asym, 0.0).astype(np.float32)

    frame_idx = pd.to_numeric(df["frame"], errors="coerce").to_numpy(dtype=np.float64)
    frame_idx = frame_idx.astype(np.int64) - 1

    valid = frame_idx >= 0
    if not np.any(valid):
        return None

    frame_idx = frame_idx[valid]
    asym = asym[valid]
    order = np.argsort(frame_idx)
    frame_idx = frame_idx[order]
    asym = asym[order]

    if frame_idx.size == 0:
        return None

    unique_frames, inv = np.unique(frame_idx, return_inverse=True)
    max_scores = np.full(unique_frames.shape, -np.inf, dtype=np.float32)
    np.maximum.at(max_scores, inv, asym)
    max_scores = np.where(np.isfinite(max_scores), max_scores, 0.0).astype(np.float32)

    return OpenFaceTrack(frames=unique_frames.astype(np.int32), scores=max_scores)


def load_openface_tracks(openface_dir: str) -> Dict[str, OpenFaceTrack]:
    if not openface_dir:
        return {}

    folder = Path(openface_dir)
    if not folder.exists() or not folder.is_dir():
        raise FileNotFoundError(f"OpenFace directory not found: {folder}")

    tracks: Dict[str, OpenFaceTrack] = {}
    required_cols = _openface_required_columns()

    for csv_path in sorted(folder.glob("*.csv")):
        try:
            df = pd.read_csv(csv_path, low_memory=False)
        except ValueError:
            continue
        if df.empty:
            continue

        track = _build_openface_track(df)
        if track is None:
            continue

        key = _canonical_openface_key(csv_path.stem)
        if not key:
            continue

        # Keep the track with more frames when duplicate names appear.
        if key not in tracks or track.frames.size > tracks[key].frames.size:
            tracks[key] = track

    return tracks


def compute_openface_sequence_score(
    item: SegmentWorkItem,
    abs_start: int,
    abs_end: int,
    openface_data: Optional[OpenFaceData],
) -> float:
    if openface_data is None:
        return 0.0

    exact_key = (item.video_id, item.segment_index, abs_start, abs_end)
    if exact_key in openface_data.summary_scores:
        return float(openface_data.summary_scores[exact_key])

    for key in _openface_video_keys(item.video_id, item.video_path):
        track = openface_data.frame_tracks.get(key)
        if track is None:
            continue

        lo = int(np.searchsorted(track.frames, abs_start, side="left"))
        hi = int(np.searchsorted(track.frames, abs_end, side="right"))
        if hi <= lo:
            continue

        return float(np.mean(track.scores[lo:hi]))

    return 0.0


def create_face_landmarker(model_path: str, running_mode: str = "VIDEO"):
    model_file = Path(model_path)
    if not model_file.exists():
        raise FileNotFoundError(f"Face landmarker model not found: {model_file}")

    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision

    base_options = mp_python.BaseOptions(model_asset_path=str(model_file))
    mode = running_mode.upper().strip()
    if mode == "VIDEO":
        mp_mode = vision.RunningMode.VIDEO
    elif mode == "IMAGE":
        mp_mode = vision.RunningMode.IMAGE
    else:
        raise ValueError(f"Unsupported running_mode: {running_mode}")
    options = vision.FaceLandmarkerOptions(
        base_options=base_options,
        running_mode=mp_mode,
        num_faces=1,
    )
    return vision.FaceLandmarker.create_from_options(options)


def create_face_detector(model_path: str = "models/blaze_face_short_range.tflite"):
    model_file = Path(model_path)
    if not model_file.exists():
        raise FileNotFoundError(f"Face detector model not found: {model_file}")

    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision

    base_options = mp_python.BaseOptions(model_asset_path=str(model_file))
    detector_options = vision.FaceDetectorOptions(base_options=base_options)
    return vision.FaceDetector.create_from_options(detector_options)


def _mask_subtitles(frame: np.ndarray, frac: float) -> np.ndarray:
    if frac <= 0.0:
        return frame
    h = frame.shape[0]
    cut = int(h * (1.0 - frac))
    masked = frame.copy()
    masked[cut:, :] = 0
    return masked


def _detect_face_box(detector, frame_bgr: np.ndarray) -> Optional[Tuple[int, int, int, int]]:
    masked = _mask_subtitles(frame_bgr, CROP_SUBTITLE_FRAC)
    rgb = cv2.cvtColor(masked, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    result = detector.detect(mp_image)
    if not result.detections:
        return None

    best = max(result.detections, key=lambda d: d.categories[0].score)
    bb = best.bounding_box
    return int(bb.origin_x), int(bb.origin_y), int(bb.width), int(bb.height)


def _add_margin_and_square(
    x: int,
    y: int,
    bw: int,
    bh: int,
    img_w: int,
    img_h: int,
    margin: float = CROP_MARGIN_FRAC,
) -> Tuple[int, int, int, int]:
    mx = int(bw * margin)
    my = int(bh * margin)

    x0 = x - mx
    y0 = y - my
    x1 = x + bw + mx
    y1 = y + bh + my

    side = max(x1 - x0, y1 - y0)
    cx = (x0 + x1) // 2
    cy = (y0 + y1) // 2
    x0 = cx - side // 2
    y0 = cy - side // 2
    x1 = x0 + side
    y1 = y0 + side

    x0 = max(0, x0)
    y0 = max(0, y0)
    x1 = min(img_w, x1)
    y1 = min(img_h, y1)

    return x0, y0, x1, y1


def _compute_stable_crop_box(
    frames: List[np.ndarray],
    detector,
    min_faces: int = MIN_FACE_FRAMES,
) -> Optional[Tuple[int, int, int, int]]:
    boxes: List[Tuple[int, int, int, int]] = []
    for frame in frames:
        box = _detect_face_box(detector, frame)
        if box is not None:
            boxes.append(box)

    if len(boxes) < min_faces:
        return None

    avg_x = int(np.mean([b[0] for b in boxes]))
    avg_y = int(np.mean([b[1] for b in boxes]))
    avg_bw = int(np.mean([b[2] for b in boxes]))
    avg_bh = int(np.mean([b[3] for b in boxes]))

    h, w = frames[0].shape[:2]
    x0, y0, x1, y1 = _add_margin_and_square(avg_x, avg_y, avg_bw, avg_bh, w, h)
    if (x1 - x0) < 20 or (y1 - y0) < 20:
        return None
    return x0, y0, x1, y1


def _crop_and_resize_with_box(
    frame: np.ndarray,
    crop_box: Tuple[int, int, int, int],
    target_size: int = 224,
) -> Optional[np.ndarray]:
    x0, y0, x1, y1 = crop_box
    masked = _mask_subtitles(frame, CROP_SUBTITLE_FRAC)
    crop = masked[y0:y1, x0:x1]
    if crop.size == 0:
        return None
    return cv2.resize(crop, (target_size, target_size), interpolation=cv2.INTER_LINEAR)


def localize_sequences_for_segment(
    item: SegmentWorkItem,
    cap: cv2.VideoCapture,
    landmarker,
    args: argparse.Namespace,
    timestamp_state: Dict[str, int],
    position_state: Dict[str, Optional[int]],
    failures: List[FailureRecord],
    no_face_by_video: Dict[Tuple[str, str], int],
    frame_counts_by_video: Dict[Tuple[str, str], int],
    openface_data: Optional[OpenFaceData],
) -> Tuple[List[SequenceCandidate], Optional[SequenceCandidate]]:
    current_pos = position_state.get("next_frame")
    if current_pos is None or item.start_frame < current_pos:
        cap.set(cv2.CAP_PROP_POS_FRAMES, item.start_frame)
        position_state["next_frame"] = item.start_frame
    elif item.start_frame > current_pos:
        for _ in range(item.start_frame - current_pos):
            if not cap.grab():
                raise FileNotFoundError(
                    f"Tier3: frame grab error in '{item.video_path}' at frame {current_pos} (Excel row {item.excel_row})"
                )
        position_state["next_frame"] = item.start_frame

    prev_rel: Optional[np.ndarray] = None
    frame_scores: List[float] = []
    valid_flags: List[bool] = []

    total_len = (item.end_frame - item.start_frame + 1)
    for rel_idx in range(total_len):
        absolute_frame = item.start_frame + rel_idx
        key = (item.type_label, item.video_id)
        frame_counts_by_video[key] += 1

        if rel_idx % args.landmark_sample_step != 0:
            ok = cap.grab()
            if not ok:
                raise FileNotFoundError(
                    f"Tier3: frame grab error in '{item.video_path}' at frame {absolute_frame} (Excel row {item.excel_row})"
                )
            position_state["next_frame"] = absolute_frame + 1
            if frame_scores:
                frame_scores.append(frame_scores[-1])
                valid_flags.append(valid_flags[-1])
            else:
                frame_scores.append(0.0)
                valid_flags.append(False)
            continue

        ok, frame = cap.read()
        if not ok or frame is None:
            raise FileNotFoundError(
                f"Tier3: frame read error in '{item.video_path}' at frame {absolute_frame} (Excel row {item.excel_row})"
            )
        position_state["next_frame"] = absolute_frame + 1

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        timestamp_ms = timestamp_state["value"]
        timestamp_state["value"] += timestamp_state["step"]
        result = landmarker.detect_for_video(mp_image, timestamp_ms)
        if not result.face_landmarks:
            failures.append(
                FailureRecord(
                    item.type_label,
                    item.video_id,
                    str(item.video_path),
                    str(item.excel_row),
                    str(item.segment_index),
                    "NO_FACE",
                    f"frame={absolute_frame}",
                )
            )
            no_face_by_video[key] += 1
            frame_scores.append(0.0)
            valid_flags.append(False)
            prev_rel = None
            continue

        lms = result.face_landmarks[0]
        nose = np.array(
            [lms[NOSE_TIP_INDEX].x, lms[NOSE_TIP_INDEX].y, lms[NOSE_TIP_INDEX].z],
            dtype=np.float32,
        )
        coords = np.asarray(
            [(lms[idx].x, lms[idx].y, lms[idx].z) for idx in EXPRESSIVE_LANDMARKS],
            dtype=np.float32,
        )
        vis = np.asarray(
            [
                1.0 if getattr(lms[idx], "visibility", None) is None else float(getattr(lms[idx], "visibility"))
                for idx in EXPRESSIVE_LANDMARKS
            ],
            dtype=np.float32,
        )
        poor_ratio = float(np.mean(vis < 0.5))
        if poor_ratio > 0.30:
            frame_scores.append(0.0)
            valid_flags.append(False)
            prev_rel = None
            continue

        curr_rel = coords - nose
        if prev_rel is None:
            frame_scores.append(0.0)
            valid_flags.append(False)
            prev_rel = curr_rel
            continue

        diffs = np.linalg.norm(curr_rel - prev_rel, axis=1)
        score = float(np.median(diffs))
        frame_scores.append(score)
        valid_flags.append(True)
        prev_rel = curr_rel

    smoothed = moving_average(frame_scores, window=5)
    positive = [s for s, valid in zip(smoothed, valid_flags) if valid]
    if not positive:
        return [], None

    threshold = robust_threshold(positive, args.k)
    runs = collect_spike_runs(smoothed, threshold)

    candidates: List[SequenceCandidate] = []
    for run_idx, (lo, hi) in enumerate(runs, start=1):
        seq_start = max(0, lo - args.buffer_frames)
        seq_end = min(total_len - 1, hi + args.buffer_frames)
        seq_len = seq_end - seq_start + 1
        if seq_len < args.min_seq_frames:
            continue

        local_scores = smoothed[seq_start : seq_end + 1]
        peak_score = float(max(local_scores))
        mean_score = float(np.mean(local_scores))
        shape_score = compute_shape_score(local_scores)
        abs_start = item.start_frame + seq_start
        abs_end = item.start_frame + seq_end
        au_score = compute_openface_sequence_score(item, abs_start, abs_end, openface_data)

        yld = clip_yield(seq_len, window_size=args.window_size, stride=args.stride)
        candidate = SequenceCandidate(
            type_label=item.type_label,
            video_id=item.video_id,
            video_path=item.video_path,
            excel_row=item.excel_row,
            segment_index=item.segment_index,
            sequence_id=run_idx,
            seq_start=abs_start,
            seq_end=abs_end,
            seq_len=seq_len,
            peak_score=peak_score,
            mean_score=mean_score,
            shape_score=shape_score,
            au_asymmetry_score=au_score,
            clip_yield=yld,
        )
        candidates.append(candidate)

    if not candidates:
        return [], None

    zero = [c for c in candidates if c.clip_yield == 0]
    non_zero = [c for c in candidates if c.clip_yield > 0]
    fallback = sorted(zero, key=lambda c: c.mean_score, reverse=True)[0] if zero else None
    return non_zero, fallback


def sequence_sort_key(candidate: SequenceCandidate, use_openface: bool) -> Tuple[int, float, float, float]:
    if use_openface:
        return (
            candidate.au_asymmetry_score,
            candidate.shape_score,
            -candidate.seq_len,
            candidate.peak_score,
        )
    return (candidate.shape_score, candidate.peak_score, candidate.mean_score, 0.0)


def select_sequences(
    class_candidates: Dict[str, List[SequenceCandidate]],
    low_priority_pool: Dict[str, List[SequenceCandidate]],
    target_per_class: int,
    max_clips_per_video: int,
    use_openface: bool,
) -> Dict[str, List[SequenceCandidate]]:
    selected: Dict[str, List[SequenceCandidate]] = {"D": [], "N": []}
    for cls in ["D", "N"]:
        cumulative = 0
        per_video_counter: Dict[str, int] = defaultdict(int)
        ranked = sorted(
            class_candidates[cls],
            key=lambda c: sequence_sort_key(c, use_openface),
            reverse=True,
        )

        for candidate in ranked:
            if cumulative >= target_per_class:
                break
            current = per_video_counter[candidate.video_id]
            if current >= max_clips_per_video:
                continue
            if cumulative + candidate.clip_yield > target_per_class:
                continue
            selected[cls].append(candidate)
            cumulative += candidate.clip_yield
            per_video_counter[candidate.video_id] += candidate.clip_yield

        if cumulative < target_per_class:
            fallback = sorted(low_priority_pool[cls], key=lambda c: c.mean_score, reverse=True)
            for candidate in fallback:
                if cumulative >= target_per_class:
                    break
                current = per_video_counter[candidate.video_id]
                if current >= max_clips_per_video:
                    continue
                if cumulative + candidate.clip_yield > target_per_class:
                    continue
                selected[cls].append(candidate)
                cumulative += candidate.clip_yield
                per_video_counter[candidate.video_id] += candidate.clip_yield

    return selected


def extract_selected_sequences(
    selected: Dict[str, List[SequenceCandidate]],
    output_root: Path,
    failures: List[FailureRecord],
    face_detector,
    window_size: int = 10,
    stride: int = 3,
) -> Dict[str, int]:
    clips_written_by_class = {"D": 0, "N": 0}

    video_groups: Dict[Path, List[SequenceCandidate]] = defaultdict(list)
    for cls in ["D", "N"]:
        for candidate in selected[cls]:
            video_groups[candidate.video_path].append(candidate)

    total_sequences = sum(len(v) for v in video_groups.values())
    pbar = tqdm(total=total_sequences, desc="Pass2 Extract", unit="sequence")

    for video_path, candidates in video_groups.items():
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            first = candidates[0]
            raise FileNotFoundError(
                f"Tier3: cannot open video file '{video_path}' for Excel row {first.excel_row}"
            )

        try:
            candidates = sorted(candidates, key=lambda c: (c.segment_index, c.seq_start))
            current_pos: Optional[int] = None
            for candidate in candidates:
                seq_start = candidate.seq_start
                seq_end = candidate.seq_end
                starts = list(range(seq_start, seq_end - window_size + 2, stride))
                if not starts:
                    pbar.update(1)
                    continue

                start_set = set(starts)
                frame_buffer: deque[np.ndarray] = deque(maxlen=window_size)

                if current_pos is None or seq_start < current_pos:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, seq_start)
                    current_pos = seq_start
                elif seq_start > current_pos:
                    for _ in range(seq_start - current_pos):
                        if not cap.grab():
                            break
                    current_pos = seq_start

                for frame_idx in range(seq_start, seq_end + 1):
                    ok, frame = cap.read()
                    if not ok or frame is None:
                        failures.append(
                            FailureRecord(
                                candidate.type_label,
                                candidate.video_id,
                                str(candidate.video_path),
                                str(candidate.excel_row),
                                str(candidate.segment_index),
                                "frame_unreadable",
                                f"frame={frame_idx}",
                            )
                        )
                        frame_buffer.clear()
                        current_pos = frame_idx + 1
                        continue

                    frame_buffer.append(frame)
                    current_pos = frame_idx + 1
                    if len(frame_buffer) < window_size:
                        continue

                    clip_start = frame_idx - window_size + 1
                    if clip_start not in start_set:
                        continue

                    clip_idx = ((clip_start - seq_start) // stride) + 1
                    clip_dir = (
                        output_root
                        / candidate.type_label
                        / candidate.video_id
                        / f"{candidate.segment_index:03d}"
                        / f"seq_{candidate.sequence_id:03d}"
                        / f"{clip_idx:04d}"
                    )
                    clip_dir.mkdir(parents=True, exist_ok=True)

                    clip_ok = True
                    crop_box = _compute_stable_crop_box(list(frame_buffer), face_detector)
                    if crop_box is None:
                        clip_ok = False
                        failures.append(
                            FailureRecord(
                                candidate.type_label,
                                candidate.video_id,
                                str(candidate.video_path),
                                str(candidate.excel_row),
                                str(candidate.segment_index),
                                "face_crop_failed",
                                "no_face_in_clip",
                            )
                        )
                    else:
                        for frame_pos, clip_frame in enumerate(frame_buffer, start=1):
                            cropped_frame = _crop_and_resize_with_box(
                                clip_frame,
                                crop_box,
                                target_size=224,
                            )
                            if cropped_frame is None:
                                clip_ok = False
                                failures.append(
                                    FailureRecord(
                                        candidate.type_label,
                                        candidate.video_id,
                                        str(candidate.video_path),
                                        str(candidate.excel_row),
                                        str(candidate.segment_index),
                                        "face_crop_failed",
                                        f"frame={frame_pos}",
                                    )
                                )
                                break

                            out_path = clip_dir / f"frame_{frame_pos:04d}.png"
                            if not cv2.imwrite(str(out_path), cropped_frame):
                                clip_ok = False
                                failures.append(
                                    FailureRecord(
                                        candidate.type_label,
                                        candidate.video_id,
                                        str(candidate.video_path),
                                        str(candidate.excel_row),
                                        str(candidate.segment_index),
                                        "frame_write_failed",
                                        str(out_path),
                                    )
                                )
                                break

                    if clip_ok:
                        clips_written_by_class[candidate.type_label] += 1

                pbar.update(1)

        finally:
            cap.release()

    pbar.close()

    return clips_written_by_class


def save_failures(failures: List[FailureRecord], output_root: Path) -> Path:
    rows = [
        {
            "type": f.type_label,
            "video_id": f.video_id,
            "video_path": f.video_path,
            "excel_row": f.excel_row,
            "segment_index": f.segment_index,
            "reason": f.reason,
            "extra": f.extra,
        }
        for f in failures
    ]
    path = output_root / "failed_items.csv"
    pd.DataFrame(rows).to_csv(path, index=False, encoding="utf-8")
    return path


def save_selected_manifest(selected: Dict[str, List[SequenceCandidate]], output_root: Path) -> Path:
    rows = []
    for cls, items in selected.items():
        for s in items:
            rows.append(
                {
                    "type": s.type_label,
                    "video_id": s.video_id,
                    "excel_row": s.excel_row,
                    "segment_index": s.segment_index,
                    "sequence_id": s.sequence_id,
                    "seq_start": s.seq_start,
                    "seq_end": s.seq_end,
                    "seq_len": s.seq_len,
                    "peak_score": s.peak_score,
                    "mean_score": s.mean_score,
                    "shape_score": s.shape_score,
                    "au_asymmetry_score": s.au_asymmetry_score,
                    "clip_yield": s.clip_yield,
                }
            )
    path = output_root / "selected_sequences.csv"
    pd.DataFrame(rows).to_csv(path, index=False, encoding="utf-8")
    return path


def class_failure_rate(failures: List[FailureRecord], frame_counts_by_video: Dict[Tuple[str, str], int]) -> Dict[str, float]:
    no_face = [f for f in failures if f.reason == "NO_FACE"]
    total_frames_by_class = {"D": 0, "N": 0}
    no_face_by_class = {"D": 0, "N": 0}
    for (cls, _), n in frame_counts_by_video.items():
        total_frames_by_class[cls] += n
    for f in no_face:
        if f.type_label in no_face_by_class:
            no_face_by_class[f.type_label] += 1

    out = {}
    for cls in ["D", "N"]:
        denom = max(1, total_frames_by_class[cls])
        out[cls] = no_face_by_class[cls] / float(denom)
    return out


def build_video_id_to_path(
    workbook: Dict[str, pd.DataFrame],
    sheet_map: Dict[str, str],
    ordered_videos: Dict[str, List[Path]],
    limit_per_type: int,
) -> Dict[Tuple[str, str], Path]:
    mapping: Dict[Tuple[str, str], Path] = {}
    for type_label in ["D", "N"]:
        df = workbook[sheet_map[type_label]]
        videos = ordered_videos[type_label]
        for row_idx in range(len(df)):
            if limit_per_type and row_idx >= limit_per_type:
                break
            if row_idx >= len(videos):
                break
            row = df.iloc[row_idx]
            video_id = sanitize_name(str(row.iloc[0]), f"{type_label}_row_{row_idx + 1:04d}")
            mapping[(type_label, video_id)] = videos[row_idx]
    return mapping


def load_selected_manifest(
    manifest_path: str,
    video_id_to_path: Dict[Tuple[str, str], Path],
    failures: List[FailureRecord],
) -> Dict[str, List[SequenceCandidate]]:
    path = Path(manifest_path)
    if not path.exists():
        raise FileNotFoundError(f"Selected manifest not found: {path}")

    df = pd.read_csv(path)
    required = {
        "type",
        "video_id",
        "excel_row",
        "segment_index",
        "sequence_id",
        "seq_start",
        "seq_end",
        "seq_len",
        "peak_score",
        "mean_score",
        "shape_score",
        "au_asymmetry_score",
        "clip_yield",
    }
    if not required.issubset(set(df.columns)):
        raise ValueError(f"Selected manifest missing required columns: {required}")

    selected: Dict[str, List[SequenceCandidate]] = {"D": [], "N": []}
    for _, row in df.iterrows():
        type_label = str(row["type"]).strip()
        video_id = str(row["video_id"]).strip()
        key = (type_label, video_id)
        video_path = video_id_to_path.get(key)
        if video_path is None:
            failures.append(
                FailureRecord(
                    type_label,
                    video_id,
                    "",
                    str(row["excel_row"]),
                    str(row["segment_index"]),
                    "resume_video_mapping_missing",
                )
            )
            continue

        candidate = SequenceCandidate(
            type_label=type_label,
            video_id=video_id,
            video_path=video_path,
            excel_row=int(row["excel_row"]),
            segment_index=int(row["segment_index"]),
            sequence_id=int(row["sequence_id"]),
            seq_start=int(row["seq_start"]),
            seq_end=int(row["seq_end"]),
            seq_len=int(row["seq_len"]),
            peak_score=float(row["peak_score"]),
            mean_score=float(row["mean_score"]),
            shape_score=int(row["shape_score"]),
            au_asymmetry_score=float(row["au_asymmetry_score"]),
            clip_yield=int(row["clip_yield"]),
        )
        if type_label in selected:
            selected[type_label].append(candidate)

    return selected


def main() -> None:
    args = parse_args()
    validate_args(args)

    excel_path = resolve_excel_path(args.excel)
    video_root = Path(args.video_dir)
    output_root = Path(args.output_dir)
    if output_root.name.lower() != "seperated_dataset":
        output_root = output_root / "seperated_dataset"
    output_root.mkdir(parents=True, exist_ok=True)

    class_to_folder = {"D": "dementia", "N": "normotypical"}

    ordered_videos: Dict[str, List[Path]] = {}
    for type_label, folder_name in class_to_folder.items():
        ordered_videos[type_label] = build_ordered_video_list(video_root / folder_name)
        print(f"[*] {type_label}: found {len(ordered_videos[type_label])} mapped videos")

    workbook = pd.read_excel(excel_path, sheet_name=None, engine="openpyxl", dtype=str)
    sheet_map = {
        "D": resolve_sheet_name(workbook, args.sheet_d, "D"),
        "N": resolve_sheet_name(workbook, args.sheet_n, "N"),
    }

    failures: List[FailureRecord] = []
    video_id_to_path = build_video_id_to_path(
        workbook,
        sheet_map,
        ordered_videos,
        args.limit_per_type,
    )

    if args.resume_extract:
        selected = load_selected_manifest(args.selected_manifest, video_id_to_path, failures)
        clips_written = {"D": 0, "N": 0}
        if not args.dry_run:
            face_detector = create_face_detector()
            try:
                clips_written = extract_selected_sequences(
                    selected,
                    output_root,
                    failures,
                    face_detector,
                    window_size=args.window_size,
                    stride=args.stride,
                )
            finally:
                face_detector.close()

        fail_log = save_failures(failures, output_root)
        print("\n" + "=" * 72)
        print("Resume Extract Report")
        print(f"selected sequences D/N:         {len(selected['D'])}/{len(selected['N'])}")
        print(f"clips written D/N:              {clips_written['D']}/{clips_written['N']}")
        print(f"failed items:                   {fail_log}")
        return

    # Build segment worklist from valid rows/segments only.
    work_items: List[SegmentWorkItem] = []
    video_meta_cache: Dict[Path, Tuple[float, int]] = {}
    for type_label in ["D", "N"]:
        df = workbook[sheet_map[type_label]]
        videos = ordered_videos[type_label]
        for row_idx in range(len(df)):
            if args.limit_per_type and row_idx >= args.limit_per_type:
                break

            excel_row = row_idx + 2
            if row_idx >= len(videos):
                failures.append(
                    FailureRecord(
                        type_label,
                        "",
                        "",
                        str(excel_row),
                        "",
                        "missing_local_video_mapping",
                        f"class={type_label}",
                    )
                )
                continue
            video_path = videos[row_idx]
            if not video_path.exists():
                failures.append(
                    FailureRecord(
                        type_label,
                        "",
                        str(video_path),
                        str(excel_row),
                        "",
                        "mapped_video_not_found",
                        f"class={type_label}",
                    )
                )
                continue

            if video_path not in video_meta_cache:
                cap_meta = cv2.VideoCapture(str(video_path))
                if not cap_meta.isOpened():
                    failures.append(
                        FailureRecord(
                            type_label,
                            "",
                            str(video_path),
                            str(excel_row),
                            "",
                            "mapped_video_open_failed",
                        )
                    )
                    continue
                try:
                    video_fps = float(cap_meta.get(cv2.CAP_PROP_FPS) or 0.0)
                    frame_count = int(cap_meta.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
                finally:
                    cap_meta.release()
                video_meta_cache[video_path] = (video_fps, frame_count)

            video_fps, frame_count = video_meta_cache[video_path]
            effective_fps = video_fps if video_fps > 0 else args.fps
            if frame_count <= 0:
                failures.append(
                    FailureRecord(
                        type_label,
                        "",
                        str(video_path),
                        str(excel_row),
                        "",
                        "video_has_no_frames",
                    )
                )
                continue

            row = df.iloc[row_idx]
            video_id = sanitize_name(str(row.iloc[0]), f"{type_label}_row_{row_idx + 1:04d}")
            segment_cells = []
            for cell in row.iloc[1:]:
                if pd.isna(cell):
                    continue
                txt = str(cell).strip()
                if txt:
                    segment_cells.append(txt)

            for seg_idx, seg_text in enumerate(segment_cells, start=1):
                try:
                    start_sec, end_sec = parse_segment(seg_text)
                except ValueError:
                    failures.append(
                        FailureRecord(
                            type_label,
                            video_id,
                            str(video_path),
                            str(excel_row),
                            str(seg_idx),
                            "invalid_segment",
                            str(seg_text),
                        )
                    )
                    continue

                start_frame = max(0, int(math.floor(start_sec * effective_fps)))
                end_frame = max(start_frame, int(math.ceil(end_sec * effective_fps)) - 1)

                if start_frame >= frame_count:
                    failures.append(
                        FailureRecord(
                            type_label,
                            video_id,
                            str(video_path),
                            str(excel_row),
                            str(seg_idx),
                            "segment_outside_video",
                            f"start={start_frame},frames={frame_count},seg={seg_text}",
                        )
                    )
                    continue

                if end_frame >= frame_count:
                    failures.append(
                        FailureRecord(
                            type_label,
                            video_id,
                            str(video_path),
                            str(excel_row),
                            str(seg_idx),
                            "segment_clamped",
                            f"end={end_frame}-> {frame_count - 1},fps={effective_fps:.3f},seg={seg_text}",
                        )
                    )
                    end_frame = frame_count - 1

                work_items.append(
                    SegmentWorkItem(
                        type_label=type_label,
                        excel_row=excel_row,
                        row_index_within_sheet=row_idx,
                        video_id=video_id,
                        video_path=video_path,
                        segment_index=seg_idx,
                        segment_text=seg_text,
                        start_frame=start_frame,
                        end_frame=end_frame,
                    )
                )

    class_candidates: Dict[str, List[SequenceCandidate]] = {"D": [], "N": []}
    low_priority_pool: Dict[str, List[SequenceCandidate]] = {"D": [], "N": []}
    no_face_by_video: Dict[Tuple[str, str], int] = defaultdict(int)
    frame_counts_by_video: Dict[Tuple[str, str], int] = defaultdict(int)

    openface_data: Optional[OpenFaceData] = None
    if args.use_openface:
        summary_scores = load_openface_scores(args.openface_csv) if args.openface_csv else {}
        frame_tracks = load_openface_tracks(args.openface_dir) if args.openface_dir else {}
        openface_data = OpenFaceData(summary_scores=summary_scores, frame_tracks=frame_tracks)
        print(
            "[*] OpenFace ranking enabled: "
            f"summary_scores={len(summary_scores)} "
            f"video_tracks={len(frame_tracks)}"
        )

    landmarker = create_face_landmarker(args.landmark_model, running_mode="VIDEO")
    timestamp_state = {
        "value": 0,
        "step": 1,
    }

    video_to_items: Dict[Path, List[SegmentWorkItem]] = defaultdict(list)
    for item in work_items:
        video_to_items[item.video_path].append(item)

    print(f"[*] Pass1 processing {len(work_items)} segments")
    pass1_bar = tqdm(total=len(work_items), desc="Pass1 Localize", unit="segment")
    for video_path, items in video_to_items.items():
        video_fps = video_meta_cache.get(video_path, (args.fps, 0))[0]
        timestamp_state["step"] = max(1, int(round(1000.0 / max(video_fps if video_fps > 0 else args.fps, 1e-6))))

        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            first = items[0]
            raise FileNotFoundError(
                f"Tier3: cannot open video file '{video_path}' for Excel row {first.excel_row}"
            )
        try:
            items = sorted(items, key=lambda x: x.start_frame)
            position_state: Dict[str, Optional[int]] = {"next_frame": None}
            for item in items:
                seqs, fallback = localize_sequences_for_segment(
                    item,
                    cap,
                    landmarker,
                    args,
                    timestamp_state,
                    position_state,
                    failures,
                    no_face_by_video,
                    frame_counts_by_video,
                    openface_data,
                )
                class_candidates[item.type_label].extend(seqs)
                if fallback is not None:
                    low_priority_pool[item.type_label].append(fallback)
                pass1_bar.update(1)
        finally:
            cap.release()
    pass1_bar.close()
    landmarker.close()

    # Exclude high-failure videos (>30% NO_FACE).
    failure_rates_by_video = no_face_failure_rate(no_face_by_video, frame_counts_by_video)
    high_failure_videos = {k for k, rate in failure_rates_by_video.items() if rate > 0.30}
    if high_failure_videos:
        class_candidates = {
            cls: [c for c in items if (c.type_label, c.video_id) not in high_failure_videos]
            for cls, items in class_candidates.items()
        }
        low_priority_pool = {
            cls: [c for c in items if (c.type_label, c.video_id) not in high_failure_videos]
            for cls, items in low_priority_pool.items()
        }

    bytes_per_frame = estimate_bytes_per_frame(ordered_videos, output_root)
    bytes_per_clip = 10 * bytes_per_frame
    max_storage_clips_total = int((args.max_storage_gb * (1024**3)) // bytes_per_clip)
    max_storage_clips_per_class = max_storage_clips_total // 2
    target_clips_per_class = min(args.max_clips_per_class, max_storage_clips_per_class)
    if target_clips_per_class <= 0:
        raise RuntimeError("Storage budget too small: target_clips_per_class <= 0")

    if args.max_clips_per_video > 0:
        max_clips_per_video = args.max_clips_per_video
    else:
        max_clips_per_video = int(math.ceil(0.20 * target_clips_per_class))

    selected = select_sequences(
        class_candidates,
        low_priority_pool,
        target_per_class=target_clips_per_class,
        max_clips_per_video=max_clips_per_video,
        use_openface=args.use_openface,
    )

    manifest_path = save_selected_manifest(selected, output_root)

    clips_written = {"D": 0, "N": 0}
    if not args.dry_run:
        face_detector = create_face_detector()
        try:
            clips_written = extract_selected_sequences(
                selected,
                output_root,
                failures,
                face_detector,
                window_size=args.window_size,
                stride=args.stride,
            )
        finally:
            face_detector.close()

    fail_log = save_failures(failures, output_root)

    # Audit report.
    rates_class = class_failure_rate(failures, frame_counts_by_video)
    gap_pct = abs(rates_class["D"] - rates_class["N"]) * 100.0

    print("\n" + "=" * 72)
    print("Audit Report")
    print(f"bytes_per_frame(p75):            {bytes_per_frame}")
    print(f"bytes_per_clip:                 {bytes_per_clip}")
    print(f"max_storage_clips_total:        {max_storage_clips_total}")
    print(f"target_clips_per_class:         {target_clips_per_class}")
    print(f"max_clips_per_video:            {max_clips_per_video}")
    print(f"selected sequences D/N:         {len(selected['D'])}/{len(selected['N'])}")
    print(f"clips written D/N:              {clips_written['D']}/{clips_written['N']}")
    print(f"NO_FACE rate D/N:               {rates_class['D']:.4f}/{rates_class['N']:.4f}")
    print(f"NO_FACE gap percentage points:  {gap_pct:.2f}")

    if gap_pct > 5.0:
        print("CLASS_BIAS_WARNING: D/N NO_FACE failure-rate gap exceeds 5 percentage points")

    if high_failure_videos:
        print("HIGH_FAILURE_VIDEO flagged (>30% NO_FACE):")
        for cls, vid in sorted(high_failure_videos):
            rate = failure_rates_by_video[(cls, vid)]
            print(f"  {cls}/{vid}: {rate:.2%}")

    for cls in ["D", "N"]:
        per_video = defaultdict(int)
        for s in selected[cls]:
            per_video[s.video_id] += s.clip_yield
        if per_video:
            values = list(per_video.values())
            print(
                f"{cls} clip distribution per video (min/max/mean): "
                f"{min(values)}/{max(values)}/{np.mean(values):.2f}"
            )
        else:
            print(f"{cls} clip distribution per video (min/max/mean): 0/0/0.00")

    print(f"manifest:                       {manifest_path}")
    print(f"failed items:                   {fail_log}")


if __name__ == "__main__":
    main()
