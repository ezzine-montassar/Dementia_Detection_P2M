"""
timeTrack.py — Face-Visibility Segmentation for MCI / Microexpression Research
================================================================================
Given a video file **or YouTube URL**, detects segments where the subject's face
is clearly visible.  Outputs (start_time, end_time) tuples with gap-tolerance
smoothing and minimum-duration filtering.  Supports both MediaPipe Face
Detection (fast) and Face Landmarker (landmark-rich) backends via a --mode flag.

YouTube support (requires ``yt-dlp``):
  * **Download mode** (default): the video is downloaded to a local file,
    processed, and optionally kept (--keep-video) or deleted afterward.
  * **Stream mode** (--stream): a direct stream URL is extracted and fed
    straight to OpenCV — no file is written to disk, but this can be less
    reliable on some networks / formats.

Uses the MediaPipe Tasks API (v0.10+), which requires .tflite model files.
Models are auto-downloaded on first run to a local 'models/' directory.

Usage (CLI):
    python timeTrack.py --video path/to/video.mp4
    python timeTrack.py --video "https://www.youtube.com/watch?v=XXXXX"
    python timeTrack.py --video "https://youtu.be/XXXXX" --stream
    python timeTrack.py --video "https://youtu.be/XXXXX" --keep-video
    python timeTrack.py --video video.mp4 --mode mesh --confidence 0.6
    python timeTrack.py --video video.mp4 --gap-tolerance 0.8 --min-segment 2.0

Usage (import):
    from timeTrack import process_video
    segments = process_video("video.mp4", mode="detection", confidence=0.5)
    segments = process_video("https://youtu.be/XXXXX", stream=True)
"""

from __future__ import annotations

import argparse
import csv
import os
import re
import sys
import tempfile
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np

# ---------------------------------------------------------------------------
# Dependency guard — give a clear message if mediapipe / opencv are missing
# ---------------------------------------------------------------------------
try:
    import cv2
except ImportError:
    sys.exit(
        "[ERROR] OpenCV is required but not installed.\n"
        "  Install it with:  pip install opencv-python"
    )

try:
    import mediapipe as mp
except ImportError:
    sys.exit(
        "[ERROR] MediaPipe is required but not installed.\n"
        "  Install it with:  pip install mediapipe"
    )

# yt-dlp is optional — only needed when processing YouTube URLs
try:
    import yt_dlp  # noqa: F401
    _HAS_YT_DLP = True
except ImportError:
    _HAS_YT_DLP = False


# ═══════════════════════════════════════════════════════════════════════════
# YouTube URL helpers
# ═══════════════════════════════════════════════════════════════════════════

_YT_URL_RE = re.compile(
    r"(?:https?://)?(?:www\.|m\.)?(?:youtube\.com/watch\?v=|youtu\.be/|youtube\.com/shorts/)"
    r"[A-Za-z0-9_-]{11}"
)


def is_youtube_url(path: str) -> bool:
    """Return True if *path* looks like a YouTube video URL."""
    return bool(_YT_URL_RE.match(path.strip()))


def _require_yt_dlp() -> None:
    """Raise a clear error if yt-dlp is not installed."""
    if not _HAS_YT_DLP:
        raise RuntimeError(
            "yt-dlp is required for YouTube URL support but is not installed.\n"
            "  Install it with:  pip install yt-dlp"
        )


def download_youtube_video(
    url: str,
    output_dir: Optional[str] = None,
    preferred_format: str = "mp4",
) -> str:
    """
    Download a YouTube video to a local file and return its path.

    Parameters
    ----------
    url : str
        YouTube video URL.
    output_dir : str | None
        Directory to save the file in.  None -> a temp directory.
    preferred_format : str
        Container format preference (default "mp4").

    Returns
    -------
    local_path : str
        Absolute path to the downloaded video file.
    """
    _require_yt_dlp()
    import yt_dlp

    if output_dir is None:
        output_dir = tempfile.mkdtemp(prefix="timeTrack_")

    outtmpl = os.path.join(output_dir, "%(title)s [%(id)s].%(ext)s")

    ydl_opts = {
        # Prefer a single pre-merged stream (no ffmpeg needed).
        # Fall back to separate video+audio merge only if ffmpeg is available.
        "format": f"best[ext={preferred_format}]/best/"
                  f"bestvideo[ext={preferred_format}]+bestaudio[ext=m4a]",
        "outtmpl": outtmpl,
        "merge_output_format": preferred_format,
        "quiet": False,
        "no_warnings": False,
        "noprogress": False,
    }

    print(f"[INFO] Downloading YouTube video ...")
    print(f"       URL : {url}")

    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(url, download=True)
        # yt-dlp may adjust the extension after merging
        local_path = ydl.prepare_filename(info)
        # Handle the case where merge changed the extension
        if not os.path.isfile(local_path):
            base, _ = os.path.splitext(local_path)
            local_path = f"{base}.{preferred_format}"

    if not os.path.isfile(local_path):
        raise FileNotFoundError(
            f"Download appeared to succeed but the file was not found at:\n"
            f"  {local_path}"
        )

    size_mb = os.path.getsize(local_path) / 1e6
    print(f"[INFO] Downloaded {size_mb:.1f} MB -> {local_path}")
    return local_path


def get_youtube_stream_url(
    url: str,
    preferred_format: str = "mp4",
) -> str:
    """
    Use yt-dlp to extract a direct stream URL (no download).

    The returned URL can be passed directly to ``cv2.VideoCapture``.

    Parameters
    ----------
    url : str
        YouTube video URL.
    preferred_format : str
        Container format preference (default "mp4").

    Returns
    -------
    stream_url : str
        A direct HTTP(S) URL to the video stream.
    """
    _require_yt_dlp()
    import yt_dlp

    ydl_opts = {
        "format": f"best[ext={preferred_format}]/best",
        "quiet": True,
        "no_warnings": True,
    }

    print(f"[INFO] Extracting stream URL for: {url}")

    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(url, download=False)
        stream_url = info.get("url")
        if not stream_url:
            # Fallback: look in requested_formats (merged streams)
            for fmt in info.get("requested_formats", []):
                if fmt.get("vcodec") != "none":
                    stream_url = fmt["url"]
                    break

    if not stream_url:
        raise RuntimeError(
            "Could not extract a direct stream URL from the YouTube video.\n"
            "  Try using download mode instead (remove --stream flag)."
        )

    print(f"[INFO] Stream URL obtained (length {len(stream_url)} chars).")
    return stream_url


# ═══════════════════════════════════════════════════════════════════════════
# Model management — auto-download on first run
# ═══════════════════════════════════════════════════════════════════════════

# Canonical Google Storage URLs for MediaPipe model bundles
_MODEL_URLS = {
    "detection": (
        "https://storage.googleapis.com/mediapipe-models/"
        "face_detector/blaze_face_short_range/float16/latest/"
        "blaze_face_short_range.tflite"
    ),
    "mesh": (
        "https://storage.googleapis.com/mediapipe-models/"
        "face_landmarker/face_landmarker/float16/latest/"
        "face_landmarker.task"
    ),
}

# Directory where models are cached (next to this script)
_MODELS_DIR = Path(__file__).parent / "models"


def _ensure_model(mode: str) -> str:
    """
    Return the local path to the required model file, downloading it if needed.

    Parameters
    ----------
    mode : str
        "detection" or "mesh".

    Returns
    -------
    model_path : str
        Absolute path to the downloaded .tflite / .task file.
    """
    url = _MODEL_URLS[mode]
    filename = url.rsplit("/", 1)[-1]
    local_path = _MODELS_DIR / filename

    if local_path.exists():
        return str(local_path)

    _MODELS_DIR.mkdir(parents=True, exist_ok=True)
    print(f"[INFO] Downloading model for '{mode}' mode ...")
    print(f"       URL  : {url}")
    print(f"       Dest : {local_path}")

    try:
        urllib.request.urlretrieve(url, str(local_path))
    except Exception as exc:
        # Clean up partial download
        if local_path.exists():
            local_path.unlink()
        raise RuntimeError(
            f"Failed to download model from {url}\n  {exc}\n"
            "  You can manually download the file and place it in the "
            f"'{_MODELS_DIR}' directory."
        ) from exc

    print(f"[INFO] Model downloaded ({local_path.stat().st_size / 1e6:.1f} MB).")
    return str(local_path)


# ═══════════════════════════════════════════════════════════════════════════
# Configuration
# ═══════════════════════════════════════════════════════════════════════════

@dataclass
class SegmentConfig:
    """All tuneable parameters for the face-visibility pipeline."""

    video_path: str = ""
    # "detection" -> MediaPipe Face Detection  |  "mesh" -> MediaPipe Face Landmarker
    mode: str = "detection"
    # Minimum confidence for a face to count as "detected"
    min_confidence: float = 0.5
    # Max gap (seconds) of missing face that is still merged into one segment
    gap_tolerance_sec: float = 0.5
    # Segments shorter than this (seconds) are discarded
    min_segment_sec: float = 1.0
    # Process every Nth frame (1 = every frame). Higher = faster but coarser.
    frame_skip: int = 1
    # Per-frame static-image threshold (0-255 scale). Frames whose mean
    # pixel difference from the previous frame is below this value are
    # treated as "static" (still image) and excluded from face-visible
    # segments.  Set to 0.0 to disable static-frame filtering.
    static_threshold: float = 0.5
    # Output CSV path.  None -> auto-generated from video filename.
    output_csv: Optional[str] = None
    # ---- YouTube options ----
    # When True, stream the YouTube video directly (no download to disk).
    stream: bool = False
    # When True, keep the downloaded YouTube video after processing.
    keep_video: bool = False


# ═══════════════════════════════════════════════════════════════════════════
# Detector helpers — MediaPipe Tasks API (v0.10+)
# ═══════════════════════════════════════════════════════════════════════════

BaseOptions = mp.tasks.BaseOptions
VisionRunningMode = mp.tasks.vision.RunningMode


def _create_face_detector(model_path: str, confidence: float):
    """Create a MediaPipe FaceDetector in VIDEO mode."""
    options = mp.tasks.vision.FaceDetectorOptions(
        base_options=BaseOptions(model_asset_path=model_path),
        running_mode=VisionRunningMode.VIDEO,
        min_detection_confidence=confidence,
    )
    return mp.tasks.vision.FaceDetector.create_from_options(options)


def _create_face_landmarker(model_path: str, confidence: float):
    """Create a MediaPipe FaceLandmarker in VIDEO mode."""
    options = mp.tasks.vision.FaceLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=model_path),
        running_mode=VisionRunningMode.VIDEO,
        num_faces=1,                          # track only the most prominent face
        min_face_detection_confidence=confidence,
        min_face_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    return mp.tasks.vision.FaceLandmarker.create_from_options(options)


def _is_static_face(face_crop, prev_face_crop_small, threshold: float):
    """
    Compare the current face crop to the previous one and decide whether
    the face is static (a still photo).

    Both crops are down-scaled to a fixed size for a fast, resolution-
    independent comparison.

    Parameters
    ----------
    face_crop : np.ndarray
        BGR crop of the detected face region (full resolution).
    prev_face_crop_small : np.ndarray | None
        Down-scaled version of the previous face crop, or None on the
        first detection.
    threshold : float
        Mean absolute pixel difference (0-255) below which two face crops
        are considered identical (static).

    Returns
    -------
    is_static : bool
    new_small : np.ndarray
        Down-scaled version of *face_crop* to store for next comparison.
    """
    small = cv2.resize(face_crop, (64, 64)).astype(np.float32)
    if prev_face_crop_small is None:
        return False, small  # first face is never considered static
    diff = np.mean(np.abs(small - prev_face_crop_small))
    return diff < threshold, small


def _detect_face_bbox(detector, mode: str, frame, timestamp_ms: int):
    """
    Run face detection and return the bounding-box of the first face found.

    Returns
    -------
    bbox : tuple (x, y, w, h) in pixel coordinates, or None if no face.
    """
    h_frame, w_frame = frame.shape[:2]
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

    if mode == "detection":
        result = detector.detect_for_video(mp_image, timestamp_ms)
        if not result.detections:
            return None
        bb = result.detections[0].bounding_box
        return (bb.origin_x, bb.origin_y, bb.width, bb.height)

    elif mode == "mesh":
        result = detector.detect_for_video(mp_image, timestamp_ms)
        if not result.face_landmarks:
            return None
        # Derive bounding box from landmarks (normalised 0-1)
        lms = result.face_landmarks[0]
        xs = [lm.x for lm in lms]
        ys = [lm.y for lm in lms]
        x_min = int(min(xs) * w_frame)
        x_max = int(max(xs) * w_frame)
        y_min = int(min(ys) * h_frame)
        y_max = int(max(ys) * h_frame)
        return (x_min, y_min, x_max - x_min, y_max - y_min)

    return None


# ═══════════════════════════════════════════════════════════════════════════
# Core segmentation logic
# ═══════════════════════════════════════════════════════════════════════════

def extract_face_segments(cfg: SegmentConfig) -> List[Tuple[float, float]]:
    """
    Iterate through a video and return time-segments where a face is visible.

    Implements:
      * Gap-tolerance smoothing — short detection drops (< gap_tolerance_sec)
        are bridged so the segment stays continuous.
      * Minimum-duration filtering — segments shorter than min_segment_sec
        are discarded (too brief for microexpression analysis).

    Parameters
    ----------
    cfg : SegmentConfig
        Pipeline configuration (video path, thresholds, mode, ...).

    Returns
    -------
    segments : list of (start_sec, end_sec) tuples, rounded to 2 dp.
    """
    # ------------------------------------------------------------------
    # 1. Resolve video source (local file or YouTube URL)
    # ------------------------------------------------------------------
    _yt_downloaded_path: Optional[str] = None   # track for cleanup

    if is_youtube_url(cfg.video_path):
        if cfg.stream:
            # Stream mode: get a direct URL, feed it to OpenCV
            video_source = get_youtube_stream_url(cfg.video_path)
        else:
            # Download mode: save to disk first
            video_source = download_youtube_video(cfg.video_path)
            _yt_downloaded_path = video_source
    else:
        if not os.path.isfile(cfg.video_path):
            raise FileNotFoundError(f"Video file not found: '{cfg.video_path}'")
        video_source = cfg.video_path

    cap = cv2.VideoCapture(video_source)
    if not cap.isOpened():
        raise ValueError(
            f"OpenCV could not open the video source: '{video_source}'\n"
            "  Check the file format, codec support, or network connectivity."
        )

    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        cap.release()
        raise ValueError(
            f"Invalid FPS ({fps}) reported for '{cfg.video_path}'. "
            "The file may be corrupt."
        )

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    gap_tolerance_frames = int(cfg.gap_tolerance_sec * fps)

    print(f"[INFO] Source : {cfg.video_path}")
    if _yt_downloaded_path:
        print(f"[INFO] Local  : {_yt_downloaded_path}")
    print(f"[INFO] FPS    : {fps:.2f}  |  Total frames: {total_frames}")
    print(f"[INFO] Mode  : {cfg.mode}  |  Confidence >= {cfg.min_confidence}")
    print(f"[INFO] Gap tolerance : {cfg.gap_tolerance_sec}s "
          f"({gap_tolerance_frames} frames)")
    print(f"[INFO] Min segment   : {cfg.min_segment_sec}s")
    if cfg.static_threshold > 0:
        print(f"[INFO] Static face   : threshold {cfg.static_threshold} (per-pixel 0-255)")
    else:
        print(f"[INFO] Static face   : disabled")
    if cfg.frame_skip > 1:
        print(f"[INFO] Frame skip    : every {cfg.frame_skip} frame(s)")
    print()

    # ------------------------------------------------------------------
    # 2. Initialise detector (auto-downloads model if needed)
    # ------------------------------------------------------------------
    model_path = _ensure_model(cfg.mode)
    if cfg.mode == "detection":
        detector = _create_face_detector(model_path, cfg.min_confidence)
    else:
        detector = _create_face_landmarker(model_path, cfg.min_confidence)

    # ------------------------------------------------------------------
    # 3. Frame-by-frame detection
    # ------------------------------------------------------------------
    raw_segments: List[Tuple[int, int]] = []   # (start_frame, end_frame)

    segment_start: Optional[int] = None        # frame where current segment began
    last_seen: Optional[int] = None            # last frame where face was detected
    frame_idx = -1
    processed = 0
    static_skipped = 0
    last_timestamp_ms = -1                     # enforce monotonic timestamps
    prev_face_small = None                     # down-scaled prev face crop for static check

    t0 = time.perf_counter()

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame_idx += 1

        # Optional frame skipping for long videos
        if cfg.frame_skip > 1 and (frame_idx % cfg.frame_skip != 0):
            continue

        # Timestamp in ms — must be strictly monotonically increasing
        timestamp_ms = int((frame_idx / fps) * 1000)
        if timestamp_ms <= last_timestamp_ms:
            timestamp_ms = last_timestamp_ms + 1
        last_timestamp_ms = timestamp_ms

        # --- Detect face and get bounding box ---
        try:
            bbox = _detect_face_bbox(detector, cfg.mode, frame, timestamp_ms)
        except Exception:
            bbox = None

        face_found = bbox is not None

        # --- Per-face static check (only when a face is detected) ---
        if face_found and cfg.static_threshold > 0:
            x, y, w, h = bbox
            fh, fw = frame.shape[:2]
            # Clamp to frame bounds
            x0 = max(0, x)
            y0 = max(0, y)
            x1 = min(fw, x + w)
            y1 = min(fh, y + h)
            if x1 > x0 and y1 > y0:
                face_crop = frame[y0:y1, x0:x1]
                is_static, new_small = _is_static_face(
                    face_crop, prev_face_small, cfg.static_threshold
                )
                prev_face_small = new_small
                if is_static:
                    # Face region hasn't changed → still photo, treat as no face
                    face_found = False
                    static_skipped += 1

        processed += 1

        if face_found:
            if segment_start is None:
                # Start a new segment
                segment_start = frame_idx
            last_seen = frame_idx
        else:
            # Face not found — check if we should close the current segment
            if segment_start is not None:
                gap = frame_idx - last_seen      # type: ignore[operator]
                if gap > gap_tolerance_frames:
                    # Gap exceeded tolerance -> close segment at last_seen
                    raw_segments.append((segment_start, last_seen))  # type: ignore[arg-type]
                    segment_start = None
                    last_seen = None

    # Close any segment still open at the end of the video
    if segment_start is not None and last_seen is not None:
        raw_segments.append((segment_start, last_seen))

    cap.release()
    detector.close()
    elapsed = time.perf_counter() - t0

    print(f"[INFO] Processed {processed} frames in {elapsed:.1f}s "
          f"({processed / max(elapsed, 1e-9):.0f} fps)")
    if static_skipped:
        print(f"[INFO] Static frames skipped: {static_skipped} "
              f"({static_skipped / max(processed, 1) * 100:.1f}% of processed)")

    # ------------------------------------------------------------------
    # 3b. Clean up downloaded YouTube video (unless --keep-video)
    # ------------------------------------------------------------------
    if _yt_downloaded_path and not cfg.keep_video:
        try:
            os.remove(_yt_downloaded_path)
            print(f"[INFO] Removed temp download: {_yt_downloaded_path}")
        except OSError:
            pass
    elif _yt_downloaded_path and cfg.keep_video:
        print(f"[INFO] Keeping downloaded video: {_yt_downloaded_path}")

    # ------------------------------------------------------------------
    # 4. Convert to seconds & filter short segments
    # ------------------------------------------------------------------
    segments: List[Tuple[float, float]] = []
    for start_f, end_f in raw_segments:
        start_sec = round(start_f / fps, 2)
        end_sec = round(end_f / fps, 2)
        duration = end_sec - start_sec
        if duration >= cfg.min_segment_sec:
            segments.append((start_sec, end_sec))

    return segments


# ═══════════════════════════════════════════════════════════════════════════
# Time formatting helper
# ═══════════════════════════════════════════════════════════════════════════

def _fmt_mm_ss(seconds: float) -> str:
    """Convert seconds to MM:SS.ss string (e.g. 125.3 -> '02:05.30')."""
    mins, secs = divmod(seconds, 60)
    return f"{int(mins):02d}:{secs:05.2f}"


# ═══════════════════════════════════════════════════════════════════════════
# CSV output
# ═══════════════════════════════════════════════════════════════════════════

def write_segments_csv(
    segments: List[Tuple[float, float]],
    output_path: str,
    cfg: SegmentConfig,
    video_duration_sec: Optional[float] = None,
) -> None:
    """Write detected segments to a CSV with metadata header."""
    total_visible = sum(end - start for start, end in segments)

    with open(output_path, "w", newline="", encoding="utf-8") as fh:
        # Metadata lines (prefixed with #)
        fh.write(f"# Face-Visibility Segments - generated by timeTrack.py\n")
        fh.write(f"# Video        : {cfg.video_path}\n")
        fh.write(f"# Mode         : {cfg.mode}\n")
        fh.write(f"# Confidence   : {cfg.min_confidence}\n")
        fh.write(f"# Gap tolerance: {cfg.gap_tolerance_sec}s\n")
        fh.write(f"# Min segment  : {cfg.min_segment_sec}s\n")
        fh.write(f"# Segments     : {len(segments)}\n")
        fh.write(f"# Total visible: {total_visible:.2f}s\n")
        if video_duration_sec and video_duration_sec > 0:
            pct = (total_visible / video_duration_sec) * 100
            fh.write(f"# Visibility % : {pct:.1f}%\n")
        fh.write("#\n")

        writer = csv.writer(fh)
        writer.writerow(["segment_id", "start_sec", "end_sec", "duration_sec",
                         "start_mmss", "end_mmss", "duration_mmss"])
        for i, (s, e) in enumerate(segments, start=1):
            writer.writerow([i, f"{s:.2f}", f"{e:.2f}", f"{e - s:.2f}",
                             _fmt_mm_ss(s), _fmt_mm_ss(e), _fmt_mm_ss(e - s)])

    print(f"[INFO] Segments saved to: {output_path}")


# ═══════════════════════════════════════════════════════════════════════════
# Public API — importable from notebooks / batch scripts
# ═══════════════════════════════════════════════════════════════════════════

def process_video(
    video_path: str,
    *,
    mode: str = "detection",
    confidence: float = 0.5,
    gap_tolerance: float = 0.5,
    min_segment: float = 1.0,
    frame_skip: int = 1,
    output_csv: Optional[str] = None,
    write_csv: bool = True,
    static_threshold: float = 0.5,
    stream: bool = False,
    keep_video: bool = False,
) -> List[Tuple[float, float]]:
    """
    Convenience wrapper: analyse a video and return face-visible segments.

    Accepts a local file path **or** a YouTube URL.  When a YouTube URL is
    given, the video is either downloaded first (default) or streamed
    directly (``stream=True``).

    Parameters
    ----------
    video_path : str
        Path to a local video file **or** a YouTube URL.
    mode : str
        "detection" (default, fast) or "mesh" (landmark-rich).
    confidence : float
        Minimum face-detection confidence (0-1).
    gap_tolerance : float
        Max seconds of missing detections to still merge.
    min_segment : float
        Discard segments shorter than this (seconds).
    frame_skip : int
        Process every Nth frame (1 = all frames).
    output_csv : str | None
        Path for the output CSV.  None -> auto-generated.
    write_csv : bool
        Whether to write the CSV (default True).
    static_threshold : float
        Per-frame mean pixel difference (0-255) below which consecutive
        frames are considered static and excluded.  0.0 disables the check.
    stream : bool
        If True *and* video_path is a YouTube URL, stream directly
        without downloading.  Ignored for local files.
    keep_video : bool
        If True, keep the downloaded YouTube file after processing
        (only relevant when stream=False and a YouTube URL is given).

    Returns
    -------
    segments : list of (start_sec, end_sec) tuples.
    """
    cfg = SegmentConfig(
        video_path=video_path,
        mode=mode,
        min_confidence=confidence,
        gap_tolerance_sec=gap_tolerance,
        min_segment_sec=min_segment,
        frame_skip=frame_skip,
        output_csv=output_csv,
        static_threshold=static_threshold,
        stream=stream,
        keep_video=keep_video,
    )

    segments = extract_face_segments(cfg)

    if write_csv:
        # Resolve output path
        if cfg.output_csv:
            out_path = cfg.output_csv
        else:
            if is_youtube_url(cfg.video_path):
                vid_id = re.search(r"[A-Za-z0-9_-]{11}", cfg.video_path)
                stem = f"youtube_{vid_id.group()}" if vid_id else "youtube_video"
                out_path = str(Path.cwd() / f"{stem}_segments.csv")
            else:
                stem = Path(cfg.video_path).stem
                out_path = str(Path(cfg.video_path).parent / f"{stem}_segments.csv")

        # Get video duration for the CSV header
        duration = None
        if not is_youtube_url(cfg.video_path) and os.path.isfile(cfg.video_path):
            cap = cv2.VideoCapture(cfg.video_path)
            fps = cap.get(cv2.CAP_PROP_FPS)
            total_frames = cap.get(cv2.CAP_PROP_FRAME_COUNT)
            cap.release()
            duration = total_frames / fps if fps > 0 else None

        write_segments_csv(segments, out_path, cfg, duration)

    return segments


# ═══════════════════════════════════════════════════════════════════════════
# CLI
# ═══════════════════════════════════════════════════════════════════════════

def _print_summary(
    segments: List[Tuple[float, float]],
    video_duration: Optional[float],
) -> None:
    """Pretty-print a summary table to the console."""
    if not segments:
        print("\n[WARN] No qualifying face-visible segments found.")
        return

    total_visible = sum(e - s for s, e in segments)
    pct = (total_visible / video_duration * 100) if video_duration else None

    print(f"\n{'='*64}")
    print(f" {'Seg':>3}   {'Start':>10}   {'End':>10}   {'Duration':>10}")
    print(f"{'-'*64}")
    for i, (s, e) in enumerate(segments, 1):
        print(f" {i:>3}   {_fmt_mm_ss(s):>10}   {_fmt_mm_ss(e):>10}   {_fmt_mm_ss(e - s):>10}")
    print(f"{'='*64}")
    print(f" Segments          : {len(segments)}")
    print(f" Total visible time: {_fmt_mm_ss(total_visible)}")
    if pct is not None:
        print(f" Video duration    : {_fmt_mm_ss(video_duration)}")
        print(f" Visibility        : {pct:.1f}%")
    print()


def main() -> None:
    """Entry point for CLI usage."""
    parser = argparse.ArgumentParser(
        description="Detect face-visible segments in a video for MCI / "
                    "microexpression research.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  python timeTrack.py --video interview.mp4\n"
            "  python timeTrack.py --video clip.mp4 --mode mesh --confidence 0.6\n"
            "  python timeTrack.py --video long.mp4 --frame-skip 3 --gap-tolerance 0.8\n"
            "\n"
            "YouTube examples:\n"
            "  python timeTrack.py --video 'https://www.youtube.com/watch?v=XXXXX'\n"
            "  python timeTrack.py --video 'https://youtu.be/XXXXX' --stream\n"
            "  python timeTrack.py --video 'https://youtu.be/XXXXX' --keep-video\n"
        ),
    )
    parser.add_argument(
        "--video", required=True,
        help="Path to a local video file or a YouTube URL.",
    )
    parser.add_argument(
        "--mode", choices=["detection", "mesh"], default="detection",
        help="MediaPipe backend: 'detection' (fast, default) or 'mesh' (landmarks).",
    )
    parser.add_argument(
        "--confidence", type=float, default=0.5,
        help="Minimum detection confidence (0-1). Default: 0.5.",
    )
    parser.add_argument(
        "--gap-tolerance", type=float, default=0.5,
        help="Max seconds of missing face to still merge segments. Default: 0.5.",
    )
    parser.add_argument(
        "--min-segment", type=float, default=1.0,
        help="Discard segments shorter than this (seconds). Default: 1.0.",
    )
    parser.add_argument(
        "--frame-skip", type=int, default=1,
        help="Process every Nth frame (1 = all). Default: 1.",
    )
    parser.add_argument(
        "--output", default=None,
        help="Output CSV path. Default: <video_name>_segments.csv.",
    )
    parser.add_argument(
        "--static-threshold", type=float, default=0.5,
        help="Mean pixel difference (0-255) in the face region below which "
             "consecutive faces are considered a static photo and excluded "
             "from face-visible segments. Set to 0 to disable. Default: 0.5.",
    )
    parser.add_argument(
        "--stream", action="store_true", default=False,
        help="(YouTube only) Stream directly without downloading. "
             "Faster start but less reliable.",
    )
    parser.add_argument(
        "--keep-video", action="store_true", default=False,
        help="(YouTube only) Keep the downloaded video file after processing.",
    )

    args = parser.parse_args()

    # ----- Validate inputs -----
    if args.confidence < 0.0 or args.confidence > 1.0:
        parser.error("--confidence must be between 0.0 and 1.0")
    if args.gap_tolerance < 0.0:
        parser.error("--gap-tolerance must be >= 0")
    if args.min_segment < 0.0:
        parser.error("--min-segment must be >= 0")
    if args.frame_skip < 1:
        parser.error("--frame-skip must be >= 1")

    # ----- Build config -----
    cfg = SegmentConfig(
        video_path=args.video,
        mode=args.mode,
        min_confidence=args.confidence,
        gap_tolerance_sec=args.gap_tolerance,
        min_segment_sec=args.min_segment,
        frame_skip=args.frame_skip,
        output_csv=args.output,
        static_threshold=args.static_threshold,
        stream=args.stream,
        keep_video=args.keep_video,
    )

    # ----- Run pipeline -----
    try:
        segments = extract_face_segments(cfg)
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        sys.exit(f"[ERROR] {exc}")

    # ----- Determine video duration for summary -----
    video_duration = None
    if not is_youtube_url(cfg.video_path) and os.path.isfile(cfg.video_path):
        cap = cv2.VideoCapture(cfg.video_path)
        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = cap.get(cv2.CAP_PROP_FRAME_COUNT)
        cap.release()
        video_duration = total_frames / fps if fps > 0 else None

    # ----- Write CSV -----
    if cfg.output_csv:
        out_path = cfg.output_csv
    elif is_youtube_url(cfg.video_path):
        vid_id = re.search(r"[A-Za-z0-9_-]{11}", cfg.video_path)
        stem = f"youtube_{vid_id.group()}" if vid_id else "youtube_video"
        out_path = str(Path.cwd() / f"{stem}_segments.csv")
    else:
        stem = Path(cfg.video_path).stem
        out_path = str(Path(cfg.video_path).parent / f"{stem}_segments.csv")

    write_segments_csv(segments, out_path, cfg, video_duration)

    # ----- Console summary -----
    _print_summary(segments, video_duration)


if __name__ == "__main__":
    main()
