"""
batch_process.py — Batch face-visibility segmentation from YTDemtalk_filtred.csv
=================================================================================
Reads YouTube URLs from the CSV, runs timeTrack.process_video on each, and saves
the results to an Excel file (.xlsx) with two sheets:
  • dementia      — one row per dementia video
  • normotypical  — one row per normotypical video

Each row: video_id | seg1 (start–end) | seg2 (start–end) | …

Usage:
    python batch_process.py
    python batch_process.py --csv YTDemtalk_filtred.csv --output results.xlsx
    python batch_process.py --mode mesh --confidence 0.6
    python batch_process.py --stream          # stream instead of download
    python batch_process.py --keep-video      # keep downloaded files
    python batch_process.py --frame-skip 3    # faster but coarser
"""

from __future__ import annotations

import argparse
import csv
import os
import re
import sys
import traceback
from pathlib import Path
from typing import Dict, List, Tuple

# ---------------------------------------------------------------------------
# Dependency checks
# ---------------------------------------------------------------------------
try:
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill, Border, Side
except ImportError:
    sys.exit(
        "[ERROR] openpyxl is required but not installed.\n"
        "  Install it with:  pip install openpyxl"
    )

# Import the processing function from timeTrack (same directory)
try:
    from timeTrack import process_video, is_youtube_url
except ImportError:
    sys.exit(
        "[ERROR] Could not import from timeTrack.py.\n"
        "  Make sure timeTrack.py is in the same directory."
    )


# ═══════════════════════════════════════════════════════════════════════════
# Helpers
# ═══════════════════════════════════════════════════════════════════════════

def _extract_video_id(url: str) -> str:
    """Extract the 11-char YouTube video ID from a URL."""
    # Standard watch, short-url, and shorts patterns
    m = re.search(r"(?:v=|youtu\.be/|shorts/)([A-Za-z0-9_-]{11})", url)
    return m.group(1) if m else url


def _fmt_mm_ss(seconds: float) -> str:
    """Convert seconds to MM:SS.ss (e.g. 125.3 → '02:05.30')."""
    mins, secs = divmod(seconds, 60)
    return f"{int(mins):02d}:{secs:05.2f}"


def _seg_label(start: float, end: float) -> str:
    """Format a segment as 'MM:SS.ss–MM:SS.ss'."""
    return f"{_fmt_mm_ss(start)}–{_fmt_mm_ss(end)}"


# ═══════════════════════════════════════════════════════════════════════════
# Read CSV
# ═══════════════════════════════════════════════════════════════════════════

def read_csv(csv_path: str) -> Dict[str, List[str]]:
    """
    Read the CSV and return {label: [url, url, …]} grouped by label.
    Labels are normalised to lowercase.
    """
    groups: Dict[str, List[str]] = {}
    with open(csv_path, newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            label = row["label"].strip().lower()
            url = row["url"].strip()
            groups.setdefault(label, []).append(url)
    return groups


# ═══════════════════════════════════════════════════════════════════════════
# Process all videos
# ═══════════════════════════════════════════════════════════════════════════

def process_all(
    groups: Dict[str, List[str]],
    *,
    mode: str = "detection",
    confidence: float = 0.5,
    gap_tolerance: float = 0.5,
    min_segment: float = 1.0,
    frame_skip: int = 1,
    static_threshold: float = 0.5,
    stream: bool = False,
    keep_video: bool = False,
) -> Dict[str, List[Tuple[str, List[Tuple[float, float]]]]]:
    """
    Run face-visibility detection on every URL.

    Returns
    -------
    results : {label: [(video_id, [(start, end), …]), …]}
    """
    results: Dict[str, List[Tuple[str, List[Tuple[float, float]]]]] = {}

    for label, urls in groups.items():
        label_results: List[Tuple[str, List[Tuple[float, float]]]] = []
        total = len(urls)

        for idx, url in enumerate(urls, 1):
            vid_id = _extract_video_id(url)
            print(f"\n{'='*70}")
            print(f"[{label.upper()}] ({idx}/{total})  Video ID: {vid_id}")
            print(f"  URL: {url}")
            print(f"{'='*70}")

            try:
                segments = process_video(
                    url,
                    mode=mode,
                    confidence=confidence,
                    gap_tolerance=gap_tolerance,
                    min_segment=min_segment,
                    frame_skip=frame_skip,
                    write_csv=False,       # we collect results in memory
                    static_threshold=static_threshold,
                    stream=stream,
                    keep_video=keep_video,
                )
                label_results.append((vid_id, segments))
                print(f"  ✓ {len(segments)} segment(s) found")
            except Exception as exc:
                print(f"  ✗ FAILED: {exc}")
                traceback.print_exc()
                label_results.append((vid_id, []))   # empty = failed / no segments

        results[label] = label_results

    return results


# ═══════════════════════════════════════════════════════════════════════════
# Write Excel
# ═══════════════════════════════════════════════════════════════════════════

def write_excel(
    results: Dict[str, List[Tuple[str, List[Tuple[float, float]]]]],
    output_path: str,
) -> None:
    """
    Write one sheet per label.  Columns:  id | seg1 | seg2 | …
    """
    wb = Workbook()
    # Remove the default sheet created by openpyxl
    wb.remove(wb.active)

    # Styling
    header_font = Font(bold=True, color="FFFFFF", size=11)
    header_fill = PatternFill(start_color="4472C4", end_color="4472C4",
                              fill_type="solid")
    header_align = Alignment(horizontal="center", vertical="center",
                             wrap_text=True)
    cell_align = Alignment(horizontal="center", vertical="center")
    thin_border = Border(
        left=Side(style="thin"),
        right=Side(style="thin"),
        top=Side(style="thin"),
        bottom=Side(style="thin"),
    )

    for label in sorted(results.keys()):
        rows = results[label]

        # Determine the max number of segments across all videos in this label
        max_segs = max((len(segs) for _, segs in rows), default=0)

        ws = wb.create_sheet(title=label.capitalize())

        # ---- Header row ----
        headers = [f"seg{i} (start–end)" for i in range(1, max_segs + 1)]
        for col_idx, header_text in enumerate(headers, 1):
            cell = ws.cell(row=1, column=col_idx, value=header_text)
            cell.font = header_font
            cell.fill = header_fill
            cell.alignment = header_align
            cell.border = thin_border

        # ---- Data rows ----
        for row_idx, (vid_id, segments) in enumerate(rows, 2):
            for seg_idx, (start, end) in enumerate(segments, 1):
                seg_cell = ws.cell(row=row_idx, column=seg_idx,
                                   value=_seg_label(start, end))
                seg_cell.alignment = cell_align
                seg_cell.border = thin_border

            # Fill remaining columns with empty bordered cells
            for col_idx in range(len(segments) + 1, max_segs + 1):
                empty_cell = ws.cell(row=row_idx, column=col_idx, value="")
                empty_cell.border = thin_border

        # ---- Auto-fit column widths (approximate) ----
        for col_idx in range(1, max_segs + 1):
            ws.column_dimensions[
                ws.cell(row=1, column=col_idx).column_letter
            ].width = 22

        # Freeze the header row
        ws.freeze_panes = "A2"

    wb.save(output_path)
    print(f"\n[INFO] Results saved to: {output_path}")


# ═══════════════════════════════════════════════════════════════════════════
# CLI
# ═══════════════════════════════════════════════════════════════════════════

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Batch process YouTube videos from YTDemtalk_filtred.csv "
                    "and save face-visible segments to Excel.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--csv", default=str(Path(__file__).parent / "YTDemtalk_filtred.csv"),
        help="Path to the input CSV file (default: YTDemtalk_filtred.csv).",
    )
    parser.add_argument(
        "--output", default=str(Path(__file__).parent / "face_segments.xlsx"),
        help="Output Excel file path (default: face_segments.xlsx).",
    )
    parser.add_argument(
        "--mode", choices=["detection", "mesh"], default="detection",
        help="MediaPipe backend. Default: detection.",
    )
    parser.add_argument(
        "--confidence", type=float, default=0.5,
        help="Min detection confidence (0–1). Default: 0.5.",
    )
    parser.add_argument(
        "--gap-tolerance", type=float, default=0.5,
        help="Max gap (sec) to merge segments. Default: 0.5.",
    )
    parser.add_argument(
        "--min-segment", type=float, default=1.0,
        help="Min segment duration (sec). Default: 1.0.",
    )
    parser.add_argument(
        "--frame-skip", type=int, default=1,
        help="Process every Nth frame. Default: 1.",
    )
    parser.add_argument(
        "--static-threshold", type=float, default=0.5,
        help="Mean pixel difference (0-255) in the face region below which "
             "consecutive faces are considered a static photo and excluded. "
             "Set to 0 to disable. Default: 0.5.",
    )
    parser.add_argument(
        "--stream", action="store_true", default=False,
        help="Stream YouTube videos directly (no download).",
    )
    parser.add_argument(
        "--keep-video", action="store_true", default=False,
        help="Keep downloaded YouTube video files after processing.",
    )

    args = parser.parse_args()

    # ---- Read CSV ----
    if not os.path.isfile(args.csv):
        sys.exit(f"[ERROR] CSV file not found: {args.csv}")

    groups = read_csv(args.csv)
    total_videos = sum(len(urls) for urls in groups.values())
    print(f"[INFO] Loaded {total_videos} videos from {args.csv}")
    for label, urls in sorted(groups.items()):
        print(f"       {label}: {len(urls)} videos")

    # ---- Process ----
    results = process_all(
        groups,
        mode=args.mode,
        confidence=args.confidence,
        gap_tolerance=args.gap_tolerance,
        min_segment=args.min_segment,
        frame_skip=args.frame_skip,
        static_threshold=args.static_threshold,
        stream=args.stream,
        keep_video=args.keep_video,
    )

    # ---- Write Excel ----
    write_excel(results, args.output)

    # ---- Summary ----
    print(f"\n{'='*70}")
    print("SUMMARY")
    print(f"{'='*70}")
    for label in sorted(results.keys()):
        rows = results[label]
        success = sum(1 for _, segs in rows if segs)
        total = len(rows)
        total_segs = sum(len(segs) for _, segs in rows)
        print(f"  {label.capitalize():15s}: {success}/{total} videos with segments "
              f"({total_segs} segments total)")
    print(f"\nOutput: {args.output}")


if __name__ == "__main__":
    main()
