"""
Batch OpenFace FeatureExtraction for all downloaded videos.
"""

from __future__ import annotations

import argparse
import subprocess
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--openface-bin",
        default=str(Path.home() / "tools" / "OpenFace" / "build" / "bin" / "FeatureExtraction"),
        help="Path to the OpenFace FeatureExtraction binary.",
    )
    parser.add_argument("--video-dir", default="downloaded_videos", help="Root folder of downloaded videos.")
    parser.add_argument("--output-dir", default="openface_csv", help="Where to write per-video OpenFace CSVs.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    openface_bin = Path(args.openface_bin)
    video_root = Path(args.video_dir)
    out_dir = Path(args.output_dir)

    out_dir.mkdir(parents=True, exist_ok=True)

    # Remove old CSVs
    for path in out_dir.glob("*.csv"):
        path.unlink(missing_ok=True)
    for path in out_dir.glob("*_of_details.txt"):
        path.unlink(missing_ok=True)

    videos = sorted(video_root.rglob("*.mp4"))
    for video in videos:
        subprocess.run(
            [str(openface_bin), "-f", str(video), "-out_dir", str(out_dir), "-2Dfp", "-q"],
            check=True,
        )
        print(f"DONE: {video.name}")

    csv_count = len(list(out_dir.glob("*.csv")))
    print(f"CSV COUNT: {csv_count}")


if __name__ == "__main__":
    main()
