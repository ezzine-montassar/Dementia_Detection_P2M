"""
Download videos from YTDemtalk_filtred.csv into separate folders by class.
Maintains CSV row order via zero-padded index prefixes.

Usage:
    python download_videos.py
    python download_videos.py --csv YTDemtalk_filtred.csv --output downloaded_videos
    python download_videos.py --resume          # skip already-downloaded files
"""

import argparse
import csv
import os
import subprocess
import sys
import time


def check_yt_dlp():
    """Ensure yt-dlp is installed."""
    try:
        subprocess.run(["yt-dlp", "--version"], capture_output=True, check=True)
    except FileNotFoundError:
        print("[!] yt-dlp not found. Installing via pip …")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "yt-dlp"])


def download_video(url: str, output_path: str, retries: int = 3) -> bool:
    """Download a single video with yt-dlp. Returns True on success."""
    cmd = [
        "yt-dlp",
        "--no-playlist",
        "-f", "bestvideo[ext=mp4]+bestaudio[ext=m4a]/best[ext=mp4]/best",
        "--merge-output-format", "mp4",
        "-o", output_path,
        "--no-overwrites",
        "--socket-timeout", "30",
        url,
    ]
    for attempt in range(1, retries + 1):
        try:
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
            if result.returncode == 0:
                return True
            print(f"      attempt {attempt}/{retries} failed: {result.stderr.strip()[:200]}")
        except subprocess.TimeoutExpired:
            print(f"      attempt {attempt}/{retries} timed out")
        if attempt < retries:
            time.sleep(3)
    return False


def main():
    parser = argparse.ArgumentParser(description="Download YTDemtalk videos by class.")
    parser.add_argument("--csv", default="YTDemtalk_filtred.csv", help="Path to the CSV file")
    parser.add_argument("--output", default="downloaded_videos", help="Root output directory")
    parser.add_argument("--resume", action="store_true", help="Skip videos whose file already exists")
    args = parser.parse_args()

    check_yt_dlp()

    # ── Read CSV ──────────────────────────────────────────────────────────
    rows = []
    with open(args.csv, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(row)

    total = len(rows)
    print(f"[*] Found {total} entries in {args.csv}")

    # ── Separate by class ─────────────────────────────────────────────────
    # Two sub-folders: dementia / normotypical
    classes = {}
    for idx, row in enumerate(rows):
        label = row["label"].strip().lower()  # "dementia" or "normotypical"
        classes.setdefault(label, []).append((idx, row))

    for label in classes:
        print(f"    {label}: {len(classes[label])} videos")

    # ── Download ──────────────────────────────────────────────────────────
    success_count = 0
    fail_count = 0
    failed_urls = []

    for label, entries in classes.items():
        folder = os.path.join(args.output, label)
        os.makedirs(folder, exist_ok=True)

        for order_in_class, (global_idx, row) in enumerate(entries, start=1):
            url = row["url"].strip()
            # File name: <order_within_class>_<global_csv_row>.mp4
            # e.g. dementia/001_row001.mp4
            pad = len(str(len(entries)))
            filename = f"{str(order_in_class).zfill(pad)}_row{str(global_idx + 1).zfill(3)}.mp4"
            filepath = os.path.join(folder, filename)

            print(f"\n[{global_idx + 1}/{total}] {label} | {filename}")
            print(f"  URL: {url}")

            if args.resume and os.path.exists(filepath):
                print("  ✓ Already exists — skipping")
                success_count += 1
                continue

            ok = download_video(url, filepath)
            if ok:
                print("  ✓ Downloaded")
                success_count += 1
            else:
                print("  ✗ FAILED")
                fail_count += 1
                failed_urls.append((global_idx + 1, label, url))

    # ── Summary ───────────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print(f"Done!  {success_count} succeeded, {fail_count} failed out of {total}")
    if failed_urls:
        print("\nFailed downloads:")
        for row_num, label, url in failed_urls:
            print(f"  Row {row_num} [{label}]: {url}")

        # Save failures to a file for easy re-processing
        fail_log = os.path.join(args.output, "failed_downloads.txt")
        with open(fail_log, "w", encoding="utf-8") as f:
            for row_num, label, url in failed_urls:
                f.write(f"{row_num},{label},{url}\n")
        print(f"\nFailed URLs saved to {fail_log}")


if __name__ == "__main__":
    main()
