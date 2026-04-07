#!/usr/bin/env python3
"""Export first frame from each episode video to a folder."""

import argparse
import glob
import os
from pathlib import Path

import cv2


def main() -> None:
    parser = argparse.ArgumentParser(description="Export first frame of each episode video.")
    parser.add_argument(
        "--dataset_path",
        required=True,
        help="LeRobot dataset root (contains videos/ and meta/).",
    )
    parser.add_argument(
        "--output_dir",
        required=True,
        help="Directory to save first-frame images.",
    )
    parser.add_argument(
        "--video_key",
        default="observation.images.head",
        help="Video key folder under videos/chunk-*/ (default: observation.images.head).",
    )
    parser.add_argument(
        "--ext",
        default="jpg",
        choices=["jpg", "png"],
        help="Saved image extension.",
    )
    args = parser.parse_args()

    dataset_path = Path(args.dataset_path)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    pattern = str(dataset_path / "videos" / "chunk-*" / args.video_key / "episode_*.mp4")
    video_files = sorted(glob.glob(pattern))
    if not video_files:
        raise FileNotFoundError(f"No videos found by pattern: {pattern}")

    ok = 0
    fail = 0
    for video_path in video_files:
        video_name = os.path.basename(video_path)
        episode_id = os.path.splitext(video_name)[0].split("_")[-1]
        cap = cv2.VideoCapture(video_path)
        ret, frame = cap.read()
        cap.release()
        if not ret or frame is None:
            fail += 1
            print(f"[WARN] Failed to read first frame: {video_path}")
            continue
        save_path = output_dir / f"episode_{episode_id}_first.{args.ext}"
        cv2.imwrite(str(save_path), frame)
        ok += 1

    print(f"Done. Saved={ok}, Failed={fail}, Output={output_dir}")


if __name__ == "__main__":
    main()
