#!/usr/bin/env python3
"""Stitch pitch-pose validation images into one FFmpeg video per sequence."""

import argparse
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}
SEQUENCE_PATTERN = re.compile(r"^(SNGS-\d+)_\d+$")


def _ffconcat_path(path):
    value = str(path.resolve()).replace("\\", "\\\\").replace("'", "'\\''")
    return f"'{value}'"


def _sequence_images(image_dir):
    sequences = {}
    for path in sorted(image_dir.iterdir()):
        if not path.is_file() or path.suffix.lower() not in IMAGE_SUFFIXES:
            continue
        match = SEQUENCE_PATTERN.fullmatch(path.stem)
        if match is None:
            raise ValueError(f"validation image name does not match SNGS-sequence_frame format: {path.name}")
        sequences.setdefault(match.group(1), []).append(path)
    return sequences


def _write_video(sequence, images, output_dir, fps):
    destination = output_dir / f"{sequence}.mp4"
    partial = output_dir / f"{sequence}.partial.mp4"
    duration = 1 / fps

    with tempfile.NamedTemporaryFile(mode="w", suffix=".ffconcat", dir=output_dir,
                                     encoding="utf-8", delete=False) as manifest:
        manifest_path = Path(manifest.name)
        for image in images:
            manifest.write(f"file {_ffconcat_path(image)}\n")
            manifest.write(f"duration {duration:.9f}\n")
        # Repeat the final still so FFmpeg applies its requested duration.
        manifest.write(f"file {_ffconcat_path(images[-1])}\n")

    try:
        command = [
            "ffmpeg", "-v", "error", "-n", "-f", "concat", "-safe", "0",
            "-i", str(manifest_path), "-vf",
            f"fps={fps},scale=trunc(iw/2)*2:trunc(ih/2)*2,format=yuv420p",
            "-an", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
            str(partial),
        ]
        subprocess.run(command, check=True)
        partial.replace(destination)
    finally:
        manifest_path.unlink(missing_ok=True)
        partial.unlink(missing_ok=True)
    return destination


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, default=Path("data/pitchpose/images/val"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/pitchpose-val-videos"))
    parser.add_argument("--max-sequences", type=int, default=2,
                        help="maximum sorted SNGS sequences to convert (default: 2)")
    parser.add_argument("--fps", type=float, default=5.0,
                        help="playback rate for sampled validation images (default: 5)")
    args = parser.parse_args(argv)

    if not args.images.is_dir():
        parser.error(f"validation image directory missing: {args.images}")
    if args.fps <= 0:
        parser.error("fps must be positive")
    if args.max_sequences < 1:
        parser.error("max-sequences must be positive")
    if args.output_dir.exists():
        parser.error(f"output directory already exists: {args.output_dir}; choose a new path")
    if subprocess.run(["ffmpeg", "-version"], capture_output=True).returncode:
        parser.error("ffmpeg is required and must be available on PATH")

    try:
        sequences = _sequence_images(args.images)
        if not sequences:
            raise ValueError(f"no supported validation images found in {args.images}")
        selected_sequences = sorted(sequences.items())[:args.max_sequences]
        args.output_dir.mkdir(parents=True)
        results = []
        for sequence, images in selected_sequences:
            video = _write_video(sequence, images, args.output_dir, args.fps)
            results.append({"sequence": sequence, "images": len(images), "video": str(video)})
        index_path = args.output_dir / "index.json"
        index_path.write_text(json.dumps({
            "fps": args.fps,
            "available_sequences": len(sequences),
            "videos": results,
        }, indent=2) + "\n")
        for result in results:
            print(f"{result['video']}: {result['images']} images")
        print(f"index: {index_path}")
        return 0
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        print(f"make_pitchpose_val_videos: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())