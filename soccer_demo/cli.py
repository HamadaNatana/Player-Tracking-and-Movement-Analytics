"""Export soccer detections and persistent tracks using the Apple GPU."""

import argparse
import json
from pathlib import Path
import sys

from .runtime import check_runtime
from .tracking import export_tracks


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--model", type=Path, default=Path("models/soccer-detect-best.pt"))
    parser.add_argument("--output", type=Path, required=True,
                        help="new directory for observations and reports (existing paths are refused)")
    parser.add_argument("--device", choices=("mps",), default="mps")
    parser.add_argument("--check-only", action="store_true", help="check runtime using one frame only")
    parser.add_argument("--max-frames", type=int, help="process only the first N frames")
    args = parser.parse_args(argv)
    if args.max_frames is not None and args.max_frames <= 0:
        parser.error("max-frames must be positive")
    for label, path in (("video", args.video), ("model", args.model)):
        if not path.is_file() or path.stat().st_size == 0:
            parser.error(f"{label} file missing or empty: {path}")
    if args.model.suffix.lower() != ".pt":
        parser.error("model must be a local .pt detection checkpoint")
    if args.output.exists() or args.output.is_symlink():
        parser.error(f"output already exists: {args.output}; choose a new directory")
    try:
        report = check_runtime(args.video, args.model, args.device)
        if not args.check_only and report["input"]["variable_frame_timing"]:
            raise ValueError("tracking requires constant frame timing; normalize using the command above")
        args.output.mkdir(parents=True, exist_ok=False)
        (args.output / "runtime.json").write_text(json.dumps(report, indent=2) + "\n")
        if not args.check_only:
            summary = export_tracks(args.video, args.model, args.output, report, args.max_frames)
    except (OSError, ValueError, RuntimeError, ImportError) as exc:
        print(f"soccer_demo: {exc}", file=sys.stderr)
        return 1
    if args.check_only:
        print(json.dumps(report, indent=2))
        print(f"Runtime check passed (one frame): {args.output / 'runtime.json'}")
    else:
        print(json.dumps(summary["processing"], indent=2))
        print(f"Tracking complete: {args.output / 'observations.jsonl'}")
    return 0
