"""Export soccer detections and persistent tracks using the Apple GPU."""

import argparse
import json
from os.path import relpath
from pathlib import Path
import sys

from .io import write_json
from .render import render_cached
from .runtime import check_runtime
from .tracking import export_tracks


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, help="input video; defaults to cached source with --render-only")
    parser.add_argument("--model", type=Path, default=Path("models/soccer-detect-best.pt"))
    parser.add_argument("--pitch-model", type=Path, default=Path("best.pt"),
                        help="YOLO-pose pitch-landmark checkpoint")
    parser.add_argument("--output", type=Path, required=True,
                        help="new directory for observations and reports (existing paths are refused)")
    parser.add_argument("--device", choices=("mps", "cpu"), default="mps",
                        help="inference device (MPS or CPU; default: mps)")
    parser.add_argument("--check-only", action="store_true", help="check runtime using one frame only")
    parser.add_argument("--max-frames", type=int, help="process only the first N frames")
    parser.add_argument("--no-grass-filter", action="store_true", help="keep green pixels for green kits")
    parser.add_argument("--render-only", type=Path, metavar="RUN_DIRECTORY",
                        help="render cached observations without loading the model or using MPS")
    args = parser.parse_args(argv)
    if args.render_only and (args.check_only or args.max_frames is not None or args.no_grass_filter):
        parser.error("render-only cannot be combined with check-only, max-frames, or no-grass-filter")
    if args.max_frames is not None and args.max_frames <= 0:
        parser.error("max-frames must be positive")
    if not args.render_only and args.video is None:
        parser.error("--video is required unless --render-only is used")
    if not args.render_only:
        for label, path in (("video", args.video), ("model", args.model),
                            ("pitch model", args.pitch_model)):
            if not path.is_file() or path.stat().st_size == 0:
                parser.error(f"{label} file missing or empty: {path}")
        if args.model.suffix.lower() != ".pt":
            parser.error("model must be a local .pt detection checkpoint")
        if args.pitch_model.suffix.lower() != ".pt":
            parser.error("pitch model must be a local .pt pose checkpoint")
    if args.output.exists() or args.output.is_symlink():
        parser.error(f"output already exists: {args.output}; choose a new directory")
    try:
        if args.render_only:
            destination = render_cached(args.render_only, args.output, args.video)
        else:
            report = check_runtime(args.video, args.model, args.device,
                                   pitch_checkpoint=args.pitch_model)
            if not args.check_only and report["input"]["variable_frame_timing"]:
                raise ValueError("tracking requires constant frame timing; normalize using the command above")
            for key, path in (("input", args.video), ("model", args.model)):
                report[key].update(path=relpath(path, args.output), path_base="run_directory")
            if report.get("pitch_model") is not None:
                report["pitch_model"]["path"] = relpath(args.pitch_model, args.output)
                report["pitch_model"]["path_base"] = "run_directory"
            args.output.mkdir(parents=True, exist_ok=False)
            write_json(args.output / "runtime.json", report)
            if not args.check_only:
                summary = export_tracks(args.video, args.model, args.output, report, args.max_frames,
                                        not args.no_grass_filter, pitch_checkpoint=args.pitch_model,
                                        device=args.device)
                destination = render_cached(args.output, args.output, args.video)
    except (OSError, ValueError, RuntimeError, ImportError, KeyError, TypeError) as exc:
        print(f"soccer_demo: {exc}", file=sys.stderr)
        return 1
    if args.render_only:
        print(f"Rendered cached observations: {destination}")
    elif args.check_only:
        print(json.dumps(report, indent=2))
        print(f"Runtime check passed (one frame): {args.output / 'runtime.json'}")
    else:
        print(json.dumps(summary["processing"], indent=2))
        print(f"Tracking complete: {args.output / 'observations.jsonl'}")
        print(f"Annotated video: {destination}")
    return 0
