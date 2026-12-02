"""Check video metadata and run one checkpoint inference on the Apple GPU."""

import argparse
import json
from pathlib import Path
import sys

from .runtime import check_runtime


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, epilog=(
        "Increment 1 checks one frame only; tracking and rendering follow later."))
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--model", type=Path, default=Path("models/soccer-detect-best.pt"))
    parser.add_argument("--output", type=Path, required=True,
                        help="new directory for runtime.json (existing paths are refused)")
    parser.add_argument("--device", choices=("mps",), default="mps")
    args = parser.parse_args(argv)
    for label, path in (("video", args.video), ("model", args.model)):
        if not path.is_file() or path.stat().st_size == 0:
            parser.error(f"{label} file missing or empty: {path}")
    if args.model.suffix.lower() != ".pt":
        parser.error("model must be a local .pt detection checkpoint")
    if args.output.exists() or args.output.is_symlink():
        parser.error(f"output already exists: {args.output}; choose a new directory")
    try:
        report = check_runtime(args.video, args.model, args.device)
        args.output.mkdir(parents=True, exist_ok=False)
        (args.output / "runtime.json").write_text(json.dumps(report, indent=2) + "\n")
    except (OSError, ValueError, RuntimeError, ImportError) as exc:
        print(f"soccer_demo: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(report, indent=2))
    print(f"Runtime check passed (one frame): {args.output / 'runtime.json'}")
    return 0
