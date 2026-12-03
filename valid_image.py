#!/usr/bin/env python3
"""Run pitch-pose dataset generation and print its landmark coverage report."""

import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent
GENERATOR = ROOT / "scripts" / "make_pitch_keypoints.py"


if __name__ == "__main__":
    result = subprocess.run(
        [sys.executable, str(GENERATOR), *sys.argv[1:]],
        cwd=ROOT,
        check=False,
    )
    raise SystemExit(result.returncode)
