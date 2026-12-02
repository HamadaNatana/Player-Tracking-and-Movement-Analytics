"""Streaming timestamps and JSON output for the video pipeline."""

import json
import math
import subprocess


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def timestamps(video):
    """Yield presentation times in seconds, in decoded frame order."""
    with subprocess.Popen([
        "ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
        "frame=best_effort_timestamp_time", "-of", "csv=p=0", str(video)
    ], stdout=subprocess.PIPE, text=True) as process:
        previous = None
        try:
            for line in process.stdout:
                value = line.strip().split(",")[0]
                if not value:
                    continue
                timestamp = float(value)
                if not math.isfinite(timestamp) or (previous is not None and timestamp <= previous):
                    raise ValueError("video timestamps must be finite and strictly increasing")
                yield timestamp
                previous = timestamp
            if process.wait():
                raise RuntimeError("ffprobe failed while reading timestamps")
        finally:
            if process.poll() is None:
                process.terminate()
                process.wait()
