"""Render cached pixel boxes and run-local identities without model inference."""

from contextlib import contextmanager
from fractions import Fraction
import json
import math
from pathlib import Path
import shutil
import subprocess
import tempfile

from .io import probe_video, timestamps


# Display colors distinguish assignments; they are not the measured jersey colors.
ROLE_COLORS = {"player": (235, 235, 235), "goalkeeper": (220, 190, 130), "referee": (130, 210, 240)}
TEAM_COLORS = {"Team A": (255, 180, 30), "Team B": (40, 150, 255)}
MIN_SPEED_BOX_HEIGHT_PX = 90  # edited: box height at 1080p below which the speed label is hidden


def draw_detections(frame, detections, assignments=None):
    import cv2

    height, width = frame.shape[:2]
    scale = max(0.4, height / 1100)
    thickness = max(1, round(height / 500))
    labels = []
    for detection in detections:
        role = detection["class_name"]
        color = ROLE_COLORS[role]
        box = detection["bbox_xyxy"]
        if len(box) != 4 or not all(isinstance(n, (int, float)) and math.isfinite(n) for n in box):
            raise ValueError("cached box must contain four finite pixel coordinates")
        x1, y1, x2, y2 = box
        if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
            raise ValueError("cached box lies outside the video dimensions")
        identity = detection["track_id"]
        if identity is not None and (type(identity) is not int or identity <= 0):
            raise ValueError("cached track ID must be a positive integer or null")
        label = f"{role} #{identity}" if identity is not None else f"{role} ?"
        if role == "player" and assignments is not None:
            team = assignments.get(str(identity), {}).get("team", "unknown")
            if team not in (*TEAM_COLORS, "unknown"):
                raise ValueError("invalid cached team assignment")
            if team == "unknown":
                continue
            color = TEAM_COLORS.get(team, ROLE_COLORS["player"])
            label = f"{team} #{identity}" if identity is not None else "unknown ?"
        if role in {"player", "goalkeeper"}:
            speed = detection.get(
                "speed_kmh_ema",
                detection.get("speed_kmh_smoothed", detection.get("speed_kmh")),
            )
            distance = detection.get(
                "cumulative_distance_m_smoothed",
                detection.get("cumulative_distance_m"),
            )
            pitch_xy = detection.get("pitch_xy_m_smoothed", detection.get("pitch_xy_m"))
            if speed is not None:
                if not isinstance(speed, (int, float)) or not math.isfinite(speed) or speed < 0:
                    raise ValueError("cached speed must be a non-negative finite value or null")
                if (y2 - y1) >= MIN_SPEED_BOX_HEIGHT_PX * height / 1080:  # edited
                    label += f" {speed:.1f}km/h"  # edited
            if distance is not None:
                if not isinstance(distance, (int, float)) or not math.isfinite(distance) or distance < 0:
                    raise ValueError("cached distance must be a non-negative finite value or null")
                label += f" {distance:.0f}m"
            if pitch_xy is not None:
                if (not isinstance(pitch_xy, (list, tuple)) or len(pitch_xy) != 2
                        or not all(isinstance(value, (int, float)) and math.isfinite(value)
                                   for value in pitch_xy)):
                    raise ValueError("cached pitch coordinates must contain two finite meter values or null")
                label += f" ({pitch_xy[0]:.1f}, {pitch_xy[1]:.1f}m)"
        left, top = round(x1), round(y1)
        right, bottom = min(width - 1, round(x2)), min(height - 1, round(y2))
        cv2.rectangle(frame, (left, top), (right, bottom), color, thickness)
        labels.append((label, left, top, color))
    occupied = []
    for label, left, top, color in labels:
        (text_width, text_height), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
        label_height = text_height + baseline + 6
        label_left = max(0, min(left, width - text_width - 6))
        label_top = max(0, min(top - label_height, height - label_height))
        # Place crowded labels on the nearest free row, retaining the original pixel boxes.
        preferred_top = label_top
        for step in range(height // label_height + 1):
            candidates = (preferred_top - step * label_height, preferred_top + step * label_height)
            found = False
            for candidate in candidates:
                rect = (label_left, candidate, label_left + text_width + 6, candidate + label_height)
                if 0 <= candidate <= height - label_height and all(
                    rect[2] <= r[0] or rect[0] >= r[2] or rect[3] <= r[1] or rect[1] >= r[3]
                    for r in occupied
                ):
                    label_top = candidate
                    found = True
                    break
            if found:
                break
        occupied.append((label_left, label_top, label_left + text_width + 6, label_top + label_height))
        if label_top != preferred_top:
            cv2.line(frame, (left, top), (label_left, label_top + label_height), color, 1)
        cv2.rectangle(frame, (label_left, label_top),
                      (min(width - 1, label_left + text_width + 6), label_top + label_height), color, -1)
        cv2.putText(frame, label, (label_left + 3, label_top + text_height + 3),
                    cv2.FONT_HERSHEY_SIMPLEX, scale, (15, 15, 15), 1, cv2.LINE_AA)
    return frame


def draw_legend(frame):
    import cv2

    left = 12
    for name, color in (*TEAM_COLORS.items(), ("unknown", ROLE_COLORS["player"])):
        cv2.rectangle(frame, (left, frame.shape[0] - 29), (left + 15, frame.shape[0] - 14), color, -1)
        cv2.putText(frame, name, (left + 20, frame.shape[0] - 15), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(frame, name, (left + 20, frame.shape[0] - 15), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, color, 1, cv2.LINE_AA)
        left += 120


@contextmanager
def encode_video(partial, width, height, frame_rate):
    """Own the FFmpeg pipe and cleanup; callers supply raw BGR frames."""
    with tempfile.TemporaryFile(mode="w+t") as errors:
        with subprocess.Popen([
            "ffmpeg", "-v", "error", "-n", "-f", "rawvideo", "-pix_fmt", "bgr24",
            "-s", f"{width}x{height}", "-framerate", frame_rate,
            "-i", "pipe:0", "-an", "-c:v", "libx264", "-preset", "fast", "-crf", "20",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-f", "mp4", str(partial)
        ], stdin=subprocess.PIPE, stderr=errors) as encoder:
            try:
                yield encoder.stdin
                encoder.stdin.close()
                if encoder.wait():
                    errors.seek(0)
                    raise RuntimeError(f"FFmpeg encoding failed: {errors.read().strip()}")
            except BrokenPipeError as exc:
                encoder.wait()
                errors.seek(0)
                raise RuntimeError(f"FFmpeg encoding failed: {errors.read().strip()}") from exc
            finally:
                if encoder.poll() is None:
                    encoder.terminate()


def render_cached(run_directory, output, video=None):
    """Encode one frame at a time; publish annotated.mp4 only after FFmpeg succeeds."""
    import cv2

    for executable in ("ffmpeg", "ffprobe"):
        if not shutil.which(executable):
            raise RuntimeError(f"{executable} is required for rendering")
    summary = json.loads((run_directory / "summary.json").read_text())
    if summary.get("schema_version") != 1:
        raise ValueError("unsupported cached observation schema")
    metadata = summary["input"]
    assignments = None
    if (run_directory / "teams.json").is_file():
        teams = json.loads((run_directory / "teams.json").read_text())
        if teams.get("schema_version") != 1 or teams.get("run_id") != summary.get("run_id"):
            raise ValueError("team assignments do not match the cached run")
        assignments = teams["assignments"]
    if video is None:
        video = Path(metadata["path"])
        if metadata.get("path_base") == "run_directory":
            video = run_directory / video
    source = probe_video(video)
    if source["variable_frame_timing"]:
        raise ValueError("cached rendering requires constant frame timing")
    for key in ("width", "height", "frame_count", "average_frame_rate", "first_timestamp_seconds", "last_timestamp_seconds"):
        if source[key] != metadata[key]:
            raise ValueError(f"source video differs from cached metadata: {key}")
    width, height = source["width"], source["height"]
    if width % 2 or height % 2:
        raise ValueError("H.264 yuv420p requires even video dimensions; normalize the source before tracking")
    target = summary["processing"]["frames"]
    timestamp_tolerance = float(Fraction(source["time_base"]))
    if type(target) is not int or not 0 < target <= source["frame_count"]:
        raise ValueError("invalid cached processing frame count")
    destination = output / "annotated.mp4"
    partial = output / "annotated.mp4.partial"
    if destination.exists() or destination.is_symlink() or partial.exists() or partial.is_symlink():
        raise ValueError(f"render output already exists: {output}")
    # Open the cache before creating an output directory or encoder.
    with (run_directory / "observations.jsonl").open() as observations:
        output.mkdir(parents=True, exist_ok=True)
        capture = cv2.VideoCapture(str(video))
        times = timestamps(video)
        try:
            with encode_video(partial, width, height, source["average_frame_rate"]) as stream:
                for index in range(target):
                    line = observations.readline()
                    if not line:
                        raise ValueError(f"cached observations end before frame {index}")
                    record = json.loads(line)
                    timestamp = next(times, None)
                    cached_time = record["timestamp_seconds"]
                    if (record["frame_index"] != index or timestamp is None
                            or not isinstance(cached_time, (int, float)) or not math.isfinite(cached_time)
                            or abs(cached_time - timestamp) > timestamp_tolerance):
                        raise ValueError(f"cached observations are out of sync at frame {index}")
                    ok, frame = capture.read()
                    if not ok or frame is None or frame.shape[:2] != (height, width):
                        raise RuntimeError(f"source video decode failed at frame {index}")
                    draw_detections(frame, record["detections"], assignments)
                    if assignments is not None:
                        draw_legend(frame)
                    stream.write(frame.tobytes())
                if observations.readline():
                    raise ValueError("cached observations contain extra frames")
        finally:
            capture.release()
            times.close()
    partial.replace(destination)
    return destination