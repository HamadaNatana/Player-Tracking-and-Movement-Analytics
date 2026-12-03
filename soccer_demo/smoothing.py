"""Offline smoothing of exported per-track pitch-space observations."""

from dataclasses import dataclass
import json
import math
from pathlib import Path

import numpy as np
from scipy.ndimage import median_filter
from scipy.signal import savgol_filter


@dataclass(frozen=True)
class SmoothingSettings:
    window: int = 13
    polyorder: int = 2
    max_gap: int = 10
    spike_window: int = 5
    spike_threshold_m: float = 1.0
    speed_ema_alpha: float = 0.25

    def __post_init__(self):
        if self.window <= 0 or self.window % 2 == 0:
            raise ValueError("smoothing window must be a positive odd integer")
        if self.polyorder < 0 or self.polyorder >= self.window:
            raise ValueError("smoothing polynomial order must be less than the window")
        if self.max_gap < 0:
            raise ValueError("maximum interpolation gap must be non-negative")
        if self.spike_window <= 0 or self.spike_window % 2 == 0:
            raise ValueError("spike window must be a positive odd integer")
        if not math.isfinite(self.spike_threshold_m) or self.spike_threshold_m <= 0:
            raise ValueError("spike threshold must be finite and positive")
        if (not math.isfinite(self.speed_ema_alpha)
                or not 0 < self.speed_ema_alpha <= 1):
            raise ValueError("speed EMA alpha must be in (0, 1]")


DEFAULT_SETTINGS = SmoothingSettings()
SMOOTHED_FIELDS = (
    "pitch_xy_m_smoothed",
    "speed_mps_smoothed",
    "speed_kmh_smoothed",
    "speed_mps_ema",
    "speed_kmh_ema",
    "step_distance_m_smoothed",
    "cumulative_distance_m_smoothed",
)


def _validated_position(detection, frame_index):
    position = detection.get("pitch_xy_m")
    if position is None:
        return None
    if (not isinstance(position, (list, tuple)) or len(position) != 2
            or any(not isinstance(value, (int, float)) or not math.isfinite(value)
                   for value in position)):
        raise ValueError(f"invalid pitch_xy_m in frame {frame_index}")
    return float(position[0]), float(position[1])


def _drop_spikes(frames, positions, settings):
    if len(frames) < settings.spike_window:
        return frames, positions
    median = np.column_stack([
        median_filter(positions[:, axis], size=settings.spike_window, mode="nearest")
        for axis in (0, 1)
    ])
    keep = np.linalg.norm(positions - median, axis=1) <= settings.spike_threshold_m
    return frames[keep], positions[keep]


def _smooth_track(track_observations, timestamps, settings):
    frames = np.asarray([item[0] for item in track_observations], dtype=int)
    positions = np.asarray([item[2] for item in track_observations], dtype=float)
    frames, positions = _drop_spikes(frames, positions, settings)
    if not len(frames):
        return {}, 0

    segments = {}
    cumulative_distance = 0.0
    short_segments = 0
    breaks = np.flatnonzero(np.diff(frames) - 1 > settings.max_gap) + 1
    for segment_frames, segment_positions in zip(
        np.split(frames, breaks), np.split(positions, breaks)
    ):
        full_frames = np.arange(segment_frames[0], segment_frames[-1] + 1)
        if len(full_frames) < settings.window:
            short_segments += 1
            continue

        filled = np.column_stack([
            np.interp(full_frames, segment_frames, segment_positions[:, axis])
            for axis in (0, 1)
        ])
        smoothed = savgol_filter(
            filled, settings.window, settings.polyorder, axis=0
        )
        frame_times = np.asarray([timestamps[int(frame)] for frame in full_frames])
        elapsed = np.diff(frame_times)
        if np.any(~np.isfinite(elapsed)) or np.any(elapsed <= 0):
            raise ValueError("frame timestamps must increase across smoothed segments")
        steps = np.concatenate([[np.nan], np.linalg.norm(np.diff(smoothed, axis=0), axis=1)])
        speeds = steps / np.concatenate([[np.nan], elapsed])
        ema_speeds = np.full_like(speeds, np.nan)
        for offset, speed in enumerate(speeds):
            if not np.isfinite(speed):
                continue
            if offset == 0 or not np.isfinite(ema_speeds[offset - 1]):
                ema_speeds[offset] = speed
            else:
                alpha = settings.speed_ema_alpha
                ema_speeds[offset] = alpha * speed + (1 - alpha) * ema_speeds[offset - 1]
        for offset, frame in enumerate(full_frames):
            step = float(steps[offset]) if np.isfinite(steps[offset]) else None
            speed = float(speeds[offset]) if np.isfinite(speeds[offset]) else None
            ema_speed = float(ema_speeds[offset]) if np.isfinite(ema_speeds[offset]) else None
            cumulative_distance += step or 0.0
            segments[int(frame)] = {
                "pitch_xy_m_smoothed": [float(smoothed[offset, 0]), float(smoothed[offset, 1])],
                "speed_mps_smoothed": speed,
                "speed_kmh_smoothed": speed * 3.6 if speed is not None else None,
                "speed_mps_ema": ema_speed,
                "speed_kmh_ema": ema_speed * 3.6 if ema_speed is not None else None,
                "step_distance_m_smoothed": step,
                "cumulative_distance_m_smoothed": cumulative_distance,
            }
    return segments, short_segments


def smooth_observations(path, settings=DEFAULT_SETTINGS):
    """Add smoothed pitch positions and movement fields to an exported JSONL file.

    Original observation fields are kept unchanged. Gaps of at most ``max_gap``
    frames are linearly filled before filtering; longer gaps split segments.
    Segments shorter than the smoothing window are left without smoothed values.
    """
    path = Path(path)
    records = []
    with path.open() as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                raise ValueError(f"blank observation line at {line_number}")
            record = json.loads(line)
            frame_index = record.get("frame_index")
            timestamp = record.get("timestamp_seconds")
            if (type(frame_index) is not int or frame_index < 0
                    or not isinstance(timestamp, (int, float)) or not math.isfinite(timestamp)):
                raise ValueError(f"invalid frame index or timestamp on line {line_number}")
            if frame_index != len(records):
                raise ValueError(f"expected frame_index {len(records)} on line {line_number}")
            if records and timestamp <= records[-1]["timestamp_seconds"]:
                raise ValueError(f"timestamps must increase on line {line_number}")
            if not isinstance(record.get("detections"), list):
                raise ValueError(f"detections must be a list on line {line_number}")
            records.append(record)

    timestamps = [record["timestamp_seconds"] for record in records]
    tracks = {}
    detection_refs = {}
    for record_index, record in enumerate(records):
        frame_index = record["frame_index"]
        seen_tracks = set()
        for detection_index, detection in enumerate(record["detections"]):
            if not isinstance(detection, dict):
                raise ValueError(f"invalid detection in frame {frame_index}")
            for field in SMOOTHED_FIELDS:
                detection[field] = None
            track_id = detection.get("track_id")
            if detection.get("class_name") not in {"player", "goalkeeper"} or track_id is None:
                continue
            if type(track_id) is not int or track_id <= 0:
                raise ValueError(f"invalid track ID in frame {frame_index}")
            if track_id in seen_tracks:
                raise ValueError(f"duplicate track ID {track_id} in frame {frame_index}")
            seen_tracks.add(track_id)
            detection_refs[(track_id, frame_index)] = (record_index, detection_index)
            position = _validated_position(detection, frame_index)
            if position is None:
                continue
            tracks.setdefault(track_id, []).append((frame_index, record_index, position))

    smoothed_segments = 0
    short_segments = 0
    smoothed_detections = 0
    for track_id, observations in tracks.items():
        observations.sort(key=lambda item: item[0])
        frame_values = [(frame, record_index, position)
                        for frame, record_index, position in observations]
        smoothed, short_count = _smooth_track(frame_values, timestamps, settings)
        short_segments += short_count
        if smoothed:
            smoothed_segments += 1
        for frame, values in smoothed.items():
            ref = detection_refs.get((track_id, frame))
            if ref is None:
                continue
            record_index, detection_index = ref
            records[record_index]["detections"][detection_index].update(values)
            smoothed_detections += 1

    partial = path.with_name(path.name + ".smoothed.partial")
    with partial.open("x") as stream:
        for record in records:
            stream.write(json.dumps(record, allow_nan=False) + "\n")
    partial.replace(path)
    return {
        "tracks_with_smoothed_segments": smoothed_segments,
        "segments_below_minimum_window": short_segments,
        "detections_with_smoothed_values": smoothed_detections,
        "settings": {
            "window": settings.window,
            "polyorder": settings.polyorder,
            "max_gap_frames": settings.max_gap,
            "spike_window": settings.spike_window,
            "spike_threshold_m": settings.spike_threshold_m,
            "speed_ema_alpha": settings.speed_ema_alpha,
        },
    }
