"""Timestamp-based movement measurements for pitch-space player observations."""

from dataclasses import dataclass
import math


MAX_GAP_SECONDS = 0.5
MAX_SPEED_MPS = 12.0


@dataclass
class TrackState:
    timestamp: float
    x: float
    y: float
    distance_m: float


class MovementTracker:
    """Accumulate plausible per-track movement without bridging long gaps."""

    def __init__(self, max_gap_seconds=MAX_GAP_SECONDS, max_speed_mps=MAX_SPEED_MPS):
        if not math.isfinite(max_gap_seconds) or max_gap_seconds <= 0:
            raise ValueError("max_gap_seconds must be finite and positive")
        if not math.isfinite(max_speed_mps) or max_speed_mps <= 0:
            raise ValueError("max_speed_mps must be finite and positive")
        self.max_gap_seconds = max_gap_seconds
        self.max_speed_mps = max_speed_mps
        self.tracks = {}

    def update(self, detection, timestamp):
        """Return movement fields for one detection and update its run-local track state."""
        if not math.isfinite(timestamp):
            raise ValueError("movement timestamps must be finite")
        fields = {
            "speed_mps": None,
            "speed_kmh": None,
            "step_distance_m": None,
            "cumulative_distance_m": None,
            "movement_status": "unavailable",
        }
        track_id = detection.get("track_id")
        position = detection.get("pitch_xy_m")
        role = detection.get("class_name")
        if role not in {"player", "goalkeeper"} or track_id is None or position is None:
            if track_id is not None and track_id in self.tracks:
                fields["cumulative_distance_m"] = self.tracks[track_id].distance_m
            return fields
        if (not isinstance(position, (list, tuple)) or len(position) != 2
                or not all(isinstance(value, (int, float)) and math.isfinite(value)
                           for value in position)):
            raise ValueError("pitch position must contain two finite meter coordinates")

        x, y = map(float, position)
        state = self.tracks.get(track_id)
        if state is None:
            self.tracks[track_id] = TrackState(timestamp, x, y, 0.0)
            fields.update(cumulative_distance_m=0.0, movement_status="track_started")
            return fields
        elapsed = timestamp - state.timestamp
        if elapsed <= 0:
            raise ValueError("track timestamps must increase")
        if elapsed > self.max_gap_seconds:
            self.tracks[track_id] = TrackState(timestamp, x, y, state.distance_m)
            fields.update(cumulative_distance_m=state.distance_m, movement_status="gap_reset")
            return fields

        step = math.hypot(x - state.x, y - state.y)
        speed = step / elapsed
        if speed > self.max_speed_mps:
            self.tracks[track_id] = TrackState(timestamp, x, y, state.distance_m)
            fields.update(cumulative_distance_m=state.distance_m, movement_status="jump_rejected")
            return fields
        distance = state.distance_m + step
        self.tracks[track_id] = TrackState(timestamp, x, y, distance)
        fields.update(
            speed_mps=speed,
            speed_kmh=speed * 3.6,
            step_distance_m=step,
            cumulative_distance_m=distance,
            movement_status="measured",
        )
        return fields
