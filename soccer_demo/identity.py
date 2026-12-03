"""Conservative video-only association across short tracker-ID interruptions."""

from dataclasses import dataclass
import math

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from .team_colors import GRASS_HUE, GRASS_MIN_SATURATION, TORSO_X, TORSO_Y


@dataclass(frozen=True)
class IdentitySettings:
    max_reassociation_seconds: float = 1.2
    appearance_threshold: float = 0.55
    max_cost: float = 0.52
    ambiguity_margin: float = 0.08
    pitch_gate_base_m: float = 4.0
    pitch_gate_speed_mps: float = 8.0
    image_gate_base: float = 0.12
    image_gate_speed_per_second: float = 0.25

    def __post_init__(self):
        positive = (
            self.max_reassociation_seconds,
            self.appearance_threshold,
            self.max_cost,
            self.pitch_gate_base_m,
            self.pitch_gate_speed_mps,
            self.image_gate_base,
            self.image_gate_speed_per_second,
        )
        if any(not math.isfinite(value) or value <= 0 for value in positive):
            raise ValueError("identity association thresholds must be finite and positive")
        if not math.isfinite(self.ambiguity_margin) or self.ambiguity_margin < 0:
            raise ValueError("identity ambiguity margin must be finite and non-negative")


DEFAULT_SETTINGS = IdentitySettings()
_UNMATCHED_COST = 1e6


@dataclass
class IdentityState:
    identity_id: int
    class_name: str
    last_timestamp: float
    image_center: tuple[float, float]
    pitch_position: tuple[float, float] | None
    appearance: np.ndarray | None
    image_velocity: tuple[float, float] | None = None
    pitch_velocity: tuple[float, float] | None = None


def _appearance_descriptor(frame, box):
    height, width = frame.shape[:2]
    x1, y1, x2, y2 = box
    box_width, box_height = x2 - x1, y2 - y1
    left = max(0, int(round(x1 + TORSO_X[0] * box_width)))
    right = min(width, int(round(x1 + TORSO_X[1] * box_width)))
    top = max(0, int(round(y1 + TORSO_Y[0] * box_height)))
    bottom = min(height, int(round(y1 + TORSO_Y[1] * box_height)))
    if right - left < 4 or bottom - top < 4:
        return None

    crop = frame[top:bottom, left:right]
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    grass = (
        (hsv[:, :, 0] >= GRASS_HUE[0])
        & (hsv[:, :, 0] <= GRASS_HUE[1])
        & (hsv[:, :, 1] >= GRASS_MIN_SATURATION)
    )
    mask = None
    if int((~grass).sum()) >= 20:
        mask = (~grass).astype(np.uint8) * 255
    histogram = cv2.calcHist(
        [hsv], [0, 1], mask, [18, 8], [0, 180, 0, 256]
    ).reshape(-1).astype(np.float32)
    total = float(histogram.sum())
    if total <= 0 or not math.isfinite(total):
        return None
    return histogram / total


def _image_center(box, width, height):
    return ((box[0] + box[2]) / (2 * width), (box[1] + box[3]) / (2 * height))


def _pitch_position(detection):
    position = detection.get("pitch_xy_m")
    if position is None:
        return None
    if (not isinstance(position, (list, tuple)) or len(position) != 2
            or any(not isinstance(value, (int, float)) or not math.isfinite(value)
                   for value in position)):
        raise ValueError("pitch position must contain two finite meter coordinates")
    return float(position[0]), float(position[1])


def _blend_velocity(previous, start, end, elapsed):
    instant = ((end[0] - start[0]) / elapsed, (end[1] - start[1]) / elapsed)
    if previous is None:
        return instant
    return (
        0.5 * previous[0] + 0.5 * instant[0],
        0.5 * previous[1] + 0.5 * instant[1],
    )


def _appearance_distance(first, second):
    if first is None or second is None:
        return None
    return float(0.5 * np.abs(first - second).sum())


class IdentityAssociator:
    """Map ephemeral BoT-SORT IDs to stable IDs within one video run.

    Matching is deliberately conservative: a tracklet is reattached only when
    its jersey appearance and short-term motion both support the same identity.
    """

    def __init__(self, settings=DEFAULT_SETTINGS):
        self.settings = settings
        self.states = {}
        self.raw_to_identity = {}
        self.next_identity_id = 1
        self.reassociated_tracklets = 0
        self.raw_ids_seen = set()

    def _features(self, detection, frame):
        box = detection.get("bbox_xyxy")
        if (not isinstance(box, (list, tuple)) or len(box) != 4
                or any(not isinstance(value, (int, float)) or not math.isfinite(value)
                       for value in box)):
            raise ValueError("identity association requires four finite box coordinates")
        height, width = frame.shape[:2]
        center = _image_center(box, width, height)
        appearance = _appearance_descriptor(frame, box)
        return center, _pitch_position(detection), appearance

    def _position_cost(self, state, features, elapsed):
        image_center, pitch_position, _ = features
        if pitch_position is not None and state.pitch_position is not None:
            if state.pitch_velocity is None:
                predicted = state.pitch_position
            else:
                predicted = (
                    state.pitch_position[0] + state.pitch_velocity[0] * elapsed,
                    state.pitch_position[1] + state.pitch_velocity[1] * elapsed,
                )
            residual = math.dist(pitch_position, predicted)
            gate = (self.settings.pitch_gate_base_m
                    + self.settings.pitch_gate_speed_mps * elapsed)
        else:
            if state.image_velocity is None:
                predicted = state.image_center
            else:
                predicted = (
                    state.image_center[0] + state.image_velocity[0] * elapsed,
                    state.image_center[1] + state.image_velocity[1] * elapsed,
                )
            residual = math.dist(image_center, predicted)
            gate = min(
                0.45,
                self.settings.image_gate_base
                + self.settings.image_gate_speed_per_second * elapsed,
            )
        return residual / gate if residual <= gate else None

    def _candidate_cost(self, state, detection, features, timestamp):
        elapsed = timestamp - state.last_timestamp
        if (elapsed <= 0 or elapsed > self.settings.max_reassociation_seconds
                or detection["class_name"] != state.class_name):
            return None
        appearance_distance = _appearance_distance(state.appearance, features[2])
        if appearance_distance is None or appearance_distance > self.settings.appearance_threshold:
            return None
        position_cost = self._position_cost(state, features, elapsed)
        if position_cost is None:
            return None
        gap_cost = elapsed / self.settings.max_reassociation_seconds
        return 0.65 * appearance_distance + 0.30 * position_cost + 0.05 * gap_cost

    def _update_state(self, identity_id, detection, features, timestamp):
        center, pitch_position, appearance = features
        state = self.states.get(identity_id)
        if state is None:
            self.states[identity_id] = IdentityState(
                identity_id, detection["class_name"], timestamp, center,
                pitch_position, appearance,
            )
            return

        elapsed = timestamp - state.last_timestamp
        if elapsed <= 0:
            raise ValueError("identity timestamps must increase")
        state.image_velocity = _blend_velocity(
            state.image_velocity, state.image_center, center, elapsed
        )
        if pitch_position is not None and state.pitch_position is not None:
            state.pitch_velocity = _blend_velocity(
                state.pitch_velocity, state.pitch_position, pitch_position, elapsed
            )
        elif pitch_position is not None:
            state.pitch_velocity = None

        if appearance is not None:
            if state.appearance is None:
                state.appearance = appearance
            else:
                blended = 0.7 * state.appearance + 0.3 * appearance
                total = float(blended.sum())
                state.appearance = blended / total if total > 0 else appearance
        state.last_timestamp = timestamp
        state.image_center = center
        state.pitch_position = pitch_position

    def associate(self, detections, frame, timestamp):
        """Replace ``track_id`` with a stable ID and preserve BoT-SORT as ``tracker_id``."""
        if not math.isfinite(timestamp):
            raise ValueError("identity timestamps must be finite")
        if frame is None or len(frame.shape) < 2:
            raise ValueError("identity association requires a decoded frame")

        raw_ids = set()
        features_by_index = {}
        for index, detection in enumerate(detections):
            raw_id = detection.get("tracker_id", detection.get("track_id"))
            if raw_id is not None:
                if type(raw_id) is not int or raw_id <= 0:
                    raise ValueError("raw tracker IDs must be positive integers or null")
                if raw_id in raw_ids:
                    raise ValueError(f"duplicate raw tracker ID {raw_id} in a frame")
                raw_ids.add(raw_id)
                self.raw_ids_seen.add(raw_id)
            detection["tracker_id"] = raw_id
            detection["track_id"] = None
            if raw_id is not None:
                features_by_index[index] = self._features(detection, frame)

        assigned_identities = set()
        new_tracklets = []
        for index, detection in enumerate(detections):
            raw_id = detection["tracker_id"]
            if raw_id is None:
                continue
            identity_id = self.raw_to_identity.get(raw_id)
            state = self.states.get(identity_id) if identity_id is not None else None
            if (state is None or state.class_name != detection["class_name"]
                    or timestamp - state.last_timestamp > self.settings.max_reassociation_seconds
                    or identity_id in assigned_identities):
                self.raw_to_identity.pop(raw_id, None)
                new_tracklets.append(index)
                continue
            detection["track_id"] = identity_id
            assigned_identities.add(identity_id)
            self._update_state(identity_id, detection, features_by_index[index], timestamp)

        candidates = [
            identity_id for identity_id, state in self.states.items()
            if identity_id not in assigned_identities
            and 0 < timestamp - state.last_timestamp <= self.settings.max_reassociation_seconds
        ]
        costs = np.full((len(new_tracklets), len(candidates)), _UNMATCHED_COST, dtype=float)
        for row, index in enumerate(new_tracklets):
            detection = detections[index]
            for column, identity_id in enumerate(candidates):
                value = self._candidate_cost(
                    self.states[identity_id], detection, features_by_index[index], timestamp
                )
                if value is not None:
                    costs[row, column] = value

        matched = {}
        if costs.size:
            rows, columns = linear_sum_assignment(costs)
            for row, column in zip(rows, columns):
                cost = costs[row, column]
                if cost > self.settings.max_cost:
                    continue
                row_options = np.sort(costs[row][costs[row] < _UNMATCHED_COST])
                column_options = np.sort(costs[:, column][costs[:, column] < _UNMATCHED_COST])
                if (len(row_options) > 1
                        and row_options[1] - row_options[0] < self.settings.ambiguity_margin):
                    continue
                if (len(column_options) > 1
                        and column_options[1] - column_options[0] < self.settings.ambiguity_margin):
                    continue
                matched[int(row)] = candidates[int(column)]

        for row, index in enumerate(new_tracklets):
            detection = detections[index]
            raw_id = detection["tracker_id"]
            identity_id = matched.get(row)
            if identity_id is None:
                identity_id = self.next_identity_id
                self.next_identity_id += 1
                self._update_state(identity_id, detection, features_by_index[index], timestamp)
            else:
                self.reassociated_tracklets += 1
                self._update_state(identity_id, detection, features_by_index[index], timestamp)
            self.raw_to_identity[raw_id] = identity_id
            detection["track_id"] = identity_id
            assigned_identities.add(identity_id)

        return {
            "stable_identities": self.next_identity_id - 1,
            "raw_tracker_ids": len(self.raw_ids_seen),
            "reassociated_tracklets": self.reassociated_tracklets,
            "settings": {
                "max_reassociation_seconds": self.settings.max_reassociation_seconds,
                "appearance_threshold": self.settings.appearance_threshold,
                "max_cost": self.settings.max_cost,
                "ambiguity_margin": self.settings.ambiguity_margin,
                "appearance_descriptor": "grass-filtered torso HSV histogram",
                "matching": "gated Hungarian assignment with position and motion",
            },
        }
