"""Whole-clip team votes from sampled outfield jersey colors."""

from collections import Counter, defaultdict
import json

import numpy as np

from .team_colors import MIN_ROWS, crop_color, fit_teams, nearest_team, torso_crop

SAMPLE_INTERVAL = 0.5
MIN_SAMPLES = 3
MIN_AGREEMENT = 0.7
TRIM = 0.05
TEAM_NAMES = ("Team A", "Team B")


def sample_jerseys(frame, record, last_sample, grass_filter=True):
    for detection in record["detections"]:
        track = detection["track_id"]
        timestamp = record["timestamp_seconds"]
        if (detection["class_name"] != "player" or track is None
                or timestamp - last_sample.get(track, float("-inf")) < SAMPLE_INTERVAL - 1e-6):
            continue
        last_sample[track] = timestamp
        crop = torso_crop(frame, detection["bbox_xyxy"])
        if crop is not None:
            detection["jersey_color_lab"] = crop_color(crop, grass_filter).tolist()


def track_vote(labels, fitted=True):
    votes = Counter(labels)
    samples = len(labels)
    agreement = max(votes.values(), default=0) / samples if samples else None
    team, reason = "unknown", "insufficient_samples"
    if not fitted:
        reason = "insufficient_or_uniform_clip_colors"
    elif samples >= MIN_SAMPLES:
        if agreement >= MIN_AGREEMENT:
            team, reason = TEAM_NAMES[votes.most_common(1)[0][0]], "assigned"
        else:
            reason = "low_agreement"
    return {"team": team, "usable_samples": samples,
            "votes": {name: votes[index] for index, name in enumerate(TEAM_NAMES)},
            "agreement": agreement, "reason": reason}


def assign_teams(observations, run_id, grass_filter=True):
    colors, owners = [], []
    observations_per_track = Counter()
    roles = Counter()
    with observations.open() as stream:
        for line in stream:
            for detection in json.loads(line)["detections"]:
                role, track = detection["class_name"], detection["track_id"]
                roles[role] += 1
                if role != "player" or track is None:
                    continue
                observations_per_track[track] += 1
                color = detection["jersey_color_lab"]
                if color is not None:
                    if np.asarray(color).shape != (3,) or not np.isfinite(color).all():
                        raise ValueError("jersey samples must contain three finite Lab values")
                    colors.append(color)
                    owners.append(track)
    fit = fit_teams(np.asarray(colors), TRIM)
    votes = defaultdict(list)
    if fit is not None:
        for track, label in zip(owners, nearest_team(np.asarray(colors), fit["centers"])):
            votes[track].append(int(label))
    sample_counts = Counter(owners)
    assignments = {}
    for track in observations_per_track:
        info = track_vote(votes[track], fitted=fit is not None)
        info["usable_samples"] = sample_counts[track]
        assignments[str(track)] = info
    assigned = sum(count for track, count in observations_per_track.items()
                   if assignments[str(track)]["team"] != "unknown")
    metrics = {
        "player_observations": roles["player"], "assigned_player_observations": assigned,
        "assignment_coverage": assigned / roles["player"] if roles["player"] else None,
        "player_tracks": len(assignments),
        "assigned_player_tracks": sum(info["team"] != "unknown" for info in assignments.values()),
        "usable_color_samples": len(colors), "observations_by_role": dict(roles),
        "team_accuracy": None, "accuracy_note": "Requires manual ground truth; coverage is not accuracy.",
    }
    return {
        "schema_version": 1, "run_id": run_id,
        "status": "fitted" if fit is not None else "insufficient_or_uniform_samples",
        "color_space": "OpenCV 8-bit Lab; Team A is the darker center (lower L)",
        "centers": {name: fit["centers"][index].tolist() for index, name in enumerate(TEAM_NAMES)}
                   if fit is not None else None,
        "silhouette": fit["silhouette"] if fit is not None else None,
        "configuration": {"sample_interval_seconds": SAMPLE_INTERVAL, "min_track_samples": MIN_SAMPLES,
                          "min_agreement": MIN_AGREEMENT, "min_clip_samples": MIN_ROWS,
                          "trim": TRIM, "grass_filter": grass_filter},
        "assignments": assignments, "metrics": metrics,
        "limitations": ["Detector role errors are preserved: a referee detected as player may receive a team.",
                        "Colors alone cannot reject every false detection or resolve identity switches."],
    }
