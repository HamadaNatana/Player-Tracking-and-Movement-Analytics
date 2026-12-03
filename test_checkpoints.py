import json
from collections import Counter

path = "outputs/sample-demo-updated/observations.jsonl"

counts = Counter()
reasons = Counter()

with open(path) as file:
    for line in file:
        record = json.loads(line)

        calibration = record.get("pitch_calibration")

        if calibration:
            counts[calibration["predicted_landmarks"]] += 1
            reasons[calibration.get("reason", "valid")] += 1

print("Frames by predicted landmark count:")
for count, frames in sorted(counts.items()):
    print(f"{count} landmarks: {frames} frames")

print("\nCalibration failure reasons:")
for reason, frames in reasons.items():
    print(f"{reason}: {frames} frames")