from pathlib import Path
import json

path = Path("data/pitchpose/landmarks.json")
landmarks = json.loads(path.read_text())

for item in landmarks:
    print(
        item["index"],
        item["name"],
        item["x_m"],
        item["y_m"]
    )