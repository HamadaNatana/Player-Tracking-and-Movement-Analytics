from ultralytics import YOLO
import numpy as np, cv2

model = YOLO("best.pt")
cap = cv2.VideoCapture("soccer_demo/sample-normalized.mp4")            # your video path

w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = cap.get(cv2.CAP_PROP_FPS) or 25
out = cv2.VideoWriter("check_video.mp4", cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

frame_no = 0
while True:
    ok, frame = cap.read()
    if not ok:
        break

    r = model.predict(frame, imgsz=960, conf=0.25, verbose=False)[0]
    kp = r.keypoints

    if kp is not None and len(kp.xy) > 0:       # skip frames with no detection
        pts = kp.xy[0].cpu().numpy()
        confs = kp.conf[0].cpu().numpy() if kp.conf is not None else np.ones(len(pts))
        for i, ((x, y), c) in enumerate(zip(pts, confs)):
            color = (0, 255, 0) if c > 0.5 else (0, 0, 255)   # green = confident, red = weak
            cv2.circle(frame, (int(x), int(y)), 6, color, -1)
            cv2.putText(frame, str(i), (int(x) + 8, int(y)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
        if frame_no % 30 == 0:                  # print a summary about once a second
            print(f"frame {frame_no}: mean kp conf {confs.mean():.2f}, "
                  f"{(confs > 0.5).sum()}/22 above 0.5")
    else:
        cv2.putText(frame, "no detection", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

    out.write(frame)
    frame_no += 1

cap.release()
out.release()
print("saved check_video.mp4")