from ultralytics import YOLO
import cv2

model = YOLO("best.pt")

image_path = "SNGS-021_000346.jpg"

r = model.predict(
    image_path,
    imgsz=960,
    conf=0.001,
    verbose=False
)[0]

annotated = r.plot(
    kpt_radius=8,
    kpt_line=False
)

cv2.imwrite("pitch_keypoint_test.jpg", annotated)