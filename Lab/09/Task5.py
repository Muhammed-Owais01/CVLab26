import cv2
import numpy as np
import torch
from ultralytics import YOLO

# Pose model: finds people and 17 body keypoints each (downloads on first run)
model = YOLO("yolov8n-pose.pt")
device = 0 if torch.cuda.is_available() else "cpu"

# Keypoint indices (COCO order)
L_SHOULDER, L_ELBOW, L_WRIST = 5, 7, 9
R_SHOULDER, R_ELBOW, R_WRIST = 6, 8, 10


def angle(a, b, c):
    """Angle at point b (in degrees) formed by points a-b-c."""
    ba, bc = a - b, c - b
    cos = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-6)
    return np.degrees(np.arccos(np.clip(cos, -1, 1)))


# a. Access webcam
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    raise RuntimeError("Could not open webcam")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # b. Pose estimation on this frame
    result = model.predict(frame, device=device, conf=0.5, verbose=False)[0]

    # c. Draw skeletons (boxes + keypoints + limbs)
    output = result.plot()

    # xy: (people, 17, 2) pixel coords, conf: how sure each keypoint is
    if result.keypoints is not None and result.keypoints.conf is not None:
        kps = result.keypoints.xy.cpu().numpy()
        confs = result.keypoints.conf.cpu().numpy()

        for person, (pts, conf) in enumerate(zip(kps, confs)):
            # d. Elbow angles (only if all 3 joints are visible)
            for name, (s, e, w) in {"L": (L_SHOULDER, L_ELBOW, L_WRIST),
                                    "R": (R_SHOULDER, R_ELBOW, R_WRIST)}.items():
                if min(conf[s], conf[e], conf[w]) > 0.5:
                    a = angle(pts[s], pts[e], pts[w])
                    x, y = pts[e].astype(int)
                    cv2.putText(output, f"{name} elbow: {a:.0f} deg", (x + 10, y),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

            # Live coordinates of both wrists, listed in the top-left corner
            for i, (name, k) in enumerate([("L wrist", L_WRIST), ("R wrist", R_WRIST)]):
                x, y = pts[k].astype(int)
                text = f"P{person + 1} {name}: ({x}, {y})" if conf[k] > 0.5 else f"P{person + 1} {name}: -"
                cv2.putText(output, text, (10, 30 + 25 * (2 * person + i)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

    cv2.imshow("Real-Time Pose Estimation", output)

    # Press Q to quit
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
