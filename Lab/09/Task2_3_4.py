import os
import cv2
import torch
import argparse
import statistics
import time
from collections import defaultdict

from ultralytics import YOLO

from torchvision.models.detection import (
    ssd300_vgg16,
    SSD300_VGG16_Weights,
    retinanet_resnet50_fpn,
    RetinaNet_ResNet50_FPN_Weights
)
from torchvision.transforms.functional import to_tensor

CONFIDENCE_THRESHOLD = 0.40

parser = argparse.ArgumentParser()
parser.add_argument("--model", choices=["yolo", "ssd", "retinanet"], required=True)
parser.add_argument("--cpu", action="store_true", help="force CPU (resource-limited test)")
args = parser.parse_args()

device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")

print("Using device:", device)

class YOLOv3Detector:
    def __init__(self):
        here = os.path.dirname(os.path.abspath(__file__))
        self.model = YOLO(os.path.join(here, "yolov3u.pt"))

    def detect(self, frame):
        results = self.model.predict(
            frame, conf=CONFIDENCE_THRESHOLD, device=device, verbose=False
        )
        r = results[0]
        dets = [(r.names[int(c)], float(p)) for c, p in zip(r.boxes.cls, r.boxes.conf)]
        return r.plot(), dets

    def torch_module(self):
        return self.model.model


class TorchvisionDetector:
    """SSD300 / RetinaNet from torchvision, pretrained on COCO."""

    def __init__(self, model_fn, weights):
        self.model = model_fn(weights=weights).to(device).eval()
        self.classes = weights.meta["categories"]

    @torch.no_grad()
    def detect(self, frame):
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        out = self.model([to_tensor(rgb).to(device)])[0]

        dets = []
        for box, label, score in zip(out["boxes"], out["labels"], out["scores"]):
            if score < CONFIDENCE_THRESHOLD:
                continue
            dets.append((self.classes[label], float(score)))
            draw_detection(frame, *box.int().tolist(), *dets[-1])

        return frame, dets

    def torch_module(self):
        return self.model

# -------------------------------
# Common drawing function
# -------------------------------

def draw_detection(frame, x1, y1, x2, y2, label, confidence):
    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
    cv2.putText(frame, f"{label}: {confidence:.2f}", (x1, max(y1 - 10, 20)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)


# -------------------------------
# Main webcam program
# -------------------------------

if args.model == "yolo":
    detector = YOLOv3Detector()
elif args.model == "ssd":
    detector = TorchvisionDetector(ssd300_vgg16, SSD300_VGG16_Weights.DEFAULT)
else:
    detector = TorchvisionDetector(
        retinanet_resnet50_fpn, RetinaNet_ResNet50_FPN_Weights.DEFAULT
    )


cap = cv2.VideoCapture(0)

if not cap.isOpened():
    raise RuntimeError("Could not open webcam")


# Model size
params = sum(p.numel() for p in detector.torch_module().parameters())
size_mb = sum(p.numel() * p.element_size() for p in detector.torch_module().parameters()) / 1e6

infer_times = []                      # seconds per frame, detect() only
class_scores = defaultdict(list)      # label -> confidences
start = time.perf_counter()

while True:

    ret, frame = cap.read()

    if not ret:
        break

    t0 = time.perf_counter()
    output, dets = detector.detect(frame)
    infer_times.append(time.perf_counter() - t0)

    for label, conf in dets:
        class_scores[label].append(conf)

    fps = len(infer_times) / (time.perf_counter() - start)
    cv2.putText(output, f"FPS: {fps:.1f}  Inference: {infer_times[-1] * 1000:.0f} ms",
                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

    cv2.imshow(
        f"{args.model.upper()} Object Detection",
        output
    )

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break


cap.release()
cv2.destroyAllWindows()

# -------------------------------
# Summary
# -------------------------------

n = len(infer_times)
if n > 1:
    avg_ms = 1000 * statistics.mean(infer_times[1:])   # skip first frame (warm-up)
    print(f"\n===== {args.model.upper()} on {device} =====")
    print(f"Parameters      : {params / 1e6:.1f} M")
    print(f"Model size      : {size_mb:.1f} MB")
    print(f"Frames          : {n}")
    print(f"Inference time  : {avg_ms:.1f} ms/frame")
    print(f"Detection FPS   : {1000 / avg_ms:.1f} (model only)")
    print(f"Overall FPS     : {n / (time.perf_counter() - start):.1f} (incl. capture + display)")
    print("Confidence per object type:")
    for label, scores in sorted(class_scores.items(), key=lambda kv: -len(kv[1])):
        print(f"  {label:<15} n={len(scores):<5} mean={statistics.mean(scores):.2f}  "
              f"min={min(scores):.2f}  max={max(scores):.2f}")