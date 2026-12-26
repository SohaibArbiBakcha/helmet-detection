"""The two helmet-detection pipelines used by the live demos (webcam.py and video_live.py).

A  YOLO           : the fine-tuned YOLO finds the heads and gives the class (helmet / no_helmet).
B  person det.+CNN: a generic COCO YOLO finds each person, the head is cut from the top of the person box,
                    and our CNN (trained from scratch) says helmet / no_helmet. The CNN cannot find heads itself.
Predictions are lists of (class, box, score) with class 0 = helmet, 1 = no_helmet.
"""
from pathlib import Path
import numpy as np
import cv2
from ultralytics import YOLO

BASE = Path(__file__).resolve().parent.parent
HEAD = (0.50, 0.08, 0.40, 0.15)      # head centre x, centre y, width, height as fractions of the person box
                                     # (median over the training labels, measured in notebook 03)
PAD, SIZE, BATCH = 0.20, 96, 16      # same crop settings as make_crops.py; fixed CNN batch size = fast
COLORS = {0: (60, 180, 75), 1: (40, 40, 230)}        # BGR: helmet green, no_helmet red
NAMES = {0: "helmet", 1: "no_helmet"}


def draw(img, preds):
    out = img.copy(); t = max(2, img.shape[1] // 400)
    for c, b, s in preds:
        x1, y1, x2, y2 = map(int, b)
        cv2.rectangle(out, (x1, y1), (x2, y2), COLORS[c], t)
        cv2.putText(out, f"{NAMES[c]} {s:.2f}", (x1, max(15, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, t * 0.35, COLORS[c], max(1, t // 2))
    return out


def counts(preds):
    return sum(c == 0 for c, *_ in preds), sum(c == 1 for c, *_ in preds)


class Pipelines:
    def __init__(self, weights=None):
        self.yolo = YOLO(str(weights or BASE / "models/yolo11s/weights/best.pt"))
        self.person_det = YOLO(str(BASE / "models/pretrained/yolo11n.pt"))
        import tensorflow as tf                              # only needed for pipeline B
        self.cnn = tf.keras.models.load_model(BASE / "models/cnn/cnn_helmet.keras")
        cnn = self.cnn

        @tf.function
        def fixed(x):
            return cnn(x, training=False)
        self._cnn_fixed = fixed
        d = np.zeros((480, 640, 3), np.uint8)                # warm-up: the first frames are not slow
        self.predict_a(d); self.predict_b(d); self.predict_b(cv2.resize(d, (320, 240)))

    def predict_a(self, img, conf=0.4):
        r = self.yolo.predict(img, conf=conf, classes=[0, 6], agnostic_nms=True, verbose=False)[0]
        return [(0 if int(c) == 0 else 1, b, float(s)) for c, s, b in
                zip(r.boxes.cls.tolist(), r.boxes.conf.tolist(), r.boxes.xyxy.tolist())]

    def plot_all_classes(self, img, conf=0.4):
        """YOLO output with all 12 classes (vest, gloves, boots ...)."""
        return self.yolo.predict(img, conf=conf, verbose=False)[0].plot()

    def predict_b(self, img, conf_person=0.35):
        h, w = img.shape[:2]
        r = self.person_det.predict(img, conf=conf_person, classes=[0], verbose=False)[0]
        boxes, crops = [], []
        for p in r.boxes.xyxy.tolist():
            pw, ph = p[2] - p[0], p[3] - p[1]
            cx, cy = p[0] + HEAD[0] * pw, p[1] + HEAD[1] * ph
            bw, bh = HEAD[2] * pw, HEAD[3] * ph
            hb = (max(0, cx - bw / 2), max(0, cy - bh / 2), min(w, cx + bw / 2), min(h, cy + bh / 2))
            x1, y1 = max(0, int(hb[0] - PAD * bw)), max(0, int(hb[1] - PAD * bh))
            x2, y2 = min(w, int(hb[2] + PAD * bw)), min(h, int(hb[3] + PAD * bh))
            if x2 - x1 < 4 or y2 - y1 < 4:
                continue
            crops.append(cv2.cvtColor(cv2.resize(img[y1:y2, x1:x2], (SIZE, SIZE), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB))
            boxes.append(hb)
        if not crops:
            return []
        probs = []
        for i in range(0, len(crops), BATCH):
            chunk = np.stack(crops[i:i + BATCH]).astype("float32"); n = len(chunk)
            if n < BATCH:
                chunk = np.concatenate([chunk, np.zeros((BATCH - n, SIZE, SIZE, 3), "float32")])
            probs.append(self._cnn_fixed(chunk).numpy().ravel()[:n])
        return [(int(p > 0.5), b, float(p if p > 0.5 else 1 - p)) for p, b in zip(np.concatenate(probs), boxes)]
