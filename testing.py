
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent
MODELS = [
    ("A  baseline", ROOT / "model_A_baseline_best.pt"),
    ("B  DSP", ROOT / "model_B_dsp_best.pt"),
]


class Score:
    def __init__(self):
        self.tp = 0
        self.fp = 0
        self.tn = 0
        self.fn = 0

    def update(self, predicted_fire: bool, real_fire: bool):
        if predicted_fire and real_fire:
            self.tp += 1
        elif predicted_fire and not real_fire:
            self.fp += 1
        elif not predicted_fire and not real_fire:
            self.tn += 1
        else:
            self.fn += 1

    @property
    def total(self):
        return self.tp + self.fp + self.tn + self.fn

    def accuracy(self):
        return (self.tp + self.tn) / self.total if self.total else 0.0

    def precision(self):
        denom = self.tp + self.fp
        return self.tp / denom if denom else 0.0

    def recall(self):
        denom = self.tp + self.fn
        return self.tp / denom if denom else 0.0

    def line(self, name: str) -> str:
        return (
            f"{name}: acc {self.accuracy():.1%}  "
            f"precision {self.precision():.1%}  recall {self.recall():.1%}  "
            f"frames {self.total}  "
            f"(TP {self.tp} FP {self.fp} TN {self.tn} FN {self.fn})"
        )


def fire_confidence(result) -> float:
    """Highest confidence of a fire box. 0 if the model sees no fire."""
    boxes = result.boxes
    if boxes is None or len(boxes) == 0:
        return 0.0

    names = result.names
    best = 0.0
    saw_fire_class = False
    for conf, cls_id in zip(boxes.conf.tolist(), boxes.cls.tolist()):
        label = str(names.get(int(cls_id), "")).lower()
        if "fire" in label or "flame" in label:
            saw_fire_class = True
            best = max(best, float(conf))
    if saw_fire_class:
        return best

    # Single-class or unnamed models: any detection counts as fire.
    return float(max(boxes.conf.tolist()))


def fit_panel(image, width, height):
    canvas = np.zeros((height, width, 3), dtype=np.uint8)
    h, w = image.shape[:2]
    scale = min(width / w, height / h)
    nw, nh = int(w * scale), int(h * scale)
    resized = cv2.resize(image, (nw, nh))
    x = (width - nw) // 2
    y = (height - nh) // 2
    canvas[y : y + nh, x : x + nw] = resized
    return canvas


def draw_banner(panel, title, is_fire, confidence, threshold):
    color = (0, 0, 220) if is_fire else (0, 160, 0)
    label = f"{title}   {'FIRE' if is_fire else 'no fire'}   {confidence:.0%}"
    cv2.rectangle(panel, (0, 0), (panel.shape[1], 36), (20, 20, 20), -1)
    cv2.putText(panel, label, (8, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2, cv2.LINE_AA)
    cv2.putText(
        panel,
        f"cutoff {threshold:.2f}",
        (panel.shape[1] - 150, 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (220, 220, 220),
        1,
        cv2.LINE_AA,
    )


def main():
    missing = [str(path.name) for _, path in MODELS if not path.exists()]
    if missing:
        raise SystemExit(f"Missing model file(s): {', '.join(missing)}")

    print("Loading models (first time can take a minute)...")
    loaded = []
    for name, path in MODELS:
        model = YOLO(str(path))
        print(f"  {name}: classes = {model.names}")
        loaded.append((name, model))

    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise SystemExit("Could not open the laptop camera. Close other apps using it and try again.")

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    threshold = 0.40
    ground_truth = None  # True = fire, False = no fire, None = not scoring yet
    scores = [Score() for _ in loaded]
    window = "Fire models  |  F = fire   N = no fire   Q = quit"

    print()
    print("Camera is on.")
    print("  F = mark the view as REAL FIRE")
    print("  N = mark the view as NO FIRE")
    print("  [ / ] = change confidence cutoff")
    print("  Q = quit and show accuracy")
    print()

    while True:
        ok, frame = cap.read()
        if not ok:
            print("Camera frame failed. Stopping.")
            break

        panels = []
        predictions = []
        for (name, model), score in zip(loaded, scores):
            result = model.predict(frame, conf=threshold, verbose=False, imgsz=640)[0]
            confidence = fire_confidence(result)
            is_fire = confidence >= threshold
            predictions.append(is_fire)
            if ground_truth is not None:
                score.update(is_fire, ground_truth)
            drawn = result.plot()
            draw_banner(drawn, name, is_fire, confidence, threshold)
            panels.append(drawn)

        target_h = 480
        fitted = [fit_panel(p, 640, target_h) for p in panels]
        view = np.hstack(fitted)

        if ground_truth is None:
            gt_text = "Press F if you see fire, N if you do not  (not scoring yet)"
            gt_color = (180, 180, 180)
        elif ground_truth:
            gt_text = "You marked: FIRE     (scoring every frame)"
            gt_color = (0, 0, 220)
        else:
            gt_text = "You marked: NO FIRE  (scoring every frame)"
            gt_color = (0, 180, 0)

        footer = np.zeros((78, view.shape[1], 3), dtype=np.uint8)
        cv2.putText(footer, gt_text, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, gt_color, 2, cv2.LINE_AA)
        stat = "   |   ".join(
            f"{name.split()[0]} acc {score.accuracy():.0%}  ({score.total})"
            for (name, _), score in zip(loaded, scores)
        )
        cv2.putText(footer, stat, (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (230, 230, 230), 1, cv2.LINE_AA)
        view = np.vstack([view, footer])

        cv2.imshow(window, view)
        key = cv2.waitKey(1) & 0xFF

        if key in (ord("q"), ord("Q"), 27):
            break
        if key in (ord("f"), ord("F")):
            ground_truth = True
            print("Ground truth set to FIRE")
        elif key in (ord("n"), ord("N")):
            ground_truth = False
            print("Ground truth set to NO FIRE")
        elif key == ord("["):
            threshold = max(0.05, round(threshold - 0.05, 2))
            print(f"Confidence cutoff = {threshold:.2f}")
        elif key == ord("]"):
            threshold = min(0.95, round(threshold + 0.05, 2))
            print(f"Confidence cutoff = {threshold:.2f}")
        elif key in (ord("s"), ord("S")):
            print_scores(scores, loaded, threshold)

    cap.release()
    cv2.destroyAllWindows()
    print()
    print_scores(scores, loaded, threshold)


def print_scores(scores, loaded, threshold):
    print(f"Confidence cutoff: {threshold:.2f}")
    if scores[0].total == 0:
        print("No scored frames yet. Press F or N while the camera is open.")
        return
    for (name, _), score in zip(loaded, scores):
        print(score.line(name))
    if scores[0].accuracy() == scores[1].accuracy():
        print("Accuracy is tied so far.")
    elif scores[0].accuracy() > scores[1].accuracy():
        print("Higher accuracy so far: model A (baseline).")
    else:
        print("Higher accuracy so far: model B (DSP).")


if __name__ == "__main__":
    main()
