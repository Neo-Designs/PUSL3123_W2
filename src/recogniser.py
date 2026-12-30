"""Building blocks of the webcam application: face detection, recognition and smoothing."""
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from data import OUT_DIR, preprocess_face
from explain import grad_cam
from models import build_model


SETTINGS_FILE = OUT_DIR / "live_settings.json"


def saved_margin():
    """Border around a face, as chosen in the pilot of live_test.py. Zero before the pilot."""
    if SETTINGS_FILE.exists():
        return float(json.loads(SETTINGS_FILE.read_text())["margin"])
    return 0.0


class ExpressionRecogniser:
    """The trained network with everything needed to use it, all read from one file."""

    def __init__(self, path):
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Model file not found: {path}")
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        self.model = build_model(ckpt["settings"])
        self.model.load_state_dict(ckpt["state_dict"])
        self.model.eval()
        self.classes = ckpt["classes"]
        self.mean, self.std = ckpt["mean"], ckpt["std"]
        self.temperature = ckpt.get("temperature", 1.0)
        self.threshold = ckpt.get("threshold", 0.0)

    def _batch(self, faces):
        return torch.cat([preprocess_face(f, self.mean, self.std) for f in faces])

    @torch.no_grad()
    def predict(self, faces):
        """Calibrated probabilities, one row per grey face crop."""
        return torch.softmax(self.model(self._batch(faces)) / self.temperature, 1).numpy()

    def heat_maps(self, faces):
        return grad_cam(self.model, self._batch(faces))[0].numpy()


class FaceDetector:
    """Haar cascade (bundled with OpenCV) or YuNet, a small neural network (separate file)."""

    def __init__(self, kind="haar", yunet_path=None, min_face=60):
        self.kind, self.min_face, self.last_ms = kind, min_face, 0.0
        if kind == "haar":
            cascade = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
            self.net = cv2.CascadeClassifier(str(cascade))
            if self.net.empty():
                raise RuntimeError(f"Could not load the Haar cascade from {cascade}")
        elif kind == "yunet":
            if yunet_path is None or not Path(yunet_path).exists():
                raise FileNotFoundError(f"YuNet model not found: {yunet_path}. See README.md.")
            self.net = cv2.FaceDetectorYN.create(str(yunet_path), "", (320, 320), 0.7)
        else:
            raise ValueError(f"Unknown detector: {kind}")

    def detect(self, frame):
        """Square boxes (x, y, side), largest first."""
        started = time.perf_counter()
        if self.kind == "haar":
            grey = cv2.equalizeHist(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
            boxes = self.net.detectMultiScale(grey, 1.1, 5, minSize=(self.min_face, self.min_face))
        else:
            self.net.setInputSize((frame.shape[1], frame.shape[0]))
            found = self.net.detect(frame)[1]
            boxes = [] if found is None else found[:, :4]
        squares = []
        for x, y, w, h in boxes:
            side = max(w, h)
            if side >= self.min_face:
                squares.append((int(x + w / 2 - side / 2), int(y + h / 2 - side / 2), int(side)))
        self.last_ms = 1000 * (time.perf_counter() - started)
        return sorted(squares, key=lambda b: -b[2])


def expand(box, margin):
    """Enlarge a square box by `margin` of its side on every edge."""
    x, y, side = box
    extra = int(side * margin)
    return x - extra, y - extra, side + 2 * extra


def crop_face(grey_frame, box):
    """Cut out a square face. Parts beyond the frame repeat the edge, so the crop is never empty."""
    x, y, side = box
    h, w = grey_frame.shape
    rows = np.clip(np.arange(y, y + side), 0, h - 1)
    cols = np.clip(np.arange(x, x + side), 0, w - 1)
    return grey_frame[np.ix_(rows, cols)]


def overlap(a, b):
    """Intersection over union of two square boxes."""
    w = min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0])
    h = min(a[1] + a[2], b[1] + b[2]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    return w * h / (a[2] ** 2 + b[2] ** 2 - w * h)


class FaceSmoother:
    """Follow each face between frames and average its probabilities.

    Single-frame predictions flicker because of noise and blinking. An exponential moving
    average damps this. Its cost is a short delay when the expression really changes.
    """

    def __init__(self, frames=7, patience=5):
        self.alpha = 2 / (frames + 1)
        self.patience = patience            # frames a face may be missed before it is forgotten
        self.tracks = []

    def update(self, boxes, probs):
        for t in self.tracks:
            t["missed"] += 1
        smoothed, free = [], list(self.tracks)
        for box, p in zip(boxes, probs):
            match = max(free, key=lambda t: overlap(t["box"], box), default=None)
            if match is not None and overlap(match["box"], box) > 0.3:
                free = [t for t in free if t is not match]
                match["probs"] = self.alpha * p + (1 - self.alpha) * match["probs"]
                match.update(box=box, missed=0)
            else:
                match = {"box": box, "probs": p.copy(), "missed": 0}
                self.tracks.append(match)
            smoothed.append(match["probs"])
        self.tracks = [t for t in self.tracks if t["missed"] <= self.patience]
        return smoothed


class VideoRecorder:
    """Save the annotated picture as an MP4 that plays at real speed.

    The application's frame rate varies, so frames are repeated or skipped to match the clock.
    """

    def __init__(self, path, size, fps=20):
        self.fps, self.size, self.written = fps, size, 0
        self.writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
        if not self.writer.isOpened():
            raise RuntimeError(f"Cannot write a video to {path}")
        self.started = time.perf_counter()

    def add(self, frame):
        due = int((time.perf_counter() - self.started) * self.fps) + 1
        while self.written < due:
            self.writer.write(frame)
            self.written += 1

    def close(self):
        self.writer.release()


def open_source(source):
    """Open a camera number, a video or an image. Returns (read function, release function)."""
    if not str(source).isdigit():
        if not Path(source).exists():
            raise FileNotFoundError(f"Input file not found: {source}")
        image = cv2.imread(str(source))
        if image is not None:
            return (lambda: image.copy()), (lambda: None)
    capture = cv2.VideoCapture(int(source) if str(source).isdigit() else str(source))

    def read():
        ok, frame = capture.read()
        return frame if ok else None

    if not capture.isOpened() or read() is None:
        capture.release()
        raise RuntimeError(f"No picture from source {source}. Check that the camera is connected, "
                           "that no other program is using it, and that access is allowed; "
                           "or try another number with --source 1.")
    return read, capture.release
