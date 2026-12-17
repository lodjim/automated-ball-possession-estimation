"""Football YOLO inference. Cache untracked boxes so experiments can share detections."""
from __future__ import annotations

import ast
import hashlib
import json
import os
import time
from pathlib import Path
from urllib.request import urlopen

import av
import cv2
import numpy as np

DEFAULT = Path("models/football.onnx")
URL = ("https://huggingface.co/boxerab/gst-python-ml-football/resolve/"
       "6ff6c36efe5d319d53dde44b2a93377caba74172/football.onnx")
SHA = "80c093f8f67e866232f3e31e71809071cf4f6c97914ab7c0cd82cbb8d6e30dfb"
ROLES = ("ball", "goalkeeper", "player", "referee")


def digest(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def get_model():
    DEFAULT.parent.mkdir(exist_ok=True, parents=True)
    if not DEFAULT.exists():
        import shutil
        temp = DEFAULT.with_suffix(".part")
        with urlopen(URL, timeout=90) as response, temp.open("wb") as f:
            shutil.copyfileobj(response, f)
        if digest(temp) != SHA:
            raise ValueError("Football model failed SHA-256 verification.")
        temp.replace(DEFAULT)
    if digest(DEFAULT) != SHA:
        raise ValueError(f"Unexpected weights in {DEFAULT}. Check the file before using it.")


def frames(path):
    """Yield presentation times relative to the first displayed frame."""
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        rate = float(stream.average_rate or 25)
        origin = None
        last = -1
        for i, frame in enumerate(container.decode(stream)):
            t = frame.time
            if t is not None and origin is None:
                origin = t - i / rate
            t = t - origin if t is not None else i / rate
            if t <= last:
                raise ValueError(f"Non-increasing timestamp at frame {i}")
            last = t
            duration = float(frame.duration * frame.time_base) if frame.duration else 1 / rate
            yield t, duration, frame.to_ndarray(format="bgr24")


def role_map(names):
    aliases = {"person": "player", "sports ball": "ball", "goal keeper": "goalkeeper",
               "football": "ball", "soccer ball": "ball"}
    mapped = {}
    for idx, name in names.items():
        name = name.lower().strip().replace("_", " ").replace("-", " ")
        name = aliases.get(name, name)
        if name in ROLES:
            mapped[int(idx)] = ROLES.index(name)
    if not {0, 2}.issubset(mapped.values()):
        raise ValueError("Weights must identify at least players and the ball.")
    return mapped


class Detector:
    def __init__(self, weights, size, device):
        if weights == DEFAULT:
            get_model()
        self.size = size
        self.onnx = weights.suffix == ".onnx"
        if self.onnx:
            import onnxruntime as ort
            config = ort.SessionOptions()
            config.intra_op_num_threads = min(os.cpu_count() or 2, 4)
            self.net = ort.InferenceSession(str(weights), config, providers=["CPUExecutionProvider"])
            meta = self.net.get_modelmeta().custom_metadata_map
            self.roles = role_map(ast.literal_eval(meta["names"]))
            inp = self.net.get_inputs()[0]
            self.key = inp.name
            if device != "cpu" or any(isinstance(n, int) and n != size for n in inp.shape[-2:]):
                raise ValueError(f"ONNX runs on CPU here. Check --size against input shape {inp.shape}.")
        else:
            from ultralytics import YOLO
            self.net = YOLO(str(weights))
            self.device = device
            self.roles = role_map(self.net.names)

    def __call__(self, frame, fraction=1.):
        if not self.onnx:
            result = self.net.predict(frame, conf=.08, imgsz=self.size, iou=.5,
                                      device=self.device, verbose=False)[0]
            return [[*row[:5], self.roles[int(row[5])]] for row in result.boxes.data.tolist()
                    if int(row[5]) in self.roles]
        h, w = frame.shape[:2]
        s = self.size
        scale = fraction * s / max(w, h)
        nw, nh = round(w * scale), round(h * scale)
        dx, dy = (s - nw) // 2, (s - nh) // 2
        padded = np.full((s, s, 3), 114, np.uint8)
        if fraction < 1:
            padded[:] = (82, 140, 77)
        padded[dy:dy+nh, dx:dx+nw] = cv2.resize(frame, (nw, nh))
        tensor = cv2.dnn.blobFromImage(padded, 1/255, swapRB=True)
        pred = self.net.run(None, {self.key: tensor})[0][0].T
        cls = pred[:, 4:].argmax(1)
        scores = pred[:, 4:].max(1)
        keep = (scores >= .08) & np.isin(cls, list(self.roles))
        cls, scores, xywh = cls[keep], scores[keep], pred[keep, :4].copy()
        xywh[:, :2] -= xywh[:, 2:] * .5 + [dx, dy]
        xywh /= scale
        out = []
        for c in np.unique(cls):
            idx = np.flatnonzero(cls == c)
            ids = cv2.dnn.NMSBoxes(xywh[idx].tolist(), scores[idx].tolist(), .079, .5)
            for j in ids:
                k = idx[int(j)]
                x, y, bw, bh = map(float, xywh[k])
                box = [max(0, x), max(0, y), min(w, x + bw), min(h, y + bh)]
                if box[2] > box[0] and box[3] > box[1]:
                    out.append([*box, float(scores[k]), self.roles[int(c)]])
        return out


def overlap(a, b):
    w = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    area = lambda x: (x[2]-x[0]) * (x[3]-x[1])
    return w*h / max(1e-9, area(a) + area(b) - w*h)


def roles_for_close_view(general, football):
    """Use full-size COCO boxes with role evidence from a reduced-scale football pass."""
    for box in general:
        if box[5] != 2:
            continue
        matches = [(overlap(box, b)*b[4], b[5]) for b in football
                   if b[5] in (1, 3) and b[4] >= .4 and overlap(box, b) >= .4]
        if matches:
            box[5] = max(matches)[1]
    return general


def detect(source, target, weights=DEFAULT, size=640, device="cpu", close_model=None):
    model = Detector(weights, size, device)
    if close_model and not model.onnx:
        raise ValueError("Use the ONNX football detector as the primary model for --close-model")
    general = Detector(close_model, size, device) if close_model else None
    started = time.perf_counter()
    rows = []
    for i, (t, duration, frame) in enumerate(frames(source)):
        boxes = (roles_for_close_view(general(frame), model(frame, .36))
                 if general else model(frame))
        rows.append(dict(t=t, duration=duration, boxes=boxes))
        if (i+1) % 100 == 0:
            print(f"{i+1} frames processed", flush=True)
    if not rows:
        raise ValueError("Empty input video")
    elapsed = time.perf_counter() - started
    for prev, curr in zip(rows, rows[1:]):
        prev["duration"] = curr["t"] - prev["t"]
    data = dict(source_sha256=digest(source), weights=weights.name, weights_sha256=digest(weights),
                roles=[ROLES[c] for c in sorted(set(model.roles.values()))],
                size=size, device=device, detection_seconds=elapsed, frames=rows)
    if close_model:
        data.update(close_model=close_model.name, close_sha256=digest(close_model))
    target.parent.mkdir(exist_ok=True, parents=True)
    target.write_text(json.dumps(data))
    return data
