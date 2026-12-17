"""ByteTrack for actors only, with per-track jersey votes and cut-safe IDs."""
from collections import Counter, defaultdict, deque
from types import SimpleNamespace

import cv2
import numpy as np
from sklearn.cluster import KMeans

from .detection import ROLES, frames


def jersey(frame, box):
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = box
    dx, dy = x2-x1, y2-y1
    x, y = max(0, round(x1+.23*dx)), max(0, round(y1+.20*dy))
    right, bottom = min(w, round(x1+.77*dx)), min(h, round(y1+.48*dy))
    if right <= x or bottom <= y:
        return None
    hsv = cv2.cvtColor(frame[y:bottom, x:right], cv2.COLOR_BGR2HSV).reshape(-1, 3)
    # Circular hue embedding avoids separating reds near 0 and 179. Low saturation
    # suppresses arbitrary hues in white kits. Brightness separates black and white.
    h, s, v = hsv.astype(float).T
    angle = h * np.pi/90
    features = np.stack((s*np.cos(angle), s*np.sin(angle), v), axis=1)/255
    return np.median(features, axis=0)


def signature(frame):
    small = cv2.resize(frame, (96, 54), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(small, cv2.COLOR_BGR2HSV)


def is_cut(before, after):
    if before is None:
        return False
    def histogram(img):
        hist = cv2.calcHist([img], [0, 1, 2], None, [12, 4, 4], [0, 180, 0, 256, 0, 256])
        return cv2.normalize(hist, hist, norm_type=cv2.NORM_L1)
    return cv2.compareHist(histogram(before), histogram(after), cv2.HISTCMP_BHATTACHARYYA) > .52


def pan(previous, current):
    """Estimate camera translation from a consensus of sparse optical-flow vectors."""
    if previous is None:
        return np.zeros(2)
    points = cv2.goodFeaturesToTrack(previous, 200, .015, 8)
    if points is None or len(points) < 8:
        return np.zeros(2)
    moved, status, error = cv2.calcOpticalFlowPyrLK(previous, current, points, None)
    good = (status.ravel() == 1) & (error.ravel() < 25)
    delta = (moved - points).reshape(-1, 2)[good]
    if len(delta) < 8:
        return np.zeros(2)
    shift = np.median(delta, axis=0)
    if np.mean(np.linalg.norm(delta - shift, axis=1) < 5) < .45:
        return np.zeros(2)
    return shift


def track(source, rows, play, cuts):
    from ultralytics.engine.results import Boxes
    from ultralytics.trackers.byte_tracker import BYTETracker

    rate = 1 / np.median([r["duration"] for r in rows])
    tracker = BYTETracker(SimpleNamespace(track_high_thresh=.25, track_low_thresh=.1,
                          new_track_thresh=.3, track_buffer=max(1, round(rate)),
                          match_thresh=.8, fuse_score=True))
    previous, prev_t, offset, high = None, -1, 0, 0
    last_gray, motion = None, np.zeros(2)
    for r, (t, _, frame) in zip(rows, frames(source), strict=True):
        if abs(t-r["t"]) > 1e-5:
            raise ValueError("Detection cache has mismatched frame times.")
        sig = signature(frame)
        r["eligible"] = play is None or any(a <= t < b for a, b, _ in play)
        r["cut"] = is_cut(previous, sig) or any(prev_t < c <= t for c in cuts)
        if r["cut"]:
            tracker.reset()
            offset = high
            last_gray, motion = None, np.zeros(2)
        h, w = frame.shape[:2]
        gray = cv2.cvtColor(cv2.resize(frame, (480, 270)), cv2.COLOR_BGR2GRAY)
        motion += pan(last_gray, gray) * (w/480, h/270)
        last_gray = gray
        shift = np.tile(motion, 2)
        previous, prev_t = sig, t
        r["actors"] = []
        actor_boxes = np.array([b for b in r["boxes"] if b[5] != 0], np.float32).reshape(-1, 6)
        # Track in a translated coordinate system, then put feet back in source pixels.
        actor_boxes[:, :4] -= shift
        tracks = tracker.update(Boxes(actor_boxes, frame.shape[:2]))
        for tr in tracks.tolist():
            box, tid, conf, role = tr[:4], offset + int(tr[4]), tr[5], ROLES[int(tr[6])]
            high = max(high, tid)
            box = np.clip(np.array(box) + shift, 0, [w, h, w, h]).tolist()
            x1, y1, x2, y2 = box
            # Shallow fragments at the image boundary have no reliable foot position.
            if y2 <= y1 or x2 <= x1 or (y2 > .97*h and (y2-y1 < .12*h or x2-x1 > y2-y1)):
                continue
            feature = jersey(frame, box) if role != "referee" else None
            r["actors"].append(dict(id=tid, box=box, conf=conf, role=role,
                                    feature=feature, team=None))
    return frame.shape[1]


def assign_teams(rows, kits=None, keepers=None):
    # Fit on equal-weight track medians to avoid overrepresenting long close-ups.
    samples = defaultdict(list)
    for r in rows:
        for p in r["actors"]:
            if r["eligible"] and p["role"] == "player" and p["feature"] is not None and p["conf"] >= .35:
                samples[p["id"]].append(p["feature"])
    if kits:
        centers = np.array([from_rgb(k) for k in kits])
    else:
        medians = [np.median(v, axis=0) for v in samples.values() if len(v) >= 3]
        if len(medians) < 2:
            return None
        km = KMeans(n_clusters=2, n_init=10, random_state=42).fit(medians)
        centers = np.array(sorted(km.cluster_centers_, key=lambda c: (-np.linalg.norm(c[:2]), c[2])))
    if np.linalg.norm(centers[0] - centers[1]) < .22:
        return None
    gk = np.array([from_rgb(k) for k in keepers]) if keepers else None
    votes = defaultdict(lambda: deque(maxlen=15))
    for r in rows:
        for p in r["actors"]:
            if p["role"] == "referee":
                continue
            palette = gk if p["role"] == "goalkeeper" else centers
            if palette is None:
                continue
            history = votes[p["id"], p["role"]]
            if p["feature"] is not None:
                distances = np.linalg.norm(palette - p["feature"], axis=1)
                if min(distances) <= .65 and abs(distances[0] - distances[1]) >= .09:
                    history.append("AB"[int(distances.argmin())])
                else:
                    history.append(None)
            if history:
                winner, count = Counter(history).most_common(1)[0]
                if count / len(history) >= .6:
                    p["team"] = winner
    return centers.tolist()


def from_rgb(value):
    raw = bytes.fromhex(value.lstrip("#"))
    if len(raw) != 3:
        raise ValueError("Expected six hex digits per kit, e.g. C8102E")
    return jersey(np.full((16, 16, 3), tuple(raw[::-1]), np.uint8), [0, 0, 16, 16])
