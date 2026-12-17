"""Component scores on exhaustively annotated sample frames. No crowd/ignore regions."""
import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from .detection import ROLES, overlap


def load(path, frames=None):
    with path.open(newline="") as f:
        rows = []
        for r in csv.DictReader(f):
            number = int(r["frame"])
            if frames is not None and number not in frames:
                continue
            box = [float(r[k]) for k in ["x1", "y1", "x2", "y2"]]
            if r["role"] not in ROLES or box[2] <= box[0] or box[3] <= box[1]:
                raise ValueError(f"Invalid role or box on frame {number}")
            rows.append(dict(frame=number, box=box, role=r["role"], team=r["team"], id=r["id"]))
        return rows


def ap(reference, predictions, threshold):
    """Greedy confidence-ranked matching and 101-point interpolated precision."""
    hits, used = [], set()
    for frame, box in sorted(predictions, key=lambda p: -p[1][4]):
        iou, idx = max(((overlap(r["box"], box), i) for i, r in enumerate(reference)
                        if r["frame"] == frame and i not in used), default=(0, -1))
        hits.append(iou >= threshold)
        if hits[-1]:
            used.add(idx)
    tp = np.cumsum(hits)
    recall = tp / len(reference)
    precision = tp / np.arange(1, len(hits)+1)
    score = np.mean([precision[recall >= q].max(initial=0.) for q in np.linspace(0, 1, 101)])
    return float(score), len(used)/len(hits) if hits else 0., len(used)/len(reference)


def identity_scores(reference, tracks):
    truth = [r for r in reference if r["role"] in ("player", "goalkeeper")]
    tracks = [r for r in tracks if r["role"] in ("player", "goalkeeper")]
    counts = Counter()
    labeled = correct = 0
    by_frame = defaultdict(list)
    for p in tracks:
        by_frame[p["frame"]].append(p)
    for frame in {r["frame"] for r in truth}:
        refs = [r for r in truth if r["frame"] == frame]
        preds = by_frame[frame]
        if not preds:
            continue
        matrix = np.zeros((len(refs), len(preds)))
        for i, r in enumerate(refs):
            for j, p in enumerate(preds):
                iou = overlap(r["box"], p["box"])
                if iou >= .5:
                    counts[r["id"], p["id"]] += 1
                    matrix[i, j] = 1 + iou / (1+len(refs))
        for i, j in zip(*linear_sum_assignment(matrix, maximize=True)):
            if matrix[i, j] and refs[i]["team"] in ("A", "B"):
                labeled += 1
                correct += int(refs[i]["team"] == preds[j]["team"])
    ids = sorted({r["id"] for r in truth})
    predicted = sorted({p["id"] for p in tracks})
    if "" in ids:
        raise ValueError("Every reference player needs an ID")
    matches = np.zeros((len(ids), len(predicted)))
    for i, a in enumerate(ids):
        for j, b in enumerate(predicted):
            matches[i, j] = counts[a, b]
    idtp = matches[linear_sum_assignment(matches, maximize=True)].sum()
    return dict(idf1=float(2*idtp/(len(truth)+len(tracks))) if truth else None,
                team_correct=correct, team_matched=labeled, team_accuracy=correct/labeled if labeled else None,
                reference_player_boxes=len(truth), predicted_player_boxes=len(tracks))


def score(folder, labels):
    ref = load(labels)
    frames = sorted({r["frame"] for r in ref})
    if not frames:
        raise ValueError("Empty object reference")
    raw = json.loads((folder/"detections.json").read_text())["frames"]
    if min(frames) < 0 or max(frames) >= len(raw):
        raise ValueError("Reference frame outside video")
    results = {}
    for c, name in enumerate(ROLES):
        gt = [r for r in ref if r["role"] == name]
        if not gt:
            continue
        pred = [(f, b) for f in frames for b in raw[f]["boxes"] if b[5] == c]
        aps = [ap(gt, pred, t/100) for t in range(50, 96, 5)]
        results[name] = dict(n=len(gt), ap50=aps[0][0], ap50_95=float(np.mean([a[0] for a in aps])),
                             precision50=aps[0][1], recall50=aps[0][2])
    tracking = identity_scores(ref, load(folder/"tracks.csv", frames))
    return dict(sample_frames=frames, by_role=results, tracking=tracking,
                map50=float(np.mean([r["ap50"] for r in results.values()])),
                map50_95=float(np.mean([r["ap50_95"] for r in results.values()])))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("labels", type=Path)
    args = parser.parse_args()
    output = json.dumps(score(args.folder, args.labels), indent=2)
    (args.folder/"components.json").write_text(output+"\n")
    print(output)
