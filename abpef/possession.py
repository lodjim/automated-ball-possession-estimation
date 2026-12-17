"""Association, temporal evidence and elapsed-time accounting, independent of video I/O."""
from __future__ import annotations

import csv
from dataclasses import dataclass
from math import dist, isfinite
from pathlib import Path

LABELS = ("A", "B", "unknown")


@dataclass(frozen=True)
class Rules:
    radius: float = .55
    margin: float = .10
    confirm: int = 3
    gap: float = .20
    ball_conf: float = .18
    player_conf: float = .30

    def __post_init__(self):
        if not (self.radius > 0 and self.margin >= 0 and self.confirm >= 1 and self.gap >= 0
                and 0 <= self.ball_conf <= 1 and 0 <= self.player_conf <= 1):
            raise ValueError("Invalid distance, confirmation, gap or confidence setting")


def read_intervals(path: Path, labeled=False):
    result = []
    with path.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            a, b = float(row["start"]), float(row["end"])
            tag = row["label"].strip() if labeled else "play"
            if not (0 <= a < b and isfinite(b)) or (result and a < result[-1][1]):
                raise ValueError(f"Expected sorted, non-overlapping intervals in {path}")
            if labeled and tag not in (*LABELS, "excluded"):
                raise ValueError(f"Invalid label {tag!r}")
            result.append((a, b, tag))
    return result


def ball_path(rows, rules, width):
    """Interpolate only between credible observations in the same uninterrupted play."""
    prev = None
    for i, r in enumerate(rows):
        r["ball"] = None
        if r["cut"] or not r["eligible"]:
            prev = None
        if not r["eligible"]:
            continue
        candidates = []
        if prev is not None:
            dt = r["t"] - rows[prev]["t"]
            anchor = rows[prev]["ball"]
            if dt > rules.gap + .10:
                prev = None
        for x1, y1, x2, y2, conf, cls in r["boxes"]:
            if cls != 0 or conf < rules.ball_conf:
                continue
            point = ((x1+x2)/2, (y1+y2)/2)
            shift = dist(point, anchor[:2])/width if prev is not None else 0
            if prev is not None and shift > .035 + 1.25 * dt:
                continue
            candidates.append((conf - 1.7 * shift, (*point, conf, "observed")))
        if not candidates:
            continue
        candidates.sort(reverse=True)
        if len(candidates) > 1 and candidates[0][0] - candidates[1][0] < .05:
            prev = None
            continue
        b = r["ball"] = candidates[0][1]
        if prev is not None and i > prev + 1:
            missing = r["t"] - rows[prev+1]["t"]
            if (missing <= rules.gap + 1e-8 and min(b[2], anchor[2]) >= max(.3, rules.ball_conf)
                    and dist(b[:2], anchor[:2]) / width <= .01 + .5 * dt):
                for j in range(prev+1, i):
                    frac = (rows[j]["t"] - rows[prev]["t"]) / dt
                    xy = [anchor[k] + frac*(b[k]-anchor[k]) for k in (0, 1)]
                    rows[j]["ball"] = (*xy, min(b[2], anchor[2]), "interpolated")
        prev = i


def candidate(actors, ball, rules, baseline=False):
    if ball is None:
        return None, "no ball"
    choices = []
    for p in actors:
        if p["role"] == "referee" or p["conf"] < rules.player_conf:
            continue
        x1, y1, x2, y2 = p["box"]
        if y2 <= y1:
            continue
        d = dist(ball[:2], ((x1+x2)/2, y2))
        choices.append((d if baseline else d/(y2-y1), p))
    if not choices:
        return None, "no player"
    choices.sort(key=lambda item: item[0])
    d, p = choices[0]
    if not baseline:
        if d > rules.radius:
            return None, "out of reach"
        if len(choices) > 1 and choices[1][0] - d < rules.margin:
            return None, "contested"
    if p["team"] not in ("A", "B"):
        return None, "unresolved team"
    return (p["id"], p["team"]), "control"


def assign(rows, rules):
    pending, n = None, 0
    for i, r in enumerate(rows):
        if r["cut"] or not r["eligible"]:
            pending, n = None, 0
        if not r["eligible"]:
            r.update(team="excluded", baseline="excluded", owner=None, reason="excluded")
            continue
        simple, _ = candidate(r["actors"], r["ball"], rules, True)
        r["baseline"] = simple[1] if simple else "unknown"
        pick, reason = candidate(r["actors"], r["ball"], rules)
        n = n + 1 if pick and pick == pending else int(pick is not None)
        pending = pick
        if pick and n < rules.confirm:
            pick, reason = None, "confirming"
        r.update(team=pick[1] if pick else "unknown", owner=pick[0] if pick else None, reason=reason)
        # Prerecorded clips permit a short look-ahead. Restore only the initial
        # frames of the exact run that just passed the confirmation threshold.
        if pick and n == rules.confirm:
            for earlier in rows[i+1-n:i]:
                earlier.update(team=pick[1], owner=pick[0], reason="control")


def percentages(seconds):
    assigned = seconds["A"] + seconds["B"]
    eligible = assigned + seconds["unknown"]
    a = 100*seconds["A"]/assigned if assigned else None
    return dict(seconds={k: round(v, 6) for k, v in seconds.items()},
                eligible_seconds=round(eligible, 6), assigned_seconds=round(assigned, 6),
                possession_pct={"A": round(a, 4) if assigned else None,
                                "B": round(100-a, 4) if assigned else None},
                coverage_pct=round(100*assigned/eligible, 4) if eligible else None)


def totals(rows, key="team"):
    seconds = dict.fromkeys((*LABELS, "excluded"), 0.)
    for r in rows:
        seconds[r[key]] += r["duration"]
    return percentages(seconds)


def evaluate(rows, intervals):
    """Reference intervals must cover the clip and agree with the independent play mask."""
    for r in rows:
        truth = next((label for a, b, label in intervals if a <= r["t"] < b), None)
        if truth is None or (truth == "excluded") != (not r["eligible"]):
            raise ValueError(f"Missing reference or play-mask mismatch at {r['t']:.4f}s")
        r["truth"] = truth
    reference = totals(rows, "truth")
    report = {"reference": reference, "label_order": LABELS}
    for method in ("baseline", "team"):
        confusion = [[0]*3 for _ in LABELS]
        for r in rows:
            if r["eligible"]:
                confusion[LABELS.index(r["truth"])][LABELS.index(r[method])] += 1
        f1 = {}
        for i, label in enumerate(LABELS):
            denom = sum(confusion[i]) + sum(row[i] for row in confusion)
            f1[label] = 2*confusion[i][i]/denom if denom else 0.
        pred = totals(rows, method)
        errors = {}
        for team in ("A", "B"):
            p, q = pred["possession_pct"][team], reference["possession_pct"][team]
            errors[team] = round(abs(p-q), 4) if None not in (p, q) else None
        report["proposed" if method == "team" else method] = dict(
            confusion=confusion, f1=f1, macro_f1=sum(f1.values())/3 if reference["eligible_seconds"] else None,
            absolute_error_pp=errors, **pred)
    return report
