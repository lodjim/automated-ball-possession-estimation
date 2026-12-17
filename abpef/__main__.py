"""Run with python -m abpef VIDEO --out DIR."""
import argparse
import csv
import json
import platform
import time
from collections import Counter
from dataclasses import asdict
from pathlib import Path

from .detection import DEFAULT, detect, digest
from .possession import Rules, assign, ball_path, evaluate, read_intervals, totals
from .render import render
from .tracking import assign_teams, track


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def export(rows, folder):
    keys = ["frame", "start", "duration", "eligible", "cut", "team", "owner", "reason",
            "baseline", "ball_x", "ball_y", "ball_conf", "ball_source"]
    with (folder/"frames.csv").open("w", newline="") as f, (folder/"tracks.csv").open("w", newline="") as g:
        out, tracks = csv.writer(f), csv.writer(g)
        out.writerow(keys)
        tracks.writerow(["frame", "id", "role", "team", "confidence", "x1", "y1", "x2", "y2"])
        for i, r in enumerate(rows):
            out.writerow([i, round(r["t"], 8), round(r["duration"], 8), int(r["eligible"]), int(r["cut"]),
                          r["team"], r["owner"], r["reason"], r["baseline"], *(r["ball"] or [""]*4)])
            for p in r["actors"]:
                tracks.writerow([i, p["id"], p["role"], p["team"], p["conf"], *p["box"]])


def main():
    parser = argparse.ArgumentParser(description="Estimate team possession from a prerecorded football clip.")
    parser.add_argument("video", type=Path)
    parser.add_argument("--out", type=Path, default=Path("runs/match"))
    parser.add_argument("--weights", type=Path, default=DEFAULT)
    parser.add_argument("--close-model", type=Path, help="Additional COCO YOLO weights for close views")
    parser.add_argument("--size", type=int, default=640)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--cache", type=Path, help="Reuse an existing detections.json for this video")
    parser.add_argument("--play", type=Path, help="CSV of eligible start,end seconds")
    parser.add_argument("--labels", type=Path, help="CSV of reference start,end,label for scoring only")
    parser.add_argument("--cut", action="append", type=float, default=[], help="Force tracker reset at second T")
    parser.add_argument("--kits", nargs=2, metavar=("A_RGB", "B_RGB"), help="Outfield kit colors in hex")
    parser.add_argument("--keepers", nargs=2, metavar=("A_RGB", "B_RGB"), help="Keeper kit colors in hex")
    parser.add_argument("--no-video", action="store_true")
    for name, default in asdict(Rules()).items():
        parser.add_argument("--"+name.replace("_", "-"), type=type(default), default=default)
    args = parser.parse_args()
    rules = Rules(**{k: vars(args)[k] for k in asdict(Rules())})
    folder = args.out
    folder.mkdir(parents=True, exist_ok=True)
    if args.video.resolve() == (folder/"annotated.mp4").resolve():
        parser.error("Use a different output directory to avoid overwriting the source.")
    play = read_intervals(args.play) if args.play else None
    if args.cache:
        data = json.loads(args.cache.read_text())
        if digest(args.video) != data["source_sha256"]:
            parser.error("Detection cache belongs to another video.")
        if args.cache.resolve() != (folder/"detections.json").resolve():
            write_json(folder/"detections.json", data)
    else:
        data = detect(args.video, folder/"detections.json", args.weights, args.size, args.device, args.close_model)
    rows = data.pop("frames")
    start = time.perf_counter()
    width = track(args.video, rows, play, args.cut)
    centers = assign_teams(rows, args.kits, args.keepers)
    if centers is None:
        print("No distinct team colors. Use --kits with two different RGB colors.")
    ball_path(rows, rules, width)
    assign(rows, rules)
    processing = time.perf_counter() - start
    summary = dict(source=args.video.name, frame_count=len(rows), detector=data,
                   hardware=f"{platform.system()} {platform.machine()}", rules=asdict(rules),
                   manual_cuts=args.cut, cut_frames=[i for i, r in enumerate(rows) if r["cut"]],
                   kit_rgb=args.kits, keeper_rgb=args.keepers, team_centers=centers,
                   play_intervals=play, track_count=len({p["id"] for r in rows for p in r["actors"]}),
                   ball_frames=dict(Counter(r["ball"][3] if r["ball"] else "missing"
                                            for r in rows if r["eligible"])),
                   frame_reasons=dict(Counter(r["reason"] for r in rows)),
                   detection_fps=len(rows)/data["detection_seconds"],
                   analysis_fps=len(rows)/(data["detection_seconds"] + processing),
                   proposed=totals(rows), baseline=totals(rows, "baseline"))
    export(rows, folder)
    write_json(folder/"summary.json", summary)
    if args.labels:
        write_json(folder/"evaluation.json", evaluate(rows, read_intervals(args.labels, labeled=True)))
    if not args.no_video:
        render(args.video, rows, folder/"annotated.mp4")
    print(json.dumps(summary["proposed"], indent=2))
    print(f"Saved results to {folder}")


if __name__ == "__main__":
    main()
