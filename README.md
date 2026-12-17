# Automated Ball Possession Estimation in Football (ABPEF)

ABPEF estimates which team controls the ball in a single-camera football clip. It turns a video into a per-team possession split, a coverage figure, an annotated video and a per-frame audit trail.

Built for **CS 4814: Computer Vision & Image Processing** (Dr. M. Guindo), DAUST, December 2026, by Djim Momar Lo.

## How it works

The pipeline runs in five stages. Both possession methods share stages 1–4.

1. **Detection.** [YOLO11](https://docs.ultralytics.com/models/yolo11/) finds players and the ball. An optional [football-specific model](https://huggingface.co/boxerab/gst-python-ml-football) labels goalkeepers and referees. For close camera views it runs on a downscaled, green-padded frame so players match its training scale.
2. **Tracking.** [ByteTrack](https://arxiv.org/abs/2110.06864) links detections over time. A median optical-flow shift cancels camera pans, and a colour-histogram test resets IDs at scene cuts.
3. **Team assignment.** K-means (k = 2) clusters each track's upper-torso colour, with hue treated as an angle and weighted by saturation. A rolling vote stabilises each label. Referees are excluded.
4. **Ball trajectory.** Each new ball position must lie near the last one. Short gaps (up to 0.2 s) between confident observations are interpolated.
5. **Possession decision.** Two rules are compared:
   - **Baseline:** the team of the nearest foot point to the ball, in pixels.
   - **Proposed:** the ball-to-foot distance divided by the player's box height must be at most 0.55, lead the runner-up by at least 0.10, and hold for the same player and team for 3 consecutive frames. Otherwise the frame is **unknown**.

Possession share is `A / (A + B)` over assigned time. Coverage is `(A + B) / eligible time`. Always read the two together.

## Pilot results

On a 15-second, 300-frame clip from the 2018 FIFA U-17 Women's World Cup (New Zealand vs Canada; [clip 24](https://commons.wikimedia.org/wiki/File:2018_FIFA_U-17_Women%27s_World_Cup_-_New_Zealand_vs_Canada_-_24.webm) and [clip 26](https://commons.wikimedia.org/wiki/File:2018_FIFA_U-17_Women%27s_World_Cup_-_New_Zealand_vs_Canada_-_26.webm), CC BY-SA 4.0 on Wikimedia Commons):

| Method | Canada (A) | New Zealand (B) | Coverage | Macro F1 | Error per team |
|---|---:|---:|---:|---:|---:|
| Visual reference | 50.70% | 49.30% | 53.79% | — | — |
| Nearest player (baseline) | 44.59% | 55.41% | 84.09% | 0.625 | 6.11 pp |
| Proposed | 40.54% | 59.46% | 42.05% | 0.846 | 10.16 pp |

The proposed rule makes much better frame-level decisions but misses more control time, so its split is further off. Neither method met the target of at most 5 pp error with at least 80% coverage. These numbers come from a single development clip with one annotator. They do not measure accuracy on unseen matches.

On four hand-labelled frames, detection reached mAP@0.50 = 0.950, identity tracking IDF1 = 0.941 and team accuracy = 81%. The combined detectors ran at about 2 fps on an Apple-silicon CPU.

## Installation

Requires Python 3.13.

```sh
git clone https://github.com/lodjim/automated-ball-possession-estimation.git
cd automated-ball-possession-estimation
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Model weights are not stored in this repository. On first use, the football model is downloaded from its pinned Hugging Face revision and checked against a SHA-256 hash. Ultralytics downloads `yolo11n.pt` automatically when you pass it by name. Load only PyTorch checkpoints you trust.

## Usage

Run the pipeline on your own clip:

```sh
python -m abpef match.mp4 --out runs/game
```

For close camera views, add the general detector:

```sh
python -m abpef match.mp4 --close-model yolo11n.pt --out runs/game
```

To use your own fine-tuned Ultralytics detector, pass `--weights best.pt --size 1280`. The default ONNX model takes a 640-pixel square input and runs on CPU. A PyTorch detector also accepts `--device mps` or `--device 0`.

Run `python -m abpef --help` for every option.

### Main options

| Option | Purpose |
|---|---|
| `--play play.csv` | Live-play intervals as sorted, non-overlapping `start,end` rows in seconds. Time outside them is excluded. Without it, the whole clip counts as live. |
| `--cut 6 --cut 19.5` | Force tracker resets at known camera cuts, useful when two shots look alike. |
| `--kits C51D38 F4F4F4` | Pin team colours (hex RGB, A then B) instead of letting K-means decide. |
| `--keepers 44B350 8844AD` | Goalkeeper colours in the same A/B order. Keepers stay unassigned without them. |
| `--labels labels.csv` | Reference `start,end,label` rows (`A`, `B`, `unknown`, `excluded`) for scoring. |
| `--cache detections.json` | Reuse saved detections for the same video, to re-tune without running the detectors. |
| `--radius`, `--margin`, `--confirm`, `--gap`, `--ball-conf`, `--player-conf` | Thresholds of the proposed rule. Tune them on separate validation matches. |
| `--no-video` | Skip rendering the annotated video. |

### Component metrics and plots

```sh
python -m abpef.metrics runs/game objects.csv   # mAP, IDF1 and team accuracy on labelled frames
python -m abpef.plot runs/game labels.csv       # timeline of reference vs both methods
```

`objects.csv` needs fully labelled sample frames with zero-based frame numbers, persistent IDs and absolute pixel boxes.

## Outputs

Each run folder contains:

| File | Contents |
|---|---|
| `annotated.mp4` | Player IDs by team, the controller and ball in gold, interpolated ball positions, and running possession and coverage. |
| `frames.csv` | Per frame: time, play mask, cut, team, owner, decision reason, baseline decision and ball position. |
| `tracks.csv` | Per frame and actor: ID, role, team, confidence and box. |
| `summary.json` | Model hashes, parameters, timings, track and ball counts, and possession for both methods. |
| `detections.json` | Raw boxes (`x1, y1, x2, y2, confidence, class`; classes 0–3 = ball, goalkeeper, player, referee). Reusable with `--cache`. |
| `evaluation.json` | With `--labels`: confusion matrices, F1 scores and absolute possession error. |

## Project layout

```
abpef/
  __main__.py     command-line entry point
  detection.py    YOLO inference, two-model fusion, model download and hash checks
  tracking.py     ByteTrack, optical-flow compensation, cut detection, team clustering
  possession.py   ball trajectory, baseline and proposed rules, timing and scoring
  render.py       annotated H.264 video
  metrics.py      detection, identity and team metrics
  plot.py         possession timeline figure
tests/            unit tests (pytest)
```

## Tests

```sh
python -m pytest -q
```

The end-to-end replay test needs the pilot clip and its saved outputs, which are not in this repository; it is skipped when they are absent.

## Limitations

- Evaluated on one short clip that was also used to tune the pipeline, labelled by one person.
- The 2D foot-point proxy can be fooled by a ball in flight, a goalkeeper holding the ball, occlusion or a nearby opponent.
- Track IDs still fragment, so the track count is not a player count.
- About 2 fps on CPU with both detectors; not real time.

A full study would use wide-angle footage such as [SoccerNet Tracking](https://www.soccer-net.org/tasks/tracking), split by match, with independent annotators and a held-out test set.

## Acknowledgements

- [Ultralytics YOLO11](https://docs.ultralytics.com/models/yolo11/) and the [gst-python-ml football model](https://huggingface.co/boxerab/gst-python-ml-football). Both have their own licences; check the model cards and the [Ultralytics licence](https://www.ultralytics.com/license) before redistributing.
- [ByteTrack](https://arxiv.org/abs/2110.06864): Zhang et al., ECCV 2022.
- Match footage by NaBUru38 on Wikimedia Commons, CC BY-SA 4.0.
