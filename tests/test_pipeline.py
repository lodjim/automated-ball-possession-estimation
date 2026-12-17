import csv
import json
from pathlib import Path

import av
import pytest

from abpef.detection import digest, roles_for_close_view
from abpef.possession import Rules, assign, ball_path, read_intervals, totals
from abpef.tracking import assign_teams, from_rgb, track


def test_role_matching_and_color_votes():
    person = [10, 0, 30, 90, .9, 2]
    assert roles_for_close_view([person], [[11, 0, 30, 90, .8, 3]])[0][5] == 3
    rows = [dict(eligible=True, actors=[
        dict(role="player", id=1, conf=.9, feature=from_rgb("dd1111" if i < 3 else "ffffff")),
        dict(role="player", id=2, conf=.9, feature=from_rgb("ffffff")),
        dict(role="goalkeeper", id=3, conf=.9, feature=from_rgb("00aa00")),
        dict(role="referee", id=4, conf=.9, feature=None, team=None)]) for i in range(4)]
    assert assign_teams(rows, keepers=["00aa00", "1122cc"]) is not None
    assert [p["team"] for p in rows[-1]["actors"]] == ["A", "B", "A", None]


DEMO_FILES = ["examples/match.mp4", "examples/play.csv", "demo/detections.json",
              "demo/summary.json", "demo/annotated.mp4", "demo/frames.csv"]


@pytest.mark.skipif(not all(Path(p).exists() for p in DEMO_FILES),
                    reason="pilot clip and saved demo outputs are not included in the repository")
def test_checked_in_demo_replays_offline():
    source = Path("examples/match.mp4")
    cache = json.loads(Path("demo/detections.json").read_text())
    assert cache["source_sha256"] == digest(source)
    rows = cache["frames"]
    width = track(source, rows, read_intervals(Path("examples/play.csv")), [6])
    assert rows[120]["cut"]
    ids = lambda part: {p["id"] for r in part for p in r["actors"]}
    assert ids(rows[:120]).isdisjoint(ids(rows[120:]))
    assign_teams(rows)
    ball_path(rows, Rules(), width)
    assign(rows, Rules())
    stats = totals(rows)
    assert stats["eligible_seconds"] == 13.2
    assert 0 < stats["coverage_pct"] < 100
    assert stats == json.loads(Path("demo/summary.json").read_text())["proposed"]
    with av.open("demo/annotated.mp4") as video:
        times = [frame.time for frame in video.decode(video=0)]
        assert times == pytest.approx([row["t"] for row in rows])
    with open("demo/frames.csv") as f:
        assert [r["team"] for r in csv.DictReader(f)] == [r["team"] for r in rows]
