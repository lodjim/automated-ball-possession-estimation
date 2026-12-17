import pytest

from abpef.possession import (Rules, assign, ball_path, candidate, evaluate, read_intervals,
                             totals)


def actor(i=1, x=50, h=100, team="A", role="player", conf=.9):
    return dict(id=i, role=role, team=team, conf=conf, box=[x-10, 100-h, x+10, 100])


def row(t, ball=True, eligible=True, cut=False):
    return dict(t=t, duration=.05, ball=(50, 100) if ball else None,
                actors=[actor()], eligible=eligible, cut=cut,
                boxes=[[48, 98, 52, 102, .8, 0]] if ball else [])


def test_proposal_example_and_exclusions():
    rows = [dict(team=k, duration=v) for k, v in zip(["A", "B", "unknown", "excluded"], [60, 40, 20, 30])]
    r = totals(rows)
    assert r["possession_pct"] == {"A": 60, "B": 40}
    assert r["coverage_pct"] == pytest.approx(83.3333)
    assert r["eligible_seconds"] == 120
    assert totals(rows[2:])["possession_pct"]["A"] is None
    assert totals(rows[3:])["coverage_pct"] is None


def test_elapsed_time_not_frame_count():
    r = totals([dict(team="A", duration=.02), dict(team="B", duration=.08)])
    assert r["possession_pct"]["A"] == 20


def test_scale_ambiguity_and_ineligible_actors():
    people = [actor(1, x=60, h=20), actor(2, x=75, h=100, team="B")]
    assert candidate(people, (50, 100), Rules())[0] == (2, "B")
    assert candidate(people, (50, 100), Rules(), True)[0] == (1, "A")
    assert candidate([actor(), actor(2, x=56)], (50, 100), Rules())[1] == "contested"
    assert candidate([actor()], (50, 10), Rules())[1] == "out of reach"
    assert candidate([actor(role="referee"), actor(conf=.1)], (50, 100), Rules())[0] is None
    assert candidate([actor(team=None)], (50, 100), Rules())[0] is None


def test_temporal_evidence_does_not_carry_over():
    rows = [row(i/20) for i in range(10)]
    for r in rows[3:]:
        r["actors"] = [actor(2, team="B")]
    rows[6]["cut"] = True
    rows[7]["eligible"] = False
    rows[8]["ball"] = None
    assign(rows, Rules())
    assert [r["team"] for r in rows] == ["A", "A", "A", "B", "B",
                                        "B", "unknown", "excluded", "unknown", "unknown"]


def test_ball_gap_and_confidence_guards():
    rows = [row(0), row(.05, False), row(.1)]
    rows[-1]["boxes"][0][0:4] = [58, 98, 62, 102]
    ball_path(rows, Rules(), 1280)
    assert rows[1]["ball"] == (55, 100, .8, "interpolated")
    for key, val in [("cut", True), ("eligible", False)]:
        rows = [row(0), row(.05, False), row(.1)]
        rows[1][key] = val
        ball_path(rows, Rules(), 1280)
        assert rows[1]["ball"] is None
    rows = [row(0), row(.05, False), row(.4)]
    ball_path(rows, Rules(), 1280)
    assert rows[1]["ball"] is None
    rows = [row(0), row(.05, False), row(.1)]
    rows[2]["boxes"][0][4] = .2
    ball_path(rows, Rules(), 1280)
    assert rows[1]["ball"] is None
    rows[2]["boxes"][0] = [900, 80, 910, 90, .8, 0]
    ball_path(rows, Rules(), 1280)
    assert rows[2]["ball"] is None


def test_reference_alignment_and_scoring(tmp_path):
    ref = tmp_path/"labels.csv"
    ref.write_text("start,end,label\n0,1,A\n1,2,B\n2,3,unknown\n3,4,excluded\n")
    intervals = read_intervals(ref, labeled=True)
    rows = [dict(t=a, duration=1, team=k, baseline="excluded" if a == 3 else "unknown",
                 eligible=a != 3) for a, b, k in intervals]
    result = evaluate(rows, intervals)
    assert result["proposed"]["macro_f1"] == 1
    assert result["baseline"]["absolute_error_pp"]["B"] is None
    with pytest.raises(ValueError):
        evaluate(rows, intervals[:-1])
    ref.write_text("start,end,label\n0,2,A\n1,3,B\n")
    with pytest.raises(ValueError):
        read_intervals(ref, labeled=True)
