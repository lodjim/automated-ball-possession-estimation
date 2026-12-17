import pytest

from abpef.metrics import ap, identity_scores


def test_ap_and_duplicate_penalty():
    truth = [dict(frame=0, box=[0, 0, 20, 20])]
    predictions = [(0, [0, 0, 20, 20, .9]), (0, [0, 0, 20, 20, .8])]
    assert ap(truth, predictions, .5) == (1, .5, 1)
    assert ap(truth, [], .5) == (0, 0, 0)


def test_identity_switch_is_penalized():
    ref = [dict(id="a", frame=i, box=[0, 0, 20, 20], role="player", team="B") for i in range(2)]
    predicted = [dict(r, id=str(i), team="A" if i else "B") for i, r in enumerate(ref)]
    outcome = identity_scores(ref, predicted)
    assert outcome["idf1"] == pytest.approx(.5)
    assert outcome["team_accuracy"] == pytest.approx(.5)
    assert identity_scores(ref, [])["idf1"] == 0
