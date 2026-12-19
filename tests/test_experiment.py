import pytest

from scaffoldshift.experiment import matched_control


def test_controls_exclude_self():
    r = matched_control(["CC", "CCC", "c1ccccc1"], [1, 2, 4], 0.1, 10, 1)
    last = r["per_molecule"][-1]
    assert last["peer_fraction"] == 0
    assert last["control_mae"] == pytest.approx(last["held_error"])
    assert r["per_molecule"][0]["training_size"] == 1
