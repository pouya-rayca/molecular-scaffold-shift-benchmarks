import json
from pathlib import Path

import numpy as np
import pytest

from conformal import evaluate
from conformal.regression import KernelFit, partition
from conformal.study import study


@pytest.fixture
def case():
    return json.loads((Path(__file__).parents[2] / "examples/input.json").read_text())


def test_holdout_blindness(case):
    opts = {"alpha": 0.5, "ridge_grid": [0.01, 0.1, 1.0]}
    first = evaluate(case, **opts)
    for row in first["test_rows"]:
        case["y"][row["row"]] += 1000
    second = evaluate(case, **opts)
    for key in ["tuning", "selected_ridge", "calibration_maxima", "normalized_radius"]:
        assert first[key] == second[key]
    for a, b in zip(first["test_rows"], second["test_rows"], strict=True):
        assert a["lower"] == b["lower"]
        assert a["upper"] == b["upper"]
        assert not b["covered"]


def test_ridge_tuning_does_not_read_calibration(case):
    from scaffoldshift.model import encode

    grid = [0.01, 0.1, 1.0]
    a = evaluate(case, ridge_grid=grid)
    _, groups = encode(case["smiles"])
    for i, group in enumerate(groups):
        if group in a["calibration_maxima"]:
            case["y"][i] += 500
    b = evaluate(case, ridge_grid=grid)
    assert a["calibration_maxima"] != b["calibration_maxima"]
    assert a["tuning"] == b["tuning"]


def test_permuting_rows_preserves_partition(case):
    first = evaluate(case, alpha=0.5)
    for name in ("smiles", "y"):
        case[name].reverse()
    second = evaluate(case, alpha=0.5)
    assert first["training_scaffolds"] == second["training_scaffolds"]
    assert second["normalized_radius"] == pytest.approx(first["normalized_radius"])


def test_fixture_too_small(case):
    r = evaluate(case)
    assert not r["bounded"] and r["mean_width"] is None
    assert all(x["lower"] is None and x["upper"] is None for x in r["test_rows"])
    json.dumps(r, allow_nan=False)


def test_reference_inverse():
    gram = np.array([[1.0, 0.6], [0.6, 1.0]])
    test = np.array([[0.4, 0.1], [0.3, 0.5]])
    y = np.array([1.0, -2.0])
    inv = np.linalg.inv(gram + np.eye(2) * 0.2)
    mu, s = KernelFit.fit(gram, y, 0.2).predict(test, 0.1)
    assert np.allclose(mu, y.mean() + test @ inv @ (y - y.mean()))
    assert np.allclose(s**2, 1.01 - np.diag(test @ inv @ test.T))


def test_split_too_small():
    with pytest.raises(ValueError):
        partition(np.array(["a", "a", "b"]), 19, None, None)


def test_shift_simulation_is_paired_and_reproducible():
    a = study(repeats=32, calibration_count=24)
    assert a == study(repeats=32, calibration_count=24)
    scenarios = a["scenarios"]
    assert scenarios["exchangeable"]["paired_coverage_gain"] == 0
    assert scenarios["mixture_shift"]["paired_coverage_gain"] > 0
    for name in ("pooled", "series", "weighted_series"):
        m = scenarios["mixture_shift"]["methods"][name]
        d = scenarios["conditional_shift"]["methods"][name]
        assert m["rare_trials"] == d["rare_trials"]
        assert m["mean_finite_width"] == d["mean_finite_width"]


def test_all_unbounded_trial_json():
    results = study(calibration_count=1, repeats=1)
    w = results["scenarios"]["exchangeable"]["methods"]["series"]
    assert w["mean_finite_width"] is None and w["unbounded_fraction"] == 1.0
    json.dumps(results, allow_nan=False)
