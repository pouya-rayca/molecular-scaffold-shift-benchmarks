"""Finite conditional checks against enumeration of every possible test index."""

from fractions import Fraction
from itertools import product
from math import inf

import pytest

from conformal import SeriesCalibration


@pytest.mark.parametrize("alpha", [0.1, 0.25, 0.5, 0.75])
def test_conditional_miscoverage_bound(alpha):
    # Condition on an unordered bag of complete series. The probability of
    # index i being the target draw is proportional to its likelihood ratio.
    # Enumerating choices directly catches omissions of the test mass.
    weights = (1, 2, 3, 7)
    for bag in product((0.0, 1.0, 2.0), repeat=len(weights)):
        failed_mass = 0
        for i, score in enumerate(bag):
            fit = SeriesCalibration(
                bag[:i] + bag[i + 1 :], weights[:i] + weights[i + 1 :]
            )
            radius = fit.radius(alpha, weights[i])
            if score > radius.value:
                failed_mass += weights[i]
        assert Fraction(failed_mass, sum(weights)) <= Fraction(str(alpha))


def test_decimal_boundary():
    fit = SeriesCalibration(range(9), [0.1] * 9)
    assert fit.radius(0.1, 0.1).value == 8
    assert fit.radius(0.099999, 0.1).value == inf
    assert fit.radius(0.1, 0.100001).value == inf


def test_infinity_is_not_truncated():
    radius = SeriesCalibration([0.2, 0.3]).radius(0.1)
    assert not radius.bounded
    assert radius.interval(-1.0, 1e-8) == (-inf, inf)


def test_weight_scale_invariance():
    a = SeriesCalibration([3.0, 1.0, 2.0], [1, 2, 3])
    b = SeriesCalibration([3.0, 1.0, 2.0], [0.1, 0.2, 0.3])
    assert a.radius(0.4, 2) == b.radius(0.4, 0.2)
    assert a.effective_groups == pytest.approx(36 / 14)


@pytest.mark.parametrize("bad", [0, -1, inf, float("nan"), False])
def test_invalid_weight(bad):
    with pytest.raises(ValueError):
        SeriesCalibration([1], [bad])


@pytest.mark.parametrize("bad", [[], [-0.1], [float("nan")], [inf]])
def test_invalid_score(bad):
    with pytest.raises(ValueError):
        SeriesCalibration(bad)


def test_truncated_weights_rejected():
    with pytest.raises(ValueError):
        SeriesCalibration([1, 2], [1])
