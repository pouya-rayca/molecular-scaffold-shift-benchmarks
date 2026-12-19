"""Weighted split conformal calibration with one score per series.

Scores are real-valued. Only rank calculations use rational arithmetic so
that a decimal alpha exactly on a finite-sample boundary is reproducible.
"""

from __future__ import annotations

import math
from bisect import bisect_left
from collections.abc import Iterable
from dataclasses import dataclass
from fractions import Fraction
from itertools import accumulate


def _positive(value: float, name: str) -> Fraction:
    if isinstance(value, bool) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be finite and positive")
    return Fraction(str(value))


@dataclass(frozen=True)
class Radius:
    """The normalized half-width and mass assigned to a hypothetical test score."""

    value: float
    test_mass: float
    calibration_count: int

    @property
    def bounded(self) -> bool:
        return math.isfinite(self.value)

    def interval(self, prediction: float, scale: float = 1.0) -> tuple[float, float]:
        if not math.isfinite(prediction) or not math.isfinite(scale) or scale <= 0:
            raise ValueError("need a finite prediction and finite positive scale")
        half_width = self.value * scale
        return prediction - half_width, prediction + half_width


class SeriesCalibration:
    """Fit a score distribution over exchangeable groups.

    One observation represents one complete series. A likelihood ratio is
    attached to each series once, irrespective of how many members it has.
    """

    def __init__(
        self, scores: Iterable[float], ratios: Iterable[float] | None = None
    ) -> None:
        values = tuple(scores)
        if not values or any(not math.isfinite(s) or s < 0 for s in values):
            raise ValueError("need finite nonnegative scores and at least one group")
        weights = (1,) * len(values) if ratios is None else tuple(ratios)
        pairs = sorted(
            (s, _positive(w, "ratio")) for s, w in zip(values, weights, strict=True)
        )
        self._scores = tuple(float(s) for s, _ in pairs)
        self._cumulative = tuple(accumulate(w for _, w in pairs))
        self._total = self._cumulative[-1]
        self.effective_groups = float(self._total**2 / sum(w * w for _, w in pairs))

    def radius(self, alpha: float, test_ratio: float = 1.0) -> Radius:
        """Left-continuous quantile after appending the test mass at infinity."""
        error = _positive(alpha, "alpha")
        if error >= 1:
            raise ValueError("alpha must be strictly less than one")
        weight = _positive(test_ratio, "test ratio")
        total = self._total + weight
        threshold = (1 - error) * total
        index = bisect_left(self._cumulative, threshold)
        score = math.inf if index == len(self._scores) else self._scores[index]
        return Radius(score, float(weight / total), len(self._scores))
