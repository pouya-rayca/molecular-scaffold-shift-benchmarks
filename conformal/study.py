"""Paired Monte Carlo audit of group coverage under two distinct shifts."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from math import ceil, sqrt

import numpy as np

from .calibration import SeriesCalibration


@dataclass(frozen=True)
class Trial:
    rare: bool
    bounded: bool
    all_in: bool
    row_fraction: float
    width: float


def _summarize(rows: list[Trial]) -> dict:
    covered = sum(x.all_in for x in rows)
    n = len(rows)
    p = covered / n
    # Wilson score interval for one independent Bernoulli trial per repetition.
    z = 1.959963984540054
    midpoint = (p + z * z / (2 * n)) / (1 + z * z / n)
    error = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    bounded = [row for row in rows if row.bounded]
    rare = [row for row in rows if row.rare]
    return {
        "whole_series": p,
        "monte_carlo_95": [max(0.0, midpoint - error), min(1.0, midpoint + error)],
        "mean_within_series": sum(x.row_fraction for x in rows) / n,
        "rare_series": sum(x.all_in for x in rare) / len(rare) if rare else None,
        "rare_trials": len(rare),
        "unbounded_fraction": 1 - len(bounded) / n,
        "mean_finite_width": sum(x.width for x in bounded) / len(bounded)
        if bounded
        else None,
    }


def _residuals(rare, latent, innovations):
    """Residuals share one group effect. Rare groups are larger and noisier."""
    return (1 + 1.8 * rare[:, None]) * (0.7 * latent[:, None] + 0.55 * innovations)


def _trial(errors, radius, rare):
    hits = np.abs(errors) <= radius
    return Trial(
        bool(rare),
        bool(np.isfinite(radius)),
        bool(hits.all()),
        float(hits.mean()),
        float(2 * radius),
    )


def study(*, seed=2026, repeats=1200, calibration_count=79, alpha=0.1):
    """Draw independent calibration sets and one unseen series per repetition.

    Across scenarios the calibration samples and random innovations are coupled.
    The covariate-only scenario preserves the type-conditional residual law.
    """
    if (
        type(repeats) is not int
        or repeats < 1
        or type(calibration_count) is not int
        or calibration_count < 1
    ):
        raise ValueError("need positive counts for repetitions and calibration groups")
    if not 0 < alpha < 1:
        raise ValueError("alpha must be in (0,1)")
    rng = np.random.default_rng(seed)
    regimes = {
        "exchangeable": (0.2, 0.0),
        "mixture_shift": (0.7, 0.0),
        "conditional_shift": (0.7, 3.0),
    }
    outcomes = {r: {"pooled": [], "series": [], "weighted_series": []} for r in regimes}
    effective = []
    for _ in range(repeats):
        rare = rng.random(calibration_count) < 0.2
        residuals = np.abs(
            _residuals(
                rare,
                rng.normal(size=calibration_count),
                rng.normal(size=(calibration_count, 6)),
            )
        )
        mask = np.arange(6) < np.where(rare, 6, 3)[:, None]
        maxima = np.where(mask, residuals, 0).max(axis=1)
        pooled = residuals[mask]
        # Deliberately naive comparator that treats members as independent.
        rank = ceil((len(pooled) + 1) * (1 - Fraction(str(alpha))))
        naive = np.sort(pooled)[rank - 1] if rank <= len(pooled) else np.inf
        unweighted = SeriesCalibration(maxima).radius(alpha).value
        # The exact density ratios are 0.7/0.2 and 0.3/0.8.
        oracle = SeriesCalibration(maxima, np.where(rare, 3.5, 0.375))
        effective.append(oracle.effective_groups)
        draw = rng.random()
        shared = rng.normal(size=1)
        individual = rng.normal(size=(1, 6))
        for regime, (mix, bias) in regimes.items():
            novel = draw < mix
            errors = _residuals(np.array([novel]), shared, individual)[
                0, : 6 if novel else 3
            ]
            if novel:
                errors = errors + bias
            adjusted = (
                unweighted
                if mix == 0.2
                else oracle.radius(alpha, 3.5 if novel else 0.375).value
            )
            for method, radius in zip(
                ("pooled", "series", "weighted_series"),
                (naive, unweighted, adjusted),
                strict=True,
            ):
                outcomes[regime][method].append(_trial(errors, radius, novel))
    summary = {}
    for regime, methods in outcomes.items():
        by_method = {name: _summarize(samples) for name, samples in methods.items()}
        differences = np.array(
            [
                int(a.all_in) - int(b.all_in)
                for a, b in zip(
                    methods["weighted_series"], methods["series"], strict=True
                )
            ]
        )
        summary[regime] = {
            "methods": by_method,
            "paired_coverage_gain": float(differences.mean()),
            "paired_gain_mcse": float(differences.std(ddof=1) / sqrt(repeats))
            if repeats > 1
            else None,
        }
    return {
        "seed": seed,
        "repeats": repeats,
        "alpha": alpha,
        "calibration_count": calibration_count,
        "mean_shifted_effective_groups": float(np.mean(effective)),
        "scenarios": summary,
    }
