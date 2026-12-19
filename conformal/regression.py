"""Train-only molecular kernel regression and held-out group evaluation."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from scaffoldshift.model import encode

from .calibration import SeriesCalibration


@dataclass(frozen=True)
class Split:
    train: np.ndarray
    calibration: np.ndarray
    test: np.ndarray


def partition(
    groups: np.ndarray, seed: int, n_calibration: int | None, n_test: int | None
) -> Split:
    """Choose whole scaffolds by name, independently of labels and row order."""
    labels = np.unique(groups)
    count = len(labels)
    n_test = max(1, count // 5) if n_test is None else n_test
    n_calibration = max(1, count // 3) if n_calibration is None else n_calibration
    if (
        type(n_test) is not int
        or type(n_calibration) is not int
        or min(n_test, n_calibration) < 1
        or n_test + n_calibration >= count
    ):
        raise ValueError("need nonempty train, calibration and test scaffolds")
    permutation = np.random.default_rng(seed).permutation(labels)
    test = np.isin(groups, permutation[:n_test])
    cal = np.isin(groups, permutation[n_test : n_test + n_calibration])
    return Split(~(test | cal), cal, test)


@dataclass(frozen=True)
class KernelFit:
    """State derived solely from training features and responses."""

    center: float
    cholesky: np.ndarray
    alpha: np.ndarray

    @classmethod
    def fit(cls, gram, response, ridge):
        center = float(response.mean())
        chol = np.linalg.cholesky(gram + ridge * np.eye(len(gram)))
        alpha = np.linalg.solve(chol.T, np.linalg.solve(chol, response - center))
        return cls(center, chol, alpha)

    def predict(self, cross: np.ndarray, floor: float) -> tuple[np.ndarray, np.ndarray]:
        """Scale by regularized kernel novelty, assuming unit self-similarity."""
        projection = np.linalg.solve(self.cholesky, cross.T)
        novelty = np.maximum(0, 1 - np.sum(projection**2, axis=0))
        return self.center + cross @ self.alpha, np.sqrt(floor**2 + novelty)


def choose_ridge(gram, responses, groups, grid):
    """Minimize mean per-scaffold absolute error on training scaffolds."""
    grid = sorted({float(x) for x in grid})
    if not grid or not np.isfinite(grid).all() or grid[0] <= 0:
        raise ValueError("ridge grid must contain finite positive values")
    if len(grid) == 1:
        return grid[0], []
    if len(np.unique(groups)) < 2:
        raise ValueError("tuning requires at least two training scaffolds")
    profile = []
    for penalty in grid:
        fold_errors = []
        for held in np.unique(groups):
            test = groups == held
            train = ~test
            fit = KernelFit.fit(gram[np.ix_(train, train)], responses[train], penalty)
            predictions = fit.center + gram[np.ix_(test, train)] @ fit.alpha
            fold_errors.append(float(np.abs(predictions - responses[test]).mean()))
        profile.append({"ridge": penalty, "macro_mae": float(np.mean(fold_errors))})
    minimum = min(row["macro_mae"] for row in profile)
    # Sorted grid makes the smallest penalty win near-ties across BLAS versions.
    best = next(
        row
        for row in profile
        if np.isclose(row["macro_mae"], minimum, atol=1e-12, rtol=1e-12)
    )
    return best["ridge"], profile


def _summarize_test(groups, observed, predicted, scales, indices, radius):
    records = []
    for idx, label, y, mu, scale in zip(
        indices, groups, observed, predicted, scales, strict=True
    ):
        low, high = radius.interval(float(mu), float(scale))
        records.append(
            {
                "row": int(idx),
                "scaffold": str(label),
                "prediction": float(mu),
                "scale": float(scale),
                "observed": float(y),
                "lower": low if radius.bounded else None,
                "upper": high if radius.bounded else None,
                "covered": bool(low <= y <= high),
            }
        )
    series = {}
    for key in np.unique(groups):
        covered = [r["covered"] for r in records if r["scaffold"] == key]
        series[str(key)] = {
            "count": len(covered),
            "all_covered": all(covered),
            "row_fraction": sum(covered) / len(covered),
        }
    return {
        "test_rows": records,
        "test_series": series,
        "series_coverage": sum(s["all_covered"] for s in series.values()) / len(series),
        "row_coverage": sum(r["covered"] for r in records) / len(records),
        "mean_width": float(2 * radius.value * scales.mean())
        if radius.bounded
        else None,
    }


def evaluate(
    data: dict,
    *,
    seed=19,
    alpha=0.1,
    n_calibration=None,
    n_test=None,
    ridge_grid=None,
    floor=0.1,
):
    """Fit once, calibrate once, then evaluate on untouched scaffold groups."""
    kernel, groups = encode(data["smiles"])
    y = np.asarray(data["y"], dtype=float)
    if y.shape != groups.shape or not np.isfinite(y).all():
        raise ValueError("supply one finite response per structure")
    if not np.isfinite(floor) or not 0 < floor <= 1:
        raise ValueError("scale floor must lie in (0,1]")
    split = partition(groups, seed, n_calibration, n_test)
    train, cal, test = split.train, split.calibration, split.test
    gram = kernel[np.ix_(train, train)]
    grid = [data.get("ridge", 0.1)] if ridge_grid is None else ridge_grid
    penalty, profile = choose_ridge(gram, y[train], groups[train], grid)
    model = KernelFit.fit(gram, y[train], penalty)
    mu, scale = model.predict(kernel[np.ix_(cal, train)], floor)
    scores = np.abs(y[cal] - mu) / scale
    maxima = {
        str(g): float(scores[groups[cal] == g].max()) for g in np.unique(groups[cal])
    }
    radius = SeriesCalibration(maxima.values()).radius(alpha)
    # Test responses first enter the computation in the reporting function.
    test_mean, test_scale = model.predict(kernel[np.ix_(test, train)], floor)
    metrics = _summarize_test(
        groups[test], y[test], test_mean, test_scale, np.flatnonzero(test), radius
    )
    return {
        "seed": seed,
        "alpha": alpha,
        "scale_floor": floor,
        "training_scaffolds": np.unique(groups[train]).tolist(),
        "selected_ridge": penalty,
        "tuning": profile,
        "calibration_maxima": maxima,
        "smallest_bounded_alpha": 1 / (1 + len(maxima)),
        "bounded": radius.bounded,
        "normalized_radius": radius.value if radius.bounded else None,
        **metrics,
    }
