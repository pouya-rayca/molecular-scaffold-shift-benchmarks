"""Separate scaffold exclusion from training size with matched controls."""

import json

import numpy as np

from .model import encode, predict


def matched_control(smiles, y, ridge, repeats, seed):
    kernel, groups = encode(smiles)
    y = np.asarray(y, dtype=float)
    held, _ = predict(kernel, y, groups, ridge)
    rng = np.random.default_rng(seed)
    rows = []
    for i, group in enumerate(groups):
        count = int((groups != group).sum())
        errors = []
        same = []
        candidates = np.delete(np.arange(len(y)), i)
        for _ in range(repeats):
            train = rng.choice(candidates, count, replace=False)
            same.append(bool((groups[train] == group).any()))
            gram = kernel[np.ix_(train, train)] + np.eye(count) * ridge
            base = y[train].mean()
            alpha = np.linalg.solve(gram, y[train] - base)
            errors.append(abs(y[i] - base - kernel[i, train] @ alpha))
        rows.append(
            {
                "training_size": count,
                "peer_fraction": float(np.mean(same)),
                "control_mae": float(np.mean(errors)),
                "held_error": float(abs(y[i] - held[i])),
            }
        )
    return {
        "matched_gap": float(
            np.mean([r["held_error"] - r["control_mae"] for r in rows])
        ),
        "per_molecule": rows,
    }


def experiment():
    rings = ["c1ccccc1", "c1ccncc1", "C1CCCCC1", "c1ccsc1", "C1CCOCC1"]
    prefixes = ["F", "C", "O", "N"]
    molecules = [p + r for r in rings for p in prefixes]
    target = [
        base + effect
        for base in [0, 0.9, -0.6, 0.5, -0.3]
        for effect in [0.2, 0.4, -0.2, -0.4]
    ]
    return matched_control(molecules, target, 0.1, 100, 47)


if __name__ == "__main__":
    print(json.dumps(experiment(), sort_keys=True, allow_nan=False, indent=2))
