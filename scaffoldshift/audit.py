"""Leave one molecule out at a time and pair its absolute error with the corresponding scaffold-held-out error. A positive gap means the scaffold split was harder. The training sizes also change, so the gap cannot be attributed entirely to structural novelty."""

import numpy as np

from .model import encode, predict


def audit(data, result):
    k, groups = encode(data["smiles"])
    y = np.asarray(data["y"], float)
    pred, nearest = predict(k, y, np.arange(len(y)), float(data.get("ridge", 0.1)))
    gap = np.abs(result["residual"]) - np.abs(y - pred)
    by_series = {str(g): float(gap[groups == g].mean()) for g in np.unique(groups)}
    return {
        "molecule_mae": float(np.abs(y - pred).mean()),
        "mae_gap": float(gap.mean()),
        "macro_gap": float(np.mean(list(by_series.values()))),
        "series_gap": by_series,
        "similarity_gain": (nearest - result["nearest_similarity"]).tolist(),
    }
