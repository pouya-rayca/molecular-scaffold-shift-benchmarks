"""Scaffold-held-out regression with training-only centering."""

import numpy as np
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator as fp
from rdkit.Chem.Scaffolds import MurckoScaffold


def encode(smiles):
    generator = fp.GetMorganGenerator(radius=2, fpSize=2048, includeChirality=True)
    groups = []
    bits = []
    seen = set()
    for text in smiles:
        mol = Chem.MolFromSmiles(text)
        if mol is None or not mol.GetNumAtoms() or len(Chem.GetMolFrags(mol)) != 1:
            raise ValueError(f"expected a connected molecule: {text}")
        key = Chem.MolToSmiles(mol)
        if key in seen:
            raise ValueError(f"duplicate molecule: {key}")
        seen.add(key)
        groups.append(MurckoScaffold.MurckoScaffoldSmiles(mol=mol) or "acyclic")
        bits.append(generator.GetFingerprint(mol))
    if len(set(groups)) < 2:
        raise ValueError("need multiple scaffold groups")
    return np.array(
        [DataStructs.BulkTanimotoSimilarity(b, bits) for b in bits]
    ), np.array(groups)


def predict(kernel, y, groups, ridge):
    """Assign each row once, without fitting any statistics on held-out responses."""
    estimates = np.zeros(len(y))
    nearest = np.zeros(len(y))
    for label in np.unique(groups):
        test = groups == label
        train = ~test
        gram = kernel[np.ix_(train, train)]
        cross = kernel[np.ix_(test, train)]
        center = y[train].mean()
        alpha = np.linalg.solve(gram + ridge * np.eye(len(gram)), y[train] - center)
        estimates[test] = cross @ alpha + center
        nearest[test] = cross.max(axis=1)
    return estimates, nearest


def analyze(data):
    kernel, groups = encode(data["smiles"])
    y = np.asarray(data["y"], float)
    ridge = float(data.get("ridge", 0.1))
    if y.shape != groups.shape or not np.isfinite(y).all():
        raise ValueError("one finite response per molecule required")
    if not np.isfinite(ridge) or ridge <= 0:
        raise ValueError("ridge must be positive")
    estimate, sim = predict(kernel, y, groups, ridge)
    return {
        "scaffold": groups.tolist(),
        "prediction": estimate.tolist(),
        "residual": (y - estimate).tolist(),
        "nearest_similarity": sim.tolist(),
        "mae": float(np.abs(y - estimate).mean()),
    }
