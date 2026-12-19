import pytest

from scaffoldshift.audit import audit
from scaffoldshift.model import analyze


@pytest.mark.parametrize("y", [[1, 1, 1], [1, 2, 5]])
def test_pairing(y):
    d = {"smiles": ["c1ccccc1", "Oc1ccccc1", "CC"], "y": y}
    r = analyze(d)
    a = audit(d, r)
    assert a["mae_gap"] == pytest.approx(r["mae"] - a["molecule_mae"])
    assert min(a["similarity_gain"]) >= 0
    assert a["series_gap"]["acyclic"] == pytest.approx(0)
