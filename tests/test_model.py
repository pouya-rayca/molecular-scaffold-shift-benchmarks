import numpy as np
import pytest

from scaffoldshift.model import analyze, encode


def test_unseen_labels_do_not_change_predictions():
    data = {"smiles": ["Oc1ccccc1", "Cc1ccccc1", "CC", "CCC"], "y": [1, 2, 3, 4]}
    a = analyze(data)
    data["y"][:2] = [20, 70]
    b = analyze(data)
    assert a["prediction"][:2] == b["prediction"][:2]
    assert a["prediction"][0] == pytest.approx(3.5, abs=0.3)


@pytest.mark.parametrize(
    "s", [["CC", "CCC"], ["C(C)O", "CCO", "c1ccccc1"], ["C.C", "c1ccccc1"], ["", "CC"]]
)
def test_bad_partition(s):
    with pytest.raises(ValueError):
        encode(s)


def test_kernel():
    k, g = encode(["CC", "c1ccccc1", "Oc1ccccc1"])
    assert np.allclose(k, k.T) and np.allclose(k.diagonal(), 1)
    assert g[1] == g[2] != g[0]
