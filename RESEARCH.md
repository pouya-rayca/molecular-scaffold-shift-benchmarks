# Should each scaffold get one vote?

[Project overview](README.md) · [Baseline report](examples/report.json) · [Method notes](docs/methods.md) · [Model tests](tests/test_model.py)

## Two averages, one set of predictions

For each compound, subtract the absolute error with that compound held out from the absolute error with its whole scaffold held out. The molecule average gives every record equal weight. The macro average first computes a mean within each scaffold, then weights the four means equally.

The [synthetic example](examples/input.json) has four three-member series. Remove compounds from the end of the last series, thiophene, one at a time. Refit both prediction procedures after each removal.

| Records | Thiophene members | Molecule gap | Macro gap | Thiophene gap |
|---:|---:|---:|---:|---:|
| 12 | 3 | 0.3069 | 0.3069 | −0.0329 |
| 11 | 2 | 0.3470 | 0.3132 | −0.0587 |
| 10 | 1 | 0.3956 | 0.3297 | 0.0000 |

At one remaining member, removing the compound and removing its scaffold yield identical training sets for that molecule. Its zero gap is a structural consequence of the split. It says nothing about the absolute difficulty of predicting thiophene.

## Reproduce the comparison

After [installing the project](README.md#run-the-study), run this block from the repository root. It works on copies of the synthetic fixture and leaves the original files unchanged.

```sh
python - <<'PYTHON'
import json
from copy import deepcopy
from pathlib import Path
from scaffoldshift.model import analyze
from scaffoldshift.audit import audit

data = json.loads(Path("examples/input.json").read_text())
for n in (12, 11, 10):
    d = deepcopy(data)
    for field in ("smiles", "y"):
        d[field] = d[field][:n]
    result = analyze(d)
    checks = audit(d, result)
    print(n, checks["mae_gap"], checks["macro_gap"], checks["series_gap"]["c1ccsc1"])
PYTHON
```

## Keep the denominator visible

Within a row, both averages use exactly the same predictions. Across rows the training sets change, so the change in either aggregate combines new predictions with different sample weights. To isolate only weighting, recompute both averages from the per-series gaps within a fixed row.

The [matched-size experiment](examples/experiment.json) instead compares held-out scaffolds with random training sets of the same size. Its gap of 0.242 answers a separate question. The basic leave-one-molecule comparison has access to more training records for any series with at least two members.

For a new dataset, report the size distribution, the fraction of singleton series and both averages. Set the ridge penalty in advance or use the [nested selection procedure](docs/advanced-computation.md) inside each outer split.

## Trace the calculation

[Model](scaffoldshift/model.py) · [Audit](scaffoldshift/audit.py) · [Audit tests](tests/test_audit.py) · [Controlled experiment](scaffoldshift/experiment.py)

## Related experiment

[Whole-series conformal calibration](conformal/README.md)

The [small example](conformal/small_sample.json) has too few calibration groups for finite 90% intervals. A [controlled shift experiment](conformal/study.json) separates changes in scaffold frequencies from changes in the conditional response. The latter can defeat the weighting correction.
