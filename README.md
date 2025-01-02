# Scaffold Shift

Measure the cost of chemical series shift with scaffold-held-out Tanimoto kernel regression.

## Research question

How much error is hidden by the presence of close analogues in training? For each Bemis–Murcko scaffold, hold out the entire series, center the training responses and solve (K + λI)α = y − mean(y). K contains pairwise Tanimoto similarities of radius-two Morgan bit fingerprints. Every molecule receives one prediction from a model that did not see its scaffold.

## Run an experiment

Use Python 3.11 or 3.12. The example runs locally without API keys or a network connection after installation.

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install -e '.[test]'
scaffold-shift examples/input.json
python -m pytest -q
```

[Input fixture](examples/input.json) · [Example output](examples/report.json) · [Implementation](scaffoldshift/model.py)

## Data and interpretation

Supply aligned arrays of SMILES and numeric responses in consistent units. The optional positive ridge constant defaults to 0.1. The output preserves input order and reports nearest training similarity, residuals and mean absolute error. All acyclic molecules share one group. Canonical duplicates are rejected.

## Scope

The dense solver is intended for small studies. Scaffold partitioning alone cannot establish prospective validity. Salt stripping, tautomer standardization and assay harmonization are upstream decisions. The example uses synthetic data. Its results are a check on the implementation and carry no empirical performance claim.

## Validation study

Compare scaffold and molecule splits with paired residuals. Leave one molecule out at a time and pair its absolute error with the corresponding scaffold-held-out error. A positive gap means the scaffold split was harder. The training sizes also change, so the gap cannot be attributed entirely to structural novelty.

See the [analysis](scaffoldshift/audit.py) and [regression cases](tests/test_audit.py). The command includes these results under `audit`.

## Reproduce the experiment

**Separate scaffold exclusion from training size with matched controls**

For each held-out molecule, keep the same training count as the scaffold split but sample peers without replacement from every other molecule. The test molecule never enters its own training set. Compare the observed absolute error with the mean across 100 matched draws. This controls the sample count while leaving chemistry and label distributions free to vary.

```sh
python -m scaffoldshift.experiment
```

[Experiment code](scaffoldshift/experiment.py) · [Recorded results](examples/experiment.json) · [Checks](tests/test_experiment.py)
