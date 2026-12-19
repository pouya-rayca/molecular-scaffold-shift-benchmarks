# Experimental protocol

**Separate scaffold exclusion from training size with matched controls**

For each held-out molecule, keep the same training count as the scaffold split but sample peers without replacement from every other molecule. The test molecule never enters its own training set. Compare the observed absolute error with the mean across 100 matched draws. This controls the sample count while leaving chemistry and label distributions free to vary.

## Reproduction

```sh
python -m scaffoldshift.experiment > reproduced.json
python -m pytest -q tests/test_experiment.py tests/test_audit.py
```

Run these commands from the repository root. The study constructs its own cases in [experiment.py](../scaffoldshift/experiment.py). Editing the CLI example changes a separate run. Keep both inputs when reporting a discrepancy.

## Recorded observation

Matched training sizes across 100 random draws per molecule. Holding out entire chemical series increased mean absolute error by 0.242 in the synthetic study.

[Inspect the recorded values](../examples/experiment.json). The numbers describe one scripted experiment. Signal strength, sampling scheme and input distribution constrain any extrapolation.

## A falsification exercise

Change every response in just one scaffold. Its held-out predictions must remain fixed. Other scaffold predictions may change because those training sets contain the edited responses.

Keep the original file unchanged and write the altered data to `alternative.json`. Run the following comparison before inspecting any aggregate metric.

```sh
scaffold-shift examples/input.json > baseline.json
scaffold-shift alternative.json > alternative-report.json
diff -u baseline.json alternative-report.json
```

A nonzero diff exit status is expected when the output changes. Check which fields moved, whether the change propagated to the audit and whether it is consistent with the mechanism above.

## What to record in a replication

Include the exact Git revision, input, Python version, dependencies, random seed where applicable and both reports. Describe any excluded cases, changed denominators or unavailable metrics. Record a null result as carefully as a positive one.

Compare the per-molecule gap with the equal-series mean. The largest series can dominate the former. Inspect the nearest training similarity next. A large error at high similarity suggests a local response discontinuity or an assay inconsistency worth reviewing.
