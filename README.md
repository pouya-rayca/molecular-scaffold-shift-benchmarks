# How well does a molecular model travel to a new scaffold?

A team has measurements for several families of related compounds. Its next decision concerns a different ring system. Random splitting answers an easier question whenever close relatives land on both sides of the split.

[Replicate the comparison](RESEARCH.md) · [Run locally](#run-the-study) · [Methods](docs/methods.md) · [Verification](docs/verification.md) · [Service guide](docs/operations.md)

## Should each scaffold get one vote?

On the balanced fixture, weighting by molecule and by scaffold gives the same error gap. After two records are removed, the estimates separate to **0.396 and 0.330**. Choose the weighting that matches how new compounds will arrive. [See the sensitivity analysis →](RESEARCH.md)

## Can a single interval procedure cover an entire unseen series?

The [small example](conformal/small_sample.json) has too few calibration groups for finite 90% intervals. A [controlled shift experiment](conformal/study.json) separates changes in scaffold frequencies from changes in the conditional response. The latter can defeat the weighting correction.

[Whole-series conformal calibration](conformal/README.md) · [Study implementation](conformal/)

```mermaid
flowchart LR
    A["Canonical structures"]
    B["Murcko series and fingerprints"]
    C["Hold one series out"]
    D["Matched molecule controls"]
    E["Paired prediction errors"]
    A --> B --> C --> D --> E
```

## Run the study

Use Python 3.11 or 3.12 from the repository root.

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install -e '.[test,service]'
scaffold-shift examples/input.json
python -m scaffoldshift.experiment
python -m pytest -q
```

The first command after installation reads [this input](examples/input.json) and writes a JSON report to standard output. The second runs the [controlled study](scaffoldshift/experiment.py). Compare your output with the [reference report](examples/report.json) and [recorded experiment](examples/experiment.json). Minor floating-point differences can occur across numerical libraries.

## What to look for

Matched training sizes across 100 random draws per molecule. Holding out entire chemical series increased mean absolute error by 0.242 in the synthetic study.

Compare the per-molecule gap with the equal-series mean. The largest series can dominate the former. Inspect the nearest training similarity next. A large error at high similarity suggests a local response discontinuity or an assay inconsistency worth reviewing.

## [Choosing regularization without using the held-out chemical series](docs/advanced-computation.md)

The core benchmark fixes its ridge penalty in advance. A researcher who tries many penalties and publishes the one with the smallest outer error has already used the test labels. The Go study makes the choice separately inside each outer split. Its output retains every candidate score so a reviewer can reconstruct the decision.

```sh
python science/export.py < examples/input.json | go run ./science
```

[Go implementation](science/main.go) · [Test cases](science/main_test.go) · [Example result](science/result.json)

## Read the implementation

| Question | Start here |
| --- | --- |
| Which assumptions drive the result? | [Derivation, worked example and failure modes](docs/methods.md) |
| What does the estimator actually compute? | [Core implementation](scaffoldshift/model.py) and [audit](scaffoldshift/audit.py) |
| Which checks are independent? | [Verification protocol](docs/verification.md) and [Rust computation](native/check.rs) |
| How are runs stored and compared? | [Architecture and transaction model](docs/architecture.md) |
| How do I replay a batch? | [Operator guide](docs/operations.md) |
| How do I challenge the assumptions? | [Tests](tests) and [experiment design](docs/experiment.md) |

## Scope and provenance

The dense solver is intended for small studies. Scaffold partitioning alone cannot establish prospective validity. Salt stripping, tautomer standardization and assay harmonization are upstream decisions. The example uses synthetic data. Its results are a check on the implementation and carry no empirical performance claim.

This research prototype includes AI-assisted code and documentation. The model, audit, experiment and Rust calculation are specific to this project. The local run service, Go client and Java comparison utility follow a shared implementation across the portfolio so each repository can run independently.
