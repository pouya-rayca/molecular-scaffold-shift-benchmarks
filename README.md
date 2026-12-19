# How well does a molecular model travel to a new scaffold?

[![Tracked source bytes by language, including tests](docs/source-bytes.svg)](#implementation-map)

A team has measurements for several families of related compounds. Its next decision concerns a different ring system. Random splitting answers an easier question whenever close relatives land on both sides of the split.

Measure the cost of chemical series shift with scaffold-held-out Tanimoto kernel regression. The package runs as a Python command or as a local experiment service. The included study uses synthetic examples.

```mermaid
flowchart LR
    A["Canonical structures"]
    B["Murcko series and fingerprints"]
    C["Hold one series out"]
    D["Matched molecule controls"]
    E["Paired prediction errors"]
    A --> B --> C --> D --> E
```

## Additional analysis

**[Choosing regularization without using the held-out chemical series](docs/advanced-computation.md)**

The core benchmark fixes its ridge penalty in advance. A researcher who tries many penalties and publishes the one with the smallest outer error has already used the test labels. The Go study makes the choice separately inside each outer split. Its output retains every candidate score so a reviewer can reconstruct the decision.

```sh
python science/export.py < examples/input.json | go run ./science
```

[Go implementation](science/main.go) · [Test cases](science/main_test.go) · [Example result](science/result.json)

## Implementation map

The chart counts bytes in tracked source and test files by extension. It excludes data, documentation, lockfiles and workflow configuration. Rebuild it from the repository root with `python scripts/source_bytes.py` after staging new files. GitHub Linguist uses its own classification rules.

| Language | Module | Responsibility |
| --- | --- | --- |
| Python | [Model](scaffoldshift/model.py) · [FastAPI](scaffoldshift/service.py) | Research computation and experiment API |
| Go | [Batch client](cmd/batch/batch.go) | Concurrent submissions with ordered receipts |
| Rust | [Independent calculation](native/check.rs) | Recompute selected measurements from tabular observations |
| Java | [Comparison utility](native/Compare.java) | Validate keys and numerical tolerances |
| SQL | [SQLite schema](scaffoldshift/schema.sql) | Transactional storage and windowed comparisons |
| Shell | [Verification script](scripts/check.sh) | Build and run the cross-language checks |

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
