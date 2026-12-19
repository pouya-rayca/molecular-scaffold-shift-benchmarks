# How well does a molecular model travel to a new scaffold?

A model predicts an analogue of a measured compound. Next week the same model will score compounds built around a ring system it has never seen. A single validation number can hide the difference between those two jobs.

This repository follows the prediction for each compound through several versions of that decision. It starts with a fixed fingerprint model, changes which relatives are available during fitting, tests how the choice of regularization affects the comparison, and finally asks whether an interval can cover a **whole new series**.

[Run the study](#run-the-study) · [Inspect a prediction](#follow-one-compound) · [Compare split rules](#three-ways-to-hold-something-out) · [Audit a decision](RESEARCH.md) · [Read the interval study](conformal/README.md)

![When rare scaffolds make up 70 percent of cases, weighting lifts whole-series coverage from 64.4 to 91.1 percent. Additional response bias cuts it to 72 percent.](figures/series-coverage.svg)

## Two decisions before any fitting

**What lands on the desk next?** A random member of an existing collection and the first member of a new series justify different controls. The former can have close analogues in training. In the latter case the entire scaffold must disappear from the fit, including any preprocessing that uses measured responses.

**What constitutes a miss?** A team choosing one compound might care about average absolute error. A team assigning a range to every member of a proposed series might reject the whole set after one miss. The average error and the probability that all intervals cover measure different events.

```mermaid
flowchart TD
    B{"Known chemical series?"}
    B -->|Yes| C["Leave one molecule out"]
    B -->|No| D["Remove its entire scaffold"]
    D --> E{"Decision unit"}
    E -->|One compound| F["Absolute error"]
    E -->|Whole series| G["Maximum scaled residual"]
    C --> F
```

The supplied labels are synthetic. The structures give the encoder real molecular graphs to work with. The examples let us inspect how the evaluation procedure behaves without attaching biological meaning to the response.

## Run the study

Use Python 3.11 or 3.12 from the repository root. The following shell commands create an isolated environment, install the package with tests and optional service dependencies, and save two distinct reports. They leave the checked-in evidence untouched.

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install -e '.[test,service]'
scaffold-shift examples/input.json > local-report.json
python -m scaffoldshift.experiment > local-control.json
python -m pytest -q
```

Compare the first file with the [reference report](examples/report.json). It follows the twelve structures in [the input](examples/input.json) in their original order. Compare the second with the [matched experiment](examples/experiment.json). The latter builds its own series in [the experiment code](scaffoldshift/experiment.py). Its row indices belong to that separate population.

| Output to check | Reference value | Meaning |
|---|---:|---|
| `mae` | 0.57658 | Mean absolute error after removing whole scaffolds |
| `audit.molecule_mae` | 0.26971 | Mean absolute error after removing one molecule at a time |
| `audit.mae_gap` | 0.30686 | First error minus second, averaged over compounds |
| `matched_gap` in the control file | 0.24180 | Average difference against equal-size random training sets |

Small numerical changes can occur with different linear algebra builds. If the group counts or closest similarities change, inspect the structures and encoder versions before adjusting tolerances.

## Follow one compound

Take zero-based row 4, `Oc1ccncc1`. Its synthetic response is −0.4. The Murcko scaffold is `c1ccncc1`. Removing all three members of that family leaves nine observations in the training fold. The model predicts approximately 0.76696. The signed residual is therefore −0.4 − 0.76696 = **−1.16696**. The absolute error contributes about 0.09725 to the twelve-row average.

The closest remaining molecule has fingerprint similarity 0.41176. The other members of the held-out family have the same maximum similarity but different prediction errors. That observation is useful when someone suggests turning nearest similarity into a hard confidence threshold.

```sh
python - <<'PY'
import json
from pathlib import Path

data = json.loads(Path("examples/input.json").read_text())
report = json.loads(Path("local-report.json").read_text())
group = report["scaffold"][4]
for i, scaffold in enumerate(report["scaffold"]):
    if scaffold == group:
        print(i, data["smiles"][i], data["y"][i],
              report["prediction"][i], report["nearest_similarity"][i])
PY
```

### What the kernel sees

The [encoder and regression](scaffoldshift/model.py) use radius-two, 2,048-bit Morgan fingerprints with chirality. For binary fingerprints A and B the Tanimoto similarity is the number of shared set bits divided by the number present in either fingerprint. Sharing three out of eight distinct set bits gives a similarity of 0.375.

For a training set T, compute its response mean $\bar y_T$. Solve the regularized system once per held-out group and add the training mean back after multiplying by the cross-kernel.

$$
(K_{TT}+\lambda I)\alpha=y_T-\bar y_T\mathbf{1},
\qquad \hat y_H=\bar y_T\mathbf{1}+K_{HT}\alpha.
$$

Here H contains the excluded compounds. With negligible similarities to training, predictions approach the training mean. A positive penalty stabilizes the solve. The input sets it to 0.1. The fingerprint transformation has no fitted parameters, so the complete similarity matrix can be computed once. A learned embedding trained on these labels would need to move inside the split.

## Three ways to hold something out

A useful control changes one mechanism at a time. Removing a large family does two things at once. It removes related compounds and reduces the number of training responses. The [paired audit](scaffoldshift/audit.py) measures their combined effect. The [matched control](docs/experiment.md) gives the random comparator exactly as many training records as the scaffold comparison.

```mermaid
flowchart TD
    A["Fix the test molecule"] --> B["Exclude only this record"]
    A --> C["Exclude the full family"]
    C --> D["Count remaining records"]
    B --> E["Use all other rows"]
    B --> F["Sample without replacement"]
    D --> F
    F --> G["Average 100 errors"]
    C --> H["Held family error"]
    H --> I["Compare errors"]
    G --> I
    E --> I
```

For the first record in the separate matched experiment, the control uses 16 training molecules. A same-series peer appears in 99% of draws. The held error is about 0.3375 versus 0.0913 averaged over controls, giving a gap near 0.2462. Read `peer_fraction` beside `training_size`. A matched draw need not contain a close relative. A rare scaffold can remain isolated under either protocol.

### Should each scaffold get one vote?

In the small input each family has three members, so equal-family and equal-molecule averages agree. The individual error gaps range from about −0.033 for thiophene to +0.586 for pyridine. Reporting only the mean conceals even the sign of one family’s result.

[Remove two thiophene records and repeat the fits](RESEARCH.md). The molecule average becomes 0.396 while the equal-family average becomes 0.330. The remaining thiophene is a singleton. Holding out its scaffold and holding out only that compound give identical training sets, so its gap must be zero. An absolute prediction error can still be large in both cases.

## Choosing regularization without using the held-out chemical series

Use the [nested analysis](docs/advanced-computation.md) with Go 1.22 or later. An [exporter](science/export.py) supplies the matrix and labels to the [Go solver](science/main.go). For every outer holdout it cycles through the remaining groups, finds a penalty using only those inner validation losses, then refits on the full outer training set.

```sh
python science/export.py < examples/input.json | go run ./science
go test ./science
```

```mermaid
sequenceDiagram
    participant O as Outer split
    participant V as Inner validation
    participant F as Final fit
    O->>V: Remaining groups only
    loop Each penalty
        V->>V: Hold out one inner group at a time
        V->>V: Average group losses
    end
    V->>F: Selected penalty
    O->>F: All outer training rows
    F-->>O: Frozen predictions
    O->>O: Compare with held labels
```

In the first [recorded outer fold](science/result.json), the ridge value 0.1 scores about 0.563 with a fold standard error of 0.197. The selection rule allows scores through roughly 0.760 and chooses the largest qualifying penalty. All four folds select 10. The resulting MAE of 0.571 barely differs from the training-mean baseline of 0.574. Shared training rows make the inner scores dependent. The one-standard-error rule is a selection heuristic.

## Can a single interval procedure cover an entire unseen series?

The [conformal study](conformal/README.md) uses a [separate calibration module](conformal/) that freezes a predictor and a positive scale for each compound. A calibration scaffold supplies a single score, its largest absolute residual divided by the corresponding compound scale. A future scaffold is covered only if every member lies inside its interval.

```sh
python -m conformal evaluate examples/input.json --ridge-grid 0.01 0.1 1
python -m conformal study --seed 2026 --repeats 1200
python -m pytest -q conformal/tests
```

With one calibration group, the rank for 90% coverage is the ceiling of 2 × 0.9, or two. The second value in a list containing one score and an infinity sentinel is infinite. The [small report](conformal/small_sample.json) consequently returns `bounded: false`. Nine equally weighted groups are the minimum for a finite deterministic radius at this level. Quoting 100% observed coverage without the width would be misleading.

The [residual simulation](conformal/study.json) isolates a separate assumption. When rare series become more frequent, using known population weights raises whole-series coverage from 64.4% to 91.1%. Introducing a further response bias in those series reduces weighted coverage to 72.0%. The weights describe how often a series type occurs. They cannot correct an unmodeled change in its response law.

### Reading the cost of a coverage correction

In the [simulation output](conformal/study.json), calibration groups include 20% rare series in expectation. The shifted population includes 70%. The weight for a rare series is therefore 0.70 / 0.20 = 3.5. For a common series it is 0.30 / 0.80 = 0.375. A rare calibration score now carries more than nine times the weight of a common one.

Those weights concentrate information. In this experiment the mean effective calibration count falls from 79 equally weighted groups to about 31. Average finite width rises from 6.97 to 11.04 in the simulated response units. When reporting coverage, include the width, the fraction of unbounded predictions and how the population weights were obtained. The molecular command uses equal weights because the example supplies no population sampling model.

## What to look for

- **One scaffold after encoding.** Empty Murcko scaffolds share the `acyclic` label. A wholly acyclic collection needs a different grouping question. Increasing the number of random seeds cannot create independent families.
- **Rejected structures.** The encoder requires a connected molecule and rejects duplicate canonical identities. Decide on salts, tautomers and repeated assays before constructing the input. Preserve the mapping to source records.
- **Memory growth.** A dense double-precision matrix alone occupies roughly eight times the square of the record count in bytes. Nested validation repeats factorizations. Start with a bounded subset and inspect group sizes before expanding the grid.

## Read the implementation

The [methods](docs/methods.md) detail the estimator. The [Python tests](tests) and [Go tests](science/main_test.go) cover separate numerical paths. For an independent check of reported errors and similarities, follow the [verification protocol](docs/verification.md). The [Rust calculation](native/check.rs) consumes projected observations and a Java comparator checks the metrics. The fingerprints themselves still come from RDKit.

For repeated local runs, the [service guide](docs/operations.md) describes the Go batch client and the [storage design](docs/architecture.md) explains how run identity and metric history work. Keep the input, split definition, penalty rule and package versions with each report.

## Scope and provenance

This is research software developed with AI assistance. The local service, batch client and comparison tools share infrastructure with related projects. The synthetic comparisons test evaluation choices. Prospective claims would require a separately defined population, harmonized measurements and evaluation on genuinely later data.
