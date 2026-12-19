# Choosing regularization without using the held-out chemical series

The core benchmark fixes its ridge penalty in advance. A researcher who tries many penalties and publishes the one with the smallest outer error has already used the test labels. The Go study makes the choice separately inside each outer split. Its output retains every candidate score so a reviewer can reconstruct the decision.

## Reproduce the study

Run the following from the repository root with the Python package installed and Go 1.22 or later.

```sh
python -m pip install -e .
python science/export.py < examples/input.json > /tmp/grouped-kernel.json
go run ./science < /tmp/grouped-kernel.json
go test ./science
```

The [exporter](../science/export.py) computes the same RDKit fingerprints and scaffold labels as the Python model. The [Go executable](../science/main.go) requires only the standard library. The kernel is computed globally because the fingerprint transformation has no fitted parameters. Learned embeddings, feature selection or trainable normalization would require a new fit inside each split.

## Which rows are visible?

```mermaid
flowchart TD
    A[All series] --> B[Set aside outer series]
    B --> C[Set aside one remaining inner series]
    C --> D[Fit ridge on remaining rows]
    D --> E[Score inner series]
    E --> F[Aggregate by scaffold for each penalty]
    F --> G[Apply one standard error rule]
    G --> H[Refit using every outer training row]
    H --> I[Predict held-out outer series once]
```

At least three scaffold groups are required. With exactly three, an inner fit sees a single series, which makes the decision particularly sensitive to within-series variation.

For each penalty, the reported mean is an **equal-scaffold** average of inner mean absolute errors. If the best candidate has errors 0.1, 0.2 and 0.3, its mean is 0.2 and its sample standard deviation is 0.1. The cutoff is approximately 0.258. A more strongly regularized model scoring 0.25 qualifies. The largest qualifying penalty wins. This is a selection heuristic. Shared training observations make the folds dependent, so the standard error does not establish a confidence interval.

## Reading the result

In the synthetic example, every outer split chooses 10 from the supplied grid. Mean absolute error is 0.571 compared with 0.574 for a constant prediction based on the training mean. Such a small difference on four groups offers little evidence of a useful gain. The grid boundary also suggests that larger penalties could be investigated in a separately specified experiment.

The JSON output includes zero-based outer indices, ordered inner group labels, validation losses aligned to those labels, and predictions in original molecular order. The molecule and group averages coincide in this example because the series have the same size.

## Numerical checks and limits

The solver centers training responses, factors the ridge-adjusted matrix and performs two triangular solves. It rejects a nonpositive pivot. The [tests](../science/main_test.go) perturb outer labels, verify the linear system directly, and check translation invariance and deterministic tie handling.

A dense matrix requires quadratic storage. For G groups and L candidate penalties there are G × (G − 1) × L inner factorizations plus G outer fits. Use the tool for bounded reference experiments. The input schema assumes a fixed symmetric Tanimoto kernel with diagonal one, finite responses and explicit scaffold names. Avoid reusing a target-dependent kernel between splits.
