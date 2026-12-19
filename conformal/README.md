# Will an interval cover every member of an unseen scaffold?

An assay team plans to evaluate a series of related molecules. Its decision fails if *any* member misses its predicted interval. Row-wise coverage can look satisfactory while this event is common. This study calibrates the maximum normalized error over a complete scaffold and checks what happens when the mix of scaffold types changes.

## Reproduce the two analyses

The commands run from the repository root in an environment with the existing test extra installed. The conformal module lives in this checkout.

```sh
python -m conformal evaluate examples/input.json --ridge-grid 0.01 0.1 1
python -m conformal study --seed 2026 --repeats 1200
python -m pytest -q conformal/tests
```

[Small-sample report](small_sample.json) · [Monte Carlo report](study.json) · [Regression code](regression.py) · [Weighted quantiles](calibration.py)

The [existing molecular example](../examples/input.json) contains four Murcko groups. With the default split, two groups fit the regression, one calibrates and one evaluates. At 90% coverage, **one calibration group gives an unbounded interval**. The report marks `bounded` false and uses null for both limits, width and radius. Its 100% observed coverage is vacuous. Nine calibration groups are the minimum for a finite deterministic 90% radius with equal weights.

## Design and estimand

```mermaid
flowchart TD
    G[Scaffold labels] --> T[Training groups]
    G --> C[Calibration groups]
    G --> E[Evaluation groups]
    T --> H[Inner leave-one-scaffold-out ridge selection]
    H --> F[Fit and freeze predictor and novelty scale]
    F --> M[Maximum normalized error per group]
    C --> M
    M --> Q[Finite-sample quantile]
    F --> P[Predictions and intervals]
    Q --> P
    E --> P
    P --> R[Whole-series and row coverage]
```

Use a complete series as the sampling unit. A series comprises its size, member structures and all responses. Dependence inside it is unrestricted. Partition by sorted scaffold identity and a seeded permutation before estimating anything from labels. Pass `--n-calibration` and `--n-test` to allocate explicit group counts. The remaining groups train the model. The same [RDKit encoder](../scaffoldshift/model.py) constructs all fingerprints. It uses no outcomes and computes no empirical normalization across the split.

When a grid is specified, choose the penalty by minimizing the unweighted mean of inner scaffold MAEs on training groups. Resolve numerical ties in favor of the smaller penalty. Without a grid, use the fixed input penalty. Fit a training-centered Tanimoto kernel regression, then freeze it. The novelty scale uses the training Gram matrix K, test-to-train similarities k and a fixed positive floor f.

$$
s(x)=\sqrt{f^2+\max(0,1-k(K+\lambda I)^{-1}k^\top)}.
$$

This scale changes the relative widths of intervals. It is a heuristic based on projection into the training kernel space. No Gaussian residual assumption is needed for rank calibration. For series g compute

$$
S_g=\max_{i\in g}\frac{|Y_i-\hat\mu(X_i)|}{s(X_i)}.
$$

With m calibration groups take the rank $\lceil(m+1)(1-\alpha)\rceil$ among their scores augmented by positive infinity. Apply the resulting radius q to every member of a new group as $\hat\mu(x)\pm q s(x)$. Conditional on training, exchangeability of the complete calibration and test series makes the test rank uniform after random tie-breaking. Including equality in intervals can only increase coverage. This gives a marginal bound for one fresh series. It gives no joint guarantee across a batch of future series or conditional guarantee for each scaffold type. A chemically curated dataset may fail exchangeability even after random splitting.

## Why reweighting can work

The simulation explores a target distribution Q and calibration distribution P. Suppose calibration series are independent draws from P and the independent new series is drawn from Q. If Q has support within P and the likelihood ratio w is a known function of the group's covariates, conditional on the unordered bag of all groups the probability that item i is the target is proportional to its weight. This follows by factoring the product of P densities out of each possible assignment.

Set the required mass to $(1-\alpha)(\sum_g w_g+w_*)$. Sort calibration scores, accumulate weights and stop at the first score reaching that mass. The target's own weight is assigned to positive infinity. For a missed target, the mass strictly below its score must have reached the threshold. Thus all possible missed targets together carry at most an alpha fraction of the bag's weight. The [enumeration test](tests/test_calibration.py) checks this claim by trying every possible held-out index for all 81 four-item score bags over three values, including ties.

The API accepts finite, strictly positive likelihood ratios and uses decimal rational arithmetic for the rank boundary. A large target weight can force an unbounded interval. The study uses oracle weights. Estimating ratios from train and test covariates would introduce extra uncertainty and require separate validation. The molecular CLI uses equal weights because the example supplies no population sampling model.

## Controlled residual experiment

Each of 1,200 independent replications generates 79 calibration groups and one target. A common group has three rows. A rare group has six. Errors share one standard normal group draw plus independent standard normal noise per member, scaled as $0.7Z_g + 0.55Z_i$. Rare groups multiply that quantity by 2.8. The simulation tests calibration in isolation and uses a fixed unit scale.

| Target distribution | Pooled row scores | Group maxima | Oracle weighted maxima |
| --- | ---: | ---: | ---: |
| 20% rare, same as calibration | 84.6% | 89.4% | 89.4% |
| 70% rare, same conditional law | 49.5% | 64.4% | 91.1% |
| 70% rare, additional rare response bias of +3 | 37.7% | 46.0% | 72.0% |

Entries report the fraction of target series where **every** interval covers. For the mixture shift, weights are 3.5 for rare groups and 0.375 otherwise. The mean effective calibration count drops to 31.0. Average finite width rises from 6.97 to 11.04. A change in the conditional response law breaks the premise behind these weights. The last row shows the resulting failure.

Within a replication, scenarios share innovations and methods use the same calibration and evaluation samples. The report includes paired gain standard errors, Wilson intervals for the simulated coverage proportion, rare-group coverage and the unbounded fraction. These Monte Carlo intervals quantify simulation variability only. No assay performance is inferred from this experiment.

## Operational constraints

The molecular study materializes a dense quadratic kernel. Each grid point and held-out inner fold needs a new factorization. The simulation instead operates on residuals. Use `--calibration-count` to stress the rank rule and compare finite widths alongside the unbounded fraction. Keep the floor, group definition and penalty search fixed before inspecting the final labels. The regression tests perturb calibration and test labels separately to check those boundaries.
