# How well does a molecular model travel to a new scaffold?

How much error is hidden by the presence of close analogues in training? For each Bemis–Murcko scaffold, hold out the entire series, center the training responses and solve (K + λI)α = y − mean(y). K contains pairwise Tanimoto similarities of radius-two Morgan bit fingerprints. Every molecule receives one prediction from a model that did not see its scaffold.

## Mathematical model

$$
\hat y_* = \bar y_T + K_{*,T}(K_{T,T}+\lambda I)^{-1}(y_T-\bar y_T\mathbf 1)
$$

Suppose one scaffold accounts for 8 of 20 molecules. Holding it out leaves 12 rows, while leave-one-out training uses 19. The matched experiment draws 12 of the other 19 structures. It refuses to put the target back into the candidate pool. A draw can include seven close relatives or none. The peer fraction records how often at least one appears.

## Input contract

Supply aligned arrays of SMILES and numeric responses in consistent units. The optional positive ridge constant defaults to 0.1. The output preserves input order and reports nearest training similarity, residuals and mean absolute error. All acyclic molecules share one group. Canonical duplicates are rejected.

Read the [complete JSON fixture](../examples/input.json) alongside the [input handling code](../scaffoldshift/model.py). Keep the fixture order when comparing the saved output. If a data transformation changes units, document the conversion before fitting or replaying the model.

## Why this validation design

Leave one molecule out at a time and pair its absolute error with the corresponding scaffold-held-out error. A positive gap means the scaffold split was harder. The training sizes also change, so the gap cannot be attributed entirely to structural novelty.

Compare the per-molecule gap with the equal-series mean. The largest series can dominate the former. Inspect the nearest training similarity next. A large error at high similarity suggests a local response discontinuity or an assay inconsistency worth reviewing.

## Cost and failure modes

The implementation retains the full similarity matrix. For n molecules its float64 entries alone occupy 8n² bytes. Every held-out split refactors a dense training matrix. For a substantially larger collection, cache the pairwise fingerprints and profile the solve before increasing the number of matched draws.

The dense solver is intended for small studies. Scaffold partitioning alone cannot establish prospective validity. Salt stripping, tautomer standardization and assay harmonization are upstream decisions. The example uses synthetic data. Its results are a check on the implementation and carry no empirical performance claim.

[Study protocol](experiment.md) · [Cross-language verification](verification.md)
