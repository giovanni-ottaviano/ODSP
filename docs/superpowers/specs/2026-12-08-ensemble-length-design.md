# Ensemble-centred G(r) and coarsening length — short design (2026-12-08)

Branch `campaign-followups`, item 2 of the post-campaign follow-ups.

## Why
`length` (where G(r) first drops to 1/2) is computed per configuration, and G(r) is centred
with that configuration's own opinion shares: for +-1 spins <s_i s_{i+r}> - m^2 with the
configuration's m. In a finite system with domains a sizable fraction of the lattice, each
configuration's m^2 is far from 0, so the subtraction biases G and the length low. In the
validation campaign the majority-rule coarsening exponent was b = 0.459-0.467 from `length`
against ~0.49-0.50 from 1/rho.

## What (approved by the user: ensemble-centred)
- Ensemble time series (`--task ensemble` with `--every` / `--log-times`): at each recording
  time, average over replicas the pair agreement P_same(r) (fraction of pairs at distance r,
  along the axes, that agree) and the opinion shares p_k; then
  G(r) = (<P_same(r)> - sum_k <p_k>^2) / (1 - sum_k <p_k>^2)
  (for +-1 spins: <s_i s_{i+r}> - <m>^2), G = 1 when the denominator vanishes (consensus of
  the whole ensemble on one label). `length` = coarsening_length(G) of this curve.
- Columns keep their names: `length_mean` (the ensemble value), `length_err`,
  `length_mean_running` (same estimator over the replicas still running at that time; NaN
  when none). odspy and the campaign read them unchanged.
- `--correlation` curves of the ensemble (`prefix_correlation.csv`, columns time, r, G_mean,
  G_err): the same ensemble-centred G(r) with jackknife errors, replacing the average of the
  per-replica centred curves.
- Where there is only one configuration — the `run` task and the ensemble's final
  per-replica values (replicas file, end-of-run summary) — `length` keeps today's
  per-configuration estimator; README and `--help observables` state that it is biased low
  once domains are a sizable fraction of the system and that ensemble time series use the
  ensemble-centred estimator.
- Out of scope: `stationary` (xi from the structure factor; its --correlation curves).
- Continuous opinions (Deffuant/HK on lattices): same idea with the ensemble mean and
  variance of the opinions (Pearson correlation centred on the ensemble mean).

## Controller's calls (within the approval)
- Errors: delete-a-group jackknife over G = 20 groups, group = (global replica index) mod 20
  (global index = --first-replica offset + local index). Fewer than 20 replicas: one group
  per replica.
- Split runs merge exactly: the driver writes per (time, group) sums (replica count, running
  count, sum of P_same(r) per r, sum of p_k per label, and the running versions; for
  continuous opinions the sums needed for the ensemble mean, variance and covariance) to a
  new file `prefix_pairs.csv` whenever `length` is a time-series observable or
  `--correlation` is given. `odspy.merge` sums the groups of all blocks (same time, group,
  r, label) and recomputes the length columns of the merged time series and the merged
  correlation curves from them. A split run merged this way equals the unsplit run (up to
  floating-point summation order); refuse to merge a time series with `length` columns
  when a block lacks its pairs file.
- Cost: the per-configuration P_same(r) pass is the same O(N D L/2) as today's G(r); memory
  O(K x 20 x r_max) sums.

## Approaches considered
1. Ensemble-centred (chosen by the user): unbiased with or without a net magnetization;
   length becomes an ensemble quantity.
2. Symmetric baseline per replica (subtract 1/k): cheap, per replica, exact only for
   balanced ensembles.
3. Both / document only: rejected.

## Left to the builder
File layout of `prefix_pairs.csv` (long format suggested: time, group, r, ...), where the
accumulation lives (Correlations.hpp helpers for per-configuration P_same(r) and shares;
Tasks.hpp ensemble loop), odspy reader/merge code, wording of docs.
