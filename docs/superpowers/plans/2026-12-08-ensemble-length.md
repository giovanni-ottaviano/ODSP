# Ensemble-Centred Coarsening Length Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Ensemble time series compute G(r) and `length` from replica-averaged pair agreement and shares (ensemble-centred), with group-jackknife errors, and split runs merge exactly.

**Architecture:** Correlations.hpp gains per-configuration sufficient statistics and an ensemble estimator; the ensemble task accumulates per-(time, group) sums, writes them to `prefix_pairs.csv`, and fills the `length` columns and `--correlation` curves from them; odspy.merge sums groups across blocks and recomputes.

**Tech Stack:** C++17 header-only (tests in `tests/`, `make -j10 test`), Python odspy (`python/odspy`, venv `python/.venv`).

**Spec:** `docs/superpowers/specs/2026-12-08-ensemble-length-design.md`

## Global Constraints

- Branch `campaign-followups`; the USER commits (never `git add/commit/stash/checkout/reset`); "Commit" steps mean: list the files for the user.
- ≤ 10 CPUs (`make -j10` at most); foreground commands < ~3 min (make test up to 10 min); no Monitor / run_in_background; 0 compiler warnings; Python numpy/scipy/matplotlib only.
- G(r) = (<P_same(r)> - sum_k <p_k>^2) / (1 - sum_k <p_k>^2); G = 1 when the denominator vanishes.
- Jackknife over 20 groups, group = (global replica index) mod 20; fewer than 20 replicas: one group per replica.
- Column names unchanged: `length_mean`, `length_err`, `length_mean_running`; correlation file `time, r, G_mean, G_err`.
- `run` task and per-replica final values keep the per-configuration estimator.
- Outputs that do not involve `length` or `--correlation` are byte-identical to before.

## Review Focus

- A recording time where every replica has reached consensus on the same label (denominator 0): G = 1, length = r_max, no NaN/inf.
- Replicas absorbed at different labels (some +1, some −1 consensus): ensemble shares stay mixed; G and length finite.
- `--first-replica` blocks with replica counts not multiples of 20, merged: equal to the unsplit run.
- Open boundaries and non-square lattices (r_max = min side / 2).
- Continuous opinions on a lattice (Deffuant/HK with `--graph lattice`): ensemble mean/variance path.

---

### Task 1: Correlations.hpp — sufficient statistics and ensemble estimator

**Files:** Modify `include/Correlations.hpp`; Test: `tests/test_correlations.cpp` (or the existing correlations test file).

**Interfaces — Produces:**
- `struct PairStats { std::vector<double> same; std::map<long long,double> shares; /* continuous: sum, sum2, cross per r */ };` — per-configuration: `same[r]` = P_same(r) for r = 0..r_max (same[0] = 1), `shares[label]` = fraction (discrete); for continuous the per-configuration mean, mean square and mean products at distance r.
- `template <typename T> PairStats pair_stats(const RegularLattice<T>&)`.
- `struct EnsembleSums` accumulating PairStats (+= per replica, count) and `std::vector<double> ensemble_correlation(const EnsembleSums&)` returning G(r).
- `double ensemble_length(const EnsembleSums&)` = coarsening_length(ensemble_correlation(...)).
- `spatial_correlation` and `coarsening_length` unchanged (per-configuration path).

- [ ] Step 1: failing tests — (a) one configuration: ensemble_correlation of a single replica's sums equals spatial_correlation of that configuration (discrete and continuous); (b) synthetic ensemble of two 1D configurations, each one domain of length L/2 at opposite phase (m = 0 each) vs two configurations with m = +0.5 and −0.5 built from domains of known size: per-configuration length short, ensemble length recovers the domain scale (assert ensemble > per-config and within 1 site of the constructed value); (c) all replicas in consensus on one label → G ≡ 1; (d) replicas in consensus on different labels → finite G.
- [ ] Step 2: run, see them fail (compile errors) — record.
- [ ] Step 3: implement.
- [ ] Step 4: `make -j10 test` → all pass, 0 warnings.
- [ ] Step 5: list files.

### Task 2: Driver — ensemble accumulation, pairs file, length columns, correlation curves, docs

**Files:** Modify `src/driver/Tasks.hpp` (ensemble task: recording hook ~360, finish hook ~384, time-series writer ~495, correlation writer ~571), `src/driver/Catalog.hpp` (`--help observables` text for `length`), `README.md`; Test: `tests/test_driver.cpp` or a new `tests/test_ensemble_length.cpp`.

**Interfaces:** Consumes Task 1's `pair_stats`, `EnsembleSums`, `ensemble_correlation`, `ensemble_length`. Produces `prefix_pairs.csv` (long format, documented in README: one row per time, group, r with replica count, running count, sum of P_same(r) [and running sum]; shares per label as columns or as r = -1 rows — builder's call, documented and stable), and the ensemble-centred `length_*` columns and correlation curves.

- [ ] Step 1: failing tests — majority 64×64 coarsening ensemble (`--init bernoulli --up 0.5`, 40 replicas, `--log-times`, observables `length`): ensemble `length_mean` ≥ the mean of per-configuration lengths at late times and equal within 2% at the earliest recorded time; `length_err` equals a hand group-jackknife from `prefix_pairs.csv`; `prefix_pairs.csv` exists only when `length` or `--correlation` is used; a run without them is byte-identical to the base driver output (compare against a stored expectation or the pre-change code path's columns); `--correlation` G_mean at r = 0 is 1 and equals ensemble_correlation from the pairs file; `run` task `length` unchanged; consensus-ensemble case (voter on 8×8 run to absorption) gives finite `length_mean`.
- [ ] Step 2: run, see them fail — record.
- [ ] Step 3: implement (sums per (time, group); group from the global replica index; running sums use the existing `is_running` rule).
- [ ] Step 4: `make -j10 test` → pass, 0 warnings; `make -j10 bin/odsp`.
- [ ] Step 5: list files.

### Task 3: odspy — merge from pairs files

**Files:** Modify `python/odspy/merge.py` (time-series and correlation recombination ~373-410, file families ~585), `python/odspy/io.py` if a reader is needed, README odspy section; Test: `python/tests/test_merge.py`.

**Interfaces:** Consumes `prefix_pairs.csv` (Task 2's documented layout). Produces merged `prefix_pairs.csv` (group sums added), merged time series whose `length_*` columns and merged correlation curves are recomputed from the merged sums with the same estimator and jackknife as the driver.

- [ ] Step 1: failing tests — run the Task 2 majority ensemble unsplit (40 replicas) and split (`--first-replica 0/13/27`, replica counts 13/14/13), merge the split parts: merged `length_mean`, `length_err`, `length_mean_running` and correlation curves equal the unsplit run's to 1e-9 relative; other time-series columns merge as before; a split time series with `length` columns but a missing pairs file is refused with a clear message.
- [ ] Step 2: run, see them fail — record.
- [ ] Step 3: implement (port the estimator to Python once, in one function used for both the time series and the curves; test it against the driver's numbers).
- [ ] Step 4: `python/.venv/bin/pytest python/tests validation/tests -q` in chunks → all pass, 0 warnings.
- [ ] Step 5: list files; mark TODO item "`length` observable bias" done (2026-12-08) with one line on the estimator.
