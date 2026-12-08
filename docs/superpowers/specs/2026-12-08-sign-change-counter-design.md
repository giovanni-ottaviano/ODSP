# Sign changes per stationary chain — short design (2026-12-08)

Branch: `campaign-followups` (from develop at fa89881). Item 1 of the four post-campaign
follow-ups (then: `length` bias, rf-voter speed, hysteresis/annealing).

## Why
The stationary task's "x changes sign only rarely" note compares each chain with tau(x).
A chain that NEVER changes sign has tau(x) ~ tau(|x|) and is invisible to it, yet its plain
mean <x> and N var(x) are biased (e.g. Ising/majority-vote chains from ordered starts below
the critical point). The validation campaign worked around it in documentation (README blind
spot, TODO item "Sign changes per chain").

## What (approved by the user)
- `stationary`: for each chain, count how often the sampled x changes sign after burn-in
  (a change = consecutive non-zero samples of opposite sign; exact zeros are skipped, the
  last non-zero sign is kept).
- Two new output columns in the stationary row / sweep table: `sign_changes` (total over the
  chains) and `sign_changes_min` (smallest over the chains).
- A driver NOTE, and the matching odspy note (stationary_flags / stationary_caveats; the
  validation campaign's condensed stationary_notes), when some chain has fewer than 2 sign
  changes: the plain mean <x> and N var(x), and their errors, are unreliable; |x|, chi' and
  the Binder cumulant are fine.
- Existing columns and outputs unchanged; files without the new columns: no new note
  (backward compatible).

## Controller's call (within the approval)
- Counts only where x is sign-symmetric by the model: the sampled observable is the +-1
  magnetization `m` and the rule is up-down symmetric (e.g. Ising with h = 0, majority vote,
  noisy/nonlinear/q-voter without zealots or bias). Otherwise both columns are written as NaN
  and no note is raised (an order parameter >= 0, an energy, or a field-biased m keep their
  sign by construction, and "never changed sign" would be a false alarm). The symmetry
  predicate lives in the driver and is unit-tested per model.
- Threshold 2 (not 1): one change can be a single excursion; the note is about chains that
  have not sampled both signs repeatedly.

## Approaches considered
1. Driver counts + symmetry predicate (chosen): exact, cheap (O(samples)), and odspy only
   reads columns.
2. Infer symmetry from the data (some chain positive, another negative): misses exactly the
   case that matters (all chains started alike and stuck on one side).
3. Document only (status quo): leaves the blind spot.

## Left to the builder
Exact place of the counter in src/driver/Tasks.hpp (per-chain sample loop), how the symmetry
predicate is expressed (Setup/Catalog), odspy/validation wording, tests (C++: counts on
hand-made series, NaN for non-symmetric, NOTE fires/does not; Python: flags from columns,
absent columns ignored).
