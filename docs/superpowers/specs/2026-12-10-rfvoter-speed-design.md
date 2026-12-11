# Rejection-free voter speed — short design (2026-12-10)

Branch `campaign-followups`, item 3 of the post-campaign follow-ups.

## Why
The paper's rf-voter speed-up table (timing stage, 128^2 coarsening, Baobab, git 48997bb) shows
the rejection-free voter SLOWER than the plain voter wherever rho >~ 0.07: its direct regime
runs at 0.86x the voter (per-flip bookkeeping of a_i and W, plus a division per attempt for the
regime test), and its jump regime, entered below p = 0.1 and held until p > 0.2, runs at
0.6-0.7x on the 2D plateau (rho 0.1-0.2). The jump regime wins only below rho ~ 0.07 (1.4x at
0.05-0.07, 24x near 0). The header comment ("insensitive between 0.02 and 0.2") is wrong.
Goal: never meaningfully slower than the voter (direct regime ~1.0x), unchanged gains at low rho.

## What (approved by the user 2026-12-10: approach 1 + a 1D/3D timing check)
- Direct regime = the plain voter: no a_i / W bookkeeping, the same RNG draws as
  `VoterModel` (node update), so same-seed trajectories coincide with the voter's until the
  first switch to the jump regime (the timing stage relies on this).
- The regime is chosen from rho = active half-edges / total half-edges (integer comparison with
  thresholds precomputed as half-edge counts; re-tested only when the state changes and on entry
  to `_advance_updates`). Enter the jump regime below rho_in, leave it above rho_out.
  Starting values rho_in = 0.05, rho_out = 0.08 (measured 2D break-even ~0.07-0.08); final
  values from the 1D/2D/3D check below.
- Entering the jump regime rebuilds a_i, the sum tree and W in O(N k) (about a sweep); leaving
  it drops them. Inside the jump regime a flip scans i's neighbours once (today: three scans —
  two `count_neighbours_in_state` in `Model::_apply` plus `_flip`'s loop) via a protected
  `Model` hook that applies a change with already-known neighbour counts.
- Exactness unchanged: every regime is an exact sampler of the voter chain, and the switch rule
  depends only on the state, so switching is exact.
- `effective_update_probability()` stays exact in both regimes (computed on demand by a scan
  in the direct regime; it is a diagnostic accessor).
- The trajectory does not depend on `track_active_links` (as today): with tracking off, the
  rf-voter keeps its own half-edge count for the regime test.
- Zealots: frozen nodes keep weight 0 in the jump regime; `_on_frozen_changed` rebuilds only
  when jumping. Regime test uses rho over all edges (frozen ones included), a proxy only.
- Header comment rewritten to match (regimes, thresholds, measured speeds).

## Timing check (local, before fixing the constants)
Quick single-thread benchmark, voter vs rf-voter, coarsening on periodic lattices in 1D, 2D and
3D (sizes so a run takes seconds), seconds per sweep binned in rho as the timing stage does:
break-even rho per dimension. If they differ, take the smallest break-even for rho_out
(never slower) and rho_in ~ 0.6-0.7 rho_out; no cost model (rejected below). Results and the
chosen constants recorded in the header comment and the plan's report.

## Follow-on
- `validation/timing.py`: ENTER_JUMP / LEAVE_JUMP and its explanatory text follow the new
  thresholds; the window labelling rule stays the same.
- Tests: existing exactness tests (consensus times, exit probabilities, rf vs plain) pass;
  new: same-seed rf == voter trajectory while rho stays above rho_in; regime switches at the
  thresholds (hysteresis); W/a_i correct after entering; zealots; track_active_links off gives
  the same trajectory.
- Reruns afterwards (user, cluster): the campaign's rfvoter check and the timing stage
  (paper Table 3). TODO.md item marked done.

## Approaches considered
1. Direct regime = plain voter, lazy bookkeeping, rho-based switch (chosen).
2. Retune thresholds and trim (drop the division, merge scans) only: smaller, but the direct
   regime keeps its bookkeeping (~0.9x).
3. Thresholds from a cost model in degree and log N, calibrated on 1D/2D/3D: more general,
   needs a benchmark campaign. Switching on measured run time rejected outright: results would
   depend on machine speed (not reproducible).

## Left to the builder
Name and signature of the Model hook; where the half-edge thresholds are stored; benchmark
sizes; test names.
