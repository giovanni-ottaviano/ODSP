# Rejection-Free Voter Speed Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** The rf-voter's direct regime costs what the plain voter costs, and its jump regime is used only where it is faster, without changing the chain it samples.

**Architecture:** `RejectionFreeVoterModel` stops maintaining a_i / W / the tree in the direct regime (which becomes the plain voter's attempt, same RNG draws) and picks its regime from rho (half-edge counts) with hysteresis; entering the jump regime rebuilds the bookkeeping, and jump-regime flips scan neighbours once through a new protected `Model` hook. A local benchmark fixes the thresholds.

**Tech Stack:** C++17 header-only (`include/`, tests in `tests/`, `make -j10 test`); Python validation (`validation/timing.py`), venv `python/.venv`.

**Spec:** `docs/superpowers/specs/2026-12-10-rfvoter-speed-design.md`

## Global Constraints

- Branch `campaign-followups`; the USER commits (never `git add/commit/stash/checkout/reset`); "Commit" steps mean: list the files for the user.
- ≤ 10 CPUs (`make -j10` at most; benchmarks single-threaded, one at a time); foreground commands < ~3 min (make test up to 10 min); no Monitor / run_in_background; 0 compiler warnings; Python numpy/scipy/matplotlib only.
- Every regime is an exact sampler of the node-update voter chain; the switch rule depends only on the current state and regime.
- Direct regime: the same RNG draws as `VoterModel` (VoterUpdate::Node) — `random_node()`, then (degree > 0) `random_neighbour(i)` even when i is frozen — so same-seed trajectories coincide with the voter's until the first switch.
- Regime test on rho = active half-edges / total half-edges: enter jump when rho < enter_below, leave when rho > leave_above; starting defaults 0.05 / 0.08 (Task 2 fixes the final values).
- Trajectory independent of `track_active_links`.
- `effective_update_probability()` exact (W / N) in both regimes.

## Review Focus

- Zealots in the direct regime: a frozen node still consumes a neighbour draw (as VoterModel does) and never flips; in the jump regime weight 0 (Task 1 tests both).
- Graph with no edges / single node: rho has a zero denominator → treated as rho = 0, no division by zero, time still advances (Task 1 test).
- Irregular graphs (star, random graph): rho ≠ W/N, switching still exact; existing star exit-probability test (`tests/test_ensemble.cpp`) and bookkeeping-vs-recount test must pass unchanged.
- `set_frozen` while in the jump regime and while in the direct regime: weights correct afterwards (Task 1 test).
- Complete graph: jump-regime flips are O(N); nothing in the direct regime may become O(N) per attempt (existing complete-graph exact-time test must not slow down noticeably).

---

### Task 1: Lazy bookkeeping, rho-based regime switch, single-scan flips

**Files:** Modify `include/RejectionFreeVoterModel.hpp`, `include/Model.hpp` (hook next to `_apply`, ~line 483); Test: `tests/test_models.cpp` (rf-voter section ~284), `tests/test_opinion_models.cpp:100-120` (zealot test comment/threshold).

**Interfaces — Produces:**
- `Model<T>`: `protected: void _apply_counted(std::size_t node, T new_value, std::size_t c_old, std::size_t c_new);` — identical effect to `_apply(node, new_value)` given c_old / c_new = number of node's neighbours in state old / new_value; `_apply` becomes count + `_apply_counted`.
- `RejectionFreeVoterModel<T>`:
  - `static constexpr double ENTER_JUMP_BELOW = 0.05, LEAVE_JUMP_ABOVE = 0.08;`
  - `void set_jump_thresholds(double enter_below, double leave_above);` — throws `std::invalid_argument` unless 0 ≤ enter_below ≤ leave_above; for tests and benchmarks (enter 0 / leave 0 = always direct; enter 2 / leave 2 = always jump).
  - `bool in_jump_regime() const;`
  - `effective_update_probability()` unchanged signature (O(N k) scan in the direct regime).

- [ ] Step 1: failing tests in `tests/test_models.cpp`:
  - `rejection_free_voter_direct_regime_draws_like_the_voter`: `VoterModel<int>` and `RejectionFreeVoterModel<int>` on the same 32×32 random lattice, `std::mt19937` with the same seed each; 50 sweeps of single updates: states equal after every update and `!rf.in_jump_regime()` throughout (rho stays > 0.08 at that stage — assert it). Repeat with zealots `{0, 100, 517}` on both (same state equality).
  - `rejection_free_voter_switches_at_its_thresholds`: ring of 400, `advance(1, false, false)` until consensus or 2·10^6 updates; record rho = `get_active_links()/get_edge_count()` before each update and the regime after it: every direct→jump change happened with rho < 0.05, every jump→direct with rho > 0.08, the regime never changed while 0.05 ≤ rho ≤ 0.08, and the jump regime was entered at least once.
  - `rejection_free_voter_trajectory_ignores_active_link_tracking`: two rf-voters on the same ring of 300, same seed, `track_active_links` true / false: identical states after each of 3000 sweeps (crossing both regimes; assert both regimes visited).
  - `rejection_free_voter_forced_regimes`: `set_jump_thresholds(0, 0)` → never jumps over 500 sweeps of a ring; `set_jump_thresholds(2, 2)` → `in_jump_regime()` after the first update; `set_jump_thresholds(0.1, 0.05)` and `(-0.1, 0.2)` throw `std::invalid_argument`.
  - `rejection_free_voter_zealots_change_in_both_regimes`: ring of 200, run into the jump regime, `set_frozen({5, 50})`, advance 200 sweeps: `effective_update_probability()` equals the recount excluding frozen nodes (1e-9) and frozen states unchanged; same with `set_frozen` called while in the direct regime (forced via thresholds 0/0, then thresholds back to defaults).
  - `rejection_free_voter_without_edges`: `AdjacencyGraph` of 3 isolated nodes: `advance(10, true, false)` returns, `get_mc_steps() == 10`, `effective_update_probability() == 0`.
- [ ] Step 2: run, see them fail (compile errors: no `in_jump_regime`, `set_jump_thresholds`) — record.
- [ ] Step 3: implement. Regime test only after a state change and on entry to `_advance_updates`, as integer/precomputed comparisons (no division per attempt): rho uses Model's tracked half-edge count when `track_active_links` is on, else the rf-voter's own count (updated from the same c_old/c_new). Entering the jump regime: rebuild a_i (O(N k)), the tree and W. Jump-regime flip: one pass over i's neighbours computing c_old, c_new, a_i and updating a_j and tree leaves, then `_apply_counted`. Remove the per-attempt `std::min(1.0, _W / N)`. Update the zealot test comment in `tests/test_opinion_models.cpp` ("below 0.1" → the new threshold; assert `in_jump_regime()` was true at some sweep instead of `lowest < 0.05`).
- [ ] Step 4: `make -j10 test` → all pass (incl. existing rf-voter exactness tests in `tests/test_ensemble.cpp`, `tests/test_models.cpp`, `tests/test_multi_opinion.cpp`), 0 warnings; `make -j10 bin/odsp`.
- [ ] Step 5: list files.

### Task 2: Break-even benchmark, final thresholds, docs

**Files:** Create (not for commit) `.superpowers/sdd/2026-12-10-rfvoter-speed/bench/breakeven.cpp`; Modify `include/RejectionFreeVoterModel.hpp` (constants, header comment), `validation/timing.py` (`ENTER_JUMP`/`LEAVE_JUMP` ~125 and the explanatory text ~55-91), `validation/README.md` (rf-voter speed-up paragraph ~360-372: note the published numbers predate this change, git 48997bb), `TODO.md` (item "rf-voter performance" marked done 2026-12-10 with one line), `README.md` only if it states the old thresholds.

**Interfaces — Consumes:** Task 1's `set_jump_thresholds`, `in_jump_regime`, `ENTER_JUMP_BELOW`, `LEAVE_JUMP_ABOVE`.

- [ ] Step 1: write `breakeven.cpp` (`g++ -std=c++17 -O2 -Iinclude`, the makefile's release flags): for periodic lattices 1D (ring), 2D (square), 3D (cubic), sizes chosen so one run takes ≤ ~60 s, coarsening from a random ±1 state, 3 seeds; for each of voter, rf forced direct (0/0), rf forced jump (2/2): time each sweep (`steady_clock`), rho after it; output CSV `dim,model,seed,rho_bin,sweeps,seconds`, bins as `validation/timing.py:223`.
- [ ] Step 2: run it (one process at a time, single-threaded), then compute per dimension seconds-per-sweep ratios voter/forced-direct and voter/forced-jump per rho bin; break-even rho_be(d) = the bin where voter/forced-jump crosses 1. Record the table in `.superpowers/sdd/2026-12-10-rfvoter-speed/bench/results.md`. Expected: voter/forced-direct ≈ 1 (within 5%) in every bin — if not, report it as a concern before going on.
- [ ] Step 3: set `LEAVE_JUMP_ABOVE` = smallest rho_be over the dimensions (rounded down to 0.01), `ENTER_JUMP_BELOW` ≈ 0.65 × that (rounded to 0.005); update Task 1's threshold test if the values changed; rewrite the header comment: the two regimes, the rho-based test with its thresholds, the measured speeds per dimension (from results.md, with machine and date), when it pays off; mirror the thresholds and wording in `validation/timing.py` and the docs listed above.
- [ ] Step 4: `make -j10 test` → pass, 0 warnings; `python/.venv/bin/pytest validation/tests -q` in chunks < 3 min → pass, 0 warnings; `python -m validation.campaign {run,merge,analyse} --scale smoke --models rfvoter --root <scratch>` (three calls, `--threads 10` at most) → the rfvoter check passes; then the same at `--scale small` if its run fits in ~3 min.
- [ ] Step 5: list files.
