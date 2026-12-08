# Sign Changes per Stationary Chain Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** The `stationary` task counts how often the sampled x changes sign in each chain, writes `sign_changes` / `sign_changes_min`, and raises a note (driver, odspy, validation) when a chain of a sign-symmetric x changed sign fewer than 2 times.

**Architecture:** The count is computed in the driver from each chain's samples (`Chain::st.m` in `task_stationary`, `src/driver/Tasks.hpp`), only when a symmetry predicate says x can change sign by the model; otherwise NaN. odspy reads the columns; the campaign's condensed notes reuse odspy's flag.

**Tech Stack:** C++17 header-only driver (tests in `tests/`, `make -j10 test`), Python odspy (`python/odspy`), validation (`validation/`), venv `python/.venv`.

**Spec:** `docs/superpowers/specs/2026-12-08-sign-change-counter-design.md`

## Global Constraints

- Branch `campaign-followups`; the USER commits (never `git add/commit/stash/checkout/reset`); "Commit" steps below mean: list the files for the user.
- ≤ 10 CPUs at once (`make -j10` at most); foreground commands < ~3 min; no Monitor / run_in_background.
- 0 compiler warnings; Python: numpy/scipy/matplotlib only.
- Threshold: a chain with **fewer than 2** sign changes triggers the note.
- A sign change = consecutive non-zero samples of opposite sign; exact zeros skipped (last non-zero sign kept).
- Non-symmetric x: both columns NaN, no note.
- Existing columns and outputs byte-identical apart from the two new columns (and the note when it fires); files without the columns: no new note.

## Review Focus

- A chain whose samples are all exactly 0 (e.g. absorbed at m = 0 is impossible for ±1 m with odd N, but possible for even N): count 0 changes → note fires only if symmetric; test it.
- One chain (R = 1): `sign_changes_min` equals `sign_changes`; the note text must not say "chains" in plural nonsense — use the same wording rule as the existing NOTE for R = 1.
- Sweeps (`--sweep`, `--sweep2`, `--sweep-point`) and `odspy.merge` of split sweep tables: the new columns must merge like other per-point columns (sum? no — they are per point, copied); test a merged sweep keeps them.
- Ising with `--h 0.1`, Potts `order`, any `--zealots`: NaN columns, no note (test each).
- Old CSVs (no columns): odspy flags unchanged (test).

---

### Task 1: Driver — count, symmetry predicate, columns, NOTE

**Files:**
- Modify: `src/driver/Tasks.hpp` (`task_stationary`, ~678-940: per-chain count, row columns after `tau_abs`, NOTE next to the existing sign NOTE ~927)
- Modify (if the predicate needs model facts): `src/driver/Setup.hpp` / `src/driver/Catalog.hpp`
- Test: `tests/test_error_bars.cpp` (stationary notes live there) or a new `tests/test_sign_changes.cpp` (add to the makefile's test list the way existing test files are)

**Interfaces:**
- Produces: `inline long long count_sign_changes(const std::vector<double>& x)` (in `Tasks.hpp` or `include/Statistics.hpp`, whichever holds similar helpers); `template <typename T> bool x_sign_symmetric(const Setup<T>& s, const TaskParams& t)`; stationary row columns `sign_changes`, `sign_changes_min` (doubles; NaN when not symmetric).

- [ ] **Step 1: Write the failing tests**
  - `count_sign_changes({1,-1,1,-1}) == 3`; `({1,1,1}) == 0`; `({1,0,0,-1}) == 1` (zeros skipped); `({0,0}) == 0`; `({}) == 0`; `({-0.5, 0.2, 0.0, 0.3, -0.1}) == 2`.
  - `x_sign_symmetric`: true for Ising (h = 0, observable m), majority-vote, noisy voter, q-voter on m; false for Ising `--h 0.1`, Potts (observable `order`), any model with `--zealots`, a continuous model.
  - Driver run (use `DriverTestHelpers.hpp`): Ising 8×8 at T = 1.5, `--init up`, `--replicas 3`, short chains → row has `sign_changes_min` < 2 and stdout contains the new NOTE text; Ising 8×8 at T = 5 → `sign_changes_min` ≥ 2 and no NOTE; Potts → both columns NaN in the CSV and no NOTE; existing columns unchanged against a run of the same command (compare all pre-existing columns' values).
- [ ] **Step 2: Run them, see them fail** — `make -j10 test FILTER=<names>` (or the project's filter syntax): compile errors / missing columns. Record the output.
- [ ] **Step 3: Implement** the helper, the predicate (observable is the ±1 magnetization `m` of a binary up–down symmetric rule, `h == 0` for Ising, no zealots), per-chain counts over `ch.st.m`, `sign_changes` = sum, `sign_changes_min` = min, both NaN when not symmetric; NOTE when symmetric and `sign_changes_min < 2`:
  `NOTE: x changed sign fewer than 2 times in <k of R chains | the chain> (sign changes: total S, fewest per chain M): the plain mean and N var(x), and their errors, are unreliable; |mean|, abs_susceptibility and Binder are fine.`
  Keep the existing NOTE logic as is (both may print).
- [ ] **Step 4: Run** `make -j10 test` → all pass, 0 warnings; `make -j10 bin/odsp`.
- [ ] **Step 5: Commit** (user): `src/driver/Tasks.hpp`, any Setup/Catalog change, the test file(s), makefile if touched.

### Task 2: odspy and validation notes, docs

**Files:**
- Modify: `python/odspy/helpers.py` (`stationary_flags` ~473: new key `'never'`; `stationary_caveats` ~515: one line per kind, same style as `'sign'`)
- Modify: `validation/analysis.py` (`stationary_notes` ~311: fold `'never'` points into the condensed sign line)
- Modify: `README.md` (stationary output columns), `validation/README.md` (remove the "never-flipping chains cannot be flagged" blind spot), `TODO.md` (mark "Sign changes per chain" done, 2026-12-08)
- Test: `python/tests/test_helpers.py`, `validation/tests/test_analysis.py`

**Interfaces:**
- Consumes: CSV columns `sign_changes`, `sign_changes_min` (Task 1).
- Produces: `stationary_flags(table)["never"]` — bool array, true where `sign_changes_min` is finite and < 2.

- [ ] **Step 1: Failing tests** — synthetic Table with `sign_changes_min = [0, 1, 2, nan]` → `never == [T, T, F, F]`; table without the columns → `never` all False and the other flags unchanged; `stationary_caveats` contains one line naming the flagged points and saying the plain mean and N var(x) are unreliable, |x|, chi', Binder fine; `stationary_notes` puts never-flipping points into its single condensed line (no second line).
- [ ] **Step 2: Run, see them fail** — `python/.venv/bin/pytest python/tests/test_helpers.py validation/tests/test_analysis.py -q`.
- [ ] **Step 3: Implement** the flag, caveat line and condensed note; update the docs.
- [ ] **Step 4: Run** `python/.venv/bin/pytest python/tests validation/tests -q` (in chunks under 3 min) → all pass, 0 warnings; `make -j10 bin/odsp` first (validation smoke tests run the driver).
- [ ] **Step 5: Commit** (user): the files above.
