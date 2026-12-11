# Validation campaign

Every ODSP model run at production scale (on a SLURM cluster) or at small scale (on one
machine) and compared with theory. The result is a table of measured value, prediction (with
its citation) and deviation in σ for every check, plus one figure per check.

Run everything from the repository root, with the analysis package's Python:

```
make -j10 bin/odsp
python/.venv/bin/python -m validation.campaign <stage> --scale <scale> [options]
```

## Scales

| scale   | what for                                    | where           |
|---------|---------------------------------------------|-----------------|
| `smoke` | seconds; the pipeline under pytest          | any machine     |
| `small` | ~45 min at 10 threads; a regression check   | one machine     |
| `full`  | production statistics and sizes             | a SLURM cluster |

All three come from one definition per model (only sizes and statistics differ), so the
small scale exercises the same pipeline as the full one.

## Stages

| stage     | what it does |
|-----------|--------------|
| `list`    | the runs of each model and the jobs they split into |
| `run`     | run the jobs not done yet on this machine, then `merge`, then `analyse` |
| `slurm`   | write SLURM job arrays for the jobs not done yet |
| `status`  | per run: jobs done, merged or not; per model: analysed or not |
| `merge`   | join the jobs of every run whose jobs are all done into one output prefix |
| `analyse` | analyse every model whose runs are all merged; write `summary.csv` and `summary.md` |
| `timing`  | single-thread throughput of every model and the rf-voter speed-up, on this machine only (see [Timing](#timing)) |
| `table`   | the paper's LaTeX tables from `summary.csv` and the timing CSVs (see [Paper tables](#paper-tables)) |

Options (every stage):

- `--scale smoke|small|full` (required by every stage but `timing`);
- `--models a,b` to restrict the stage to some models (default: all);
- `--threads N`: the local thread budget of `run` (default 10). A job starts when the
  threads of the running jobs plus its own fit in the budget;
- `--force`: `run` reruns jobs already done, `slurm` lists them again (and removes their
  done markers), `merge` and `run` re-merge runs that are up to date;
- `--root DIR`: the results root (default `validation/results`);
- `--odsp PATH`: the driver binary used by `run` (default `bin/odsp`);
- `--conf FILE`: the SLURM configuration of `slurm` (default `validation/slurm.conf`);
- `--quick`: `timing` at tiny sizes, in seconds (a check of the stage; its numbers mean nothing).

The exit status is 0 when everything the stage attempted succeeded and 1 otherwise (a failed
job, merge or analysis, or a model skipped because its runs are not ready).

## How a run becomes jobs

A model (`validation/models/<name>.py`) declares, per scale, its logical **runs**: odsp
arguments, a seed, the threads per job and, for a large ensemble, a replica block size.
Each run is split into jobs:

- a sweep (`--sweep`, optionally `--sweep2`) gives one job per point, `--sweep-point i`:
  the job runs exactly what point i gets in the full sweep (same seed, same files);
- an ensemble with a `block` gives one job per block of replicas,
  `--replicas b --first-replica k` (same seed, disjoint replica ranges);
- both together give one job per (point, block); anything else is one job (e.g. a
  stationary run without `--sweep`, whose samples and histogram `merge` copies as they are).

Every job gets `--seed`, `--threads` and `--csv results/<scale>/<model>/parts/<run>/p<point>_b<first>`.
A job is **done** when `<prefix>.done` exists and its first line is the job's key,
`sha256:` and the hash of its odsp arguments (without `--csv`, so a moved results root keeps
its jobs done). The marker is written only when odsp exits with 0, so an interrupted or failed
job is simply run again by the next `run` (its partial outputs are removed first). A job whose
arguments changed since it ran (a model's settings edited) is **stale**: not done, run again by
`run` and listed again by `slurm`, and `status` counts it as stale; there is nothing to delete
by hand. Markers written before job keys existed are stale too (a one-time rerun). The
driver binary is not part of the key: after rebuilding `bin/odsp` with a change that affects
results, rerun with `--force` (or remove the affected `.done` markers). The marker
also holds the arguments and `wall_seconds`, the job's wall time, which can be compared with the
model's estimate. Locally, each job's output goes to `<prefix>.log`.

Each run may carry the model's estimate of its jobs' wall time (`Run.hours`, one value or one
per sweep point, and `Run.worst_hours` for jobs with a long tail, e.g. a replica that may run
to the step cap), computed at 2·10⁷ single-site updates per second per thread
(`core.UPDATE_RATE`, the figure the model tasks estimated with). `list` prints them and the
estimated CPU-h per model; `slurm` uses them for the time classes. The small run measured
0.4–0.9 of the estimate for most models (voter ~0.5, majority ~0.4, Ising/MV ~0.7), 1.1–1.6
for q-voter, nonlinear voter and Potts (the Potts L = 48 points 1.3): the estimates are
conservative for the long jobs except Potts, whose L = 192 points (4.2 h estimated) may take
~5.5 h.

`merge` joins a run's jobs with `odspy.merge` into `results/<scale>/<model>/<run>`, which
odspy then reads as if it came from one run; its provenance is the merged run's (the
configuration and the `# command:` line give the total `--replicas`, no `--sweep-point` or
`--first-replica`, the merged `--csv`: the one command that reproduces it), and a
`# merged by odspy from:` line lists the parts. A merge is redone only when a job finished after
it (or with `--force`); a failed merge leaves no merged outputs behind.

**Majority coarsening after the ensemble-centred `length`.** The only campaign run with
`length` in a time series is `majority/coarsening`. Its parts written before the
ensemble-centred `length` (the small run locally, the full run on the cluster) have no
`_pairs.csv`, so a re-merge of their blocks (small: 10 × 6 replicas; full: 8 × 25 replicas
on 512²) is refused, while their `.done` markers keep the jobs "done" (the binary is not part
of the job key), so `run` and `slurm` do not rerun them by themselves. The merged outputs
already there stay valid and analyse as before: the check (1/rho, ruling R19) is unchanged,
and the `length` diagnostic is labelled as the older per-configuration estimator. A rerun
matters only for the ensemble-centred `length` diagnostic. To rerun: delete
`results/<scale>/majority/parts/coarsening/*.done`, then rerun all the coarsening blocks with
one driver build (`run --scale small --models majority` locally; `slurm --scale full
--models majority` on the cluster, as in [On a SLURM cluster](#on-a-slurm-cluster), then
`merge` and `analyse`). Do **not** use `--force --models majority`: it reruns every
majority job, the expensive stripes runs included. (The smoke run is one block, which
merges without a pairs file.)

`analyse` calls each model's analysis only when all its runs are merged and up to date;
otherwise the model is skipped and `log.txt` names the runs it waits for. A model whose
analysis raises is reported (with the traceback) and the others still go into the table.
Each model's checks are kept in `results/<scale>/<model>/checks.json`, so analysing one
model (`--models`) leaves the other models' rows in the summary.

## Locally

```
python/.venv/bin/python -m validation.campaign list --scale small
python/.venv/bin/python -m validation.campaign run --scale small --threads 10
python/.venv/bin/python -m validation.campaign status --scale small
```

`run` can be interrupted and started again: it runs only the jobs not done, merges only
what changed and re-analyses. Interrupting kills the running jobs (they restart from scratch
next time), so a run cut into short slices (e.g. `timeout -s INT 165 ... run`) needs slices
longer than its longest job: at small scale the majority-vote L = 64 points take ~150 s each
(on 2 threads, 5 at once), every other job under 90 s.

Measured small-scale cost (2026-11-29, a 12-core VM, `--threads 10`): 3781 jobs, 7.2
thread-hours in total (per model, in thread-minutes: bounded confidence 240, MV 49, Potts 32,
Sznajd 24, voter 24, Ising 24, q-voter 21, majority 16, the rest under 2), so about 45 minutes
of wall time at 10 threads when run uninterrupted. The run here, cut into 165 s slices, took
~69 min, read from the time stamps of `log.txt` and of the markers: 11-26 15:14:32 to ~15:54
(14 slices), 11-29 21:09:35 to 21:25:39 (the MV L = 64 points, run two at a time after a
failed slice; ~6 min of it lost to killed attempts) and 21:25:54 to 21:39:35 (5 slices and
the analysis). Merging and analysing all 44 checks takes ~30 s.

## On a SLURM cluster

1. **One clean build, never rebuilt until the merge.** Commit every change (and push it),
   make a clean checkout of that commit on the cluster, build `bin/odsp` there
   (`make -j10 bin/odsp`) and create the Python environment (`python/.venv`) as in the main
   README. Check that `bin/odsp --version` shows the commit **without `-dirty`**: every
   output records the driver's version and commit, and `merge` refuses to join outputs of
   different ones. Do **not** rebuild `bin/odsp` (or edit the checkout) until
   `campaign merge` is done: the binary is not part of the job key, so the jobs already done
   keep their markers, and a rebuild in the middle leaves runs whose parts were written by
   two builds, which can no longer be merged. `campaign slurm` prints a WARNING (it does not
   refuse) when `bin/odsp --version` says `-dirty` or cannot be run.
2. Copy `validation/slurm.conf.example` to `validation/slurm.conf` and edit it (the file is
   not tracked by git). Keys (all but `time_long`, `long_hours` and `max_array_size`
   required; all but `time` may be empty, which leaves that line out):

   | key              | meaning |
   |------------------|---------|
   | `partition`      | `#SBATCH --partition` |
   | `account`        | `#SBATCH --account` |
   | `time`           | wall-time limit of one array task (one job) of the default class, `#SBATCH --time` |
   | `time_long`      | optional: the limit of the long class (jobs estimated above `long_hours`); without it every job uses `time` |
   | `long_hours`     | optional, default 1: jobs whose estimated wall time (worst case where the model gives one) exceeds this many hours go to the long class |
   | `mem`            | memory per task, `#SBATCH --mem` |
   | `max_concurrent` | at most this many tasks of one array at once, `--array=1-n%max` |
   | `max_array_size` | optional, default 1000: at most this many jobs per array script; keep it below the cluster's `MaxArraySize` (`scontrol show config \| grep MaxArraySize`, 1001 by default) |
   | `setup`          | one shell line run before the job, e.g. `module load gcc` |

   **Time classes.** Jobs are split by their estimated wall time (`Run.hours`, see
   [How a run becomes jobs](#how-a-run-becomes-jobs)) so that the few long jobs do not force
   every short one to request a long limit: jobs estimated above `long_hours` go to separate
   arrays (`array_long_t<n>.sbatch`) that request `time_long`, every other job (and any job
   without an estimate) requests `time`. With the example conf (`time = 04:00:00`,
   `time_long = 2-00:00:00`, `long_hours = 1`) the full scale gives:

   | array | jobs | threads | class / limit | estimated CPU-h | longest job (estimate) |
   |---|---|---|---|---|---|
   | `array_t1_1`, `_2`, `_3` | 1000, 1000, 715 | 1 | default, 4 h | 53, 35, 77 | 0.75 h |
   | `array_t4` | 896 | 4 | default, 4 h | 253 | 0.7 h |
   | `array_t8` | 108 | 8 | default, 4 h | 88 | 0.6 h (MV L = 128) |
   | `array_long_t1` | 150 | 1 | long, 2 days | 208 | 2.8 h worst case (HK fixed-order and random-order sweeps, N = 10⁴; 78–90 min measured) |
   | `array_long_t2` | 500 | 2 | long, 2 days | 623 | 12 h worst case (majority stripes L = 256; typically 20–60 min) |
   | `array_long_t4` | 76 | 4 | long, 2 days | 1010 | 4.2 h (voter, largest sizes) |
   | `array_long_t8` | 27 | 8 | long, 2 days | 1500 | 11 h (MV L = 256; Ising L = 256 5.5 h, Potts L = 192 4.2 h) |

   4472 jobs, about 3850 CPU-h (the bounded-confidence estimates recalibrated on the full run's
   wall times, 2026-12-03: HK sequential sweeps ~20 s per replica at N = 10⁴, scaled as N³;
   Deffuant at the step cap for N ≥ 16000 and for the count runs). `slurm` logs this table for the jobs not yet done and warns
   when an estimate exceeds its class's limit. The default class's 4 h is 4x its longest
   estimate and the long class's 2 days 4x the longest one: ask for more on shared or
   virtualised nodes (slowdowns of up to 5x were seen on a local virtual machine). A job that
   hits the limit is killed and run again from the start by the next `slurm` call (jobs do not
   checkpoint). The majority-rule stripe blocks at L = 256 (20 replicas on 2 threads) usually
   take 20–60 min, but a replica caught in a long-lived diagonal stripe (decay time ~ 0.06 L³
   sweeps, about 55 min at L = 256) runs alone: the slowest of the ~400 such replicas is
   expected near 5.5 h, and a replica that runs to the step cap (1.23·10⁷ sweeps, chosen so that
   fewer than 0.01 replicas of the whole run are expected to reach it) takes about 11.2 h, the
   worst case of that job. If such a job is killed by the time limit it would time out again
   with the same seed: run its line from `jobs_long_t2.txt` by hand without a limit, or lower
   the cap (`TAU_DIAG` or `CAPPED_EXPECTED` in `validation/models/majority.py`) and run `slurm`
   again, which reruns that whole size (a capped replica counts as not frozen in stripes and is
   reported in the row).

3. Write the arrays, test them on the cluster, then submit every script it lists:

   ```
   python/.venv/bin/python -m validation.campaign slurm --scale full
   for f in validation/results/full/slurm/array_*.sbatch; do bash -n "$f" || echo "BAD $f"; done
   sbatch --array=1-2 validation/results/full/slurm/array_t1_1.sbatch   # a 2-task trial
   # when both tasks have ended: their two jobs' <prefix>.done markers exist (status, or
   # head -n 1 on the markers of lines 1-2 of jobs_t1_1.txt); then submit everything:
   sbatch validation/results/full/slurm/array_t1_1.sbatch     # its first 2 tasks are skipped
   sbatch validation/results/full/slurm/array_t4.sbatch       # ... one sbatch per script
   ```

   `bash -n` checks each script's syntax with the cluster's bash (the job list is a heredoc
   inside `$( )`, checked here on bash 5.2 only); the trial array checks the partition,
   account, setup line and paths end to end (`--array` on the command line overrides the
   script's `#SBATCH --array`). The scripts carry their job lists and reach ~2 MB at full
   scale (longer cluster paths make every line longer: each prefix appears 4 times per line);
   SLURM refuses scripts above `max_script_size` (4 MB by default, `scontrol show config |
   grep -i max_script_size`; sites may set it lower): if yours is smaller, lower
   `max_array_size` in the conf so that each script holds fewer jobs.

   Jobs are grouped by time class and thread count, and a group with more than
   `max_array_size` jobs is cut into several scripts, `array_t<n>_1.sbatch`,
   `array_t<n>_2.sbatch`, ... (`array_long_t<n>...` for the long class). Each script requests
   `--cpus-per-task=<n>` and its class's limit, and carries its own job list: task i runs line i,

   ```
   [ "$(head -n 1 <prefix>.done 2>/dev/null)" = <key> ] || { cd <repo> && rm -f <prefix>.done <prefix>_* <prefix>.* &&
     t0=$SECONDS && bin/odsp <args> && printf '%s\n%s\nwall_seconds %s\n' <key> '<args>' "$((SECONDS - t0))" > <prefix>.done; }
   ```

   (one line), so a job already done with the same arguments is skipped; otherwise what an
   earlier attempt of the same job left (a stale marker and its outputs: the files whose
   names start with `<prefix>_` or `<prefix>.`, as the local runner removes them) is removed
   before the job runs, so a failed rerun leaves no marker and a rerun whose arguments no
   longer write some output leaves no old file for `merge` to pick up. Prefixes are
   `p<point>_b<first>` without leading zeros, so these patterns never match another job's
   files (`p1_b1_*` does not match `p1_b10_...` or `p11_b1_...`). The marker is the one the
   local runner writes, and a task id outside the list exits with an error.
   Because sbatch keeps a copy of the script, a later `slurm` call (which rewrites the
   scripts in `results/full/slurm/`) cannot change what already submitted arrays run.
   `jobs_[long_]t<n>[_<k>].txt` is a readable copy of each script's list. Task output goes to
   `results/full/slurm/logs/`.
4. When the arrays have finished (or been cancelled; a job still running in an old array
   is not done yet and would be listed again), `status` shows what is done. Run `slurm`
   again to write arrays for the jobs that failed or timed out (only those), then

   ```
   python/.venv/bin/python -m validation.campaign merge --scale full
   python/.venv/bin/python -m validation.campaign analyse --scale full
   ```

   A run whose merge fails (odspy's refusal, or any unexpected error, logged with its
   traceback) is reported in `log.txt` and on the terminal, the other runs are still merged,
   and the stage exits with 1. Only after `merge` has succeeded may `bin/odsp` be rebuilt.

## Outputs

Under `results/<scale>/` (not tracked by git):

- `<model>/parts/<run>/`: the jobs' outputs, `.done` markers and logs;
- `<model>/<run>_*.csv`, `<model>/<run>_config.txt`: the merged runs;
- `figures/`: one figure per check;
- `summary.csv` (full precision: model, check, quantity, measured, error, predicted,
  predicted_error, source, sigma, dof, p, fit_p, tolerance_sigma, one_sided, sizes,
  statistics, warnings, figure; fit_p blank for rows without a χ² fit) and `summary.md` (the
  same as tables with a caption: the checks against a predicted value, `!` after p or after
  fit p when that test fails, then the qualitative (one-sided) checks with their one-sided
  p);
- `paper/`: the paper's LaTeX tables (`campaign table`, see [Paper tables](#paper-tables));
- `log.txt`: what every `run`, `slurm`, `merge`, `analyse` and `table` did, skipped or failed.

σ = (measured − predicted) / hypot(error, predicted error). **dof** (`Check.dof`) is the number
of degrees of freedom of the error (ruling R16): ∞ (Gaussian) for binomial errors and errors
over many independent replicas; chains − 1 for the leave-one-chain-out errors of a few Markov
chains (Ising, Potts, majority vote, q-voter, noisy voter), kept for the crossings, collapses,
weighted ratios and fits built on such points; bootstrap time-series fits (Hotelling) keep the
points' dof and their errors. **Ruling R16b** (user decision 2026-11-30, fixed before the
full-scale data; it replaces R16a, under which a fit whose errors odspy had scaled by √(χ²/ν)
took min(points' dof, ν), so that at full scale, with ν = 2, a misfit row needed |σ| > 19 to
be flagged): a row whose error comes from an ordinary χ² fit (every finite-size-scaling
exponent, the voter size fits; for the one-sided `sznajd.lattice_step` and `hk.clusters` see
R16c below) gets **two tests**.
(1) The parameter against theory: σ and p use the *unscaled* fit error (`analysis.unscaled_error`
divides odspy's √(χ²/ν) factor out; the same fit) and the points' dof. (2) The goodness of
fit: **fit p** (`Check.fit_p`, `analysis.fit_p`) = P(F(ν, d) ≥ χ²/ν), ν the fit's residual
degrees of freedom and d the points' dof (the χ²_ν survival function for d = ∞); the F form is
an approximation that allows for point errors estimated from d-dof chains. A two-sided fit
row is flagged when either test fails (fit p below the same two-sided 0.0027, or NaN).
**Ruling R16c** (user decision 2026-11-30, also fixed before the full-scale data; it refines
R16b for one-sided rows only): a one-sided fit row (`sznajd.lattice_step`, `hk.clusters`)
takes the *stricter* error, since for an inequality a larger error makes passing harder:
odspy's error as reported, i.e. scaled by √(χ²/ν) when odspy scaled it for misfit, with
dof = min(points' dof, ν) in that scaled case and the points' dof otherwise
(`analysis.one_sided_fit_error`). Its fit p is still computed and shown, but does not flag
the row (the line is only a summary of the inequality, not a model); when it is below
0.0027 the row's warnings say so (`analysis.one_sided_fit_warnings`). **p** is the two-sided p-value of σ under Student's t
with that dof, and a row is flagged (`!`, "investigate") when p < 0.0027, the Gaussian 3σ
level (`Check.tolerance_sigma` = 3 is kept as the Gaussian-equivalent level), or when p is
NaN: with 7 dof that is |σ| > 4.5, with 15 dof |σ| > 3.6 (the caption lists the dofs of the
table). A one-sided check (`Check.one_sided = "below"`, e.g. an
exponent that must be negative where no value is predicted) tests H0: measured ≥ predicted;
its one-sided p = P(T ≤ σ) must be below 0.00135 and the row is flagged otherwise. Such rows
are in a separate "Qualitative (one-sided) checks" block of `summary.md`. At full scale the
table reports σ, dof, p and fit p; at smoke and small scale it doubles as a regression check.

Every crossing or threshold row (`ising.tc`, `potts.tc`, `mv.qc`, `qvoter.pc_q3/q4`,
`deffuant.threshold`, `hk.threshold`, `majority.stripes`) reports the value at the largest
size(s) as measured, without extrapolation, with every size's (or pair's) value as the drift
and the caveat that a residual finite-size shift may remain (ruling R17; the smoke tests
assert both). Where the two curves of a pair cross more than once, every Binder-crossing row
(Ising, Potts, majority vote, q-voter) uses one rule (`_critical.walk_pairs`): the crossing
nearest the previous pair's, starting from the centre of the smallest size's grid; the row's
warnings say how often the two largest sizes cross.

**Reproducibility.** Fixed seeds make every run reproducible on the same platform (the small
run repeated from scratch after the job-key change reproduced every row: same values and σ to the digits shown). Trajectories also
depend on the C++ standard library's distributions and `std::shuffle`
(`uniform_int_distribution`, the HK sweep orders, ...): the same seed gives different (equally
valid) trajectories with another standard library (libstdc++, libc++, MSVC).

## Timing

```
make -j10 bin/odsp
python/.venv/bin/python -m validation.campaign timing
```

A separate stage, independent of the scale: run it on one **otherwise idle** machine, never
on shared cluster nodes and never through `slurm` (other jobs, frequency scaling and
virtualisation all change the numbers; drifts of up to 2x between runs were seen on a local
virtual machine). Every job runs alone, single-threaded (`--threads 1`, `ODSP_MAX_THREADS=1`),
so the stage uses one core, plus ~8% of another for the thread that polls the speed-up runs'
time series (harmless on an idle multi-core machine; on a 1–2 vCPU machine it competes with
the driver and slows the timed runs). It takes about 6.5 minutes on a 2025
laptop core (Intel Core Ultra 7 265H): ~4 min of throughput and ~2.5 min of speed-up runs.

- **Throughput**, `results/timing.csv`: sweeps per second of every model of the driver's
  catalog, as in `benchmarks/run_benchmarks.sh` section I (`--task run --stop false`), at
  N = 64² and 1000², on the 2D lattice or on the complete graph as the campaign runs each model
  (column `graph`), with the campaign's parameters (column `options`): Ising and Potts at T_c,
  majority vote at q_c, q-voter q = 3 at p_c, Deffuant and HK at their thresholds; HK both in
  its default synchronous mode and in the ordered mode of the campaign's threshold runs (whose
  large row is at N = 10⁴: an ordered sweep of the complete graph costs O(N²); both its rows
  time the converged state). Each timing is wall(n + 1 sweeps) − wall(1 sweep), which removes
  start-up, with n chosen for ~2–3 s; every row is timed once, then every row again (3 rounds;
  9 for the short 64² voter and rf-voter rows), so a slow period shows up in the range
  (`seconds_min`, `seconds_max`) instead of shifting one row. `cpu_seconds` is the child's CPU
  time (equal to the wall time when nothing else competes), `load_1min` and `steal_seconds`
  are sampled per row. `absorbed` rows (open markers in the figure) also time sweeps of the
  absorbed state: at 64² majority rule, Sznajd, Deffuant and HK end absorbed or converged, so
  quote the 1000² rows as active-state throughputs. Both rf-voter rows time its direct regime
  only: at 64² its 3000 sweeps end before ρ first falls below 0.03 (seed 1: in sweep 3396),
  so with the same seed it follows the voter row's trajectory exactly and the two rows compare
  the cost of the same updates; at 1000² ρ stays above 0.2. Neither row times the jump regime
  (the speed-up below does). For the paper quote 2 significant figures with the range over
  the repeats (column `quote`); the CSV keeps full precision.
- **rf-voter speed-up**, `results/timing_speedup.csv`: the voter and the rejection-free voter
  coarsening from a random state to consensus on a 128² lattice (5 seeds), timed in windows of
  ~370 sweeps within each run (a thread polls the size of its time series file, which grows by
  one ~8 KB buffer at a time) and binned by the active-link density ρ, separately for the
  rf-voter's two regimes (column `regime`: direct, until its time series first differs from the
  voter's with the same seed; jump, after that): the speed-up is the voter's seconds per sweep
  over the rf-voter's in each bin, with a cluster-bootstrap error over seeds (`speedup_err`;
  none with fewer than 5 windows or 2 seeds in the bin), the
  range over seeds and the share of the time spent recording ρ (`record_share`, which biases
  the lowest bins low). The published `timing_speedup.csv` (cluster run, Xeon E5-2643 v4, git
  48997bb) predates the rf-voter's speed fix (2026-12-10). There the direct regime took
  ~15% more time per sweep than the voter (speed-up 0.86), and the jump regime, entered when ρ
  first dipped below 0.1 and kept until ρ exceeded 0.2, was 1.4–1.7x slower than the voter at
  ρ = 0.1–0.2 (speed-up 0.71 at [0.1, 0.15), 0.60 at [0.15, 0.2)); it was already faster below
  ρ = 0.1 (1.02 at [0.07, 0.1), 1.4 at [0.05, 0.07), 2.0 at [0.03, 0.05)) and reached ≈ 10 at
  [0.005, 0.01) and 24 at [0, 0.005) (ranges over seeds 8.8–10.5 and 22.6–40.8 respectively;
  the lowest windows last only a few ms and come from few seeds, so these bins carry ±30–50%
  per seed and get no `speedup_err`: quote them as an order of magnitude). A first local run
  on a laptop had given ~30% (0.77) and ~2x (0.45). Since the fix the direct regime draws
  exactly as the voter and costs 0–10% less per sweep in 1D/2D and 0–14% in 3D, more as
  ρ → 0 (~19% in 2D, ~27% in 3D), and the jump regime is entered below ρ = 0.03 and left
  above ρ = 0.045: expect speed-up ≈ 1 (direct regime) down to ρ ≈ 0.03, where the jump
  regime starts on the descent, and jump-regime gains below it; the timing stage must be rerun
  on the cluster to replace these numbers. `results/timing_runs/` keeps each run's windows.
  - *Thresholds.* `ENTER_JUMP_BELOW` = 0.03 and `LEAVE_JUMP_ABOVE` = 0.045
    (`include/RejectionFreeVoterModel.hpp`) were calibrated on the laptop above (Intel Core
    Ultra 7 265H, g++ 13.3 `-O2`, 2026-12-11) by the rule "smallest measured break-even, never
    slower": the voter against the rf-voter forced into each regime, coarsening on periodic
    lattices (1D ring of 2×10⁵ sites, 2D 64² and 128², 3D 24³), broke even with the jump regime
    at ρ ≈ 0.06 in 1D and 2D and ≈ 0.049 in 3D (linear interpolation between bin centres), so
    leave = 0.045 (rounded down to a multiple of 0.005) and enter = 0.7 × leave rounded to
    0.005 = 0.03. They are conservative: the break-even on the cluster may be higher (in the published
    cluster data the old jump regime, with 3–4 neighbour scans per flip against one now, already
    beat the voter at ρ = 0.05–0.1), in which case the rf-voter runs its direct regime, at the
    voter's speed, where it could already gain. To check or retune on a machine, run the
    benchmark there, single-threaded and one process at a time on an otherwise idle node
    (~10 min; a single-core SLURM job on the cluster), from the repository root:

    ```
    g++ -std=c++17 -Wall -Wextra -pthread -Iinclude -O2 benchmarks/rfvoter_breakeven.cpp -o bin/rfvoter_breakeven
    mkdir -p benchmarks/results; B=benchmarks/results/breakeven.csv
    for s in 1 2 3; do bin/rfvoter_breakeven 1 200000 $s 12; done  > $B
    for s in 1 2 3; do bin/rfvoter_breakeven 2 128 $s 25; done    >> $B
    for s in 1 2 3 4; do bin/rfvoter_breakeven 3 24 $s 25; done   >> $B
    python/.venv/bin/python benchmarks/rfvoter_breakeven.py $B
    ```

    (arguments: dimension, side, seed, cap in seconds per model; the 2D and 3D runs reach
    consensus within the cap, the 1D ring gets below ρ = 0.005). The script prints the per-bin table, each
    system's break-even and the constants the rule gives (leave = the smallest break-even
    rounded down to a multiple of 0.005, enter = 0.7 x leave rounded to 0.005). To retune, set the two constants in
    the header, set `LEAVE_JUMP` / `ENTER_JUMP` in `validation/timing.py` to the same values (a
    test checks they agree), rebuild `bin/odsp`, and rerun the `rfvoter` check and the timing
    stage (the rf-voter's random stream after a switch changes).
- **Figure** `results/timing.pdf/.png`: updates per second of every row, and the speed-up
  against ρ in each regime.

The `timing.csv` preamble records the ODSP version and commit, the compiler (from the binary)
and the makefile's release flags (read from its text; make is not run), the CPU and its
frequency governor, the date and the 1-minute load average before and after (near 0 before on
an idle machine; the stage's own job adds up to ~1). Timings are stated, not compared with a
prediction, and never enter `summary.csv`.
`python -m validation.campaign timing --quick` checks the stage in ~15 s (32² rows, the
rf-voter's on 96², each sized for ≥ ~0.3 s of timed work and differenced against the fastest of 2
start-up runs, so a loaded machine cannot make a timing ≤ 0; its numbers mean nothing).

## Paper tables

```
python/.venv/bin/python -m validation.campaign table --scale full
```

Reads `results/<scale>/summary.csv`, `results/timing.csv` and `results/timing_speedup.csv` (it
computes nothing: each row's σ, p and flag come from `Check`, rebuilt from the summary row) and
writes `results/<scale>/paper/` (`validation/paper.py`); rerun it whenever the results change,
never edit its output. It refuses (FAILED in `log.txt`) a missing, empty or malformed summary.

- `validation_table.tex`, Table 1 (a `longtable`): every check, grouped by model in the
  paper's order, the one-sided checks in a final block (their one-sided p written p₁). Observable
  is a curated label per check (`paper.LABELS`; the sizes come from the row, so the labels fit
  every scale, and every smoke test asserts each of its checks has one); Measured and Predicted
  in concise notation (`0.26957(4)`: the error to 2 significant digits when its leading digit
  is 1 or 2, else 1; exact predictions as fractions such as `7/4`); Ref. `\cite{<source key>}`;
  σ with a dagger on flagged rows; dof; p; fit p. Footnotes, lettered in order of first use:
  the definition of M_N; the ρ(t)-exponent row's prediction (the same fit to the exact ρ(t));
  crossing, threshold and largest-size rows (no extrapolation); the majority-vote exponents'
  shift with the cited q_c ± its uncertainty; the Deffuant major cluster and how the rate
  equation's predictions and error are built; the flagged Deffuant rows (numbers only, from each
  row's drift over N; a cause only where the warnings document one); the HK threshold's
  prediction (midpoint of Fortunato's bracket, half-width/√3). Set in `\footnotesize` with
  `\tabcolsep` 2.5 pt; the Observable column takes what the other columns leave of
  `\linewidth` (estimated from glyph widths; about 335 pt on a 345 pt line at full scale).
- `timing_table.tex`, Table 2: throughput per model in Table 1's order at both sizes (the
  `quote` column; a row timed at another N, HK ordered at 10⁴, is marked), with the machine, the
  compiler that built ODSP, the flags and the commit from the CSV's preamble in the caption.
- `speedup_table.tex`, Table 3: the rf-voter's speed-up per regime and ρ bin.
- `citations.tex`: a `\bibitem{<key>}` with a short curated reference
  (`paper.BIBLIOGRAPHY`, built from the references of `theory.CITATIONS`) for every source
  Table 1 cites: a starting point to merge into the paper's bibliography.
- `README.txt`: the same in one paragraph, with the width estimate.

The tables need `\usepackage{booktabs,longtable,amsmath}` only. Tables 2 and 3 are skipped
(with a note in `log.txt`) when the timing stage has not run.

## Adding a model

A module `validation/models/<name>.py` defines

```python
NAME = "<name>"
def runs(scale: str) -> list[Run]: ...                              # validation.core.Run
def analyse(scale: str, data: Path, figures: Path) -> list[Check]: ...  # validation.core.Check
```

where `data` is `results/<scale>/<name>/` (the merged prefix of run `r` is `data / r`).
Give each `Run` a time estimate (`hours`, `worst_hours`; `core.job_hours` computes one from
sweeps, sites, replicas and threads) and each `Check` its `dof` when its error rests on few
chains (`analysis.chains_dof`).
Run arguments never contain `--csv`, `--seed`, `--threads`, `--sweep-point` or
`--first-replica`: the campaign sets them. Every `Check.source` is a key of
`theory.CITATIONS`. The package registers every such module by `NAME`.

`validation/analysis.py` holds the helpers the model analyses share: `weighted_ratio` and
`ratio_check` (simulation / theory over several points, predicted 1), `exponent_check` (a fit
parameter from an odspy `FitResult`, with the fit's warnings and quality in `Check.warnings`,
the unscaled error and `fit_p` of ruling R16b; any other row built on an ordinary χ² fit uses
`unscaled_error` and `fit_p` the same way), `plot_ratio`, `plot_exponent` and `save_figure`
(`figures/<check>.pdf/.png`). Each model has a smoke test `validation/tests/test_models_<name>.py` built on `tests/smoke.py`'s `run_smoke`.

## Tests

```
python/.venv/bin/pytest validation/tests -q
```
