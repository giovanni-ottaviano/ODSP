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
| `small` | about an hour; a regression check           | one machine     |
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
A job is **done** when `<prefix>.done` exists: it is written only when odsp exits with 0, so
an interrupted or failed job is simply run again by the next `run` (its partial outputs are
removed first). Locally, each job's output goes to `<prefix>.log`.

`merge` joins a run's jobs with `odspy.merge` into `results/<scale>/<model>/<run>`, which
odspy then reads as if it came from one run. A merge is redone only when a job finished after
it (or with `--force`); a failed merge leaves no merged outputs behind.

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
what changed and re-analyses.

## On a SLURM cluster

1. Build `bin/odsp` on the cluster, and create the Python environment (`python/.venv`) as in
   the main README.
2. Copy `validation/slurm.conf.example` to `validation/slurm.conf` and edit it (the file is
   not tracked by git). Keys (all but `max_array_size` required; all but `time` may be
   empty, which leaves that line out):

   | key              | meaning |
   |------------------|---------|
   | `partition`      | `#SBATCH --partition` |
   | `account`        | `#SBATCH --account` |
   | `time`           | wall-time limit of one array task (one job), `#SBATCH --time` |
   | `mem`            | memory per task, `#SBATCH --mem` |
   | `max_concurrent` | at most this many tasks of one array at once, `--array=1-n%max` |
   | `max_array_size` | optional, default 1000: at most this many jobs per array script; keep it below the cluster's `MaxArraySize` (`scontrol show config \| grep MaxArraySize`, 1001 by default) |
   | `setup`          | one shell line run before the job, e.g. `module load gcc` |

   `time` is one limit for every array, so it must cover the longest job of the scale. A
   job that hits it is killed and run again from the start by the next `slurm` call (jobs
   do not checkpoint). At full scale the longest jobs are the finite-size-scaling points at
   the largest size, 16 chains on 8 threads (two rounds of chains), estimated at 2e7
   single-site updates per second per thread: majority vote L = 256 about 11 h, Ising
   L = 256 about 5.5 h, Potts L = 192 about 4.2 h. The zero-temperature majority-rule stripe
   blocks at L = 256 (20 replicas on 2 threads) usually take 20-60 min, but a replica caught in
   a long-lived diagonal stripe (decay time ~ 0.06 L^3 sweeps, about 55 min at L = 256) runs
   alone: the slowest of the ~400 such replicas is expected near 5.5 h, and a replica that runs
   to the step cap (1.23e7 sweeps, chosen so that fewer than 0.01 replicas of the whole run are
   expected to reach it) takes about 11.2 h, the worst case of that job. If such a job is killed
   by the time limit, it would time out again with the same seed: run its line from
   `jobs_t2.txt` by hand without a limit, or lower the cap (`TAU_DIAG` or `CAPPED_EXPECTED` in
   `validation/models/majority.py`) and run `slurm` again, which reruns that whole size (a capped replica counts
   as not frozen in stripes and is reported in the row). Every other job takes under 1 h. Ask for
   at least 24 h (twice the longest) on dedicated nodes, and up to 55 h (five times) on
   shared or virtualised nodes: slowdowns of up to 5x were seen on a local virtual machine.

3. Write the arrays and submit every script it lists:

   ```
   python/.venv/bin/python -m validation.campaign slurm --scale full
   sbatch validation/results/full/slurm/array_t1.sbatch
   sbatch validation/results/full/slurm/array_t4.sbatch     # one array per thread count
   ```

   Jobs are grouped by thread count, and a group with more than `max_array_size` jobs is
   cut into several scripts, `array_t<n>_1.sbatch`, `array_t<n>_2.sbatch`, ... Each script
   requests `--cpus-per-task=<n>` and carries its own job list: task i runs line i,

   ```
   [ -e <prefix>.done ] || { cd <repo> && bin/odsp <args> && touch <prefix>.done; }
   ```

   so a job already done is skipped, and a task id outside the list exits with an error.
   Because sbatch keeps a copy of the script, a later `slurm` call (which rewrites the
   scripts in `results/full/slurm/`) cannot change what already submitted arrays run.
   `jobs_t<n>[_<k>].txt` is a readable copy of each script's list. Task output goes to
   `results/full/slurm/logs/`.
4. When the arrays have finished (or been cancelled; a job still running in an old array
   is not done yet and would be listed again), `status` shows what is done. Run `slurm`
   again to write arrays for the jobs that failed or timed out (only those), then

   ```
   python/.venv/bin/python -m validation.campaign merge --scale full
   python/.venv/bin/python -m validation.campaign analyse --scale full
   ```

## Outputs

Under `results/<scale>/` (not tracked by git):

- `<model>/parts/<run>/`: the jobs' outputs, `.done` markers and logs;
- `<model>/<run>_*.csv`, `<model>/<run>_config.txt`: the merged runs;
- `figures/`: one figure per check;
- `summary.csv` (full precision: model, check, quantity, measured, error, predicted,
  predicted_error, source, sigma, tolerance_sigma, one_sided, sizes, statistics, warnings,
  figure) and `summary.md` (the same as a table; `!` marks |σ| above the check's tolerance);
- `log.txt`: what every `run`, `slurm`, `merge` and `analyse` did, skipped or failed.

σ = (measured − predicted) / hypot(error, predicted error). At full scale the table reports
σ; at smoke and small scale it doubles as a regression check against each check's stated
tolerance. A one-sided check (`Check.one_sided = "below"`, e.g. an exponent that must be
negative where no value is predicted) passes only when σ is below minus its tolerance and is
marked `!` otherwise; the table says "one-sided" next to its σ.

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
  9 and 5 for the short 64² voter and rf-voter rows), so a slow period shows up in the range
  (`seconds_min`, `seconds_max`) instead of shifting one row. `cpu_seconds` is the child's CPU
  time (equal to the wall time when nothing else competes), `load_1min` and `steal_seconds`
  are sampled per row. `absorbed` rows (open markers in the figure) also time sweeps of the
  absorbed state: at 64² majority rule, Sznajd, Deffuant and HK end absorbed or converged, so
  quote the 1000² rows as active-state throughputs. The rf-voter's two rows are not a size
  comparison: at 64² the run spans its direct and jump regimes, at 1000² it is in the direct
  regime only. For the paper quote 2 significant figures with the range over the repeats
  (column `quote`); the CSV keeps full precision.
- **rf-voter speed-up**, `results/timing_speedup.csv`: the voter and the rejection-free voter
  coarsening from a random state to consensus on a 128² lattice (5 seeds), timed in windows of
  ~370 sweeps within each run (a thread polls the size of its time series file, which grows by
  one ~8 KB buffer at a time) and binned by the active-link density ρ, separately for the
  rf-voter's two regimes (column `regime`: direct, until its time series first differs from the
  voter's with the same seed; jump, after that): the speed-up is the voter's seconds per sweep
  over the rf-voter's in each bin, with a cluster-bootstrap error over seeds (`speedup_err`;
  none with fewer than 5 windows or 2 seeds in the bin), the
  range over seeds and the share of the time spent recording ρ (`record_share`, which biases
  the lowest bins low). On the machine above the rf-voter is slower than the voter for
  ρ ≳ 0.05, for two reasons: its direct regime takes ~30% more time per sweep than the voter
  (bookkeeping; speed-up ≈ 0.77), and its jump regime, entered when ρ first dips below 0.1 and kept until ρ
  exceeds 0.2, costs ~2x the voter on the long 2D plateau at ρ ~ 0.1–0.15 (speed-up ≈ 0.45);
  below ρ ≈ 0.05 it wins, by about an order of magnitude as ρ → 0 just before consensus
  (5–13 below ρ = 0.01; the lowest windows last only a few ms and come from few seeds, so these
  bins carry ±30–50% per seed and get no `speedup_err`: quote them as an order of magnitude). `results/timing_runs/` keeps each run's windows.
- **Figure** `results/timing.pdf/.png`: updates per second of every row, and the speed-up
  against ρ in each regime.

The `timing.csv` preamble records the ODSP version and commit, the compiler (from the binary)
and the makefile's release flags (read from its text; make is not run), the CPU and its
frequency governor, the date and the 1-minute load average before and after (near 0 before on
an idle machine; the stage's own job adds up to ~1). Timings are stated, not compared with a
prediction, and never enter `summary.csv`.
`python -m validation.campaign timing --quick` checks the stage in seconds.

## Adding a model

A module `validation/models/<name>.py` defines

```python
NAME = "<name>"
def runs(scale: str) -> list[Run]: ...                              # validation.core.Run
def analyse(scale: str, data: Path, figures: Path) -> list[Check]: ...  # validation.core.Check
```

where `data` is `results/<scale>/<name>/` (the merged prefix of run `r` is `data / r`).
Run arguments never contain `--csv`, `--seed`, `--threads`, `--sweep-point` or
`--first-replica`: the campaign sets them. Every `Check.source` is a key of
`theory.CITATIONS`. The package registers every such module by `NAME`.

`validation/analysis.py` holds the helpers the model analyses share: `weighted_ratio` and
`ratio_check` (simulation / theory over several points, predicted 1), `exponent_check` (a fit
parameter from an odspy `FitResult`, with the fit's warnings and quality in `Check.warnings`),
`plot_ratio`, `plot_exponent` and `save_figure` (`figures/<check>.pdf/.png`). Each model has a
smoke test `validation/tests/test_models_<name>.py` built on `tests/smoke.py`'s `run_smoke`.

## Tests

```
python/.venv/bin/pytest validation/tests -q
```
