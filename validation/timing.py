"""The timing stage (python -m validation.campaign timing): single-thread throughput of every
model and the speed-up of the rejection-free voter (rf-voter) over the plain voter against
the active-link density rho. Timings are stated in the paper, never compared with a
prediction, and never written to summary.csv. Run it on one otherwise idle machine, not on
shared cluster nodes: every job runs alone with --threads 1 and ODSP_MAX_THREADS=1.

Throughput (timing.csv): every model of the driver's catalog (src/driver/Catalog.hpp) as in
benchmarks/run_benchmarks.sh section I (--task run --stop false --observables m --seed 1),
on the periodic 2D lattice where the campaign runs it there and on the complete graph where
it runs it there (q-voter, noisy voter, nonlinear voter, Deffuant, HK), at N = 64^2 and
1000^2. Parameters are the campaign's: Ising and Potts at T_c, majority vote at q_c, q-voter
q = 3 at p_c, Deffuant at the major-cluster threshold, HK at the consensus threshold, noisy
voter at noise N = 1, nonlinear voter at alpha = 0.5 (alpha = 2 reaches consensus within ~ln N
sweeps, after which nothing is left to time). HK is timed in its default synchronous mode and
in the ordered mode the campaign's threshold runs use; ordered sweeps on the complete graph
cost O(N^2) (a sorted copy of the opinions is kept up to date, O(N) per update), about 5 min
per sweep at N = 1000^2, so its large row is at N = 10^4, the campaign's largest HK size, and
it times the converged state (both its rows end converged).
The driver prints no wall time, so each job is timed with time.perf_counter around the
subprocess, and its CPU time (user + system) is read from resource.getrusage(RUSAGE_CHILDREN).
Start-up (building a 1000^2 lattice and its initial state) takes ~0.3 s, about 10% of a
timing, so it is removed by difference: seconds = wall(--steps n + 1) - wall(--steps 1) for
the n timed sweeps (the quick plan, a check of the stage under pytest, subtracts the fastest
of 2 start-up runs and sizes every row for >= ~0.3 s, so a start-up stall on a loaded machine
cannot make the difference <= 0; the full plan times one start-up run). The repeats are the
OUTER loop (every row once, then every row again, ...), so a slow period of the machine hits
one repeat of many rows rather than every repeat of one row, and the range over repeats (seconds_min, seconds_max) shows drift; the 1-minute
load average and the system's steal time (/proc/stat, virtual machines) are sampled per row.
n is chosen so a timing lasts ~2-3 s at both sizes on the machine the stage was written on
(Intel Core Ultra 7 265H, virtualised), except the voter and rf-voter (3000 sweeps, ~0.15-0.2 s
each) at 64^2, which must stop before consensus (seed 1: after 4352 and 3829 sweeps; the
rf-voter's was 16426 before its speed fix of 2026-12-10, which changed its random stream) and
are repeated more often instead. `absorbed` says whether the timed run ended in an
absorbing state: then the row also times sweeps of that state (at 64^2 majority rule, Sznajd,
Deffuant and HK end absorbed or converged), so only the 1000^2 rows (HK ordered excepted) are
active-state throughputs. Both rf-voter rows time its direct regime only: at 64^2 its 3000
sweeps end before rho first falls below 0.03 (seed 1: during sweep 3396; rho = 0.064 at sweep
3000), so with the same seed it follows the voter row's trajectory exactly and the two rows
compare the cost of the same updates; at 1000^2 (25 sweeps) rho > 0.2. Neither row times the
jump regime: that is the speed-up's job (below). For the paper, quote 2 significant figures with the range over repeats (`quote`).

Speed-up (timing_speedup.csv): voter and rf-voter coarsening from a random +/-1 state on the
same periodic L x L lattice (L = 128) with the same seeds, each run to consensus (--stop true,
at most `cap` sweeps), one run per model and seed. The driver prints no per-window timing, so
it is measured without changing the C++ core: each run records rho every sweep into its time
series, a regular file; a thread polls the file's size every ~0.2 ms and stamps each change
(time.perf_counter); a write the poll misses (the thread was not scheduled in time, which a
virtual machine sometimes does for tens of ms) merges two windows, which is harmless; a size
seen in the middle of a buffer write (it would map to an older row of the buffer) is
recognised by the next size change following within 1 ms and dropped. The poller costs ~8% of
one core (measured: 0.21 s of CPU in a 2.4 s run): harmless on an idle multi-core machine,
where it runs on another core, but on a 1-2 vCPU machine it competes with the driver and slows
the timed runs. The driver's file stream writes its buffer every ~8 KB (~370 rows of
"sweep,rho"), and each write marks the sweep whose row was being written, so the wall time of
the sweeps between two writes is the difference of their stamps, within one continuous run
(one trajectory; no start-up; nothing differenced across processes). Each window's rho is the
time average of rho over it.

Regimes. The rf-voter has two samplers (include/RejectionFreeVoterModel.hpp): direct plain
attempts, drawn exactly as the voter's (same draws; measured 0-10% cheaper per sweep in 1D/2D
and 0-14% in 3D, more as rho -> 0: ~19% in 2D, ~27% in 3D), and jumps to the next effective
update, entered when the active-link density rho falls below 0.03 and left only when it
exceeds 0.045 (hysteresis, so the O(N k) rebuild on entering is rare). The thresholds come from
a break-even benchmark on a laptop (benchmarks/rfvoter_breakeven.cpp: voter against the
rf-voter forced into each regime on 1D, 2D and 3D periodic lattices; the jump regime wins below
rho ~ 0.05-0.06, the direct regime matches the voter above it); they are conservative, and on a
machine where the jump regime is relatively cheaper the break-even may be higher. Each window
is labelled: in the direct regime the rf-voter draws its random numbers exactly as the voter
does, so with the same seed their time series are identical up to the switch; the first sweep
at which they differ is the switch (a coincidence of rho in two different states could delay it
by a sweep or so). Windows before it are `direct`, the window across it `mixed`, and windows
after it `jump`, except that a sweep ending above the leave threshold minus a margin (3 rms
sweep-to-sweep steps of rho, for excursions within a sweep) makes the regime `unknown` (the
rf-voter may have gone back to direct) until a sweep ends below the enter threshold, which
proves the jump regime again from the next sweep; mixed and unknown windows are counted but
left out of the table. (The speed-up published before this change, from the cluster run at git
48997bb with thresholds 0.1 / 0.2 on the effective-update probability, found the old direct
regime ~15% slower than the voter (speed-up 0.86), the old jump regime 1.4-1.7x slower at rho
0.1-0.2 (0.71 and 0.60), already faster below rho 0.1 (1.02 at [0.07, 0.1), 1.4 at [0.05,
0.07)) and ~10x faster at [0.005, 0.01); an earlier run on the laptop above had given ~30% and
~2x.)

Binning and errors. The windows of all seeds are binned by rho (`edges`), the rf-voter's
separately per regime, the voter's all together (it has one sampler); in each bin seconds per
sweep = total seconds / total sweeps, and the speed-up is the voter's seconds per sweep over
the rf-voter's. speedup_err is a cluster bootstrap over seeds (the seeds resampled with
replacement, both models' windows of the drawn seeds pooled in the bin), so it includes the
seed-to-seed variation as well as the stamp jitter; it is left out (NaN, no error bar) when
either model has fewer than 5 windows or windows from fewer than 2 seeds in the bin.
speedup_min/max is the range over the seeds in which both models visit the bin. Resolution:
windows of ~370 sweeps, ~0.1 s for the voter at 128^2 but only 4-10 ms for the rf-voter at rho
< 0.01, comparable with the stamp jitter (the 0.2 ms poll plus scheduling, up to a few ms on a
virtual machine): the lowest bins carry +-30-50% per seed, so quote their speed-up as an order
of magnitude with its range. Recording rho and writing its row every sweep costs both models
the same time per sweep (measured each run: typically 0.15-0.18 us, 0.09-0.37 us seen; the
`record_share` column gives its share of the rf-voter's time in each bin), which biases the
lowest bins' speed-up low by about that share. A cleaner low-rho measurement (restarting from
saved low-rho states and differencing long runs) is possible below rho = 0.03, where the
rf-voter enters the jump regime at once, but is not implemented.
"""

from __future__ import annotations

import csv
import math
import os
import platform
import re
import resource
import statistics
import subprocess
import tempfile
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import NamedTuple

import numpy as np

from odspy.plots.style import color, finish, log_axes, new_fig, positive, save

from .slurm import REPO
from .theory import (ISING_TC, MV_QC, POTTS3_TC, deffuant_major_threshold, hk_threshold,
                     qvoter_pc)

CSV_NAME = "timing.csv"
SPEEDUP_NAME = "timing_speedup.csv"
FIGURE_STEM = "timing"
RUNS_DIR = "timing_runs"            # each speed-up run's windows (with provenance)
LEAVE_JUMP = 0.045                  # the rf-voter leaves its jump regime above rho = 0.045
ENTER_JUMP = 0.03                   # ... and enters it below rho = 0.03 (the C++ defaults:
                                    # RejectionFreeVoterModel::LEAVE_JUMP_ABOVE / ENTER_JUMP_BELOW)
REGIMES = ("direct", "jump")        # the regimes tabulated
THROUGHPUT_TIMEOUT = 900            # seconds; a timing run that takes longer is killed
SPEEDUP_TIMEOUT = 3600
POLL = 0.0002                       # seconds between size checks of a streamed time series
MIN_GAP = 0.001                     # a size seen less than this before the next is mid-write
BOOTSTRAP = 1000


def _g(x: float) -> str:
    return f"{x:.10g}"


def _sig2(x: float) -> str:
    """x to 2 significant figures, without an exponent in the usual ranges."""
    if not math.isfinite(x) or x == 0:
        return f"{x:g}"
    d = 1 - int(math.floor(math.log10(abs(x))))
    v = round(x, d)
    if abs(v) >= 1e7 or abs(v) < 1e-3:
        return f"{v:.2g}"
    return f"{v:.{d}f}" if d > 0 else f"{int(v)}"


@dataclass(frozen=True)
class Spec:
    """One throughput row's model: driver name, variant tag, graph and model options."""
    model: str
    variant: str
    graph: str                                  # "lattice" (L x L, periodic) or "complete"
    options: Callable[[int], tuple[str, ...]]   # model options for N nodes


def specs() -> list[Spec]:
    """Every model of the driver's catalog, with the parameters the campaign uses."""
    eps_d = deffuant_major_threshold()[0]
    eps_h = hk_threshold()[0]
    return [
        Spec("voter", "default", "lattice", lambda n: ()),
        Spec("rf-voter", "default", "lattice", lambda n: ()),
        Spec("noisy-voter", "default", "complete", lambda n: ("--noise", _g(1.0 / n))),
        Spec("majority", "default", "lattice", lambda n: ("--tie", "random")),
        Spec("qvoter", "default", "complete", lambda n: ("--q", "3", "--p", _g(qvoter_pc(3)))),
        Spec("nonlinear-voter", "default", "complete", lambda n: ("--alpha", "0.5")),
        Spec("majority-vote", "default", "lattice", lambda n: ("--noise", _g(MV_QC[0]))),
        Spec("ising", "default", "lattice", lambda n: ("--temperature", _g(ISING_TC))),
        Spec("potts", "default", "lattice",
             lambda n: ("--q", "3", "--temperature", _g(POTTS3_TC))),
        Spec("sznajd", "default", "lattice", lambda n: ()),
        Spec("deffuant", "default", "complete", lambda n: ("--epsilon", _g(eps_d), "--mu", "0.5")),
        Spec("hk", "synchronous", "complete",
             lambda n: ("--epsilon", _g(eps_h), "--update", "synchronous")),
        Spec("hk", "ordered", "complete",
             lambda n: ("--epsilon", _g(eps_h), "--update", "ordered")),
    ]


Key = tuple[str, str, int]          # (model, variant, L)


@dataclass(frozen=True)
class Plan:
    sides: tuple[int, ...]                  # L; complete graphs get N = L^2
    sweeps: Mapping[Key, int]               # timed sweeps of each row
    n_override: Mapping[Key, int]           # N instead of L^2 (complete graphs)
    repeats: int                            # repeats of every row (outer loop)
    more_repeats: Mapping[Key, int]         # rows repeated more often (short timings)
    speedup_side: int
    speedup_seeds: tuple[int, ...]
    cap: int                                # speed-up runs stop here at the latest
    edges: tuple[float, ...]                # rho bins of the speed-up
    # Start-up runs (1 sweep) per timing; the fastest is subtracted, so one stalled start-up
    # cannot make wall(n + 1) - wall(1) <= 0.
    startup_runs: int = 1
    # Rows run on another lattice side than their key's L (same row key; the quick plan's
    # rf-voter, which at 32^2 reaches consensus, where its sweeps cost nothing, in ~20 ms).
    side_override: Mapping[Key, int] = field(default_factory=dict)


_FULL_SWEEPS = {   # (model, variant): (timed sweeps at 64^2, at 1000^2)
    ("voter", "default"): (3000, 40), ("rf-voter", "default"): (3000, 25),
    ("noisy-voter", "default"): (30000, 100), ("majority", "default"): (50000, 25),
    ("qvoter", "default"): (20000, 70), ("nonlinear-voter", "default"): (20000, 70),
    ("majority-vote", "default"): (25000, 20), ("ising", "default"): (30000, 24),
    ("potts", "default"): (20000, 20), ("sznajd", "default"): (20000, 12),
    ("deffuant", "default"): (25000, 80), ("hk", "synchronous"): (30000, 70),
    ("hk", "ordered"): (600, 120)}

FULL = Plan(
    sides=(64, 1000),
    sweeps={(m, v, L): s[i] for (m, v), s in _FULL_SWEEPS.items() for i, L in enumerate((64, 1000))},
    n_override={("hk", "ordered", 1000): 10_000},
    repeats=3,
    # the 64^2 voter and rf-voter rows are short (~0.15-0.2 s each): repeated more often
    more_repeats={("voter", "default", 64): 9, ("rf-voter", "default", 64): 9},
    # 128^2: a voter run reaches consensus after ~4e4 sweeps (~10 s), and rho falls to ~1/L
    # (two straight interfaces) and then to 0 before it does.
    speedup_side=128, speedup_seeds=(1, 2, 3, 4, 5), cap=400_000,
    # edges at ENTER_JUMP and LEAVE_JUMP: the rf-voter's jump windows start at ENTER_JUMP on the
    # descent, so a bin straddling it would weight its two models' windows to different ends
    edges=tuple(sorted({0.0, 0.005, 0.01, 0.015, 0.02, 0.03, 0.05, 0.07, 0.1, 0.15, 0.2, 0.25,
                        0.3, 0.4, 1.0} | {ENTER_JUMP, LEAVE_JUMP})),
)

# Quick rows are sized for >= ~0.3 s of timed work each (0.45-0.85 s measured on a 12-core VM),
# so a start-up stall under load cannot swallow the difference wall(n + 1) - wall(1): the
# full plan's 64^2 counts on 32^2 (lattice rows at least 4x shorter), more for the voter
# (absorbed within ~1000 sweeps at 32^2, ~10 us per absorbed sweep) and the ordered HK
# (O(N^2) per sweep: 16x cheaper at N = 32^2), and the rf-voter on 96^2 (at 32^2 it reaches
# consensus, whose sweeps cost nothing, in ~20 ms; its 3000 sweeps take ~0.3 s at 96^2, and
# consensus comes later than sweep 3000 there, while at 64^2 it comes at sweep 3829 for seed 1
# and 3000 sweeps take only ~0.15 s).
_QUICK_SWEEPS = {("voter", "default"): 50000, ("hk", "ordered"): 2400}

QUICK = Plan(        # tiny sizes, for the test: seconds; the numbers mean nothing
    sides=(32,),
    sweeps={(s.model, s.variant, 32): _QUICK_SWEEPS.get((s.model, s.variant),
                                                        _FULL_SWEEPS[(s.model, s.variant)][0])
            for s in specs()},
    n_override={}, repeats=1, more_repeats={("voter", "default", 32): 2},
    # 64^2 is the smallest lattice whose runs span several 8 KB writes (~0.3 s and ~2 s)
    speedup_side=64, speedup_seeds=(1,), cap=100_000,
    edges=(0.0, 0.05, 0.1, 0.2, 0.3, 1.0),
    startup_runs=2, side_override={("rf-voter", "default", 32): 96},
)


class Window(NamedTuple):
    """Sweeps (t_k, t_k+1] of one run: time-averaged rho, number of sweeps, wall seconds, and
    (rf-voter) its regime."""
    rho: float
    sweeps: int
    seconds: float
    regime: str = ""
    seed: int = 0


# --- running the driver -----------------------------------------------------------------------

def _env() -> dict[str, str]:
    return dict(os.environ, ODSP_MAX_THREADS="1")


def _child_cpu() -> float:
    r = resource.getrusage(resource.RUSAGE_CHILDREN)
    return r.ru_utime + r.ru_stime


def _timed(odsp: Path, args: Sequence[str], timeout: float = THROUGHPUT_TIMEOUT
           ) -> tuple[float, float, str]:
    """Wall and CPU seconds of one odsp run and its output; an error is raised with the
    output. subprocess.run kills the child on a timeout or any exception (Ctrl-C too)."""
    c0 = _child_cpu()
    t0 = time.perf_counter()
    try:
        r = subprocess.run([str(odsp), *args], env=_env(), stdin=subprocess.DEVNULL,
                           capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired as e:
        raise RuntimeError(f"odsp {' '.join(args)} took more than {timeout} s") from e
    dt = time.perf_counter() - t0
    cpu = _child_cpu() - c0
    if r.returncode != 0:
        raise RuntimeError(f"odsp {' '.join(args)} failed ({r.returncode}): "
                           f"{(r.stdout + r.stderr).strip()[-500:]}")
    return dt, cpu, r.stdout


def _absorbed(stdout: str) -> bool:
    """The run task's last line says 'Stopped after n sweeps in consensus.' or '..., converged
    (no further change).' when it ended in an absorbing state."""
    last = [l for l in stdout.splitlines() if l.startswith("Stopped after")]
    return bool(last) and (" sweeps in consensus." in last[-1] or "converged" in last[-1])


def _steal() -> float:
    """System-wide steal time so far (seconds, all CPUs; /proc/stat), NaN where unknown."""
    try:
        fields = Path("/proc/stat").read_text().splitlines()[0].split()
        return int(fields[8]) / os.sysconf("SC_CLK_TCK")
    except (OSError, IndexError, ValueError):
        return math.nan


def _graph_args(spec: Spec, side: int, n: int) -> tuple[str, ...]:
    if spec.graph == "lattice":
        return ("--graph", "lattice", "--dims", f"{side}x{side}")
    return ("--graph", "complete", "--n", str(n))


def measure_throughput(odsp: Path, plan: Plan, log: Callable[[str], None] = print) -> list[dict]:
    """One row per (spec, side) of the plan, as in the module docstring; repeats outermost."""
    jobs = []
    for side in plan.sides:
        for spec in specs():
            key = (spec.model, spec.variant, side)
            run_side = plan.side_override.get(key, side)
            n = plan.n_override.get(key, run_side * run_side)
            if spec.graph == "lattice" and n != run_side * run_side:
                raise ValueError(f"{spec.model}: N override on a lattice")
            base = ("--model", spec.model, *spec.options(n), *_graph_args(spec, run_side, n),
                    "--task", "run", "--stop", "false", "--observables", "m",
                    "--threads", "1", "--seed", "1")
            jobs.append((spec, side, n, plan.sweeps[key], plan.more_repeats.get(key, plan.repeats),
                         base, {"wall": [], "cpu": [], "start": [], "load": [], "steal": 0.0,
                                "absorbed": False}))
    for r in range(max(j[4] for j in jobs)):
        log(f"  repeat {r + 1}")
        for spec, side, n, n_sweeps, reps, base, acc in jobs:
            if r >= reps:
                continue
            s0 = _steal()
            # the fastest of the start-up runs (plan.startup_runs): a stall in one is dropped
            t1, c1, _ = min(_timed(odsp, (*base, "--steps", "1", "--every", "1"))
                            for _ in range(plan.startup_runs))
            tn, cn, out = _timed(odsp, (*base, "--steps", str(n_sweeps + 1),
                                        "--every", str(n_sweeps + 1)))
            acc["steal"] += _steal() - s0
            acc["wall"].append(tn - t1)
            acc["cpu"].append(cn - c1)
            acc["start"].append(t1)
            acc["load"].append(os.getloadavg()[0])
            acc["absorbed"] = _absorbed(out)
            if tn - t1 <= 0:
                raise RuntimeError(f"{spec.model} ({spec.variant}) N = {n}: {n_sweeps} sweeps "
                                   f"took no measurable time; time more sweeps")
            log(f"    {spec.model:16s} {spec.variant:12s} N = {n:8d}: {n_sweeps / (tn - t1):10.4g} "
                f"sweeps/s ({tn - t1:.2f} s){', ends absorbed' if acc['absorbed'] else ''}")
    rows = []
    for spec, side, n, n_sweeps, reps, base, acc in jobs:
        wall = acc["wall"]
        seconds = statistics.median(wall)
        sps = n_sweeps / seconds
        lo, hi = n_sweeps / max(wall), n_sweeps / min(wall)
        rows.append({"model": spec.model, "variant": spec.variant, "graph": spec.graph,
                     "N": n, "sweeps": n_sweeps, "seconds": seconds,
                     "sweeps_per_second": sps, "updates_per_second": sps * n,
                     "seconds_min": min(wall), "seconds_max": max(wall), "repeats": reps,
                     "cpu_seconds": statistics.median(acc["cpu"]),
                     "startup_seconds": statistics.median(acc["start"]),
                     "load_1min": max(acc["load"]), "steal_seconds": acc["steal"],
                     "absorbed": acc["absorbed"],
                     "quote": f"{_sig2(sps)} ({_sig2(lo)}-{_sig2(hi)}) sweeps/s",
                     "options": " ".join(spec.options(n))})
    return rows


def windows(grid: Sequence[int], seconds: Sequence[float], rec_sweeps: Sequence[float],
            rec_rho: Sequence[float]) -> list[Window]:
    """The windows between consecutive grid times (wall seconds at each in `seconds`), each
    with the time average of rho (trapezoid over the records; every grid time must be a
    record time)."""
    s = np.asarray(rec_sweeps, float)
    r = np.asarray(rec_rho, float)
    out = []
    for a, b, ta, tb in zip(grid[:-1], grid[1:], seconds[:-1], seconds[1:]):
        if a not in s or b not in s:
            raise ValueError(f"grid times {a}, {b} must be recording times")
        m = (s >= a) & (s <= b)
        x, y = s[m], r[m]
        avg = float(np.sum(0.5 * (y[1:] + y[:-1]) * np.diff(x)) / (b - a))
        out.append(Window(avg, int(b - a), float(tb - ta)))
    return out


def switch_sweep(voter_rho: Sequence[float], rf_rho: Sequence[float]) -> int | None:
    """The first sweep at which the rf-voter's rho (recorded every sweep from 0) differs from
    the voter's with the same seed: the rf-voter left its direct regime, where it draws as the
    voter does, during that sweep. None if they agree as far as both go."""
    n = min(len(voter_rho), len(rf_rho))
    v, r = np.asarray(voter_rho[:n], float), np.asarray(rf_rho[:n], float)
    diff = np.flatnonzero(v != r)
    return int(diff[0]) if diff.size else None


def regimes(spans: Sequence[tuple[int, int]], switch: int | None, rf_rho: Sequence[float],
            leave: float = LEAVE_JUMP, margin: float = 0.0, enter: float = ENTER_JUMP
            ) -> list[str]:
    """The rf-voter's regime in each window (a, b] of sweeps: direct before the switch, mixed
    across it, jump after it. Within a sweep rho may cross a threshold the sweep-end records
    miss, so a sweep that ends above `leave` - `margin` makes the regime unknown from that sweep
    (the rf-voter may have gone back to direct), and a sweep that ends below `enter` proves the
    jump regime again from the next sweep on (rho < ENTER_JUMP at that moment)."""
    rho = np.asarray(rf_rho, float)
    known = np.zeros(len(rho), bool)            # sweep k (the interval (k-1, k]) surely jump
    if switch is not None:
        state = True
        for k in range(switch + 1, len(rho)):
            if state and rho[k] > leave - margin:
                state = False
            known[k] = state
            if not state and rho[k] < enter:
                state = True                    # from sweep k + 1
    out = []
    for a, b in spans:
        if switch is None or b < switch:
            out.append("direct")
        elif a < switch:
            out.append("mixed")
        elif known[a + 1:b + 1].all():
            out.append("jump")
        else:
            out.append("unknown")
    return out


def speedup_table(voter: Sequence[Window], rf: Sequence[Window], edges: Sequence[float],
                  boot: int = BOOTSTRAP, seed: int = 12345) -> list[dict]:
    """Bin each model's windows by rho (lo <= rho < hi) and compare seconds per sweep: one row
    per bin that either model visits; speedup = voter / rf seconds per sweep (NaN unless both
    models have windows, with time, in the bin). speedup_err is a cluster bootstrap over seeds
    (Window.seed): resample the seeds with replacement, pool both models' windows of the drawn
    seeds in the bin, and take the spread of the ratio, so the seed-to-seed variation is in it;
    NaN when either model has fewer than 5 windows or windows from fewer than 2 seeds."""
    rng = np.random.default_rng(seed)
    rows = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        row: dict = {"rho_lo": lo, "rho_hi": hi}
        rate, per = {}, {}
        for name, ws in (("voter", voter), ("rf", rf)):
            inside = [w for w in ws if lo <= w.rho < hi]
            sw = sum(w.sweeps for w in inside)
            sec = sum(w.seconds for w in inside)
            row[f"{name}_windows"] = len(inside)
            row[f"{name}_sweeps"] = sw
            row[f"{name}_seconds"] = sec
            row[f"{name}_rho"] = (sum(w.rho * w.sweeps for w in inside) / sw) if sw else math.nan
            rate[name] = sec / sw if sw and sec > 0 else math.nan
            sums: dict[int, list[float]] = {}           # seed -> [sweeps, seconds]
            for w in inside:
                t = sums.setdefault(w.seed, [0.0, 0.0])
                t[0] += w.sweeps
                t[1] += w.seconds
            per[name] = sums
        if not (row["voter_windows"] or row["rf_windows"]):
            continue
        row["speedup"] = rate["voter"] / rate["rf"]
        row["speedup_err"] = math.nan
        if (boot > 0 and math.isfinite(row["speedup"])
                and min(row["voter_windows"], row["rf_windows"]) >= 5
                and min(len(per["voter"]), len(per["rf"])) >= 2):
            seeds = sorted(set(per["voter"]) | set(per["rf"]))
            tab = {name: np.array([per[name].get(k, [0.0, 0.0]) for k in seeds])
                   for name in per}                     # rows: seeds; columns: sweeps, seconds
            draws = np.full(boot, math.nan)
            for j in range(boot):
                pick = rng.integers(0, len(seeds), len(seeds))
                v = tab["voter"][pick].sum(axis=0)
                r = tab["rf"][pick].sum(axis=0)
                if v[0] > 0 and r[0] > 0 and r[1] > 0:
                    draws[j] = (v[1] / v[0]) / (r[1] / r[0])
            row["speedup_err"] = float(np.nanstd(draws))
        rows.append(row)
    return rows


def stream_boundaries(chunks: Sequence[tuple[float, bytes]]
                      ) -> tuple[list[tuple[int, float]], np.ndarray, np.ndarray, list[str]]:
    """Parse a time series (sweep,rho rows, '#' preamble, header) that arrived in timed chunks.
    Returns the boundaries (sweep, time) -- one per chunk that ends inside or right after a
    row, at that row's sweep: the driver wrote its buffer while recording that sweep -- the
    recorded sweeps and rho, and the preamble lines."""
    text = b"".join(c for _, c in chunks)
    starts, sweeps_of_line, rec_s, rec_rho, comments = [], [], [], [], []
    pos, header = 0, False
    for line in text.split(b"\n"):
        starts.append(pos)
        pos += len(line) + 1
        s = line.decode()
        sweep = None
        if s.startswith("#"):
            comments.append(s)
        elif not header and s:
            header = True
            if s.split(",")[:2] != ["sweep", "rho"]:
                raise ValueError(f"unexpected time series header {s!r}")
        elif s:
            a, b = s.split(",")[:2]
            sweep = int(a)
            rec_s.append(sweep)
            rec_rho.append(float(b))
        sweeps_of_line.append(sweep)
    bounds, end = [], 0
    for t, c in chunks:
        end += len(c)
        if not c:
            continue
        i = int(np.searchsorted(starts, end - 1, side="right")) - 1   # line holding byte end-1
        # a row cut by the write is parsed from the full text, so its sweep is known
        if sweeps_of_line[i] is not None:
            bounds.append((sweeps_of_line[i], t))
    return bounds, np.asarray(rec_s, float), np.asarray(rec_rho, float), comments


def _streamed_run(odsp: Path, args: Sequence[str], path: Path, timeout: float = SPEEDUP_TIMEOUT
                  ) -> tuple[list[tuple[float, bytes]], str]:
    """Run odsp, whose arguments make it write a time series to the regular file `path`,
    while a thread polls the file's size every POLL seconds and stamps each change with
    time.perf_counter. Returns the chunks (stamp, the bytes added since the previous stamp)
    and the driver's output. The driver is killed on a timeout or any exception (Ctrl-C too),
    and an error is raised with its output when it fails."""
    path.unlink(missing_ok=True)
    stamps: list[tuple[float, int]] = []
    stop = threading.Event()

    def poll() -> None:
        last = 0
        while not stop.is_set():
            try:
                size = os.stat(path).st_size
            except OSError:
                size = 0
            if size != last:
                stamps.append((time.perf_counter(), size))
                last = size
            time.sleep(POLL)

    th = threading.Thread(target=poll, daemon=True)
    th.start()
    try:
        with subprocess.Popen([str(odsp), *args], env=_env(), stdin=subprocess.DEVNULL,
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              text=True) as proc:
            try:
                out, _ = proc.communicate(timeout=timeout)
            except BaseException:
                proc.kill()
                proc.wait()
                raise
            t_exit = time.perf_counter()
    except subprocess.TimeoutExpired as e:
        raise RuntimeError(f"odsp {' '.join(args)} took more than {timeout} s") from e
    finally:
        stop.set()
        th.join()
    if proc.returncode != 0:
        raise RuntimeError(f"odsp {' '.join(args)} failed ({proc.returncode}): "
                           f"{out.strip()[-500:]}")
    data = path.read_bytes() if path.exists() else b""
    if not stamps or stamps[-1][1] < len(data):     # the last write came after the last poll
        stamps.append((t_exit, len(data)))
    chunks, prev = [], 0
    for t, size in _settled(stamps):
        if size > prev:
            chunks.append((t, data[prev:size]))
            prev = size
    return chunks, out


def _settled(stamps: Sequence[tuple[float, int]], min_gap: float = MIN_GAP
             ) -> list[tuple[float, int]]:
    """Drop the sizes seen in the middle of a buffer write: such a size ends inside the buffer,
    at a row recorded up to ~370 sweeps earlier, and is followed by the rest of the write at
    the next poll. Real writes are >= ~4 ms apart (370 sweeps of the fastest run here), so a
    size followed by another within `min_gap` is merged into the next one (two windows
    merged, which is harmless)."""
    return [s for i, s in enumerate(stamps)
            if i + 1 == len(stamps) or stamps[i + 1][0] - s[0] >= min_gap]


@dataclass
class _Run:
    spans: list[tuple[int, int]]
    windows: list[Window]
    rho: np.ndarray                 # rho at every sweep from 0
    comments: list[str]
    t_end: int


def _coarsening_run(odsp: Path, model: str, side: int, seed: int, plan: Plan,
                    scratch: Path) -> _Run:
    """One coarsening run to consensus, timed in windows between the driver's writes of its
    time series (rho every sweep)."""
    prefix = scratch / f"{model}_L{side}_seed{seed}"
    args = ("--model", model, "--graph", "lattice", "--dims", f"{side}x{side}", "--init",
            "random", "--task", "run", "--stop", "true", "--steps", str(plan.cap),
            "--observables", "rho", "--every", "1", "--threads", "1", "--seed", str(seed),
            "--csv", str(prefix))
    chunks, _ = _streamed_run(odsp, args, Path(f"{prefix}_timeseries.csv"))
    bounds, rec_s, rec_rho, comments = stream_boundaries(chunks)
    if len(rec_s) == 0 or not np.array_equal(rec_s, np.arange(len(rec_s))):
        raise RuntimeError(f"{model} seed {seed}: expected rho at every sweep from 0")
    kept: list[tuple[int, float]] = []
    for sw, t in bounds:              # writes seen by one poll give one boundary
        if not kept or sw > kept[-1][0]:
            kept.append((sw, t))
    spans = [(a, b) for (a, _), (b, _) in zip(kept[:-1], kept[1:])]
    ws = windows([b[0] for b in kept], [b[1] for b in kept], rec_s, rec_rho)
    return _Run(spans, ws, rec_rho, comments, int(rec_s[-1]))


def _write_windows(path: Path, run: _Run, note: str) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        for c in run.comments:
            f.write(c + "\n")
        f.write(f"# timing.py: windows between the driver's writes of its time series; "
                f"consensus (or cap) after {run.t_end} sweeps; {note}\n")
        w = csv.writer(f)
        w.writerow(("sweep_from", "sweep_to", "seconds", "rho", "regime"))
        for (a, b), win in zip(run.spans, run.windows):
            w.writerow((a, b, f"{win.seconds:.9g}", f"{win.rho:.9g}", win.regime))


def _record_cost(odsp: Path) -> float:
    """Seconds per sweep that recording rho and writing its row add (noisy voter on 8^2, whose
    rho keeps changing, with rows every sweep against none in between)."""
    steps = 300_000
    with tempfile.TemporaryDirectory(prefix="odsp_timing_") as tmp:
        base = ("--model", "noisy-voter", "--noise", "0.5", "--dims", "8x8", "--task", "run",
                "--stop", "false", "--steps", str(steps), "--observables", "rho",
                "--threads", "1", "--seed", "1", "--csv", str(Path(tmp) / "r"))
        every1 = min(_timed(odsp, (*base, "--every", "1"))[0] for _ in range(2))
        none = min(_timed(odsp, (*base, "--every", str(steps)))[0] for _ in range(2))
    return max(0.0, (every1 - none) / steps)


def measure_speedup(odsp: Path, plan: Plan, runs_dir: Path, record_cost: float = 0.0,
                    log: Callable[[str], None] = print) -> tuple[list[dict], dict[str, int]]:
    """The regime-split speed-up table of the module docstring, with its errors and range over
    seeds, and the number of windows of each rf-voter regime label."""
    runs_dir.mkdir(parents=True, exist_ok=True)
    voter_all: list[Window] = []
    rf_all: list[Window] = []
    per_seed = []
    counts = {"direct": 0, "jump": 0, "mixed": 0, "unknown": 0}
    L = plan.speedup_side
    with tempfile.TemporaryDirectory(prefix="odsp_timing_") as tmp:     # time series, configs
        for seed in plan.speedup_seeds:
            runs = {}
            for model in ("voter", "rf-voter"):
                t0 = time.perf_counter()
                runs[model] = _coarsening_run(odsp, model, L, seed, plan, Path(tmp))
                log(f"  {model:8s} {L}x{L} seed {seed}: consensus after {runs[model].t_end} "
                    f"sweeps ({len(runs[model].windows)} windows, "
                    f"{time.perf_counter() - t0:.1f} s)")
            v, r = runs["voter"], runs["rf-voter"]
            switch = switch_sweep(v.rho, r.rho)
            # rho moves within a sweep as much as between sweeps: 3 rms sweep-to-sweep steps
            # below the leave threshold count as possibly above it (the rf-voter may have left the jump regime)
            steps = np.diff(r.rho[switch:]) if switch is not None else np.array([])
            margin = 3.0 * float(np.sqrt(np.mean(steps ** 2))) if steps.size else 0.0
            v.windows = [w._replace(regime="voter", seed=seed) for w in v.windows]
            r.windows = [w._replace(regime=g, seed=seed)
                         for w, g in zip(r.windows, regimes(r.spans, switch, r.rho,
                                                            margin=margin))]
            for w in r.windows:
                counts[w.regime] += 1
            log(f"    rf-voter left its direct regime at sweep {switch} (jump while rho <= "
                f"{LEAVE_JUMP - margin:.4f})")
            _write_windows(runs_dir / f"voter_L{L}_seed{seed}_windows.csv", v, "voter")
            _write_windows(runs_dir / f"rf-voter_L{L}_seed{seed}_windows.csv", r,
                           f"left the direct regime at sweep {switch} (first sweep where its "
                           "rho differs from the voter's with this seed)")
            voter_all += v.windows
            rf_all += r.windows
            per_seed.append({g: speedup_table(v.windows, [w for w in r.windows if w.regime == g],
                                              plan.edges, boot=0) for g in REGIMES})
    rows = []
    for g in REGIMES:
        for row in speedup_table(voter_all, [w for w in rf_all if w.regime == g], plan.edges):
            if not row["rf_windows"]:
                continue                  # the rf-voter never was in this regime at this rho
            vals = [x["speedup"] for t in per_seed for x in t[g]
                    if x["rho_lo"] == row["rho_lo"] and math.isfinite(x["speedup"])]
            row["regime"] = g
            row["speedup_min"] = min(vals) if vals else math.nan
            row["speedup_max"] = max(vals) if vals else math.nan
            row["seeds"] = len(vals)
            row["record_share"] = (record_cost * row["rf_sweeps"] / row["rf_seconds"]
                                   if row["rf_seconds"] > 0 else math.nan)
            rows.append(row)
    return rows, counts


# --- provenance, files, figure -----------------------------------------------------------------

def _cpu() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine() or "unknown"


def _governor() -> str:
    try:
        return Path("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor").read_text().strip()
    except OSError:
        return "not readable (no cpufreq: virtual machine?)"


def _compiler(odsp: Path) -> str:
    """The compiler named in the binary's .comment section, and whether it is a sanitizer
    build (its timings would mean nothing)."""
    try:
        data = odsp.read_bytes()
    except OSError:
        return "unknown"
    names = sorted({m.decode(errors="replace") for m in
                    re.findall(rb"(?:GCC: \([^\x00]{1,120}|clang version [^\x00]{1,120})", data)})
    text = "; ".join(names) or "unknown"
    if b"AddressSanitizer" in data:
        text += " -- SANITIZER BUILD: timings are not representative"
    return text


def _makefile_flags(makefile: Path, build: str = "release") -> str | None:
    """`CXX CXXFLAGS` of the makefile's `build` configuration, read from its text (make is
    not run: it would rewrite bin/.git_version and force a rebuild). Handles `:=`, `+=` and
    `ifeq ($(BUILD),x)` / `else ifeq` / `else` / `endif`; values built from make variables
    (the version define) are left out."""
    try:
        lines = makefile.read_text().splitlines()
    except OSError:
        return None
    cxx, flags = None, []
    stack: list[list[bool]] = []          # per open conditional: [this branch active, taken]

    def branch(cond: str) -> bool:
        m = re.match(r"ifeq\s*\(\s*\$\(BUILD\)\s*,\s*([^)\s]*)\s*\)", cond)
        return bool(m) and m.group(1) == build

    for raw in lines:
        line = raw.split("#", 1)[0].strip()
        if line.startswith("ifeq") or line.startswith("ifneq") or line.startswith("ifdef"):
            on = branch(line) if line.startswith("ifeq") else False
            stack.append([on, on])
            continue
        if line.startswith("else") and stack:
            rest = line[4:].strip()
            on = (not stack[-1][1]) and (branch(rest) if rest else True)
            stack[-1] = [on, stack[-1][1] or on]
            continue
        if line == "endif" and stack:
            stack.pop()
            continue
        if not all(s[0] for s in stack):
            continue
        m = re.match(r"(CXX|CXXFLAGS)\s*(:=|\+=|=|\?=)\s*(.*)$", line)
        if not m:
            continue
        name, op, value = m.groups()
        words = [w for w in value.split() if "$(" not in w]
        if name == "CXX":
            cxx = " ".join(words)
        elif op == "+=":
            flags += words
        else:
            flags = words
    return f"{cxx or 'c++'} {' '.join(flags)}".strip() if flags else None


def _preamble(odsp: Path, version: str, quick: bool, load: tuple[float, float],
              plan: Plan) -> list[str]:
    lines = [
        f"ODSP timing stage (validation/timing.py, campaign.py timing{' --quick' if quick else ''})",
        f"date: {datetime.now().astimezone().isoformat(timespec='seconds')}",
        f"odsp: {odsp} ({version})",
        f"compiler: {_compiler(odsp)}",
    ]
    if odsp.resolve() == (REPO / "bin" / "odsp").resolve():
        flags = _makefile_flags(REPO / "makefile")
        if flags:
            lines.append(f"flags (the makefile's release build, read from its text): {flags}")
    lines += [
        f"cpu: {_cpu()}; {os.cpu_count()} logical CPUs; frequency governor: {_governor()}; "
        f"{platform.system()} {platform.release()}",
        f"load average (1 min) before: {load[0]:.2f}, after: {load[1]:.2f} -- the machine should "
        "be otherwise idle: near 0 before; the stage's own single-thread job adds up to ~1 "
        "(load_1min: its maximum over a row's repeats; steal_seconds: system-wide steal time "
        "during the row's runs, all CPUs, virtual machines)",
    ]
    return lines


def _write_csv(path: Path, preamble: Sequence[str], rows: Sequence[dict],
               columns: Sequence[str]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        for line in preamble:
            f.write(f"# {line}\n")
        w = csv.writer(f)
        w.writerow(columns)
        for r in rows:
            w.writerow([f"{r[c]:.9g}" if isinstance(r[c], float)
                        else str(r[c]).lower() if isinstance(r[c], bool) else r[c] for c in columns])


THROUGHPUT_COLUMNS = ("model", "variant", "graph", "N", "sweeps", "seconds", "sweeps_per_second",
                      "updates_per_second", "seconds_min", "seconds_max", "repeats",
                      "cpu_seconds", "startup_seconds", "load_1min", "steal_seconds", "absorbed",
                      "quote", "options")
SPEEDUP_COLUMNS = ("regime", "rho_lo", "rho_hi", "voter_rho", "rf_rho", "voter_windows",
                   "voter_sweeps", "voter_seconds", "rf_windows", "rf_sweeps", "rf_seconds",
                   "speedup", "speedup_err", "speedup_min", "speedup_max", "seeds",
                   "record_share")


def _label(s: Spec) -> str:
    return (s.model + ("" if s.variant == "default" else f" ({s.variant})")
            + (" [K]" if s.graph == "complete" else "")
            + (", converged" if s.variant == "ordered" else ""))


def plot(rows: Sequence[dict], speed: Sequence[dict], plan: Plan, title: str,
         warnings: list[str] | None = None):
    """Left: updates per second of every throughput row (error bar: range over repeats; open
    markers: the run ended absorbed); right: the rf-voter speed-up against rho in each of its
    regimes (error bar: cluster bootstrap over seeds; none where it is not defined)."""
    fig, axes = new_fig(1, 2, size=(4.6, 4.2))
    ax = axes[0, 0]
    labels = [_label(s) for s in specs()]
    ypos = {(s.model, s.variant): i for i, s in enumerate(specs())}
    for k, side in enumerate(plan.sides):
        sel = [r for r in rows if (r["N"] == side * side
                                   or plan.n_override.get((r["model"], r["variant"], side)) == r["N"])]
        if not sel:
            continue
        extra = [f"{r['model']} {r['variant']}: N = {r['N']}" for r in sel if r["N"] != side * side]
        label = f"N = {side}²" + (f" ({'; '.join(extra)})" if extra else "")
        for absorbed in (False, True):
            part = [r for r in sel if r["absorbed"] == absorbed]
            if not part:
                continue
            y = np.array([ypos[(r["model"], r["variant"])] for r in part], float) + 0.15 * (k - 0.5)
            u = np.array([r["updates_per_second"] for r in part])
            lo = u - np.array([r["sweeps"] / r["seconds_max"] * r["N"] for r in part])
            hi = np.array([r["sweeps"] / r["seconds_min"] * r["N"] for r in part]) - u
            ax.errorbar(u, y, xerr=np.clip(np.vstack([lo, hi]), 0, None), fmt="o", ms=4,
                        color=color(k), mfc="none" if absorbed else color(k), capsize=0,
                        label=None if absorbed else label)
    ax.set(xscale="log", yticks=range(len(labels)), xlabel="site updates per second (1 thread)")
    ax.set_yticklabels(labels, fontsize=7)
    ax.invert_yaxis()
    if rows:
        ax.plot([], [], "o", ms=4, color="#555555", mfc="none",
                label="open marker: ended absorbed")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15))   # below: the panel is full
    ax.set_title("throughput, --stop false ([K]: complete graph)", fontsize=8)

    ax = axes[0, 1]
    pairs, series = [], []
    for i, g in enumerate(REGIMES):
        sel = [r for r in speed if r["regime"] == g]
        x = np.array([r["rf_rho"] for r in sel], float)
        y = np.array([r["speedup"] for r in sel], float)
        e = np.array([r["speedup_err"] for r in sel], float)
        xm, ym, _ = positive(x, y, warnings, "timing", f"speed-up ({g})")
        pairs.append((xm, ym))
        series.append((g, i, xm, ym, np.where(np.isfinite(e), e, 0.0)))
    if log_axes(ax, pairs, warnings, "timing", "speed-up"):
        for g, i, xm, ym, e in series:
            ax.errorbar(xm, ym, yerr=e, fmt="o-" if g == "direct" else "s-", ms=4, lw=1,
                        color=color(2 * i), capsize=0, label=f"rf-voter {g} regime")
        ax.axhline(1.0, color=color(1), lw=1, ls="--", label="break-even")
        ax.legend(loc="upper right")
    ax.set(xlabel="active-link density ρ (window average)",
           ylabel="speed-up: voter ÷ rf-voter seconds per sweep")
    L = plan.speedup_side
    ax.set_title(f"{L}×{L} coarsening, {len(plan.speedup_seeds)} seeds, binned by ρ "
                 "(bars: seed bootstrap)", fontsize=8)
    return finish(fig, None, title)


def run_timing(out_dir: Path, odsp: Path, quick: bool = False, plan: Plan | None = None,
               log: Callable[[str], None] = print) -> Path:
    """Run the timing stage and write out_dir/timing.csv (throughput), timing_speedup.csv
    (rf-voter against voter by regime and rho), timing.pdf/.png (the figure) and each speed-up
    run's windows in timing_runs/. Returns the path of timing.csv."""
    plan = plan or (QUICK if quick else FULL)
    out_dir = Path(out_dir)
    odsp = Path(odsp)
    out_dir.mkdir(parents=True, exist_ok=True)
    load0 = os.getloadavg()[0]
    log(f"timing: throughput ({plan.repeats} repeat(s) of every row, outer loop)")
    rows = measure_throughput(odsp, plan, log) if plan.sides else []
    record = _record_cost(odsp)
    log(f"timing: recording rho every sweep costs {record * 1e6:.3f} us per sweep")
    log(f"timing: rf-voter speed-up on {plan.speedup_side}x{plan.speedup_side}, "
        f"seeds {', '.join(map(str, plan.speedup_seeds))}")
    speed, counts = measure_speedup(odsp, plan, out_dir / RUNS_DIR, record, log)
    load1 = os.getloadavg()[0]
    version = _timed(odsp, ("--version",))[2].strip()
    pre = _preamble(odsp, version, quick, (load0, load1), plan)
    path = out_dir / CSV_NAME
    reps = sorted({r["repeats"] for r in rows})
    _write_csv(path, pre + [
        f"method: seconds = median over the row's repeats ({', '.join(map(str, reps))}; the "
        "outer loop) of wall(--steps sweeps + 1) - wall(--steps 1) (start-up removed); "
        "seconds_min/max: their range; cpu_seconds: the same difference of the child's user + "
        "system CPU time; --threads 1, ODSP_MAX_THREADS=1, --task run --stop false "
        "--observables m --seed 1",
        "absorbed: the timed run ended in an absorbing state (it also timed sweeps of that "
        "state); quote: sweeps/s to 2 significant figures with its range over the repeats; "
        "timings are stated, not compared with a prediction",
    ], rows, THROUGHPUT_COLUMNS)
    sp_pre = pre + [
        f"rf-voter against voter: coarsening from a random +/-1 state on a periodic "
        f"{plan.speedup_side}x{plan.speedup_side} lattice to consensus (at most {plan.cap} "
        f"sweeps), seeds {', '.join(map(str, plan.speedup_seeds))}, one run per model and seed; "
        "rho recorded every sweep, its time series file polled every ~0.2 ms and each write of "
        "the driver's ~8 KB buffer (~370 sweeps) stamped: windows between writes",
        "regime: the rf-voter's sampler in the window (direct until the first sweep where its "
        "rho differs from the voter's with the same seed, jump after it, unknown from a sweep "
        f"ending above {LEAVE_JUMP} minus 3 rms sweep-to-sweep steps of rho until a sweep ends below "
        f"{ENTER_JUMP}); "
        f"windows per rf-voter label: {counts} (mixed and unknown are left out); the voter's "
        "windows are all used in every row",
        "per rho bin [rho_lo, rho_hi): windows, sweeps and seconds of each model (pooled over "
        "seeds), their sweep-weighted mean rho, speedup = voter / rf seconds per sweep, "
        "speedup_err its cluster bootstrap over seeds (NaN: fewer than 5 windows of a model "
        "or fewer than 2 seeds), speedup_min/max its range over the "
        "seeds in which both models visit the bin (seeds: how many; the pooled value can lie "
        "outside it, as it also counts seeds in which one model only visits the bin)",
        f"record_share: share of the rf-voter's seconds in the bin spent recording rho "
        f"({record * 1e6:.3f} us per sweep, measured; both models pay it, so the speed-up is "
        "biased low by about this share); windows of each run in " + str(out_dir / RUNS_DIR),
    ]
    _write_csv(out_dir / SPEEDUP_NAME, sp_pre, speed, SPEEDUP_COLUMNS)
    warnings: list[str] = []
    fig = plot(rows, speed, plan, f"ODSP timings, one thread: {version}; {_cpu()}", warnings)
    save(fig, out_dir, FIGURE_STEM)
    for w in warnings:
        log(f"  warning: {w}")
    log(f"timing: wrote {path}, {out_dir / SPEEDUP_NAME}, {out_dir / FIGURE_STEM}.pdf/.png")
    return path
