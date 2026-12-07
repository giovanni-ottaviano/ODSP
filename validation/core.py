"""The campaign's data model: a model's logical runs, the jobs they split into, and the checks
its analysis returns.

A model module (validation/models/<name>.py) defines `NAME: str`, `runs(scale) -> list[Run]`
and `analyse(scale, data, figures) -> list[Check]`, where `data` is results/<scale>/<model>/
holding one merged prefix per run (named after the run) and `figures` the folder for its
figures. `split` turns one run into the jobs that run it: one job per sweep point
(--sweep-point) and, for an ensemble with `block`, one job per replica block
(--first-replica); `odspy.merge.merge` joins the jobs' outputs back into the run's prefix.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

from odspy.merge import sweep_grid_size
from scipy import stats

SCALES = ("smoke", "small", "full")      # smoke: seconds, for pytest; small: ~1 h locally; full: cluster

# Options split sets on every job; a model passing them would clash with the split.
_RESERVED = ("--csv", "--seed", "--threads", "--sweep-point", "--first-replica")

# Ruling R17 (user decision): every crossing or threshold row reports the value at the largest
# size(s) as measured, with every size's (or pair's) value as the drift and the caveat that a
# residual finite-size shift may remain (no extrapolation). The smoke tests assert it on each
# (validation/tests/smoke.py); the paper's Table 1 footnotes these rows (validation/paper.py).
CROSSING_CHECKS = ("ising.tc", "potts.tc", "mv.qc", "qvoter.pc_q3", "qvoter.pc_q4",
                   "deffuant.threshold", "hk.threshold", "majority.stripes", "ising.binder",
                   "mv.binder")

# Single-site updates per second per thread assumed by the models' time estimates (Run.hours):
# the figure Tasks 8-10 estimated the full scale with. Task 12's timing stage measured 0.6-4.5e7
# depending on the model and on whether the lattice fits in cache (validation/README.md, Timing).
UPDATE_RATE = 2e7


def job_hours(sweeps: float, sites: float, replicas: int, threads: int,
              rate: float = UPDATE_RATE) -> float:
    """Estimated wall hours of a job that runs `replicas` independent replicas (or chains) of
    `sweeps` sweeps of `sites` single-site updates each on `threads` threads: the replicas run
    in ceil(replicas / threads) rounds, each round as long as one replica, at `rate` updates
    per second per thread."""
    rounds = math.ceil(replicas / max(1, threads))
    return rounds * float(sweeps) * float(sites) / rate / 3600.0


@dataclass(frozen=True)
class Run:
    name: str                  # unique within the model; merged prefix results/<scale>/<model>/<name>
    args: tuple[str, ...]      # odsp arguments without --csv/--seed/--threads/--sweep-point/--first-replica
    seed: int
    threads: int = 1
    block: int | None = None   # ensemble replicas per job; None: no replica split
    # The model's estimate of the wall time of each job of the run, in hours at `threads` (at
    # UPDATE_RATE): one value for every job, or one per sweep point (--sweep outer, --sweep2
    # inner); None: not estimated. It sets the SLURM time class (validation/slurm.py) and the
    # CPU-h the campaign reports (hours x threads per job).
    hours: float | tuple[float, ...] | None = None
    # For jobs whose duration has a long tail (e.g. a replica that can run to the step cap):
    # the time to plan the limit for; the class follows it instead of `hours`, the CPU-h not.
    worst_hours: float | None = None


@dataclass(frozen=True)
class Job:
    model: str
    run: str
    args: tuple[str, ...]      # complete odsp command line after "odsp"
    prefix: Path               # results/<scale>/<model>/parts/<run>/p<point>_b<first>
    threads: int
    hours: float | None = None         # the run's estimate for this job (Run.hours)
    worst_hours: float | None = None   # Run.worst_hours, else `hours`


@dataclass
class Check:
    model: str
    check: str                 # e.g. "ising.tc"
    quantity: str              # what was measured, in words
    measured: float
    error: float
    predicted: float
    predicted_error: float     # 0 for exact values
    source: str                # key into theory.CITATIONS
    sizes: str
    statistics: str            # replicas / samples / chains
    warnings: list[str] = field(default_factory=list)
    figure: str | None = None
    # The significance level of the flag, as the Gaussian sigma it corresponds to: a two-sided
    # check is flagged when p < 2 Phi(-tolerance_sigma) (0.0027 for 3), a one-sided one when
    # its one-sided p is not below Phi(-tolerance_sigma) (0.00135).
    tolerance_sigma: float = 3.0
    # None: a two-sided check. "below": a one-sided check of an inequality, measured <
    # predicted (H0: measured >= predicted), passed only when its one-sided p is small, e.g. an
    # exponent that must be negative when no value is predicted; the summary lists these rows
    # in a separate qualitative block (ruling R16).
    one_sided: str | None = None
    # Degrees of freedom of the error (rulings R16, R16b): p comes from Student's t with dof
    # degrees of freedom. infinity (Gaussian) for binomial and replica errors over many
    # replicas; chains - 1 for leave-one-chain-out errors of few chains, and for the
    # crossings and fits built on such points (a chi2 fit keeps the points' dof: R16b).
    dof: float = math.inf
    # Ruling R16b (user decision 2026-11-30, replaces R16a): for a row whose error comes from
    # an ordinary chi2 fit, the fit's goodness-of-fit p, P(F(nu, d) >= chi2/nu)
    # (analysis.fit_p); a two-sided row is flagged when p or fit_p fails. Ruling R16c (user
    # decision 2026-11-30): a one-sided row shows its fit_p but is flagged by its own test
    # only. None: not a fit row.
    fit_p: float | None = None

    def __post_init__(self) -> None:
        if self.one_sided not in (None, "below"):
            raise ValueError(f"{self.check}: one_sided must be None or 'below', got {self.one_sided!r}")
        if not self.dof > 0:
            raise ValueError(f"{self.check}: dof must be positive (got {self.dof})")

    @property
    def p(self) -> float:
        """The p-value of the deviation sigma under Student's t with `dof` degrees of freedom
        (the normal law for dof = infinity): two-sided, P(|T| >= |sigma|); one-sided
        ("below"), P(T <= sigma), small when the measurement is significantly below the
        prediction."""
        dist = stats.norm if math.isinf(self.dof) else stats.t(self.dof)
        if self.one_sided == "below":
            return float(dist.cdf(self.sigma))
        return float(2.0 * dist.sf(abs(self.sigma)))

    @property
    def p_threshold(self) -> float:
        """The p below which the deviation is significant: 2 Phi(-tolerance_sigma) for a
        two-sided check (0.0027, the Gaussian 3 sigma level), Phi(-tolerance_sigma) for a
        one-sided one (0.00135)."""
        tail = float(stats.norm.sf(self.tolerance_sigma))
        return tail if self.one_sided == "below" else 2.0 * tail

    @property
    def fit_p_threshold(self) -> float:
        """The fit_p below which the fit fails its goodness-of-fit test (R16b): the two-sided
        2 Phi(-tolerance_sigma) (0.0027) for every row, one-sided ones included."""
        return 2.0 * float(stats.norm.sf(self.tolerance_sigma))

    @property
    def p_flagged(self) -> bool:
        """The test of the value against the prediction fails: a two-sided check whose p is
        below p_threshold or not finite (NaN sigma), or a one-sided check whose p is not below
        it (not significantly below its prediction, NaN included)."""
        p = self.p
        significant = p < self.p_threshold
        if self.one_sided == "below":
            return not significant
        # a NaN sigma or p (e.g. a NaN measurement) is something to investigate, not a pass
        return significant or not math.isfinite(p)

    @property
    def fit_fails(self) -> bool:
        """The fit fails its goodness-of-fit test: fit_p below fit_p_threshold or NaN; False
        for rows without a fit (fit_p None)."""
        if self.fit_p is None:
            return False
        return not (math.isfinite(self.fit_p) and self.fit_p >= self.fit_p_threshold)

    @property
    def fit_flagged(self) -> bool:
        """The failing fit flags the row (R16b): two-sided rows only. A one-sided row's fit is
        only a summary of its inequality, so its fit p is shown but never flags it; it takes
        the stricter misfit-scaled error instead (ruling R16c)."""
        return self.fit_fails and self.one_sided is None

    @property
    def flagged(self) -> bool:
        """To investigate: the value fails its test (p_flagged) or, for a two-sided chi2-fit
        row, the fit fails its goodness of fit (fit_flagged; ruling R16b: flagged by either;
        R16c: never for a one-sided row)."""
        return self.p_flagged or self.fit_flagged

    @property
    def sigma(self) -> float:
        """(measured - predicted) / hypot(error, predicted_error); with both errors zero, 0 for
        an exact match and +-inf otherwise."""
        diff = self.measured - self.predicted
        scale = math.hypot(self.error, self.predicted_error)
        if scale == 0:
            return 0.0 if diff == 0 else math.copysign(math.inf, diff)
        return diff / scale


def _value(args: tuple[str, ...], key: str) -> str | None:
    """The value of option `key` in an argument list ('--key value' or '--key=value'), the last
    one when repeated, as the driver reads it; None when absent."""
    value = None
    for i, a in enumerate(args):
        if a == key and i + 1 < len(args):
            value = args[i + 1]
        elif a.startswith(key + "="):
            value = a[len(key) + 1:]
    return value


def _without(args: tuple[str, ...], key: str) -> tuple[str, ...]:
    """`args` with every occurrence of option `key` and its value removed."""
    out: list[str] = []
    skip = False
    for a in args:
        if skip:
            skip = False
        elif a == key:
            skip = True
        elif not a.startswith(key + "="):
            out.append(a)
    return tuple(out)


def merged_prefix(scale_root: Path, model: str, run: str) -> Path:
    """Where the merged outputs of a run go: results/<scale>/<model>/<run>."""
    return Path(scale_root) / model / run


def split(model: str, run: Run, scale_root: Path) -> list[Job]:
    """The jobs of one run: one per sweep point when its args contain --sweep (counted with
    sweep_grid_size), times one per replica block of `run.block` replicas covering --replicas
    when `block` is set (ensembles only). Every job gets --seed run.seed --threads
    run.threads --csv <prefix>; the prefix is parts/<run>/p<point>_b<first replica> under the
    model's folder (point 0 and first replica 0 for a run without that split). Each job takes
    the run's time estimate: run.hours, or its entry for the job's point when it is a tuple
    (one per sweep point), and run.worst_hours (default: the job's hours)."""
    for key in _RESERVED:
        if any(a == key or a.startswith(key + "=") for a in run.args):
            raise ValueError(f"{model}/{run.name}: {key} is set by the campaign, not by the model")
    if run.threads < 1:
        raise ValueError(f"{model}/{run.name}: threads must be >= 1 (got {run.threads})")
    sweep = _value(run.args, "--sweep")
    points: list[int | None] = [None]
    if sweep is not None:
        config = {"sweep": sweep}
        sweep2 = _value(run.args, "--sweep2")
        if sweep2 is not None:
            config["sweep2"] = sweep2
        points = list(range(sweep_grid_size(config) or 0))
    blocks: list[tuple[int, int] | None] = [None]
    if run.block is not None:
        if _value(run.args, "--task") != "ensemble":
            raise ValueError(f"{model}/{run.name}: block applies only to runs with --task ensemble")
        if run.block < 1:
            raise ValueError(f"{model}/{run.name}: block must be >= 1 (got {run.block})")
        replicas = _value(run.args, "--replicas")
        if replicas is None or not replicas.isdigit() or int(replicas) < 1:
            raise ValueError(f"{model}/{run.name}: block needs --replicas R (R >= 1) in the args")
        total = int(replicas)
        blocks = [(k, min(run.block, total - k)) for k in range(0, total, run.block)]
    hours = run.hours
    if isinstance(hours, tuple) and len(hours) != len(points):
        raise ValueError(f"{model}/{run.name}: hours has {len(hours)} values for "
                         f"{len(points)} sweep point(s)")
    base = _without(run.args, "--replicas") if run.block is not None else run.args
    parts = Path(scale_root) / model / "parts" / run.name
    jobs: list[Job] = []
    for k, point in enumerate(points):
        h = hours[k] if isinstance(hours, tuple) else hours
        worst = run.worst_hours if run.worst_hours is not None else h
        for blk in blocks:
            prefix = parts / f"p{point or 0}_b{blk[0] if blk else 0}"
            args = base
            if point is not None:
                args += ("--sweep-point", str(point))
            if blk is not None:
                args += ("--replicas", str(blk[1]), "--first-replica", str(blk[0]))
            args += ("--seed", str(run.seed), "--threads", str(run.threads), "--csv", str(prefix))
            jobs.append(Job(model, run.name, args, prefix, run.threads, h, worst))
    return jobs
