"""The ensemble-centred G(r) and coarsening length, from the driver's pair sums.

An ensemble time series with ``length`` among its observables (or with ``--correlation``)
writes ``prefix_pairs.csv``: per recording time and replica group (global replica index mod
20) the sums of the replicas' pair statistics, over all the group's replicas (``sum``) and
over those still running (``sum_running``). The driver's ``length_mean``, ``length_err``,
``length_mean_running`` and its G(r) curves (``G_mean``, ``G_err``) are functions of these
sums only, so a run split into replica blocks is merged by adding the blocks' group sums and
recomputing; the blocks' lengths cannot be averaged.

This module is the Python port of the driver's estimator, operation for operation (so it
reproduces the driver's numbers from the same sums): ``EnsembleSums`` and its ``+=``
(include/Correlations.hpp), ``ensemble_correlation``, ``coarsening_length``, and the
delete-a-group jackknife of ``group_estimate`` (src/driver/Tasks.hpp).

    discrete opinions:   G(r) = (<P_same(r)> - sum_k <p_k>^2) / (1 - sum_k <p_k>^2)
    continuous opinions: the Pearson correlation about the ensemble mean opinion

with G = 1 where the denominator vanishes (the whole ensemble in consensus on one label).
"""

from __future__ import annotations

import math
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .errors import InputError
from .io import _read_lines

HEADER = "time,group,stat,index,sum,sum_running"
# Time-series observables whose `<obs>_mean` is computed from the pair sums (an ensemble
# value, not the mean of the replicas' own values in the trajectories file).
ENSEMBLE_CENTRED = ("length",)
_SCALARS = ("pivot", "dmean", "dmean_sq", "var")
_VECTORS = ("same", "cov", "edge", "dmean_edge")


def _empty() -> np.ndarray:
    return np.zeros(0)


def _accumulate(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """a + b element by element, the shorter padded with zeros (a new array: never aliased)."""
    out = np.zeros(max(len(a), len(b)))
    out[:len(a)] = a
    out[:len(b)] += b
    return out


@dataclass
class EnsembleSums:
    """Replica-summed pair statistics of one group (corr::EnsembleSums). Divide by `count`
    for the ensemble averages.

    discrete:   same[r] (sum of P_same(r), r = 0..r_max), shares[label] (sum of the shares);
    continuous: var (sum of the configurations' variances), cov[r], edge[r] (sums), and the
                replicas' mean opinions m_c about `pivot`: dmean = sum (m_c - pivot),
                dmean_sq = sum (m_c - pivot)^2, dmean_edge[r] = sum (m_c - pivot) edge_c[r].
    """
    count: int = 0
    continuous: bool = False
    same: np.ndarray = field(default_factory=_empty)
    shares: dict[int, float] = field(default_factory=dict)
    pivot: float = 0.0
    dmean: float = 0.0
    dmean_sq: float = 0.0
    var: float = 0.0
    cov: np.ndarray = field(default_factory=_empty)
    edge: np.ndarray = field(default_factory=_empty)
    dmean_edge: np.ndarray = field(default_factory=_empty)

    def __iadd__(self, o: EnsembleSums) -> EnsembleSums:
        """Merge another accumulator: plain sums, except that o's three deviation sums are
        first re-referenced from its pivot to this one (delta = o.pivot - pivot, k = o.count):
            sum (d' + delta)        = o.dmean + k delta
            sum (d' + delta)^2      = o.dmean_sq + 2 delta o.dmean + k delta^2
            sum (d' + delta) edge_c = o.dmean_edge[r] + delta o.edge[r]
        An accumulator with count 0 contributes nothing (its fields, pivot included, are
        placeholders); an empty accumulator takes the other's pivot."""
        if o.count == 0:
            return self
        if self.count > 0 and self.continuous != o.continuous:
            raise ValueError("EnsembleSums: cannot mix discrete and continuous statistics")
        if self.count == 0:
            self.pivot = o.pivot
        k, delta = float(o.count), o.pivot - self.pivot
        self.count += o.count
        self.continuous = o.continuous
        self.same = _accumulate(self.same, o.same)
        self.cov = _accumulate(self.cov, o.cov)
        self.edge = _accumulate(self.edge, o.edge)
        de = o.dmean_edge + delta * o.edge[:len(o.dmean_edge)]
        self.dmean_edge = _accumulate(self.dmean_edge, de)
        for label, v in o.shares.items():
            self.shares[label] = self.shares.get(label, 0.0) + v
        self.dmean_sq += o.dmean_sq + 2.0 * delta * o.dmean + k * delta * delta
        self.dmean += o.dmean + k * delta
        self.var += o.var
        return self


def ensemble_correlation(s: EnsembleSums) -> np.ndarray:
    """The ensemble-centred G(r), r = 0..r_max (empty for an empty accumulator)."""
    G = np.ones(len(s.cov) if s.continuous else len(s.same))
    if s.count == 0:
        return G
    k = float(s.count)
    if s.continuous:
        e1 = s.dmean / k                      # M - pivot
        M = s.pivot + e1
        spread = s.dmean_sq / k - e1 * e1     # between-replica variance of the means
        if spread < 0.0:
            spread = 0.0
        var = s.var / k + spread
        if var <= 1e-30 * M * M or var <= 0.0:
            return G                          # all opinions equal
        # <(x_i - M)(x_j - M)> = <cov> + <d edge> + <d^2>, d = m_c - M
        G[1:] = (s.cov[1:] / k + (s.dmean_edge[1:] - e1 * s.edge[1:]) / k + spread) / var
    else:
        p2 = 0.0
        for label in sorted(s.shares):
            p2 += (s.shares[label] / k) * (s.shares[label] / k)
        if 1.0 - p2 <= 1e-15:
            return G                          # the whole ensemble in consensus on one label
        G[1:] = (s.same[1:] / k - p2) / (1.0 - p2)
    return G


def coarsening_length(G: Sequence[float]) -> float:
    """Where G first drops to 1/2, interpolated linearly between integer distances; the
    largest distance if it never does (0 for an empty curve)."""
    for r in range(1, len(G)):
        if G[r] <= 0.5:
            a, b = float(G[r - 1]), float(G[r])
            return (r - 1) + (a - 0.5) / (a - b)
    return 0.0 if len(G) == 0 else float(len(G) - 1)


@dataclass
class GroupEstimate:
    G: np.ndarray
    G_err: np.ndarray
    length: float
    length_err: float
    # the leave-one-group-out lengths, one per non-empty group in increasing group order
    # (empty for fewer than 2 groups)
    length_out: np.ndarray = field(default_factory=_empty)


def _total(groups: Mapping[int, EnsembleSums], skip: int | None = None) -> EnsembleSums:
    """The sum of the groups in increasing group order (as the driver adds them)."""
    out = EnsembleSums()
    for g in sorted(groups):
        if g != skip:
            out += groups[g]
    return out


def group_estimate(groups: Mapping[int, EnsembleSums]) -> GroupEstimate:
    """G(r) and the length of the summed groups, with delete-a-group jackknife errors over
    the g non-empty groups: sqrt((g-1)/g sum_j (x_-j - mean_j x_-j)^2), x_-j the estimate
    without group j (errors 0 for one group; NaN length when no group holds a replica)."""
    used = {g: s for g, s in groups.items() if s.count > 0}
    if not used:
        return GroupEstimate(np.zeros(0), np.zeros(0), math.nan, math.nan)
    G = ensemble_correlation(_total(used))
    est = GroupEstimate(G, np.zeros(len(G)), coarsening_length(G), 0.0)
    if len(used) < 2:
        return est
    G_out = [ensemble_correlation(_total(used, skip=j)) for j in sorted(used)]
    L_out = [coarsening_length(x) for x in G_out]
    g = float(len(used))

    def jackknife(xs):
        mean = 0.0
        for v in xs:
            mean = mean + v
        mean = mean / g
        ss = 0.0
        for v in xs:
            ss = ss + (v - mean) * (v - mean)
        return np.sqrt((g - 1.0) / g * ss)

    est.length_err = float(jackknife(L_out))
    est.length_out = np.array(L_out, dtype=float)
    est.G_err = jackknife(G_out)
    return est


def running_length(groups: Mapping[int, EnsembleSums]) -> float:
    """The length of the summed running accumulators (length_mean_running): NaN when no
    replica is running."""
    total = _total(groups)
    return coarsening_length(ensemble_correlation(total)) if total.count > 0 else math.nan


# ------------------------------------------------------------------ the file

PairSums = dict[int, dict[int, tuple[EnsembleSums, EnsembleSums]]]
"""time -> group -> (sums over all the group's replicas, sums over its running replicas)."""


def _build(fields: dict[str, dict[int, float]], path: Path, where: str) -> EnsembleSums:
    count = fields.get("count", {}).get(0)
    if count is None or count != int(count) or count < 0:
        raise InputError(f"{path}: {where}: no valid count row")
    if int(count) == 0:
        return EnsembleSums()       # a placeholder: its other fields mean nothing
    s = EnsembleSums(count=int(count), continuous="pivot" in fields)
    for name in _VECTORS:
        v = fields.get(name, {})
        if sorted(v) != list(range(len(v))):
            raise InputError(f"{path}: {where}: '{name}' rows are not r = 0, 1, 2, ...")
        setattr(s, name, np.array([v[r] for r in range(len(v))], dtype=float))
    for name in _SCALARS:
        setattr(s, name, fields.get(name, {}).get(0, 0.0))
    s.shares = dict(fields.get("share", {}))
    if s.continuous and not (len(s.cov) == len(s.edge) == len(s.dmean_edge) > 0):
        raise InputError(f"{path}: {where}: continuous sums need cov, edge and dmean_edge rows "
                         "for every r")
    if not s.continuous and (len(s.same) == 0 or not s.shares):
        raise InputError(f"{path}: {where}: discrete sums need 'same' and 'share' rows")
    return s


def parse_pairs(path: Path, header: str, data: Sequence[str]) -> PairSums:
    """The pair sums of a pairs file, from its header and data lines."""
    if header != HEADER:
        raise InputError(f"{path}: unexpected columns {header} (expected {HEADER})")
    raw: dict[tuple[int, int], tuple[dict, dict]] = {}
    known = {"count", "share", *_SCALARS, *_VECTORS}
    for lineno, line in enumerate(data, start=1):
        cells = line.split(",")
        try:
            t, g, stat, i, s, sr = cells
            t, g, i, s, sr = int(t), int(g), int(i), float(s), float(sr)
        except ValueError:
            raise InputError(f"{path}: bad data line {lineno}: '{line}'") from None
        if stat not in known:
            raise InputError(f"{path}: data line {lineno}: unknown stat '{stat}'")
        a, b = raw.setdefault((t, g), ({}, {}))
        a.setdefault(stat, {})[i] = s
        b.setdefault(stat, {})[i] = sr
    out: PairSums = {}
    for (t, g), (a, b) in raw.items():
        where = f"time {t}, group {g}"
        out.setdefault(t, {})[g] = (_build(a, path, where), _build(b, path, where + " (running)"))
    times = list(out)
    if times != sorted(times):
        raise InputError(f"{path}: times are not in increasing order")
    return out


def pairs_path(timeseries: str | Path) -> Path:
    """The pairs file written next to a time series (<prefix>_timeseries.csv ->
    <prefix>_pairs.csv; the same for a sweep point's files)."""
    p = Path(timeseries)
    suffix = "_timeseries.csv"
    if not p.name.endswith(suffix):
        raise InputError(f"{p}: not a time-series file (<prefix>{suffix})")
    return p.with_name(p.name[:-len(suffix)] + "_pairs.csv")


def read_pairs(path: str | Path) -> PairSums:
    """The pair sums of `path` (a prefix_pairs.csv)."""
    path = Path(path)
    lines = [ln for ln in _read_lines(path) if ln.strip() and not ln.startswith("#")]
    if not lines:
        raise InputError(f"{path}: no header line found")
    return parse_pairs(path, lines[0], lines[1:])


def pair_rows(sums: PairSums) -> Iterator[tuple[int, int, str, int, float, float]]:
    """The rows (time, group, stat, index, sum, sum_running) of a pairs file holding `sums`,
    in the driver's order: times and groups ascending; per group count, then discrete same r
    and share label (labels ascending), or continuous pivot, dmean, dmean_sq, var, cov r,
    edge r, dmean_edge r. A field the running sums lack is 0."""
    def at(v: np.ndarray, r: int) -> float:
        return float(v[r]) if r < len(v) else 0.0

    for t in sorted(sums):
        for g in sorted(sums[t]):
            a, b = sums[t][g]
            if a.count == 0:
                continue
            yield t, g, "count", 0, a.count, b.count
            if a.continuous:
                for name in _SCALARS:
                    yield t, g, name, 0, getattr(a, name), getattr(b, name)
                for name in ("cov", "edge", "dmean_edge"):
                    va, vb = getattr(a, name), getattr(b, name)
                    for r in range(len(va)):
                        yield t, g, name, r, float(va[r]), at(vb, r)
            else:
                for r in range(len(a.same)):
                    yield t, g, "same", r, float(a.same[r]), at(b.same, r)
                for label in sorted(a.shares):
                    yield t, g, "share", label, a.shares[label], b.shares.get(label, 0.0)
