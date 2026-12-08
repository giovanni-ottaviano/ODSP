"""Small helpers shared by the model analyses (validation/models/*.py): a ratio of simulation
to theory over several sizes or points, an exponent from an odspy fit, and their figures.

Both kinds of check have predicted value 1 for a ratio and the theory's exponent for a fit;
what odspy says about the measurement (excluded points, fit quality, scaled errors) goes into
`Check.warnings`, so the summary table carries it next to the number. A row from an ordinary
chi2 fit gets two tests (ruling R16b): its parameter against theory with the unscaled fit error
(unscaled_error), and its goodness of fit (fit_p, Check.fit_p). A one-sided row instead takes
the stricter misfit-scaled error, and its fit p is shown but does not flag it (ruling R16c,
one_sided_fit_error).
"""

from __future__ import annotations

import math
import textwrap
import warnings
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from matplotlib.collections import LineCollection, PathCollection
from matplotlib.figure import Figure
from matplotlib.ticker import (FixedLocator, FuncFormatter, MaxNLocator, NullFormatter,
                               ScalarFormatter)
from scipy import stats

from odspy import FitResult, error_bar_uncertainty
from odspy.fits import WEIGHTED
from odspy.helpers import stationary_caveats, stationary_flags
from odspy.io import Provenance, Table
from odspy.plots.style import color, finish, new_fig, save

from validation.core import Check

P_THRESHOLD = 0.01      # below this p-value a ratio's points are called inconsistent

# Ruling R17 (user decision): a crossing or threshold row reports the value at the largest
# size(s) as measured, every size's (or pair's) value as the drift, and this caveat.
R17_CAVEAT = ("ruling R17: the value at the largest size is reported as measured, without "
              "extrapolation; a residual finite-size shift may remain")


def chains_dof(chains: int) -> float:
    """The Student-t degrees of freedom of a leave-one-chain-out error over `chains`
    independent chains (ruling R16): chains - 1; infinity (Gaussian) for a single chain, whose
    errors come from many jackknife blocks instead."""
    return float(chains - 1) if chains > 1 else math.inf


def is_chi2_fit(r: FitResult) -> bool:
    """An ordinary weighted chi2 fit (odspy.fit on points with error bars), the rows ruling
    R16b gives two tests: it reports chi2 with nu > 0 residual degrees of freedom, and is
    neither a Hotelling (bootstrap time-series) fit, whose errors come from the replicas, nor
    an unweighted or correlated-point fit (no chi2)."""
    return (r.chi2 is not None and r.chi2_expected is None and r.method == WEIGHTED
            and r.dof is not None and r.dof > 0)


def unscaled_error(r: FitResult, param: str) -> float:
    """Ruling R16b, test 1: the error of fit parameter `param` without odspy's misfit inflation.
    For an ordinary chi2 fit odspy multiplies the absolute-sigma errors by exactly
    sqrt(chi2/nu) when chi2/nu > 1 (r.scaled; odspy.fits._fit), so the factor is divided out
    here (no re-fit: the same fit, the same parameters). Every other fit's error is returned
    as odspy gives it."""
    e = float(r.errors[param])
    if r.scaled and is_chi2_fit(r):
        return e / math.sqrt(r.chi2 / r.dof)
    return e


def fit_p(r: FitResult, points_dof: float = math.inf) -> float | None:
    """Ruling R16b, test 2: the goodness-of-fit p of an ordinary chi2 fit,
    P(F(nu, d) >= chi2/nu), nu the fit's residual degrees of freedom and d = points_dof those
    of the points' errors (chains - 1); for d = infinity (exact or many-replica errors) the
    chi2_nu survival function. The F form is an approximation: it treats chi2 as a chi2_nu
    variable divided by a common chi2_d/d variance estimate, which allows for errors
    estimated from d-dof chains but not for each point's error being estimated separately.
    None for fits without an ordinary chi2 (Hotelling, unweighted, correlated points)."""
    if not is_chi2_fit(r):
        return None
    nu = float(r.dof)
    if math.isinf(points_dof):
        return float(stats.chi2.sf(r.chi2, nu))
    return float(stats.f.sf(r.chi2 / nu, nu, points_dof))


def one_sided_fit_error(r: FitResult, param: str,
                        points_dof: float = math.inf) -> tuple[float, float]:
    """Ruling R16c (user decision 2026-11-30, refines R16b for one-sided rows): the (error,
    dof) of a one-sided row built on fit parameter `param`. For an inequality a larger error
    makes passing harder, so the row takes the stricter error, odspy's as reported (scaled by
    sqrt(chi2/nu) when odspy scaled it for misfit), resting then on the fit's nu residual
    degrees of freedom: dof = min(points_dof, nu) in that scaled case, points_dof
    otherwise."""
    e = float(r.errors[param])
    if r.scaled and is_chi2_fit(r):
        return e, min(points_dof, float(r.dof))
    return e, points_dof


R16C_NOTE = ("fit p below 0.0027: the line is a summary of the inequality, not a model; the "
             "one-sided test uses the misfit-scaled error (ruling R16c)")


def one_sided_fit_warnings(c: Check) -> list[str]:
    """R16c: the warning of a one-sided fit row whose fit fails its goodness of fit (shown in
    the fit p column, not a flag); [] otherwise."""
    if c.one_sided is None or not c.fit_fails:
        return []
    return [R16C_NOTE]          # the fit p value itself is in the fit-quality line


def one_sided_verdict(c: Check, claim: str) -> str:
    """The warning that states a one-sided check's outcome from its one-sided p (ruling R16):
    `claim` is the inequality tested, e.g. "b < 0". (A fit row's goodness of fit does not
    enter it: ruling R16c, one_sided_fit_warnings.)"""
    dof = "∞" if math.isinf(c.dof) else f"{c.dof:g}"
    stat = f"one-sided p = {c.p:.2g} (sigma = {c.sigma:+.1f}, dof {dof})"
    if c.p_flagged:
        return (f"ONE-SIDED CHECK FAILED: {claim} not established: {stat}, not below "
                f"{c.p_threshold:.2g}")
    return f"one-sided check passed: {claim}, {stat} < {c.p_threshold:.2g}"


@dataclass
class Ratio:
    """Weighted mean of r_i = sim_i / theory_i: value +- error, the per-point ratios and their
    errors, and the consistency statistic of the points around one common ratio (`statistic`
    names it; p None when it is not assessed), plus any warnings about it."""
    value: float
    error: float
    ratios: np.ndarray
    errors: np.ndarray
    chi2: float
    dof: int
    p_value: float | None
    statistic: str = "chi2/dof"
    warnings: list[str] = field(default_factory=list)


def weighted_ratio(sim, sim_err, theory, theory_err=None) -> Ratio:
    """r_i = sim_i / theory_i with error hypot(sim_err_i, r_i theory_err_i) / theory_i (theory
    errors default to 0, for exact predictions), and their inverse-variance weighted mean."""
    sim, err, th = (np.asarray(v, float) for v in (sim, sim_err, theory))
    th_err = np.zeros_like(th) if theory_err is None else np.asarray(theory_err, float)
    if not (sim.ndim == 1 and sim.shape == err.shape == th.shape == th_err.shape and sim.size):
        raise ValueError("sim, sim_err, theory (and theory_err) must be 1-D of the same length")
    r = sim / th
    e = np.hypot(err, r * th_err) / np.abs(th)
    if not (np.all(np.isfinite(r)) and np.all(np.isfinite(e)) and np.all(e > 0)):
        raise ValueError(f"ratios need finite values and positive errors (ratios {r}, errors {e})")
    w = 1.0 / e ** 2
    value = float(np.sum(w * r) / np.sum(w))
    chi2 = float(np.sum(w * (r - value) ** 2))
    dof = r.size - 1
    return Ratio(value, float(1.0 / math.sqrt(np.sum(w))), r, e, chi2, dof,
                 float(stats.chi2.sf(chi2, dof)) if dof > 0 else None)


def replica_ratio(V, exact) -> Ratio:
    """sim/theory over K correlated points measured on the same R replicas: V[R, K] holds each
    replica's value at each point, `exact` the K predictions (e.g. a time series against an
    exact curve). x_ki = V_ki / exact_i; r_i = mean_k x_ki. The weighted mean uses weights
    w_i = 1 / var_k(x_ki); being linear in the replicas, it is the mean of one number per
    replica, z_k = sum_i w_i x_ki / sum_i w_i, so its error is sd(z)/sqrt(R): exactly the
    bootstrap over whole replicas, correlations between points included.

    Consistency with one common ratio (when R >= 2K): Hotelling's
    T^2 = min_mu (r - mu)^T C^-1 (r - mu), C = covariance of x over replicas / R, with
    q = K - 1 and (R - q) T^2 / ((R - 1) q) ~ F(q, R - q), as odspy's fit_timeseries does."""
    V, ex = np.asarray(V, float), np.asarray(exact, float)
    if V.ndim != 2 or ex.ndim != 1 or V.shape[1] != ex.size or V.shape[0] < 2 or ex.size < 1:
        raise ValueError("V must be (R >= 2, K) and exact of length K")
    X = V / ex
    R, K = X.shape
    var = X.var(axis=0, ddof=1)
    if not (np.all(np.isfinite(X)) and np.all(var > 0)):
        raise ValueError("replica values must be finite with non-zero spread at every point")
    w = 1.0 / var
    z = X @ w / w.sum()
    r = X.mean(axis=0)
    chi2, p, warns = math.nan, None, []
    q = K - 1
    if q < 1:
        pass
    elif R < 2 * K:
        warns.append(f"consistency over the {K} points not assessed: R = {R} replicas (need "
                     "R >= 2K)")
    else:
        Ci = np.linalg.inv(np.cov(X, rowvar=False) / R)
        one = np.ones(K)
        mu = float(one @ Ci @ r / (one @ Ci @ one))
        chi2 = float((r - mu) @ Ci @ (r - mu))
        p = float(stats.f.sf(chi2 * (R - q) / ((R - 1) * q), q, R - q))
    return Ratio(float(z.mean()), float(z.std(ddof=1) / math.sqrt(R)), r,
                 np.sqrt(var / R), chi2, q, p, "T^2/dof (Hotelling)", warns)


def ratio_check(ratio: Ratio, *, model: str, check: str, quantity: str, source: str, sizes: str,
                statistics: str, warnings: Sequence[str] = (), figure: str | None = None,
                report_consistency: bool = False, dof: float = math.inf) -> Check:
    """A Check of a weighted ratio against 1 (exact). Points inconsistent with one common
    ratio (p < P_THRESHOLD) are flagged in the warnings; the error is not inflated. With
    `report_consistency` the consistency statistic is reported even when it is fine. `dof`:
    the degrees of freedom of the points' errors (Check.dof)."""
    warns = list(warnings) + list(ratio.warnings)
    stat = f"{ratio.statistic} = {ratio.chi2:.3g}/{ratio.dof}, p = {ratio.p_value:.2g}" \
        if ratio.p_value is not None else ""
    # one line, with the statistic once: inconsistent points say so, otherwise (on request)
    # the statistic is reported as fine
    if ratio.p_value is not None and ratio.p_value < P_THRESHOLD:
        warns.append(f"ratios inconsistent across the {ratio.dof + 1} points: {stat}")
    elif report_consistency and stat:
        warns.append(f"consistency over {ratio.dof + 1} points: {stat}")
    return Check(model=model, check=check, quantity=quantity, measured=ratio.value,
                 error=ratio.error, predicted=1.0, predicted_error=0.0, source=source,
                 sizes=sizes, statistics=statistics, warnings=warns, figure=figure, dof=dof)


def _fit_p_form(nu: int, points_dof: float) -> str:
    """How fit_p computes the goodness of fit, in words."""
    if math.isinf(points_dof):
        return f"P(chi2_{nu} >= chi2)"
    return f"P(F({nu}, {points_dof:g}) >= chi2/{nu})"


def fit_quality(r: FitResult, one_sided: bool = False,
                points_dof: float = math.inf) -> list[str]:
    """What a FitResult says about itself, as warning texts: its own warnings, chi2/dof (or
    Hotelling's T^2 for a bootstrap time-series fit) and the scaling of its errors. An
    ordinary chi2 fit quotes the row's own goodness of fit, fit p (fit_p with the points' dof
    `points_dof`: the fit p column), never odspy's plain chi2 p or its 'poor fit' threshold
    of 0.01, which the summary's 0.0027 rule replaces. For a two-sided row the misfit scaling
    is not applied (ruling R16b: the row takes the unscaled error and tests the misfit with
    fit p); a one-sided row (`one_sided`) keeps the scaled error with dof min(points' dof, nu)
    and shows its fit p without flagging on it (ruling R16c). The text says which."""
    out = list(r.warnings)
    if r.chi2 is not None and is_chi2_fit(r):
        p = fit_p(r, points_dof)
        role = ("shown, not a flag: ruling R16c" if one_sided
                else "the row's second test: ruling R16b")
        out.append(f"fit: chi2/dof = {r.chi2:.3g}/{r.dof}, fit p = {p:.2g} "
                   f"({_fit_p_form(r.dof, points_dof)}; {role})")
        if r.scaled and one_sided:
            out.append(f"errors scaled by {math.sqrt(r.chi2 / r.dof):.3g} (misfit), kept for "
                       "this one-sided row as the stricter error, with dof min(points' dof, "
                       f"nu = {r.dof}) (ruling R16c)")
        elif r.scaled:
            out.append(f"odspy's misfit scaling of the errors by {math.sqrt(r.chi2 / r.dof):.3g} "
                       "not applied: the row's error is the unscaled fit error and the misfit "
                       "is tested by fit p (ruling R16b)")
    elif r.chi2 is not None:
        stat = "T^2/dof (Hotelling)" if r.chi2_expected is not None else "chi2/dof"
        name = "Hotelling p" if r.chi2_expected is not None else "chi2 p"
        out.append(f"fit: {stat} = {r.chi2:.3g}/{r.dof}, {name} = {r.p_value:.2g} (shown, not "
                   "a flag)")
        if r.scaled:
            ref = r.chi2_expected if r.chi2_expected is not None else r.dof
            out.append(f"errors scaled by {math.sqrt(r.chi2 / ref):.3g} (misfit)")
    elif r.scaled:
        out.append("errors scaled for misfit")
    return out


def fit_param_text(r: FitResult, param: str = "b", points_dof: float = math.inf,
                   one_sided: bool = False, digits: int = 4) -> str:
    """A diagnostic fit quoted next to a row, by the row's own rule: `param` with the unscaled
    error and the fit's chi2/nu and fit p (F form with the points' dof) for a two-sided row
    (ruling R16b), with odspy's error, misfit-scaled when odspy scaled it, for a one-sided row
    (ruling R16c). A fit without an ordinary chi2 (Hotelling) keeps odspy's error and p. The
    text never reads 'fit: chi2/dof', which marks the row's own fit (tests/smoke.py)."""
    value = f"{r.params[param]:.{digits}f}"
    if not is_chi2_fit(r):
        text = f"{value} ± {float(r.errors[param]):.2g}"
        if r.chi2 is not None:
            text += f" (T^2/nu = {r.chi2:.3g}/{r.dof}, Hotelling p = {r.p_value:.2g})"
        return text
    p = fit_p(r, points_dof)
    if one_sided:
        kind = "misfit-scaled error, R16c" if r.scaled else "error not scaled"
        return (f"{value} ± {float(r.errors[param]):.2g} ({kind}; chi2/nu = {r.chi2:.3g}/{r.dof}, "
                f"fit p = {p:.2g})")
    return (f"{value} ± {unscaled_error(r, param):.2g} (unscaled error, R16b; chi2/nu = "
            f"{r.chi2:.3g}/{r.dof}, fit p = {p:.2g})")


def exponent_check(r: FitResult, predicted: float, *, model: str, check: str, quantity: str,
                   source: str, sizes: str, statistics: str, param: str = "b",
                   warnings: Sequence[str] = (), figure: str | None = None,
                   dof: float = math.inf) -> Check:
    """A Check of fit parameter `param` (the exponent b of "power" / "power+c") against an exact
    prediction; the fit's warnings and quality follow the caller's warnings. `dof`: the
    degrees of freedom of the fitted points' errors, the row's dof. For an ordinary chi2 fit
    (ruling R16b) sigma and p use the unscaled fit error and the row carries the fit's
    goodness of fit in fit_p (flagged by either test); a Hotelling fit keeps its errors."""
    return Check(model=model, check=check, quantity=quantity, measured=r.params[param],
                 error=unscaled_error(r, param), predicted=float(predicted), predicted_error=0.0,
                 source=source, sizes=sizes, statistics=statistics,
                 warnings=list(warnings) + fit_quality(r, points_dof=dof), figure=figure,
                 dof=dof, fit_p=fit_p(r, dof))


# odspy's per-file wording of the two stationary notes stationary_notes condenses
# (odspy.helpers.stationary_caveats); every other caveat is kept as it is.
_SIGN_NOTE = "changes sign only rarely"
_ERROR_BAR_NOTE = "are themselves uncertain by about"
_NEVER_NOTE = "fewer than 2 times in some chain"


def stationary_notes(tables: Sequence[Table], labels: Sequence[str]) -> list[str]:
    """odspy's stationary caveats of several sweep tables (one per size, named by `labels`,
    e.g. "L=16"), condensed for a summary row: the per-file notes that x changes sign only
    rarely become one line naming each size and how many of its points are concerned, saying
    that only the plain mean and N var(x) (and their errors) may be biased while |x|, chi' and
    the Binder cumulant are fine, and ending with the error-bar uncertainty, stated once; with
    no such point, that uncertainty alone. Every other caveat (short jackknife blocks, chains
    that disagree) is kept as odspy writes it."""
    if len(tables) != len(labels):
        raise ValueError("stationary_notes: one label per table")
    other: list[str] = []
    sign: list[str] = []
    top = 0.0
    fewer = 0                            # points where some chain changed sign < 2 times
    groups: dict[str, int] = {}          # "chains" / "jackknife blocks" -> how many
    for t, label in zip(tables, labels):
        other += [c for c in stationary_caveats(t)
                  if _SIGN_NOTE not in c and _NEVER_NOTE not in c
                  and _ERROR_BAR_NOTE not in c and c not in other]
        flags = stationary_flags(t)
        rare, never = flags["sign"], flags["never"]
        if (rare | never).any():
            n, k = len(t), int((rare | never).sum())
            sign.append(f"{label}: {'all' if k == n else k} of {n} points")
            if rare.any():
                top = max(top, float(np.nanmax(np.asarray(t["tau"], float)[rare])))
            if never.any():
                fewer += int(never.sum())
        config = t.provenance.config
        blocks = int(float(config.get("blocks", 20)))
        chains = (np.asarray(t["chains"], float) if t.has("chains")
                  else np.full(len(t), float(config.get("replicas", 1))))
        for c in np.unique(chains):
            if c > 1:
                groups.setdefault(f"{int(c)} chains", int(c))
            elif blocks > 1:
                groups.setdefault(f"{blocks} jackknife blocks", blocks)
    bars = ", ".join(f"{what} about ±{math.floor(100.0 * error_bar_uncertainty(k) + 0.5)}%"
                     for what, k in groups.items())
    bars = (f"error bars from {bars.replace(' about', ' are themselves uncertain by about', 1)}"
            if len(groups) == 1 else f"error bars are themselves uncertain by: {bars}"
            if groups else "")
    out = list(other)
    if sign:
        detail = ([f"autocorrelation of x up to {top:.3g} samples"] if top > 0 else []) + (
            [f"some chain changed sign fewer than 2 times at {fewer} point"
             f"{'' if fewer == 1 else 's'}"] if fewer else [])
        line = ("x changes sign only rarely within a chain at " + ", ".join(sign)
                + f" ({'; '.join(detail)}): only the plain mean <x> and "
                "N var(x), and their errors, may be biased; |x|, chi' and the Binder cumulant "
                "are fine")
        out.append(line + (f"; {bars}" if bars else ""))
    elif bars:
        out.append(bars)
    return out


# ---------------------------------------------------------------------------------------------
# Figures: every campaign figure is finished by polish() when it is saved

def _renderer(fig: Figure):
    fig.canvas.draw()
    get = getattr(fig.canvas, "get_renderer", None)
    return get() if get is not None else fig._get_renderer()


def _fit_text(text, renderer, width: float) -> None:
    """Wrap the Text `text` (at word boundaries) until it is at most `width` pixels wide."""
    raw = text.get_text().replace("\n", " ")
    if not raw or text.get_window_extent(renderer).width <= width:
        return
    for chars in range(len(raw) - 1, 8, -1):
        text.set_text(textwrap.fill(raw, chars, break_long_words=False))
        if text.get_window_extent(renderer).width <= width:
            return


def _wrap_titles(fig: Figure) -> None:
    """B1: titles that do not fit the figure (suptitle) or their axes (panel titles) are
    wrapped, so the whole title shows at the saved size."""
    renderer = _renderer(fig)
    sup = getattr(fig, "_suptitle", None)
    if sup is not None:
        _fit_text(sup, renderer, 0.97 * fig.bbox.width)
    for ax in fig.axes:
        _fit_text(ax.title, renderer, 1.05 * ax.get_window_extent(renderer).width)


def _no_offsets(fig: Figure) -> None:
    """B4: no offset notation ('+9.999e-1') on linear axes: the numbers are written out."""
    for ax in fig.axes:
        for axis in (ax.xaxis, ax.yaxis):
            fmt = axis.get_major_formatter()
            if isinstance(fmt, ScalarFormatter):
                fmt.set_useOffset(False)


def _tick_label(v: float, _pos=None) -> str:
    if 1e-3 <= abs(v) < 1e5:
        return f"{float(f'{v:.6g}'):g}"
    e = math.floor(math.log10(abs(v)) + 1e-12)
    m = v / 10 ** e
    return f"$10^{{{e}}}$" if abs(m - 1) < 1e-9 else f"${m:g}\\times10^{{{e}}}$"


def _log_ticks(ax, axis) -> None:
    """B2: tick labels of a log axis that never collide. Spanning two decades or more, the
    decades are labelled and the minor ticks are not; spanning less, a sparse set of 1, 2, 5
    (then 3, 4, 6, ...) times a power of ten, each at least 18% of the axis from the others."""
    lo, hi = sorted(axis.get_view_interval())
    if not (lo > 0 and hi > lo):
        return
    axis.set_minor_formatter(NullFormatter())
    decades = math.floor(math.log10(hi) + 1e-12) - math.ceil(math.log10(lo) - 1e-12) + 1
    if decades >= 2:
        return
    span = math.log10(hi / lo)
    decades = range(math.floor(math.log10(lo)) - 1, math.ceil(math.log10(hi)) + 1)
    candidates = [m * 10.0 ** e for m in (1, 5, 2, 3, 4, 6, 7, 8, 9) for e in decades]
    # a span below a factor of ~3 may hold a single such value: then round linear steps too
    candidates += list(MaxNLocator(nbins=4, steps=[1, 2, 2.5, 5, 10]).tick_values(lo, hi))
    chosen: list[float] = []
    for v in candidates:
        if v > 0 and lo * (1 - 1e-9) <= v <= hi * (1 + 1e-9) and all(
                abs(math.log10(v / c)) >= 0.18 * span for c in chosen):
            chosen.append(v)
    axis.set_major_locator(FixedLocator(sorted(chosen)))
    axis.set_major_formatter(FuncFormatter(_tick_label))


def _data_px(ax, reference_lines: bool = True) -> np.ndarray:
    """Display coordinates of what an axes shows as data: every line (densely sampled along
    its segments, so a line through a box is seen), every error bar and every marker; without
    the reference lines spanning the axes (axhline, axvline) when not `reference_lines`."""
    segs: list[np.ndarray] = []
    spanning = (ax.get_xaxis_transform(), ax.get_yaxis_transform())
    for line in ax.get_lines():
        if not line.get_visible() or (not reference_lines and line.get_transform() in spanning):
            continue
        xy = np.ma.filled(np.ma.asarray(line.get_xydata(), float), np.nan)
        segs.append(line.get_transform().transform(xy))
    for col in ax.collections:
        if not col.get_visible():
            continue
        if isinstance(col, LineCollection):
            segs += [col.get_transform().transform(np.asarray(sg, float))
                     for sg in col.get_segments()]
        elif isinstance(col, PathCollection):
            off = np.asarray(col.get_offsets(), float)
            if off.size:
                segs.append(col.get_offset_transform().transform(off))
    out = []
    for xy in segs:
        xy = xy[np.all(np.isfinite(xy), axis=1)] if xy.size else xy
        if len(xy) == 0:
            continue
        out.append(xy)
        for a, b in zip(xy[:-1], xy[1:]):
            n = int(min(400, np.hypot(*(b - a)) / 2.0))
            if n > 1:
                out.append(a + np.linspace(0, 1, n)[:, None] * (b - a))
    return np.vstack(out) if out else np.empty((0, 2))


# matplotlib's legend location codes, in the order they are tried after the given one
_LOCS = (1, 2, 3, 4, 9, 8, 7, 6, 10)
_BORDERAXESPAD = 0.5        # matplotlib's default legend.borderaxespad (font-size units)


def _legend_box(code: int, w: float, h: float, box, pad: float) -> tuple[float, float]:
    """Lower-left corner of a w x h legend at location `code` inside `box` (display units)."""
    x = {2: box.x0 + pad, 3: box.x0 + pad, 6: box.x0 + pad, 1: box.x1 - pad - w,
         4: box.x1 - pad - w, 5: box.x1 - pad - w, 7: box.x1 - pad - w}.get(
        code, 0.5 * (box.x0 + box.x1 - w))
    y = {1: box.y1 - pad - h, 2: box.y1 - pad - h, 9: box.y1 - pad - h, 3: box.y0 + pad,
         4: box.y0 + pad, 8: box.y0 + pad}.get(code, 0.5 * (box.y0 + box.y1 - h))
    return x, y


def _free_spot(ax, leg, renderer, margin: float, reference_lines: bool = True):
    """Where the legend covers no data point (with `margin` pixels around it): ("loc", code)
    for the legend's own location or one of _LOCS, else ("anchor", (fx, fy)), the lower-left
    corner in axes fractions of the free spot nearest the axes' edges on a 16 x 16 scan;
    None when there is none."""
    box = ax.get_window_extent(renderer)
    ext = leg.get_window_extent(renderer)
    w, h = ext.width, ext.height
    pts = _data_px(ax, reference_lines)

    def free(x: float, y: float) -> bool:
        return not ((pts[:, 0] >= x - margin) & (pts[:, 0] <= x + w + margin)
                    & (pts[:, 1] >= y - margin) & (pts[:, 1] <= y + h + margin)).any()

    own = (leg._loc if isinstance(leg._loc, int) and leg._loc in _LOCS
           and not getattr(leg, "_odsp_anchored", False) else None)
    pad = _BORDERAXESPAD * renderer.points_to_pixels(leg._fontsize)
    if box.width - 2 * pad < w or box.height - 2 * pad < h:
        return None                          # it does not fit inside the axes at all
    for code in ([own] if own else []) + [c for c in _LOCS if c != own]:
        if free(*_legend_box(code, w, h, box, pad)):
            return "loc", code
    xs = np.linspace(box.x0 + pad, box.x1 - pad - w, 16)
    ys = np.linspace(box.y0 + pad, box.y1 - pad - h, 16)
    spots = sorted(((x, y) for x in xs for y in ys),
                   key=lambda q: (min(q[0] - xs[0], xs[-1] - q[0]) / box.width
                                  + min(q[1] - ys[0], ys[-1] - q[1]) / box.height))
    for x, y in spots:
        if free(x, y):
            return "anchor", ((x - box.x0) / box.width, (y - box.y0) / box.height)
    return None


def _headroom(ax, leg, renderer, margin: float) -> bool:
    """Raise the top of the y axis so that the data end below a strip as tall as the legend
    (with its pad and margin); False when the legend is too tall for that (over 45% of the
    axes) or the axis cannot be raised."""
    box = ax.get_window_extent(renderer)
    ext = leg.get_window_extent(renderer)
    pad = _BORDERAXESPAD * renderer.points_to_pixels(leg._fontsize)
    strip = (ext.height + pad + 2 * margin) / box.height
    if strip > 0.45:
        return False
    pts = _data_px(ax)
    inside = (pts[:, 0] >= box.x0) & (pts[:, 0] <= box.x1)
    if not inside.any():
        return False
    top = (np.max(pts[inside, 1]) - box.y0) / box.height        # data top, axes fraction
    target = 1.0 - strip
    if top <= target:
        return False
    scale = ax.yaxis.get_transform()
    lo, hi = scale.transform(np.array([[v] for v in ax.get_ylim()])).ravel()
    new_hi = lo + (lo + top * (hi - lo) - lo) / (0.98 * target)
    ax._odsp_ylim = ax.get_ylim()
    ax.set_ylim(ax.get_ylim()[0], float(scale.inverted().transform([[new_hi]])[0, 0]))
    return True


def _relegend(ax, leg, ncols: int):
    """The axes' legend drawn again with `ncols` columns: the same entries (the original
    artists, so error bars keep their look), font size and title, at its first location."""
    handles, labels = ax.get_legend_handles_labels()
    by_label = dict(zip(labels, handles))
    keys = [getattr(t, "_odsp_label", t.get_text()) for t in leg.texts]
    texts = [t.get_text() for t in leg.texts]
    title = leg.get_title().get_text()
    new = ax.legend([by_label[k] for k in keys], texts, ncols=ncols, fontsize=leg._fontsize,
                    title=title or None, loc=getattr(leg, "_odsp_first_loc", leg._loc),
                    columnspacing=1.0)
    new._odsp_first_loc = getattr(leg, "_odsp_first_loc", leg._loc)
    new._odsp_wrapped = getattr(leg, "_odsp_wrapped", False)
    for t, k in zip(new.texts, keys):
        t._odsp_label = k
    return new


def _wrap_wide_legend(ax, leg, renderer) -> bool:
    """A legend too wide to fit inside its axes (a long label, or tick labels that narrowed the
    axes) has its labels wrapped at word boundaries until it fits, once; True if it changed.
    Each wrapped text keeps its original label (_odsp_label) for _relegend."""
    leg._odsp_wrapped = True
    box, ext = ax.get_window_extent(renderer), leg.get_window_extent(renderer)
    pad = _BORDERAXESPAD * renderer.points_to_pixels(leg._fontsize)
    room = box.width - 2 * pad - renderer.points_to_pixels(6.0)
    if ext.width <= room or not leg.texts:
        return False
    widest = max(t.get_window_extent(renderer).width for t in leg.texts)
    target = widest - (ext.width - room)          # the frame and handles keep their width
    if target <= 0:
        return False
    for t in leg.texts:
        t._odsp_label = getattr(t, "_odsp_label", t.get_text())
        _fit_text(t, renderer, target)
    return True


def _place_legends(fig: Figure) -> None:
    """B3: no legend covers data. Each axes legend goes, in this order of preference: to its
    own location or another standard one where no data point, error bar or line lies under
    it; to any such free spot of the axes; above the data, the top of the y axis raised once
    to make room; the same in two columns when it has four entries or more; over a reference
    line (axhline, axvline) but no data; and, failing all that, outside the axes on the right
    (one column, the y axis as it was)."""
    for _ in range(8):        # a move changes the layout: check the others again
        renderer = _renderer(fig)
        margin = renderer.points_to_pixels(3.0)
        changed = False
        for ax in fig.axes:
            leg = ax.get_legend()
            if leg is None or getattr(leg, "_odsp_outside", False):
                continue
            if not getattr(leg, "_odsp_wrapped", False) and _wrap_wide_legend(ax, leg, renderer):
                changed = True              # narrower now: place it from scratch
                continue
            spot = _free_spot(ax, leg, renderer, margin)
            if spot is None and getattr(leg, "_odsp_relaxed", False):
                spot = _free_spot(ax, leg, renderer, margin, reference_lines=False)
            if spot is not None and spot[0] == "loc":
                if spot[1] != leg._loc or getattr(leg, "_odsp_anchored", False):
                    leg.set_bbox_to_anchor(None)
                    leg.borderaxespad = _BORDERAXESPAD
                    leg._odsp_anchored = False
                    leg.set_loc(spot[1])
            elif spot is not None:
                leg.set_loc("lower left")
                leg.set_bbox_to_anchor((*spot[1], 0.0, 0.0), transform=ax.transAxes)
                leg.borderaxespad = 0.0
                leg._odsp_anchored = True
            elif not getattr(ax, "_odsp_headroom", False) and _headroom(ax, leg, renderer, margin):
                ax._odsp_headroom = True
                changed = True
            elif len(leg.texts) >= 4 and leg._ncols == 1:
                # a tall legend in two columns is half as tall: try everything again with it
                _relegend(ax, leg, ncols=2)
                changed = True
            elif not getattr(leg, "_odsp_relaxed", False):
                # last resort inside: over a reference line (axhline, axvline), not over data
                leg._odsp_relaxed = True
                changed = True
            else:
                if leg._ncols > 1:      # outside, one column is narrower
                    leg = _relegend(ax, leg, ncols=1)
                if hasattr(ax, "_odsp_ylim"):     # the room made above the data is not needed
                    ax.set_ylim(*ax._odsp_ylim)
                leg.set_loc("upper left")
                leg.set_bbox_to_anchor((1.02, 1.0), transform=ax.transAxes)
                leg._odsp_outside = True
                changed = True
        if not changed:
            return


def polish(fig: Figure) -> Figure:
    """The paper-level finish of a campaign figure (save_figure applies it): no offset
    notation on linear axes (B4), titles wrapped to the figure (B1), legends where they cover
    no data (B3), and log-axis tick labels that do not collide (B2)."""
    _no_offsets(fig)
    _wrap_titles(fig)
    _place_legends(fig)
    for ax in fig.axes:
        for axis in (ax.xaxis, ax.yaxis):
            if axis.get_scale() == "log":
                _log_ticks(ax, axis)
    _inside(fig)
    return fig


_MIN_RECT = 0.5    # _inside never narrows the layout to less than half the figure


def _inside(fig: Figure) -> None:
    """Keep every axes' decorations (labels, tick labels, an outside legend) inside the
    figure: constrained layout can leave a y label a few pixels past the edge after the
    limits of a neighbouring panel changed (seen with matplotlib 3.11), so the layout's
    rectangle is narrowed by the overflow, measured after each draw."""
    engine = fig.get_layout_engine()
    if engine is None or not hasattr(engine, "get") or "rect" not in engine.get():
        return
    for _ in range(4):
        renderer = _renderer(fig)
        W, H = fig.bbox.width, fig.bbox.height
        boxes = [ax.get_tightbbox(renderer) for ax in fig.axes if ax.get_visible()]
        boxes = [b for b in boxes if b is not None]
        if not boxes:
            return
        over = (max(0.0, -min(b.x0 for b in boxes)), max(0.0, max(b.x1 for b in boxes) - W),
                max(0.0, -min(b.y0 for b in boxes)), max(0.0, max(b.y1 for b in boxes) - H))
        if max(over) < 0.5:
            return
        x0, y0, w, h = engine.get()["rect"]
        left, right = (over[0] + 2) / W if over[0] else 0.0, (over[1] + 2) / W if over[1] else 0.0
        bottom, top = (over[2] + 2) / H if over[2] else 0.0, (over[3] + 2) / H if over[3] else 0.0
        if w - left - right < _MIN_RECT or h - bottom - top < _MIN_RECT:
            return              # an overflow this large is not a few pixels: never collapse
        engine.set(rect=(x0 + left, y0 + bottom, w - left - right, h - bottom - top))


def save_figure(fig: Figure, figures: Path, name: str) -> str:
    """Finish `fig` (polish), save it as figures/<name>.pdf and .png (odspy's save) and
    return `name`, the Check.figure value. polish uses matplotlib internals: if it fails
    (e.g. another matplotlib version), the figure is saved unpolished with a RuntimeWarning
    rather than aborting the model's analysis."""
    try:
        polish(fig)
    except Exception as e:                      # cosmetic step: never lose the analysis
        warnings.warn(f"{name}: figure polish failed ({e!r}); saved unpolished",
                      RuntimeWarning, stacklevel=2)
        engine = fig.get_layout_engine()        # polish may have left the layout broken
        if engine is not None and hasattr(engine, "get") and "rect" in engine.get():
            engine.set(rect=(0.0, 0.0, 1.0, 1.0))
    save(fig, figures, name)
    return name


def plot_ratio(x, ratio: Ratio, xlabel: str, title: str | None = None,
               prov: Provenance | None = None, absolute=None, logx: bool = True,
               groups: Sequence[str] | None = None) -> Figure:
    """sim/theory at each x with its error bar, the line 1 (theory) and the weighted mean's band.
    `absolute` = (sim, sim_err, theory_x, theory_y, ylabel) adds a left panel with the data
    against the theory curve (log axes when `logx`). `groups`: a label per point (e.g.
    "N = 100"); each group gets its own colour and marker and a legend entry in both panels."""
    x = np.asarray(x, float)
    labels = [None] * x.size if groups is None else list(groups)
    if len(labels) != x.size:
        raise ValueError("plot_ratio: one group label per point")
    names = list(dict.fromkeys(labels))
    sets = [(np.array([g == n for g in labels]), n, k) for k, n in enumerate(names)]
    fig, axes = new_fig(1, 2 if absolute is not None else 1)
    ax = axes[0, -1]
    if absolute is not None:
        sim, sim_err, tx, ty, ylabel = absolute
        sim, sim_err = np.asarray(sim, float), np.asarray(sim_err, float)
        a0 = axes[0, 0]
        for sel, n, k in sets:
            a0.errorbar(x[sel], sim[sel], yerr=sim_err[sel], fmt="osD^v"[k % 5], ms=4,
                        color=color(0 if n is None else 2 + k), capsize=0,
                        label="simulation" if n is None else n)
        a0.plot(tx, ty, "-", color=color(1), lw=1, label="theory")
        scale = "log" if logx else "linear"
        a0.set(xscale=scale, yscale=scale, xlabel=xlabel, ylabel=ylabel)
        a0.legend(fontsize=6.5 if groups is not None else None)
    for sel, n, k in sets:
        ax.errorbar(x[sel], ratio.ratios[sel], yerr=ratio.errors[sel], fmt="osD^v"[k % 5], ms=4,
                    color=color(0 if n is None else 2 + k), capsize=0,
                    label="simulation / theory" if n is None else n)
    ax.axhline(1.0, color=color(1), lw=1, label="theory")
    lo, hi = ratio.value - ratio.error, ratio.value + ratio.error
    ax.axhspan(lo, hi, color=color(0), alpha=0.15, lw=0,
               label=f"weighted mean {ratio.value:.4f} ± {ratio.error:.2g}")
    ax.set(xscale="log" if logx else "linear", xlabel=xlabel, ylabel="simulation / theory")
    ax.legend(fontsize=6.5 if groups is not None else None)
    return finish(fig, prov, title)


def plot_exponent(r: FitResult, predicted: float, xlabel: str, ylabel: str,
                  title: str | None = None, prov: Provenance | None = None,
                  param: str = "b", theory=None, legend: str = "upper left") -> Figure:
    """The fitted points with error bars (unused ones faded), the fit, and the theory curve:
    `theory` = (x, y, label) when given, else the same model with the exponent fixed at
    `predicted` and the other parameters refitted by weighted least squares. Log-log axes for
    "power", linear for "power+c". `legend`: its preferred location (polish moves it off the
    data). Under it (B8), the residuals data / fit - 1 with their errors and the theory curve
    relative to the fit, so deviations of a per mille show over decades; fig.axes[0] is the
    main panel."""
    x, y = np.asarray(r.x, float), np.asarray(r.y, float)
    e = None if r.yerr is None else np.asarray(r.yerr, float)
    used = np.asarray(r.used, bool) & np.isfinite(x) & np.isfinite(y)
    fig, axes = new_fig(2, 1, size=(4.2, 2.3), sharex=True,
                        gridspec_kw={"height_ratios": (2.6, 1.0)})
    ax, res = axes[0, 0], axes[1, 0]
    fitted = r.predict(x)
    for sel, alpha, label in ((used, 1.0, "fitted"), (~used & np.isfinite(y), 0.35, "not fitted")):
        if sel.any():
            ax.errorbar(x[sel], y[sel], yerr=None if e is None else e[sel], fmt="o", ms=4,
                        color=color(0), alpha=alpha, capsize=0, label=label)
            res.errorbar(x[sel], y[sel] / fitted[sel] - 1.0,
                         yerr=None if e is None else e[sel] / np.abs(fitted[sel]), fmt="o", ms=3,
                         color=color(0), alpha=alpha, capsize=0)
    xs = np.geomspace(x[used].min(), x[used].max(), 200) if r.model == "power" else \
        np.linspace(x[used].min(), x[used].max(), 200)
    ax.plot(xs, r.predict(xs), "-", color=color(0), lw=1,
            label=f"fit: {param} = {r.params[param]:.3f} ± {unscaled_error(r, param):.2g}")
    res.axhline(0.0, color=color(0), lw=1)
    if theory is not None:
        tx, ty = np.asarray(theory[0], float), np.asarray(theory[1], float)
        ax.plot(tx, ty, "--", color=color(1), lw=1, label=theory[2])
    else:   # exponent fixed, amplitude (and constant) by weighted least squares
        w = np.ones(used.sum()) if e is None else 1.0 / e[used] ** 2
        xb = x[used] ** predicted
        if r.model == "power+c":
            X = np.column_stack([xb, np.ones_like(xb)])
            A, c = np.linalg.solve(X.T @ (w[:, None] * X), X.T @ (w * y[used]))
        else:
            A, c = np.sum(w * xb * y[used]) / np.sum(w * xb * xb), 0.0
        tx, ty = xs, A * xs ** predicted + c
        ax.plot(tx, ty, "--", color=color(1), lw=1, label=f"theory: {param} = {predicted:g}")
    rel = ty / r.predict(tx) - 1.0
    res.plot(tx, rel, "--", color=color(1), lw=1)
    # the residual axis spans the fitted points and the theory curve over them: an unfitted
    # point far off the fit (early times, small sizes) must not squash them
    inside = (tx >= x[used].min()) & (tx <= x[used].max()) & np.isfinite(rel)
    du = y[used] / fitted[used] - 1.0
    eu = np.zeros_like(du) if e is None else e[used] / np.abs(fitted[used])
    lo = min(np.min(du - eu), np.min(rel[inside], initial=0.0), 0.0)
    hi = max(np.max(du + eu), np.max(rel[inside], initial=0.0), 0.0)
    pad = 0.15 * (hi - lo) if hi > lo else 1e-3
    res.set_ylim(lo - pad, hi + pad)
    if r.model == "power":
        ax.set(xscale="log", yscale="log")
    ax.set(ylabel=ylabel)
    ax.tick_params(labelbottom=False)
    res.set(xlabel=xlabel, ylabel="data / fit − 1")
    ax.legend(loc=legend, fontsize=6.5)
    return finish(fig, prov, title)
