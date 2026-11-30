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
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure
from matplotlib.ticker import NullFormatter
from scipy import stats

from odspy import FitResult
from odspy.fits import WEIGHTED
from odspy.io import Provenance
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
    return [f"fit p = {c.fit_p:.2g}, {R16C_NOTE}"]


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
    if report_consistency and stat:
        warns.append(f"consistency over {ratio.dof + 1} points: {stat}")
    if ratio.p_value is not None and ratio.p_value < P_THRESHOLD:
        warns.append(f"ratios inconsistent across points: {stat}")
    return Check(model=model, check=check, quantity=quantity, measured=ratio.value,
                 error=ratio.error, predicted=1.0, predicted_error=0.0, source=source,
                 sizes=sizes, statistics=statistics, warnings=warns, figure=figure, dof=dof)


def fit_quality(r: FitResult, one_sided: bool = False) -> list[str]:
    """What a FitResult says about itself, as warning texts: its own warnings, chi2/dof and p
    (Hotelling's T^2 for a bootstrap time-series fit), poor fit, scaled errors. For an
    ordinary chi2 fit of a two-sided row the scaling is not applied by the campaign (ruling
    R16b: the row takes the unscaled error and tests the misfit with fit_p); a one-sided row
    (`one_sided`) keeps the scaled error with dof min(points' dof, nu) (ruling R16c). The text
    says which."""
    out = list(r.warnings)
    if r.chi2 is not None:
        stat = "T^2/dof (Hotelling)" if r.chi2_expected is not None else "chi2/dof"
        out.append(f"fit: {stat} = {r.chi2:.3g}/{r.dof}, p = {r.p_value:.2g}")
        if r.poor:
            out.append(f"poor fit: p = {r.p_value:.2g} < {r.p_threshold:g}")
        if r.scaled and is_chi2_fit(r) and one_sided:
            out.append(f"errors scaled by {math.sqrt(r.chi2 / r.dof):.3g} (misfit), kept for "
                       "this one-sided row as the stricter error, with dof min(points' dof, "
                       f"nu = {r.dof}) (ruling R16c)")
        elif r.scaled and is_chi2_fit(r):
            out.append(f"odspy's misfit scaling of the errors by {math.sqrt(r.chi2 / r.dof):.3g} "
                       "not applied: the row's error is the unscaled fit error and the misfit "
                       "is tested by fit p (ruling R16b)")
        elif r.scaled:
            ref = r.chi2_expected if r.chi2_expected is not None else r.dof
            out.append(f"errors scaled by {math.sqrt(r.chi2 / ref):.3g} (misfit)")
    elif r.scaled:
        out.append("errors scaled for misfit")
    return out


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
                 warnings=list(warnings) + fit_quality(r), figure=figure, dof=dof,
                 fit_p=fit_p(r, dof))


def save_figure(fig: Figure, figures: Path, name: str) -> str:
    """Save `fig` as figures/<name>.pdf and .png (odspy's save) and return `name`, the
    Check.figure value."""
    save(fig, figures, name)
    return name


def plot_ratio(x, ratio: Ratio, xlabel: str, title: str | None = None,
               prov: Provenance | None = None, absolute=None, logx: bool = True) -> Figure:
    """sim/theory at each x with its error bar, the line 1 (theory) and the weighted mean's band.
    `absolute` = (sim, sim_err, theory_x, theory_y, ylabel) adds a left panel with the data
    against the theory curve (log axes when `logx`)."""
    x = np.asarray(x, float)
    fig, axes = new_fig(1, 2 if absolute is not None else 1)
    ax = axes[0, -1]
    if absolute is not None:
        sim, sim_err, tx, ty, ylabel = absolute
        a0 = axes[0, 0]
        a0.errorbar(x, sim, yerr=sim_err, fmt="o", ms=4, color=color(0), capsize=0, label="simulation")
        a0.plot(tx, ty, "-", color=color(1), lw=1, label="theory")
        scale = "log" if logx else "linear"
        a0.set(xscale=scale, yscale=scale, xlabel=xlabel, ylabel=ylabel)
        a0.legend()
    ax.errorbar(x, ratio.ratios, yerr=ratio.errors, fmt="o", ms=4, color=color(0), capsize=0,
                label="simulation / theory")
    ax.axhline(1.0, color=color(1), lw=1, label="theory")
    lo, hi = ratio.value - ratio.error, ratio.value + ratio.error
    ax.axhspan(lo, hi, color=color(0), alpha=0.15, lw=0,
               label=f"weighted mean {ratio.value:.4f} ± {ratio.error:.2g}")
    ax.set(xscale="log" if logx else "linear", xlabel=xlabel, ylabel="simulation / theory")
    ax.legend()
    return finish(fig, prov, title)


def plot_exponent(r: FitResult, predicted: float, xlabel: str, ylabel: str,
                  title: str | None = None, prov: Provenance | None = None,
                  param: str = "b", theory=None, legend: str = "upper left") -> Figure:
    """The fitted points with error bars (unused ones faded), the fit, and the theory curve:
    `theory` = (x, y, label) when given, else the same model with the exponent fixed at
    `predicted` and the other parameters refitted by weighted least squares. Log-log axes for
    "power", linear for "power+c". `legend`: its location (the default suits rising curves)."""
    x, y = np.asarray(r.x, float), np.asarray(r.y, float)
    e = None if r.yerr is None else np.asarray(r.yerr, float)
    used = np.asarray(r.used, bool) & np.isfinite(x) & np.isfinite(y)
    fig, axes = new_fig()
    ax = axes[0, 0]
    for sel, alpha, label in ((used, 1.0, "fitted"), (~used & np.isfinite(y), 0.35, "not fitted")):
        if sel.any():
            ax.errorbar(x[sel], y[sel], yerr=None if e is None else e[sel], fmt="o", ms=4,
                        color=color(0), alpha=alpha, capsize=0, label=label)
    xs = np.geomspace(x[used].min(), x[used].max(), 200) if r.model == "power" else \
        np.linspace(x[used].min(), x[used].max(), 200)
    ax.plot(xs, r.predict(xs), "-", color=color(0), lw=1,
            label=f"fit: {param} = {r.params[param]:.3f} ± {unscaled_error(r, param):.2g}")
    if theory is not None:
        ax.plot(theory[0], theory[1], "--", color=color(1), lw=1, label=theory[2])
    else:   # exponent fixed, amplitude (and constant) by weighted least squares
        w = np.ones(used.sum()) if e is None else 1.0 / e[used] ** 2
        xb = x[used] ** predicted
        if r.model == "power+c":
            X = np.column_stack([xb, np.ones_like(xb)])
            A, c = np.linalg.solve(X.T @ (w[:, None] * X), X.T @ (w * y[used]))
        else:
            A, c = np.sum(w * xb * y[used]) / np.sum(w * xb * xb), 0.0
        ax.plot(xs, A * xs ** predicted + c, "--", color=color(1), lw=1,
                label=f"theory: {param} = {predicted:g}")
    if r.model == "power":
        ax.set(xscale="log", yscale="log")
        ax.xaxis.set_minor_formatter(NullFormatter())    # minor labels collide within a decade
    ax.set(xlabel=xlabel, ylabel=ylabel)
    ax.legend(loc=legend)
    return finish(fig, prov, title)
