"""Fits to ensemble time series, whose points are correlated in time.

Every time point of an ensemble time series comes from the same replicas, so a
chi2 treating the points as independent means nothing. With the per-replica
file (`_trajectories.csv`, from --save-trajectories true) the parameter errors
come from a bootstrap over whole replicas, and a correlated chi2 is reported
when there are enough replicas. Without it the fit is made, no goodness of fit
is reported, and the result is labelled as untrustworthy.

The ensemble-centred `length` is not the mean of the replicas' own lengths (the
trajectories file holds those), so it is not bootstrapped from them: its points are
`length_mean` and the errors come from a delete-a-group jackknife over the replica groups
of the pair sums (`_pairs.csv`, odspy.pairs).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy import stats

from .errors import InputError, check_threshold, rng_from
from .fits import (_MODELS, ERRORS_UNKNOWN, NOT_POSITIVE, WEIGHTED, FitResult, _check_model, _core,
                   _fit, _FitFailed)
from .io import Table
from .pairs import ENSEMBLE_CENTRED, PairSums, group_estimate, pairs_path, read_pairs

UNTRUSTWORTHY = "errors not trustworthy: correlated points (rerun with --save-trajectories true)"
UNTRUSTWORTHY_G = ("errors not trustworthy: correlated points (G(r) at different r share the "
                   "same configurations)")
UNTRUSTWORTHY_RUN = "errors not trustworthy: one autocorrelated trajectory"
UNTRUSTWORTHY_PREFIX = "errors not trustworthy"
BOOTSTRAP = "bootstrap over replicas"
JACKKNIFE = "delete-a-group jackknife over replica groups"
PER_CONFIGURATION = ("length_mean: the per-configuration estimator (no <prefix>_pairs.csv: an "
                     "output of an older driver, whose length_mean averages the replicas' own "
                     "lengths, each from a G(r) centred on its configuration's own shares, "
                     "biased low once domains are a sizable fraction of the system)")
NO_PAIRS = ("length_mean: no <prefix>_pairs.csv and no trajectories next to the time series, "
            "so odspy cannot tell which estimator it holds: an output of an older driver holds "
            "the per-configuration estimator (the mean of the replicas' own lengths, each from a "
            "G(r) centred on its configuration's own shares, biased low once domains are a "
            "sizable fraction of the system); a current output whose pairs file was removed "
            "holds the ensemble-centred one (keep the pairs file for the jackknife fit)")
SINGULAR = ("goodness of fit not assessed: covariance of the replica values at the fitted times "
            "is singular")
CORRELATED = "weighted, correlated points"
_SPREAD = "{points} with zero or missing error excluded (all replicas equal, or one replica)"
_SPREAD_JK = ("{points} with zero or missing error excluded (every leave-one-group-out value "
              "equal)")


def _apply(transform, m: np.ndarray) -> np.ndarray:
    if transform is None:
        return m
    with np.errstate(all="ignore"):
        y = np.asarray(transform(m), dtype=float)
    if y.shape != m.shape:
        raise InputError(f"transform must act elementwise: got shape {y.shape} for {m.shape}")
    return y


def _slope(transform, m: np.ndarray) -> np.ndarray:
    """d transform / dm at m (central difference); 1 without a transform."""
    if transform is None:
        return np.ones_like(m)
    h = 1e-6 * np.maximum(np.abs(m), 1e-12)
    return (_apply(transform, m + h) - _apply(transform, m - h)) / (2 * h)


def _replica_matrix(traj: Table, observable: str) -> tuple[np.ndarray, np.ndarray]:
    """(values[R, T], times[T]) from a trajectories table."""
    cols = [traj[name] for name in (observable, "replica", "time")]
    try:
        vals, rep, tim = (np.asarray(c, dtype=float) for c in cols)
    except (TypeError, ValueError):
        raise InputError(f"{traj.path}: non-numeric values in the replica, time or "
                         f"'{observable}' column") from None
    if vals.size == 0:
        raise InputError(f"{traj.path}: no rows")
    # Group by replica, keeping each replica's rows in file order (the driver writes
    # times in recording order; a NaN time must stay in place to be counted later).
    order = np.argsort(rep, kind="stable")
    reps = np.unique(rep)
    R = reps.size
    if vals.size % R:
        raise InputError(f"{traj.path}: replicas have different recording times")
    T = vals.size // R
    times = tim[order].reshape(R, T)
    if not np.all(rep[order].reshape(R, T) == reps[:, None]) or \
            not np.all((times == times[0]) | (np.isnan(times) & np.isnan(times[0]))):
        raise InputError(f"{traj.path}: replicas have different recording times")
    return vals[order].reshape(R, T), times[0]


def _without_trajectories(ts, observable, model, xrange, transform, p_threshold) -> FitResult:
    t = ts["time"]
    m, e = ts[f"{observable}_mean"], ts[f"{observable}_err"]
    y = _apply(transform, m)
    with np.errstate(all="ignore"):
        ey = np.abs(_slope(transform, m)) * e
        spread = np.isfinite(y) & ~(np.isfinite(ey) & (ey > 0))
    r = _fit(t, y, ey, model, xrange, False, p_threshold, exclude=[(spread, _SPREAD)])
    return mark_untrustworthy(r, UNTRUSTWORTHY)


def mark_untrustworthy(r: FitResult, label: str) -> FitResult:
    """A fit to correlated points, made as if they were independent: no chi2 or p-value
    (they would mean nothing), never flagged poor, `label` (an "errors not trustworthy: …"
    text) added to the warnings; a weighted fit's method becomes CORRELATED."""
    if r.scaled and r.chi2 is not None:
        r.notes.append(f"errors scaled by sqrt(chi2/dof) = {np.sqrt(r.chi2 / r.dof):.3g} of "
                       "the independent-point fit (not a goodness of fit: points correlated)")
    r.chi2 = r.p_value = None
    r.poor = False
    if r.method == WEIGHTED:
        r.method = CORRELATED
    if label not in r.warnings:
        r.warnings.append(label)
    return r


def _correlated_chi2(model, xu, yu, C, p0, n: int, sample: str, need: str, spread: str,
                     errors: np.ndarray, warnings: list[str], notes: list[str],
                     covariance: str = "replica covariance", caveat: str = ""):
    """Goodness of fit of a time-series fit whose errors come from `n` independent samples
    (replicas, or replica groups) with C the estimated covariance of the fitted points (or
    None when n < 2K): (chi2, p, E[T^2], scaled, errors), warnings and notes appended.
    `covariance` names C in the notes; `caveat` is appended to the note on p."""
    K, P = len(xu), len(p0)
    dof = K - P
    chi2 = p = expected = None
    scaled = False
    if C is None:
        warnings.append(f"goodness of fit not assessed: {sample} for K = {K} correlated points "
                        f"(need {need})")
    else:
        try:
            pg, _, _ = _core(model, xu, yu, C, p0)
            L = np.linalg.cholesky(C)
            with np.errstate(all="ignore"):
                z = np.linalg.solve(L, yu - _MODELS[model][2](xu, *pg))
            chi2 = float(z @ z)
            if not np.isfinite(chi2):
                raise _FitFailed("non-finite chi2")
        except np.linalg.LinAlgError:
            chi2 = None
            warnings.append(SINGULAR)
        except _FitFailed as e:
            chi2 = None
            warnings.append(SINGULAR if NOT_POSITIVE in str(e) else
                            f"goodness of fit not assessed: the fit with the {covariance} "
                            f"did not converge ({e})")
        if chi2 is not None:
            p = float(stats.f.sf(chi2 * (n - dof) / ((n - 1) * dof), dof, n - dof))
            notes.append(f"chi2 correlated: minimised over the parameters with the "
                         f"{covariance} at the K = {K} fitted times; p from Hotelling's T^2 "
                         f"({sample}){caveat}")
            # E[T^2] for a correct model: T^2 ~ (n-1)q/(n-q) F(q, n-q), q = K - P
            expected = (n - 1) * dof / (n - dof - 2) if n - dof - 2 > 0 else None
            if expected is not None and chi2 > expected:
                # the resampling spread sees only the replica noise, not the misfit
                errors = errors * np.sqrt(chi2 / expected)
                scaled = True
    if chi2 is None:
        notes.append(f"errors: {spread} spread only; they do not include any misfit of the "
                     "model (goodness of fit not assessed)")
    return chi2, p, expected, scaled, errors


def _jackknife_sd(X: np.ndarray) -> np.ndarray:
    """Delete-a-group jackknife standard deviation over axis 0 (the leave-one-out values):
    sqrt((g-1)/g sum_j (x_-j - mean)^2)."""
    g = X.shape[0]
    with np.errstate(invalid="ignore"):
        return np.sqrt((g - 1) / g * np.sum((X - X.mean(axis=0)) ** 2, axis=0))


def _jackknife_cov(Y: np.ndarray, used: np.ndarray):
    """(C, n): the delete-a-group jackknife covariance of the fitted points, (n-1)/n D^T D over
    the n leave-one-group-out rows of Y [group, time] that are finite at every fitted time
    (`used`), and n; C is None when n < 2K (K = fitted times: too few for Hotelling)."""
    Yu = Y[:, used]
    Yu = Yu[np.all(np.isfinite(Yu), axis=1)]
    n, K = Yu.shape
    if n < 2 * K:
        return None, n
    D = Yu - Yu.mean(axis=0)
    return (n - 1) / n * (D.T @ D), n


def _find_pairs(ts: Table) -> Path | None:
    """The pairs file next to the time series `ts`, if there is one."""
    try:
        p = pairs_path(ts.path)
    except InputError:
        return None
    return p if p.is_file() else None


def _fit_ensemble_centred(ts: Table, observable: str, model, xrange, transform, p_threshold,
                          pairs: PairSums, path: Path) -> FitResult:
    """Fit `<observable>_mean` (computed by the driver from the pair sums) with the errors of a
    delete-a-group jackknife over the replica groups: each leave-one-group-out curve is rebuilt
    from the pair sums (odspy.pairs.group_estimate, as the driver does for length_err) and
    refitted; errors = sqrt((g-1)/g sum_j (p_-j - mean)^2)."""
    names = _check_model(model)[0]
    t = np.asarray(ts["time"], float)
    m = np.asarray(ts[f"{observable}_mean"], float)
    times = list(pairs)
    if len(times) != t.size or not np.array_equal(np.asarray(times, float), t):
        raise InputError(f"{path} and {ts.path}: recording times differ (not from the same run?)")
    groups = sorted(g for g, (a, _) in pairs[times[0]].items() if a.count > 0)
    est = []
    for tt in times:
        here = {g: a for g, (a, _) in pairs[tt].items() if a.count > 0}
        if sorted(here) != groups:
            raise InputError(f"{path}: the replica groups differ between recording times")
        est.append(group_estimate(here))
    g = len(groups)
    if g < 2:
        raise InputError(f"{path}: need at least 2 replica groups for a jackknife, have {g}")
    full = np.array([e.length for e in est])
    if not np.allclose(full, m, rtol=1e-9, atol=1e-12, equal_nan=True):
        raise InputError(f"{path} does not reproduce {observable}_mean of {ts.path} (not from "
                         "the same run?)")
    y = _apply(transform, m)
    Y = _apply(transform, np.array([e.length_out for e in est]).T)     # [group, time]
    yerr = _jackknife_sd(Y)
    with np.errstate(invalid="ignore"):
        spread = np.isfinite(y) & ~(np.isfinite(yerr) & (yerr > 0))
    base = _fit(t, y, None, model, xrange, True, p_threshold, exclude=[(spread, _SPREAD_JK)])
    used = base.used
    xu = t[used]
    p0 = [base.params[k] for k in names]
    outs, nonfinite, failed = [], 0, 0
    for yj in Y:
        if not np.all(np.isfinite(yj[used])):
            nonfinite += 1
            continue
        try:
            params, _, _ = _core(model, xu, yj[used], None, p0)
        except _FitFailed:
            failed += 1
            continue
        if np.all(np.isfinite(params)):
            outs.append(params)
        else:
            failed += 1
    warnings = [w for w in base.warnings if not w.startswith(ERRORS_UNKNOWN)]
    if len(outs) < 2:
        raise InputError(f"fit_timeseries: only {len(outs)} of {g} leave-one-group-out curves "
                         "could be fitted")
    if nonfinite:
        warnings.append(f"{nonfinite} of {g} leave-one-group-out curves left out of the "
                        "jackknife (non-finite values at fitted times)")
    if failed:
        warnings.append(f"{failed} of {g} leave-one-group-out curves left out of the "
                        "jackknife (fit did not converge)")
    errors = _jackknife_sd(np.array(outs))
    notes = [f"points: the ensemble-centred {observable}_mean; errors: delete-a-group jackknife "
             f"over the g = {g} replica groups of {path.name} (each leave-one-group-out curve "
             "refitted)"]
    K = int(used.sum())
    C, n = _jackknife_cov(Y, used)
    sample = f"g = {n} replica groups" if n == g else \
        f"the g = {n} of {g} replica groups with finite values at the fitted times"
    chi2, p, expected, scaled, errors = _correlated_chi2(
        model, xu, y[used], C, p0, n, sample, "g >= 2K", "jackknife", errors, warnings, notes,
        covariance="jackknife covariance of the replica groups",
        caveat="; approximate: the jackknife covariance of a nonlinear estimator only "
               "approximates the Wishart form Hotelling assumes")
    return FitResult(
        model=model, params=base.params,
        errors={k: float(v) for k, v in zip(names, errors)},
        chi2=chi2, dof=K - len(names), p_value=p, scaled=scaled,
        poor=p is not None and p < p_threshold, method=JACKKNIFE,
        x=t, y=y, yerr=yerr, used=used, xrange=base.xrange,
        warnings=warnings, p_threshold=p_threshold, notes=notes,
        chi2_expected=expected if chi2 is not None else None,
    )


def fit_timeseries(ts: Table, observable: str, model="power", xrange=None,
                   trajectories: Table | None = None, transform=None,
                   n_boot=1000, seed=0, p_threshold=0.01,
                   pairs: str | Path | None = "auto") -> FitResult:
    """Fit `model` to `<observable>_mean` against `time` of an ensemble time series.

    `transform` (elementwise, e.g. ``lambda rho: 1 / rho``) is applied to the mean
    series before fitting.

    Without `trajectories`: weighted fit with `<observable>_err` (propagated through
    `transform` to first order); no chi2 or p-value, labelled UNTRUSTWORTHY.

    With `trajectories` (R replicas): `params` from an unweighted fit to the
    full-sample means; `errors` = standard deviation of the parameters over
    `n_boot` resamples of whole replicas (numpy Generator(seed)); `yerr` the
    bootstrap standard deviation of each (transformed) mean. Resamples that are
    non-finite at a fitted time (e.g. 1/rho with rho = 0) are discarded from both
    and counted in `warnings`. Goodness of fit, only
    when R >= 2K for K fitted times: chi2 = min over the parameters of r^T C^-1 r,
    C = covariance of the replica values at the fitted times / R (through
    `transform` to first order); because C is itself estimated from the R
    replicas, p comes from Hotelling's T^2 (F distribution with K - P and
    R - K + P degrees of freedom) rather than from chi2(K - P), which would flag
    most correct fits as poor. When T^2 exceeds its expectation for a correct model,
    E[T^2] = (R-1)q/(R-q-2) with q = K - P, the bootstrap errors (which see only the
    replica noise) are multiplied by sqrt(T^2/E[T^2]) and `scaled` is set; when T^2
    cannot be assessed, a note says the errors do not include any misfit.

    Points with zero spread over the replicas (all equal, e.g. after every
    replica stopped) are excluded and counted in `warnings`.

    The trajectories are used only if their means reproduce `<observable>_mean` (to
    rounding); otherwise the result is the fit without trajectories, with a warning.

    Ensemble-centred observables (odspy.pairs.ENSEMBLE_CENTRED: `length`): with the pairs
    file (`pairs`: "auto" finds <prefix>_pairs.csv next to the time series; or its path; None
    for none), the points are `<observable>_mean` (the driver's ensemble value) and the
    errors those of a delete-a-group jackknife over the replica groups (each
    leave-one-group-out curve rebuilt from the pair sums and refitted); `yerr` is the
    jackknife error of each point (the driver's `<observable>_err`); goodness of fit as above
    with the jackknife covariance and the g groups in place of R (g >= 2K). Without a pairs
    file the fit is made as for any observable; with trajectories whose means reproduce
    `<observable>_mean` (an older output) it is labelled PER_CONFIGURATION, without
    trajectories NO_PAIRS (an older output and a current one whose pairs file was removed
    cannot be told apart).
    """
    names = _check_model(model)[0]
    p_threshold = check_threshold(p_threshold)
    if not ts.has("time"):
        raise InputError(f"{ts.path}: no 'time' column: fit_timeseries needs an ensemble "
                         "time series (<prefix>_timeseries.csv from --task ensemble)")
    centred = observable in ENSEMBLE_CENTRED
    auto = isinstance(pairs, str) and pairs == "auto"
    if auto:
        pairs = _find_pairs(ts) if centred else None
    if pairs is not None and centred:
        path = Path(pairs)
        return _fit_ensemble_centred(ts, observable, model, xrange, transform, p_threshold,
                                     read_pairs(path), path)
    # no pairs file found next to the time series: an older output (pairs=None asks for the
    # plain treatment without saying anything about the file)
    labels = [PER_CONFIGURATION] if centred and auto else []
    if trajectories is None:
        r = _without_trajectories(ts, observable, model, xrange, transform, p_threshold)
        r.warnings[:0] = [NO_PAIRS] if labels else []
        return r

    try:
        n_boot = int(n_boot)
    except (TypeError, ValueError):
        raise InputError(f"n_boot must be an integer >= 2, got {n_boot!r}") from None
    if n_boot < 2:
        raise InputError(f"n_boot must be an integer >= 2, got {n_boot}")
    V, times = _replica_matrix(trajectories, observable)
    t = np.asarray(ts["time"], float)
    if t.shape != times.shape or not np.allclose(t, times, equal_nan=True):
        raise InputError(f"{trajectories.path} and {ts.path}: recording times differ "
                         "(not from the same run?)")
    R = V.shape[0]
    if R < 2:
        raise InputError(f"{trajectories.path}: need at least 2 replicas for a bootstrap, "
                         f"have {R}")
    m = V.mean(axis=0)
    written = np.asarray(ts[f"{observable}_mean"], float)
    if not np.allclose(m, written, rtol=1e-9, atol=1e-12, equal_nan=True):
        # the trajectories hold other values than those averaged into the time series (e.g.
        # the replicas' own lengths of an ensemble-centred length): a bootstrap of them would
        # fit and resample the wrong points
        r = _without_trajectories(ts, observable, model, xrange, transform, p_threshold)
        r.warnings.insert(0, f"the trajectories ({trajectories.path.name}) do not reproduce "
                             f"{observable}_mean of {ts.path.name} (their means differ): no "
                             "bootstrap from them; plain fit of the time series")
        return r
    y = _apply(transform, m)
    with np.errstate(invalid="ignore"):
        spread = np.isfinite(y) & ~(np.ptp(V, axis=0) > 0)
    base = _fit(t, y, None, model, xrange, True, p_threshold, exclude=[(spread, _SPREAD)])
    used = base.used
    xu = t[used]
    p0 = [base.params[k] for k in names]

    rng = rng_from(seed)
    boot_params, boot_y, nonfinite, failed = [], [], 0, 0
    for _ in range(n_boot):
        yb = _apply(transform, V[rng.integers(0, R, R)].mean(axis=0))
        if not np.all(np.isfinite(yb[used])):
            nonfinite += 1          # discarded entirely: neither errors nor yerr see it
            continue
        boot_y.append(yb)
        try:
            params, _, _ = _core(model, xu, yb[used], None, p0)
        except _FitFailed:
            failed += 1
            continue
        if np.all(np.isfinite(params)):
            boot_params.append(params)
        else:
            failed += 1
    # the bootstrap gives the errors: the plain fit's "could not be estimated" note does not apply
    warnings = [w for w in base.warnings if not w.startswith(ERRORS_UNKNOWN)]
    if len(boot_params) < 2:
        raise InputError(f"fit_timeseries: only {len(boot_params)} of {n_boot} bootstrap "
                         "resamples could be fitted")
    if nonfinite:
        warnings.append(f"{nonfinite} of {n_boot} bootstrap resamples discarded "
                        "(non-finite values at fitted times)")
    if failed:
        warnings.append(f"{failed} of {n_boot} bootstrap resamples discarded "
                        "(fit did not converge)")
    errors = np.std(np.array(boot_params), axis=0, ddof=1)
    with np.errstate(invalid="ignore"):
        yerr = np.std(np.array(boot_y), axis=0, ddof=1)
    yerr[~np.isfinite(yerr)] = np.nan   # unknown at unfitted points with non-finite resamples
    notes = [f"errors: standard deviation over {len(boot_params)} bootstrap resamples of "
             f"R = {R} replicas (seed {seed})"]

    K, P = int(used.sum()), len(names)
    dof = K - P
    C = None
    if R >= 2 * K:
        d = _slope(transform, m[used])
        C = np.cov(V[:, used], rowvar=False) / R * np.outer(d, d)
    chi2, p, expected, scaled, errors = _correlated_chi2(
        model, xu, y[used], C, p0, R, f"R = {R} replicas", "R >= 2K", "bootstrap", errors,
        warnings, notes)
    warnings[:0] = labels
    return FitResult(
        model=model, params=base.params,
        errors={k: float(v) for k, v in zip(names, errors)},
        chi2=chi2, dof=dof, p_value=p, scaled=scaled,
        poor=p is not None and p < p_threshold, method=BOOTSTRAP,
        x=t, y=y, yerr=yerr, used=used, xrange=base.xrange,
        warnings=warnings, p_threshold=p_threshold, notes=notes,
        chi2_expected=expected if chi2 is not None else None,
    )
