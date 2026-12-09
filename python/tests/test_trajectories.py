from pathlib import Path

import numpy as np
import pytest

from odspy.errors import InputError
from odspy.fits import fit
from odspy.io import Provenance, Table, find_outputs
from odspy.trajectories import fit_timeseries

LABEL = "errors not trustworthy: correlated points (rerun with --save-trajectories true)"
TIMES = np.logspace(0, 4, 12)


def tables(V, times=TIMES, name="y"):
    """Synthetic (timeseries_ensemble, trajectories) tables from a replicas x times matrix."""
    R, T = V.shape
    cols = {"time": times, f"{name}_mean": V.mean(0),
            f"{name}_err": V.std(0, ddof=1) / np.sqrt(R)}
    ts = Table(Path("syn_timeseries.csv"), "timeseries_ensemble", Provenance(), cols, list(cols))
    tcols = {"replica": np.repeat(np.arange(R, dtype=float), T),
             "time": np.tile(times, R), name: V.ravel()}
    tr = Table(Path("syn_trajectories.csv"), "trajectories", Provenance(), tcols, list(tcols))
    return ts, tr


def ensemble(rng, R, times=TIMES, scale=0.1, noise=0.01):
    """y_r(t) = t^0.5 + u_r + noise: a per-replica offset u_r, so the points are
    strongly correlated in time and the offset biases the fitted exponent."""
    u = rng.normal(0, scale, R)
    return times ** 0.5 + u[:, None] + noise * rng.normal(size=(R, times.size))


def test_timeseries_without_trajectories_labelled(outputs):
    # rho (`length` would be fitted with the jackknife over the replica groups of its pairs file)
    out = find_outputs(outputs["ens"])
    r = fit_timeseries(out.get("timeseries_ensemble"), "rho", trajectories=None)
    assert r.p_value is None and r.chi2 is None and r.poor is False
    assert LABEL in r.warnings
    assert r.method == "weighted, correlated points"
    assert LABEL in r.summary()


def test_timeseries_with_real_trajectories(outputs):
    # rho: its time-series mean is the mean of the replicas' values (bootstrap over replicas;
    # `length`, ensemble-centred, takes the jackknife over replica groups instead, below)
    out = find_outputs(outputs["ens"])
    r = fit_timeseries(out.get("timeseries_ensemble"), "rho", xrange=(1, 63),
                       trajectories=out.get("trajectories"), n_boot=200)
    assert r.method == "bootstrap over replicas"
    assert r.used.sum() == 10                       # times 1, 2, 3, 4, 6, 10, ..., 63
    assert np.isfinite(r.errors["b"]) and r.errors["b"] > 0
    assert isinstance(r.p_value, float)             # R = 24 >= 2K = 20
    assert LABEL not in r.warnings


def test_bootstrap_covers_truth():
    rng = np.random.default_rng(21)
    boot, naive = 0, 0
    n = 100
    for i in range(n):
        V = ensemble(rng, 40)
        ts, tr = tables(V)
        r = fit_timeseries(ts, "y", trajectories=tr, n_boot=300, seed=i)
        assert r.method == "bootstrap over replicas"
        boot += abs(r.params["b"] - 0.5) < r.errors["b"]
        nf = fit(ts["time"], ts["y_mean"], ts["y_err"])     # independent-point weighted fit
        naive += abs(nf.params["b"] - 0.5) < nf.errors["b"]
    print(f"bootstrap coverage {boot / n:.2f}, naive coverage {naive / n:.2f}")
    assert 0.55 <= boot / n <= 0.80
    assert naive / n < 0.40


def test_correlated_chi2_needs_enough_replicas():
    rng = np.random.default_rng(22)
    ts, tr = tables(ensemble(rng, 10))
    r = fit_timeseries(ts, "y", trajectories=tr, n_boot=50)
    assert r.p_value is None and r.chi2 is None
    assert ("goodness of fit not assessed: R = 10 replicas for K = 12 correlated points "
            "(need R >= 2K)") in r.warnings
    ts, tr = tables(ensemble(rng, 60))
    r = fit_timeseries(ts, "y", trajectories=tr, n_boot=50)
    assert isinstance(r.p_value, float) and isinstance(r.chi2, float)
    assert r.dof == 10
    assert not any(w.startswith("goodness of fit not assessed") for w in r.warnings)


def test_correlated_p_values_calibrated():
    # Correct model, correlated points: the p-values should be roughly uniform,
    # so a correct fit is rarely flagged.
    rng = np.random.default_rng(23)
    ps = []
    for i in range(100):
        ts, tr = tables(ensemble(rng, 40))
        ps.append(fit_timeseries(ts, "y", trajectories=tr, n_boot=20, seed=i).p_value)
    ps = np.array(ps)
    print(f"mean p {ps.mean():.3f}, fraction p < 0.01 {np.mean(ps < 0.01):.3f}")
    assert 0.3 < ps.mean() < 0.7
    assert np.mean(ps < 0.01) <= 0.05


def test_correlated_wrong_model_flagged():
    rng = np.random.default_rng(24)
    V = 3 + ensemble(rng, 60)                       # y = 3 + t^0.5: not a pure power law
    ts, tr = tables(V)
    r = fit_timeseries(ts, "y", trajectories=tr, n_boot=50)
    assert r.poor is True
    assert "poor fit" in r.summary()


def test_transform_and_zero_spread():
    rng = np.random.default_rng(25)
    V = ensemble(rng, 30)
    V[:, -1] = 100.0                                # all replicas equal at the last time
    ts, tr = tables(V)
    r = fit_timeseries(ts, "y", trajectories=tr, transform=lambda y: y ** 2, n_boot=50)
    assert r.params["b"] == pytest.approx(1.0, abs=0.1)
    assert not r.used[-1]
    assert "1 point with zero or missing error excluded (all replicas equal, or one replica)" \
        in r.warnings
    r = fit_timeseries(ts, "y", transform=lambda y: y ** 2)
    assert r.params["b"] == pytest.approx(1.0, abs=0.1)
    assert not r.used[-1]


def test_bad_trajectories():
    rng = np.random.default_rng(26)
    ts, tr = tables(ensemble(rng, 10))
    with pytest.raises(InputError, match="no column 'z'"):
        fit_timeseries(ts, "z", trajectories=tr)
    ts2, _ = tables(ensemble(rng, 10), times=TIMES * 2)
    with pytest.raises(InputError, match="times"):
        fit_timeseries(ts2, "y", trajectories=tr)
    ragged = Table(tr.path, tr.kind, tr.provenance,
                   {k: v[:-1] for k, v in tr.columns.items()}, tr.names)
    with pytest.raises(InputError, match="times"):
        fit_timeseries(ts, "y", trajectories=ragged)
    with pytest.raises(InputError, match="n_boot"):
        fit_timeseries(ts, "y", trajectories=tr, n_boot=1)


def test_bootstrap_yerr_finite_with_nonfinite_resamples():
    # 1/y is infinite in the resamples that miss replica 0 (mean 0 at the first time).
    rng = np.random.default_rng(27)
    V = ensemble(rng, 30)
    V[:, 0] = 0.0
    V[0, 0] = 1.0
    ts, tr = tables(V)
    r = fit_timeseries(ts, "y", trajectories=tr, transform=lambda y: 1 / y, n_boot=200,
                       model="line", xrange=(0, 10))
    assert np.all(np.isfinite(r.yerr[r.used]))
    assert any("bootstrap resamples discarded (non-finite" in w for w in r.warnings)


def test_bootstrap_yerr_finite_when_mean_crosses_zero():
    rng = np.random.default_rng(28)
    V = ensemble(rng, 30)
    V[:, 3] = rng.normal(0, 1, 30)
    V[:, 3] -= V[:, 3].mean() - 0.2                 # full-sample mean 0.2, resamples cross 0
    ts, tr = tables(V)
    r = fit_timeseries(ts, "y", trajectories=tr, transform=lambda y: np.sqrt(y), n_boot=200)
    assert r.used[3]
    assert np.all(np.isfinite(r.yerr[r.used]))
    w = [s for s in r.warnings if "bootstrap resamples discarded (non-finite" in s]
    assert len(w) == 1 and w[0].endswith("of 200 bootstrap resamples discarded "
                                         "(non-finite values at fitted times)")


def test_nan_time_counted_in_timeseries_fits():
    rng = np.random.default_rng(29)
    times = TIMES.copy()
    times[4] = np.nan
    ts, tr = tables(ensemble(rng, 30), times=times)
    for traj in (None, tr):
        r = fit_timeseries(ts, "y", trajectories=traj, xrange=(1, 1e4), n_boot=50)
        assert "1 point with NaN values excluded" in r.warnings
        assert not r.used[4] and r.x.size == 12


@pytest.mark.parametrize("with_traj", [False, True])
def test_refusal_names_the_zero_spread_exclusions(with_traj):
    V = np.ones((6, TIMES.size))                      # every replica identical: zero spread
    ts, tr = tables(V)
    with pytest.raises(InputError) as e:
        fit_timeseries(ts, "y", trajectories=tr if with_traj else None)
    msg = str(e.value)
    assert "have 0" in msg and "zero or missing error excluded" in msg and "12 points" in msg


def test_poor_bootstrap_fit_scales_its_errors(monkeypatch):
    rng = np.random.default_rng(24)
    ts, tr = tables(3 + ensemble(rng, 60))          # wrong model: T^2 far above E[T^2]
    unscaled = fit_timeseries(ts, "y", trajectories=tr, n_boot=50)
    R, K, P = 60, int(unscaled.used.sum()), 2
    q = K - P
    expected = (R - 1) * q / (R - q - 2)
    assert unscaled.chi2 > expected
    assert unscaled.scaled is True
    assert unscaled.chi2_expected == pytest.approx(expected)
    # the bootstrap sd times sqrt(T^2 / E[T^2]): the same bootstrap with T^2 unavailable
    def singular(*a, **k):
        raise np.linalg.LinAlgError("singular")
    with monkeypatch.context() as m:
        m.setattr(np.linalg, "cholesky", singular)
        raw = fit_timeseries(ts, "y", trajectories=tr, n_boot=50)
    assert raw.chi2 is None and raw.scaled is False
    factor = np.sqrt(unscaled.chi2 / expected)
    for k in ("A", "b"):
        assert unscaled.errors[k] == pytest.approx(raw.errors[k] * factor)
    s = unscaled.summary()
    assert "errors scaled by sqrt(T²/E[T²]) = " in s
    assert "T²/dof (Hotelling, not centred on dof)" in s and "E[T²] = " in s
    assert "chi2/dof" not in s


def test_good_bootstrap_fit_is_not_scaled():
    rng = np.random.default_rng(24)
    ts, tr = tables(ensemble(rng, 60))
    r = fit_timeseries(ts, "y", trajectories=tr, n_boot=50)
    assert r.chi2 <= r.chi2_expected                 # the fixture: T^2 below its expectation
    assert r.scaled is False and "errors scaled" not in r.summary()


def test_unassessed_bootstrap_fit_says_errors_exclude_misfit():
    rng = np.random.default_rng(22)
    ts, tr = tables(ensemble(rng, 10))                # R = 10 < 2K = 24
    r = fit_timeseries(ts, "y", trajectories=tr, n_boot=50)
    assert r.scaled is False
    assert any("do not include any misfit" in n for n in r.notes)


def test_correlated_fit_not_converging_is_not_called_singular(monkeypatch):
    import odspy.trajectories as T
    from odspy.fits import _FitFailed
    rng = np.random.default_rng(25)
    ts, tr = tables(ensemble(rng, 60))
    real = T._core

    def gls_fails(model, x, y, sigma=None, p0=None):
        if sigma is not None and np.ndim(sigma) == 2:
            raise _FitFailed("maxfev reached")
        return real(model, x, y, sigma, p0)
    monkeypatch.setattr(T, "_core", gls_fails)
    r = fit_timeseries(ts, "y", trajectories=tr, n_boot=30)
    assert r.chi2 is None
    assert any("did not converge (maxfev reached)" in w for w in r.warnings)
    assert not any("singular" in w for w in r.warnings)


def test_bootstrap_errors_drop_the_plain_fits_unknown_errors_note(monkeypatch):
    import odspy.fits as F
    rng = np.random.default_rng(26)
    ts, tr = tables(ensemble(rng, 60))
    real = F._core

    def no_errors(model, x, y, sigma=None, p0=None):
        params, cov, notes = real(model, x, y, sigma, p0)
        return params, np.full_like(cov, np.inf), notes + [f"{F.ERRORS_UNKNOWN} (singular covariance)"]
    monkeypatch.setattr(F, "_core", no_errors)       # the plain fit only: the bootstrap uses its own
    r = fit_timeseries(ts, "y", trajectories=tr, n_boot=30)
    assert all(np.isfinite(v) for v in r.errors.values())
    assert not any(F.ERRORS_UNKNOWN in w for w in r.warnings + r.notes)


# ------------------------------------------------------------------ ensemble-centred length

JACKKNIFE = "delete-a-group jackknife over replica groups"


def _copy_run(prefix, dest, drop_pairs=False, per_config=False, drop_traj=False):
    """A copy of the run's files in `dest`; drop_pairs removes its pairs file, drop_traj its
    trajectories; per_config
    rewrites length_mean as the mean of the replicas' own lengths (the trajectories), as the
    driver wrote it before the ensemble-centred estimator (an older output)."""
    import shutil
    src = Path(prefix)
    dest.mkdir()
    for f in src.parent.glob(src.name + "_*"):
        if not ((drop_pairs and f.name.endswith("_pairs.csv"))
                or (drop_traj and f.name.endswith("_trajectories.csv"))):
            shutil.copy(f, dest / f.name)
    new = dest / src.name
    if per_config:
        out = find_outputs(new)
        V = _matrix(out.get("trajectories"), "length")
        path = dest / (src.name + "_timeseries.csv")
        lines = path.read_text().splitlines()
        head = next(i for i, ln in enumerate(lines) if not ln.startswith("#"))
        col = lines[head].split(",").index("length_mean")
        for k, i in enumerate(range(head + 1, len(lines))):
            cells = lines[i].split(",")
            cells[col] = repr(float(V[:, k].mean()))
            lines[i] = ",".join(cells)
        path.write_text("\n".join(lines) + "\n")
    return str(new)


def _matrix(traj, name):
    rep, time = np.asarray(traj["replica"], float), np.asarray(traj["time"], float)
    order = np.lexsort((time, rep))
    R = np.unique(rep).size
    return np.asarray(traj[name], float)[order].reshape(R, -1)


def test_length_fit_takes_the_ensemble_length_and_group_jackknife(outputs):
    """`length` (ensemble-centred): the fitted points are length_mean, not the mean of the
    replicas' own lengths, and the parameter errors are the delete-a-group jackknife over the
    replica groups of the pairs file (each leave-one-group-out curve refitted)."""
    from odspy.helpers import coarsening_fit
    from odspy.pairs import EnsembleSums, coarsening_length, ensemble_correlation, read_pairs
    prefix = outputs["ens"]
    out = find_outputs(prefix)
    ts, traj = out.get("timeseries_ensemble"), out.get("trajectories")
    want = np.asarray(ts["length_mean"], float)
    assert not np.allclose(_matrix(traj, "length").mean(axis=0), want)   # the two differ
    r = coarsening_fit(prefix, "length", xrange=(2, 100))
    assert r.method == JACKKNIFE
    assert np.array_equal(r.y, want)
    u = r.used
    assert r.yerr[u] == pytest.approx(np.asarray(ts["length_err"], float)[u], rel=1e-12)
    assert not any("not trustworthy" in w for w in r.warnings)
    assert any("pairs.csv" in n and "20 replica groups" in n for n in r.notes)
    # by hand: leave each group out of the summed pair statistics, refit
    sums = read_pairs(f"{prefix}_pairs.csv")
    groups = sorted(sums[next(iter(sums))])
    assert len(groups) == 20

    def without(t, j):
        acc = EnsembleSums()
        for g in sorted(sums[t]):
            if g != j:
                acc += sums[t][g][0]
        return coarsening_length(ensemble_correlation(acc))
    t = np.asarray(ts["time"], float)
    b = []
    for j in groups:
        yj = np.array([without(int(tt), j) for tt in t])
        b.append(fit(t[u], yj[u], model="power", unweighted=True).params["b"])
    b = np.array(b)
    g = len(groups)
    err = np.sqrt((g - 1) / g * np.sum((b - b.mean()) ** 2))
    if r.scaled:            # a misfit beyond the jackknife noise (Hotelling T^2 > E[T^2])
        err *= np.sqrt(r.chi2 / r.chi2_expected)
    # (rel 1e-3: the refits here start from their own initial guess, not the base fit's)
    assert r.errors["b"] == pytest.approx(err, rel=1e-3)
    assert r.errors["b"] > 0
    # the base fit: unweighted, to length_mean
    assert r.params["b"] == pytest.approx(fit(t[u], want[u], model="power",
                                              unweighted=True).params["b"], rel=1e-6)


def test_length_fit_through_the_cli_reads_the_pairs_file(outputs, tmp_path, capsys):
    from odspy import cli
    code = cli.main(["fit", outputs["ens"], "--x", "time", "--y", "length", "--range", "2:40",
                     "--out", str(tmp_path)])
    out = capsys.readouterr().out
    assert code == 0
    assert JACKKNIFE in out and "_pairs.csv" in out


def test_length_fit_of_an_older_output_is_labelled_per_configuration(outputs, tmp_path):
    """No pairs file (an older driver: length_mean is the mean of the replicas' own lengths):
    the bootstrap over replicas as before, labelled as the per-configuration estimator."""
    from odspy.helpers import coarsening_fit
    old = _copy_run(outputs["ens"], tmp_path / "old", drop_pairs=True, per_config=True)
    r = coarsening_fit(old, "length", xrange=(2, 100))
    assert r.method == "bootstrap over replicas"
    label = [w for w in r.warnings if "per-configuration estimator" in w]
    assert len(label) == 1 and "pairs.csv" in label[0]
    # unchanged apart from the label: the same fit of the same numbers under another name
    out = find_outputs(old)
    ts, traj = out.get("timeseries_ensemble"), out.get("trajectories")
    cols = {"time": ts["time"], "y_mean": ts["length_mean"], "y_err": ts["length_err"]}
    ren = Table(Path("ren_timeseries.csv"), ts.kind, ts.provenance, cols, list(cols))
    tcols = {"replica": traj["replica"], "time": traj["time"], "y": traj["length"]}
    rtr = Table(Path("ren_trajectories.csv"), traj.kind, traj.provenance, tcols, list(tcols))
    same = fit_timeseries(ren, "y", xrange=(2, 100), trajectories=rtr)
    assert r.params == same.params and r.errors == same.errors
    assert r.p_value == same.p_value and np.array_equal(r.yerr, same.yerr)
    assert [w for w in r.warnings if w not in label] == same.warnings


def test_length_fit_without_its_pairs_file_does_not_bootstrap_other_values(outputs, tmp_path):
    """A current output whose pairs file is gone: the trajectories hold the replicas' own
    lengths, which do not average to length_mean, so no bootstrap from them (the guard)."""
    from odspy.helpers import coarsening_fit
    gone = _copy_run(outputs["ens"], tmp_path / "gone", drop_pairs=True)
    r = coarsening_fit(gone, "length", xrange=(2, 100))
    assert r.method != "bootstrap over replicas"
    assert LABEL in r.warnings
    assert any("do not reproduce length_mean" in w for w in r.warnings)
    assert not any("per-configuration estimator" in w for w in r.warnings)
    want = np.asarray(find_outputs(gone).get("timeseries_ensemble")["length_mean"], float)
    assert np.array_equal(r.y, want)


def test_length_fit_without_pairs_file_or_trajectories_does_not_name_the_estimator(outputs,
                                                                                   tmp_path):
    """Neither a pairs file nor trajectories: an older output and a current one whose pairs
    file was removed cannot be told apart, so the label names both, not one."""
    from odspy.helpers import coarsening_fit
    bare = _copy_run(outputs["ens"], tmp_path / "bare", drop_pairs=True, drop_traj=True)
    r = coarsening_fit(bare, "length", xrange=(2, 100))
    label = [w for w in r.warnings if w.startswith("length_mean:")]
    assert len(label) == 1
    assert "cannot tell" in label[0] and "older driver" in label[0]
    assert "per-configuration estimator" in label[0] and "ensemble-centred" in label[0]
    assert "pairs.csv" in label[0]
    assert LABEL in r.warnings


def test_length_jackknife_goodness_of_fit_note_names_its_covariance(outputs):
    """With g >= 2K the jackknife fit is assessed; the note names the jackknife covariance of
    the replica groups and says the p-value is approximate (nonlinear estimator)."""
    from odspy.helpers import coarsening_fit
    ts = find_outputs(outputs["ens"]).get("timeseries_ensemble")
    t = np.asarray(ts["time"], float)
    lo, hi = t[t >= 2][0], t[t >= 2][min(5, int((t >= 2).sum()) - 1)]
    r = coarsening_fit(outputs["ens"], "length", xrange=(lo, hi))
    assert r.method == JACKKNIFE and r.chi2 is not None
    note = [n for n in r.notes if "Hotelling" in n]
    assert len(note) == 1
    assert "jackknife covariance of the replica groups" in note[0]
    assert "approximate" in note[0] and "nonlinear" in note[0]
    assert "replica covariance" not in note[0]


def test_jackknife_covariance_counts_only_the_groups_it_keeps():
    """Leave-one-group-out rows with non-finite values at fitted times are dropped from the
    covariance, and the sample size passed to Hotelling is the number of rows kept."""
    from odspy.trajectories import _jackknife_cov
    rng = np.random.default_rng(3)
    Y = rng.normal(size=(8, 5))
    used = np.array([True, True, False, True, False])
    C, n = _jackknife_cov(Y, used)
    assert n == 8 and C.shape == (3, 3)
    Y[2, 0] = np.nan                       # a fitted time: row dropped
    Y[5, 2] = np.inf                       # an unfitted time: row kept
    C, n = _jackknife_cov(Y, used)
    assert n == 7
    Yk = np.delete(Y, 2, axis=0)[:, used]
    D = Yk - Yk.mean(axis=0)
    assert np.allclose(C, 6 / 7 * D.T @ D)
    Y[[0, 1], 1] = np.nan                  # 5 rows left < 2K = 6: not assessed
    C, n = _jackknife_cov(Y, used)
    assert C is None and n == 5


def test_trajectories_that_do_not_reproduce_the_mean_are_not_bootstrapped():
    rng = np.random.default_rng(30)
    V = ensemble(rng, 30)
    ts, tr = tables(V)
    # equal to rounding: the bootstrap as before
    near = dict(ts.columns, y_mean=ts["y_mean"] * (1 + 1e-13))
    r = fit_timeseries(Table(ts.path, ts.kind, ts.provenance, near, ts.names), "y",
                       trajectories=tr, n_boot=50)
    assert r.method == "bootstrap over replicas"
    off = dict(ts.columns, y_mean=ts["y_mean"] * 1.01)
    t_off = Table(ts.path, ts.kind, ts.provenance, off, ts.names)
    r = fit_timeseries(t_off, "y", trajectories=tr, n_boot=50)
    assert r.method != "bootstrap over replicas"
    assert LABEL in r.warnings
    assert any("do not reproduce y_mean" in w for w in r.warnings)
    assert np.array_equal(r.y, off["y_mean"])
    plain = fit_timeseries(t_off, "y")
    assert r.params == plain.params
