"""Tests of the shared helpers the model analyses use (validation/analysis.py)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from odspy import fit

from validation.analysis import (exponent_check, plot_exponent, plot_ratio, ratio_check,
                                 replica_ratio, save_figure, weighted_ratio)


def test_weighted_ratio():
    r = weighted_ratio([2.0, 4.4], [0.2, 0.44], [2.0, 4.0])
    assert r.ratios == pytest.approx([1.0, 1.1])
    assert r.errors == pytest.approx([0.1, 0.11])
    w = np.array([1 / 0.1 ** 2, 1 / 0.11 ** 2])
    assert r.value == pytest.approx((w * [1.0, 1.1]).sum() / w.sum())
    assert r.error == pytest.approx(1 / math.sqrt(w.sum()))
    assert r.dof == 1 and r.chi2 == pytest.approx(((np.array([1.0, 1.1]) - r.value) ** 2 * w).sum())
    # a theory error adds in quadrature to the ratio's error: (sim / th^2) * th_err
    r = weighted_ratio([3.0], [0.3], [2.0], [0.2])
    assert r.value == pytest.approx(1.5) and r.error == pytest.approx(math.hypot(0.15, 0.15))
    assert r.dof == 0 and r.p_value is None
    with pytest.raises(ValueError):
        weighted_ratio([1.0, 2.0], [0.1], [1.0, 2.0])
    with pytest.raises(ValueError):
        weighted_ratio([1.0], [0.0], [1.0])


def test_ratio_check():
    good = weighted_ratio([1.0, 1.02, 0.99], [0.02, 0.02, 0.02], [1.0, 1.0, 1.0])
    c = ratio_check(good, model="m", check="m.r", quantity="T_sim / T_exact", source="voter_complete",
                    sizes="N=1,2,3", statistics="10 replicas", warnings=["given"], figure="m.r")
    assert (c.model, c.check, c.predicted, c.predicted_error) == ("m", "m.r", 1.0, 0.0)
    assert c.measured == good.value and c.error == good.error and c.figure == "m.r"
    assert c.warnings == ["given"]
    bad = weighted_ratio([1.0, 1.5, 0.5], [0.01, 0.01, 0.01], [1.0, 1.0, 1.0])
    c = ratio_check(bad, model="m", check="m.r", quantity="q", source="voter_complete", sizes="",
                    statistics="")
    assert len(c.warnings) == 1 and "inconsistent" in c.warnings[0] and "chi2/dof" in c.warnings[0]


def test_replica_ratio():
    rng = np.random.default_rng(3)
    R, K = 400, 6
    exact = np.geomspace(0.5, 0.1, K)
    common = rng.normal(0, 0.05, (R, 1))                      # correlated across times
    V = exact * (1 + common + rng.normal(0, 0.05, (R, K)))
    r = replica_ratio(V, exact)
    X = V / exact
    w = 1 / X.var(axis=0, ddof=1)
    z = X @ w / w.sum()                                       # one weighted ratio per replica
    assert r.value == pytest.approx(z.mean()) and r.error == pytest.approx(z.std(ddof=1) / math.sqrt(R))
    assert r.ratios == pytest.approx(X.mean(axis=0))
    assert r.errors == pytest.approx(X.std(axis=0, ddof=1) / math.sqrt(R))
    assert r.dof == K - 1 and r.p_value is not None and r.p_value > 0.001
    assert r.statistic == "T^2/dof (Hotelling)" and not r.warnings
    # the correlated error is larger than the independent-point one would be
    assert r.error > 1 / math.sqrt(np.sum(1 / r.errors ** 2))
    # one time off by 10% is inconsistent with a common ratio, and ratio_check says so
    bad = replica_ratio(V * np.where(np.arange(K) == 2, 1.1, 1.0), exact)
    assert bad.p_value < 1e-6
    c = ratio_check(bad, model="m", check="m.r", quantity="q", source="voter_interface_2d",
                    sizes="", statistics="", report_consistency=True)
    assert len(c.warnings) == 2 and "T^2/dof (Hotelling)" in c.warnings[0]
    assert "inconsistent" in c.warnings[1]
    good = ratio_check(r, model="m", check="m.r", quantity="q", source="voter_interface_2d",
                       sizes="", statistics="", report_consistency=True)
    assert len(good.warnings) == 1 and good.warnings[0].startswith("consistency over 6 points")
    # too few replicas for the covariance: no consistency test, and a warning saying so
    few = replica_ratio(V[:10], exact)
    assert few.p_value is None and len(few.warnings) == 1 and "R >= 2K" in few.warnings[0]
    with pytest.raises(ValueError):
        replica_ratio(V, exact[:-1])


def test_exponent_check():
    x = np.array([10.0, 20.0, 40.0, 80.0, 160.0])
    y = 3.0 * x ** 1.0
    r = fit(x, y * (1 + 0.01 * np.array([1, -1, 1, -1, 1])), 0.02 * y)
    c = exponent_check(r, 1.0, model="m", check="m.b", quantity="b in T ~ N^b",
                       source="voter_lattice", sizes="N=10..160", statistics="s",
                       warnings=["given"], figure="m.b")
    assert c.measured == r.params["b"] and c.error == r.errors["b"] and c.predicted == 1.0
    assert c.warnings[0] == "given"
    assert any(w.startswith("fit: chi2/dof") and "p = " in w for w in c.warnings)
    # a poor fit and the fit's own warnings are carried along
    yb = y * (1 + 0.3 * np.array([1, -1, 1, -1, 1]))
    rb = fit(np.append(x, np.nan), np.append(yb, 1.0), np.append(0.01 * y, 1.0))
    cb = exponent_check(rb, 1.0, model="m", check="m.b", quantity="q", source="voter_lattice",
                        sizes="", statistics="")
    assert any("poor fit" in w for w in cb.warnings)
    assert any("NaN" in w for w in cb.warnings)
    assert any("misfit scaling" in w and "not applied" in w for w in cb.warnings)   # R16b


def test_figures(tmp_path):
    x = np.array([10.0, 20.0, 40.0, 80.0])
    y = 2.0 * x
    r = fit(x, y * (1 + 0.01 * np.array([1, -1, 1, -1])), 0.02 * y)
    name = save_figure(plot_exponent(r, 1.0, "N", "T", title="t"), tmp_path / "figs", "m.b")
    assert name == "m.b"
    assert (tmp_path / "figs" / "m.b.pdf").exists() and (tmp_path / "figs" / "m.b.png").exists()
    ratio = weighted_ratio(y, 0.02 * y, y)
    fig = plot_ratio(x, ratio, "N", title="t", absolute=(y, 0.02 * y, x, y, "T"))
    assert save_figure(fig, tmp_path / "figs", "m.r") == "m.r"
    assert (tmp_path / "figs" / "m.r.png").exists()
    # power+c fits are drawn too (linear axes)
    rc = fit(x, 0.5 * x + 3 + 0.01 * np.array([1, -1, 1, -1]), np.full(4, 0.02), model="power+c")
    assert save_figure(plot_exponent(rc, 1.0, "ln t", "1/rho"), tmp_path / "figs", "m.c") == "m.c"


def _fits():
    x = np.array([10.0, 20.0, 40.0, 80.0, 160.0])
    y = 3.0 * x
    noisy = fit(x, y * (1 + 0.1 * np.array([1, -1, 1, -1, 1])), 0.02 * y)       # chi2/nu >> 1
    clean = fit(x, y * (1 + 0.001 * np.array([1, -1, 1, -1, 1])), 0.02 * y)     # chi2/nu < 1
    assert noisy.scaled and not clean.scaled and noisy.dof == 3
    return x, y, noisy, clean


def test_unscaled_error_r16b():
    """Ruling R16b, test 1: a chi2 fit's parameter error without odspy's sqrt(chi2/nu) misfit
    inflation. odspy multiplies the absolute-sigma errors by exactly sqrt(chi2/nu) when
    chi2/nu > 1, so dividing that factor out gives the error of the same fit with absolute
    errors; checked against scipy's absolute-sigma fit and the analytic line fit."""
    from scipy.optimize import curve_fit

    from validation.analysis import unscaled_error
    x, y, noisy, clean = _fits()
    yn = y * (1 + 0.1 * np.array([1, -1, 1, -1, 1]))
    _, cov = curve_fit(lambda t, A, b: A * t ** b, x, yn, p0=[3.0, 1.0], sigma=0.02 * y,
                       absolute_sigma=True)
    assert unscaled_error(noisy, "b") == pytest.approx(math.sqrt(cov[1, 1]), rel=1e-6)
    assert unscaled_error(noisy, "b") < noisy.errors["b"]
    assert noisy.errors["b"] / unscaled_error(noisy, "b") == pytest.approx(
        math.sqrt(noisy.chi2 / noisy.dof))
    assert unscaled_error(clean, "b") == clean.errors["b"]          # never scaled
    # a weighted line: the error is sqrt((X^T W X)^-1)_bb exactly
    xs = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    ys = 2.0 + 0.5 * xs + 0.3 * np.array([1, -1, 1, -1, 1, -1])
    es = np.full(6, 0.05)
    line = fit(xs, ys, es, model="line")
    assert line.scaled
    X = np.column_stack([np.ones_like(xs), xs]) / es[:, None]
    assert unscaled_error(line, "b") == pytest.approx(math.sqrt(np.linalg.inv(X.T @ X)[1, 1]))
    # a Hotelling (bootstrap time-series) fit keeps its errors: not an ordinary chi2 fit
    import dataclasses
    hot = dataclasses.replace(noisy, chi2_expected=3.5)
    assert unscaled_error(hot, "b") == noisy.errors["b"]


def test_fit_p_r16b():
    """Ruling R16b, test 2: p_fit = P(F(nu, d) >= chi2/nu), nu the fit's residual dof and d the
    points' dof; the chi2_nu survival function for d = infinity; None for fits without an
    ordinary chi2 (Hotelling, unweighted)."""
    import dataclasses

    from scipy import stats

    from validation.analysis import fit_p
    _, _, noisy, clean = _fits()
    for r in (noisy, clean):
        assert fit_p(r, 7.0) == pytest.approx(stats.f.sf(r.chi2 / 3, 3, 7))
        assert fit_p(r, math.inf) == pytest.approx(stats.chi2.sf(r.chi2, 3))
        assert fit_p(r, math.inf) == pytest.approx(r.p_value)
    # a known chi2/nu: 2.5 with nu = 2 and d = 15
    known = dataclasses.replace(noisy, chi2=5.0, dof=2)
    assert fit_p(known, 15.0) == pytest.approx(stats.f.sf(2.5, 2, 15))
    assert fit_p(known, 15.0) == pytest.approx(0.1156, abs=5e-4)
    assert fit_p(known, math.inf) == pytest.approx(math.exp(-2.5))   # chi2_2 survival
    assert fit_p(dataclasses.replace(noisy, chi2_expected=3.5), 7.0) is None
    unweighted = fit(np.array([1.0, 2.0, 3.0, 4.0]), np.array([1.0, 2.1, 2.9, 4.2]),
                     model="line", unweighted=True)
    assert fit_p(unweighted, 7.0) is None


def test_exponent_check_r16b():
    """exponent_check of an ordinary chi2 fit (ruling R16b): the unscaled error and the
    points' dof for sigma and p, the fit's goodness of fit in fit_p, flagged by either; no
    R16a dof reduction or weak-test warning any more. A Hotelling fit is unchanged."""
    import dataclasses

    from scipy import stats

    from validation.analysis import unscaled_error
    x, y, noisy, clean = _fits()
    kw = dict(model="m", check="m.b", quantity="q", source="voter_lattice", sizes="", statistics="")
    c = exponent_check(noisy, 1.0, dof=7, **kw)
    assert c.dof == 7 and c.error == unscaled_error(noisy, "b")
    assert c.fit_p == pytest.approx(stats.f.sf(noisy.chi2 / 3, 3, 7))
    assert exponent_check(noisy, 1.0, **kw).dof == math.inf
    assert exponent_check(noisy, 1.0, **kw).fit_p == pytest.approx(noisy.p_value)
    assert not any("weak test" in w for w in c.warnings)
    assert any("R16b" in w for w in c.warnings)
    assert not any(w.startswith("errors scaled by") for w in c.warnings)
    ok = exponent_check(clean, 1.0, dof=7, **kw)
    assert ok.dof == 7 and ok.error == clean.errors["b"] and not ok.flagged
    # a gross misfit whose exponent is on the prediction: flagged by fit_p alone
    bad = fit(x, y * (1 + 0.3 * np.array([1, -1, 1, -1, 1])), 0.01 * y)
    cb = exponent_check(bad, bad.params["b"], dof=7, **kw)
    assert cb.sigma == 0 and cb.p == pytest.approx(1.0)
    assert cb.fit_p < cb.p_threshold and cb.flagged
    # Hotelling: errors, dof and fit_p as before (no second test)
    hot = dataclasses.replace(noisy, chi2_expected=3.5)
    ch = exponent_check(hot, 1.0, dof=7, **kw)
    assert ch.error == noisy.errors["b"] and ch.dof == 7 and ch.fit_p is None
    import validation.analysis as analysis
    assert not hasattr(analysis, "weak_fit_warning") and not hasattr(analysis, "fit_dof")


def test_one_sided_fit_error_r16c():
    """Ruling R16c (user decision 2026-11-30, refines R16b for one-sided rows): a one-sided fit
    row takes the stricter error, odspy's as reported (scaled by sqrt(chi2/nu) when odspy
    scaled it for misfit), with dof min(points' dof, nu) in that scaled case and the points'
    dof otherwise; its fit p is still computed. Two-sided rows keep R16b."""
    from validation.analysis import fit_p, fit_quality, one_sided_fit_error, unscaled_error
    _, _, noisy, clean = _fits()
    assert one_sided_fit_error(noisy, "b", 7.0) == (noisy.errors["b"], 3.0)      # min(7, nu = 3)
    assert one_sided_fit_error(noisy, "b", math.inf) == (noisy.errors["b"], 3.0)
    assert one_sided_fit_error(noisy, "b", 2.0) == (noisy.errors["b"], 2.0)
    assert one_sided_fit_error(clean, "b", 7.0) == (clean.errors["b"], 7.0)      # not scaled
    assert noisy.errors["b"] > unscaled_error(noisy, "b")                        # stricter
    assert fit_p(noisy, 7.0) is not None
    text = " ".join(fit_quality(noisy, one_sided=True))
    assert "R16c" in text and "errors scaled by" in text and "not applied" not in text
    assert "R16b" in " ".join(fit_quality(noisy))                                # two-sided
