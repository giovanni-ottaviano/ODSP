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
    # the statistic is stated once (A5): one line saying the points are inconsistent
    assert len(c.warnings) == 1 and "T^2/dof (Hotelling)" in c.warnings[0]
    assert "inconsistent" in c.warnings[0]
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
    assert any(w.startswith("fit: chi2/dof") and "fit p = " in w for w in c.warnings)
    # the fit's own warnings are carried along; a poor fit is the fit p's business (A1: no
    # second 'poor fit' threshold of 0.01 next to the 0.0027 rule)
    yb = y * (1 + 0.3 * np.array([1, -1, 1, -1, 1]))
    rb = fit(np.append(x, np.nan), np.append(yb, 1.0), np.append(0.01 * y, 1.0))
    cb = exponent_check(rb, 1.0, model="m", check="m.b", quantity="q", source="voter_lattice",
                        sizes="", statistics="")
    assert not any("poor fit" in w for w in cb.warnings) and cb.fit_p < 0.0027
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


# ---------------------------------------------------------------------------------------------
# Paper-level clean-up (2026-12-07): warning texts (A1, A2, A5) and figures (B1-B4, B6, B8)

def test_fit_quality_quotes_the_rows_fit_p_a1():
    """A1: a chi2-fit row quotes its own goodness of fit, the F-form fit p of ruling R16b (the
    fit p column), labelled as such; never odspy's plain chi2 p nor a second 'poor fit'
    threshold (0.01) next to the 0.0027 rule."""
    import dataclasses

    from validation.analysis import fit_p, fit_quality
    x, y, noisy, clean = _fits()
    bad = fit(x, y * (1 + 0.3 * np.array([1, -1, 1, -1, 1])), 0.01 * y)
    for r in (noisy, clean, bad):
        for d in (7.0, math.inf):
            text = "; ".join(fit_quality(r, points_dof=d))
            assert f"fit p = {fit_p(r, d):.2g}" in text
            assert "poor fit" not in text and "< 0.01" not in text
            assert text.startswith(f"fit: chi2/dof = {r.chi2:.3g}/{r.dof}")   # smoke._FIT_NU
            if d == 7.0:
                assert "F(3, 7)" in text and f"p = {r.p_value:.2g}" not in text.replace(
                    f"fit p = {fit_p(r, d):.2g}", "")
    # one-sided rows (R16c): fit p shown, not a flag; the scaled error kept, said so
    text = "; ".join(fit_quality(noisy, one_sided=True))
    assert f"fit p = {fit_p(noisy):.2g}" in text and "not a flag" in text
    assert "errors scaled by" in text and "poor fit" not in text
    # a Hotelling fit has no fit p column: its own p, labelled, and no poor-fit line
    hot = dataclasses.replace(bad, chi2_expected=3.5, poor=True)
    text = "; ".join(fit_quality(hot))
    assert "Hotelling p = " in text and "poor fit" not in text and "fit p =" not in text


def test_fit_param_text_follows_the_rows_rule_a1():
    """A1: a diagnostic fit quoted next to a row follows the row's rule: the unscaled error and
    the F-form fit p for a two-sided chi2-fit row (R16b), the misfit-scaled error for a
    one-sided row (R16c)."""
    from validation.analysis import fit_p, fit_param_text, unscaled_error
    _, _, noisy, _ = _fits()
    two = fit_param_text(noisy, "b", points_dof=7.0)
    assert f"{noisy.params['b']:.4f} ± {unscaled_error(noisy, 'b'):.2g}" in two
    assert f"fit p = {fit_p(noisy, 7.0):.2g}" in two and "unscaled" in two
    assert f"{noisy.errors['b']:.2g}" not in two.replace(f"{unscaled_error(noisy, 'b'):.2g}", "")
    one = fit_param_text(noisy, "b", one_sided=True)
    assert f"{noisy.params['b']:.4f} ± {noisy.errors['b']:.2g}" in one and "misfit-scaled" in one
    assert "chi2/dof" not in two and "chi2/nu" in two        # never matched as the row's own fit


def test_ratio_check_states_the_statistic_once_a5():
    """A5: with report_consistency the statistic is not repeated when the points are
    inconsistent: one line says both."""
    bad = weighted_ratio([1.0, 1.5, 0.5], [0.01, 0.01, 0.01], [1.0, 1.0, 1.0])
    c = ratio_check(bad, model="m", check="m.r", quantity="q", source="voter_complete", sizes="",
                    statistics="", report_consistency=True)
    assert len(c.warnings) == 1 and "inconsistent" in c.warnings[0]
    assert sum(w.count("chi2/dof = ") for w in c.warnings) == 1


def _sweep_table(name, rows, **cfg):
    from pathlib import Path

    from odspy.io import Provenance, Table
    cols = {k: np.array([r[k] for r in rows], float) for k in rows[0]}
    return Table(Path(name), "sweep", Provenance(config={k: str(v) for k, v in cfg.items()}),
                 cols, list(cols))


def test_stationary_notes_one_line_per_row_a2():
    """A2: odspy's per-file stationary notes of several tables (one per size) are condensed into
    one line: which sizes and how many points have rare sign changes, that only the plain mean
    and N var(x) are affected, and the error-bar uncertainty once; other caveats are kept."""
    from odspy.helpers import stationary_caveats

    from validation.analysis import stationary_notes
    flip = {"tau": 30.0, "tau_abs": 2.0, "chains": 16}
    calm = {"tau": 2.0, "tau_abs": 1.0, "chains": 16}
    t16 = _sweep_table("fss_L16_sweep.csv", [{"temperature": 2.0, **flip},
                                             {"temperature": 2.2, **flip},
                                             {"temperature": 2.5, **calm}],
                       samples=1000, blocks=20, sweep="temperature=2.0,2.2,2.5")
    t32 = _sweep_table("fss_L32_sweep.csv", [{"temperature": 2.1, **flip},
                                             {"temperature": 2.2, **calm},
                                             {"temperature": 2.4, **calm}],
                       samples=1000, blocks=20, sweep="temperature=2.1,2.2,2.4")
    raw = stationary_caveats(t16) + stationary_caveats(t32)
    assert sum("changes sign only rarely" in c for c in raw) == 2
    notes = stationary_notes([t16, t32], ["L=16", "L=32"])
    assert len(notes) == 1, notes
    line = notes[0]
    assert "L=16: 2 of 3 points" in line and "L=32: 1 of 3 points" in line
    assert "plain mean" in line and "N var(x)" in line and "Binder" in line and "fine" in line
    assert line.count("uncertain by about") == 1 and "16 chains" in line and "18%" in line
    # no sign change anywhere: the error-bar note alone, once
    quiet = stationary_notes([_sweep_table("a_sweep.csv", [{"temperature": 2.5, **calm}],
                                           samples=1000, blocks=20, sweep="temperature=2.5")] * 2,
                             ["L=8", "L=16"])
    assert quiet == ["error bars from 16 chains are themselves uncertain by about ±18%"]
    # other caveats (chains that disagree) are kept as odspy writes them
    dis = _sweep_table("d_sweep.csv", [{"temperature": 2.0, "tau_abs": 1.0, "chains": 4,
                                        "abs_mean_err": 0.05, "abs_mean_err_within": 0.01,
                                        "binder_err": 0.01, "binder_err_within": 0.01}],
                       samples=1000, blocks=20, sweep="temperature=2.0")
    notes = stationary_notes([dis], ["L=8"])
    assert any("disagree" in n for n in notes) and len(notes) == 2


def test_stationary_notes_never_flipping_in_the_condensed_line():
    """Points with a chain that never changed sign (sign_changes_min < 2) join the single
    condensed sign line (no second line), even where the tau rule does not fire."""
    from validation.analysis import stationary_notes
    calm = {"tau": 2.0, "tau_abs": 1.0, "chains": 16, "sign_changes": 50.0}
    t = _sweep_table("n_sweep.csv", [{"temperature": 2.0, **calm, "sign_changes_min": 0.0},
                                     {"temperature": 2.2, **calm, "sign_changes_min": 1.0},
                                     {"temperature": 2.5, **calm, "sign_changes_min": 9.0}],
                     samples=1000, blocks=20, sweep="temperature=2.0,2.2,2.5")
    notes = stationary_notes([t], ["L=16"])
    assert len(notes) == 1, notes
    line = notes[0]
    assert "L=16: 2 of 3 points" in line and "fewer than 2 times at 2 points" in line
    assert "plain mean" in line and "N var(x)" in line and "Binder" in line
    assert line.count("uncertain by about") == 1
    # one table with both kinds of point: still one line, the union of the points
    both = _sweep_table("b_sweep.csv", [{"temperature": 2.0, "tau": 30.0, "tau_abs": 2.0,
                                         "chains": 16, "sign_changes_min": 5.0},
                                        {"temperature": 2.2, **calm, "sign_changes_min": 0.0},
                                        {"temperature": 2.5, **calm, "sign_changes_min": 5.0}],
                        samples=1000, blocks=20, sweep="temperature=2.0,2.2,2.5")
    notes = stationary_notes([both], ["L=8"])
    assert len(notes) == 1 and "L=8: 2 of 3 points" in notes[0], notes


def test_stationary_notes_point_with_both_rules_counted_once():
    """One point that triggers the tau rule and the never rule is one point of one line."""
    from odspy.helpers import stationary_flags

    from validation.analysis import stationary_notes
    row = {"temperature": 2.0, "tau": 30.0, "tau_abs": 2.0, "chains": 16, "sign_changes": 3.0,
           "sign_changes_min": 0.0}
    calm = {"temperature": 2.5, "tau": 2.0, "tau_abs": 1.0, "chains": 16, "sign_changes": 99.0,
            "sign_changes_min": 9.0}
    t = _sweep_table("x_sweep.csv", [row, calm], samples=1000, blocks=20,
                     sweep="temperature=2.0,2.5")
    fl = stationary_flags(t)
    assert fl["sign"][0] and fl["never"][0]
    notes = stationary_notes([t], ["L=8"])
    assert len(notes) == 1 and "L=8: 1 of 2 points" in notes[0], notes
    assert "autocorrelation of x up to 30" in notes[0]
    assert "fewer than 2 times at 1 point" in notes[0]


def _draw(fig):
    fig.canvas.draw()
    return fig.canvas.get_renderer()


def test_polish_wraps_titles_a_b1():
    """B1: a single-panel title longer than the figure is wrapped to fit at the saved size."""
    from validation.analysis import polish
    r = fit(np.array([10.0, 20.0, 40.0, 80.0]), np.array([20.0, 41.0, 79.0, 161.0]),
            np.full(4, 2.0))
    fig = plot_exponent(r, 1.0, "L", "y", title="2D Ising (Metropolis): 1/nu from |dU/dT| at "
                        "the exact T_c ~ L^(1/nu), and some more words to make it long")
    polish(fig)
    ren = _draw(fig)
    box = fig.get_suptitle and fig._suptitle.get_window_extent(ren)
    assert box.x0 >= 0 and box.x1 <= fig.bbox.width + 0.5
    assert "\n" in fig._suptitle.get_text()


def _data_points_px(ax):
    pts = []
    for line in ax.get_lines():
        xy = line.get_transform().transform(np.asarray(line.get_xydata(), float))
        pts.append(xy[np.all(np.isfinite(xy), axis=1)])
    for col in ax.collections:
        for seg in getattr(col, "get_segments", lambda: [])():
            seg = col.get_transform().transform(np.asarray(seg, float))
            for a, b in zip(seg[:-1], seg[1:]):
                pts.append(a + np.linspace(0, 1, 50)[:, None] * (b - a))
    return np.vstack(pts)


def test_polish_moves_legends_off_the_data_b3():
    """B3: a legend never covers a data point or an error bar: it goes to a free corner, or
    outside the axes when there is none."""
    from validation.analysis import polish
    from odspy.plots.style import new_fig
    fig, axes = new_fig()
    ax = axes[0, 0]
    x = np.linspace(0, 1, 30)
    ax.errorbar(x, x, yerr=0.05, fmt="o", label="rising points")        # free: top left
    ax.plot(x, np.full_like(x, 0.95), label="flat line near the top")    # (blocks upper right)
    ax.legend(loc="upper right")
    polish(fig)
    ren = _draw(fig)
    box = ax.get_legend().get_window_extent(ren)
    pts = _data_points_px(ax)
    inside = ((pts[:, 0] >= box.x0) & (pts[:, 0] <= box.x1) & (pts[:, 1] >= box.y0)
              & (pts[:, 1] <= box.y1))
    assert not inside.any()
    # data everywhere: a short legend gets room above the data (the y axis raised), a tall one
    # leaves the axes
    gx, gy = np.meshgrid(np.linspace(0, 1, 25), np.linspace(0, 1, 25))
    for entries in (1, 12):
        fig, axes = new_fig()
        ax = axes[0, 0]
        ax.plot(gx.ravel(), gy.ravel(), "o", ms=2, label="everywhere")
        for k in range(entries - 1):
            ax.plot([], [], label=f"entry {k}")
        ax.legend()
        polish(fig)
        ren = _draw(fig)
        box, abox = ax.get_legend().get_window_extent(ren), ax.get_window_extent(ren)
        pts = _data_points_px(ax)
        assert not ((pts[:, 0] >= box.x0) & (pts[:, 0] <= box.x1) & (pts[:, 1] >= box.y0)
                    & (pts[:, 1] <= box.y1)).any()
        outside = box.x0 >= abox.x1 or box.y1 <= abox.y0 or box.y0 >= abox.y1 or box.x1 <= abox.x0
        assert outside == (entries == 12)
        assert (ax.get_ylim()[1] > 1.1) == (entries == 1)


def test_polish_log_ticks_do_not_collide_b2():
    """B2: on a log axis spanning less than two decades the tick labels never overlap (no
    minor labels such as '3x10^3 4x10^3' side by side), and some labels remain."""
    from validation.analysis import polish
    from odspy.plots.style import new_fig
    for lo, hi in ((2000.0, 32000.0), (16.0, 128.0), (3000.0, 9000.0), (1000.0, 1e6)):
        fig, axes = new_fig()
        ax = axes[0, 0]
        ax.plot([lo, hi], [1.0, 2.0], "o")
        ax.set(xscale="log")
        polish(fig)
        ren = _draw(fig)
        boxes = [t.get_window_extent(ren) for t in ax.get_xticklabels(minor=False)
                 + ax.get_xticklabels(minor=True)
                 if t.get_visible() and t.get_text() and lo * 0.999 <= t.get_position()[0]
                 <= hi * 1.001]
        assert len(boxes) >= 2, (lo, hi)
        boxes.sort(key=lambda b: b.x0)
        for a, b in zip(boxes, boxes[1:]):
            assert a.x1 < b.x0, (lo, hi)


def test_polish_no_offset_notation_b4():
    """B4: no '+9.999e-1' offset on ratio axes: the numbers are written out."""
    from validation.analysis import polish
    ratio = weighted_ratio([0.9861, 0.9699, 0.9383], [1e-6, 1e-6, 2e-6],
                           [0.98600, 0.96980, 0.93821])
    fig = plot_ratio([1.5, 1.7, 1.9], ratio, "T", logx=False,
                     absolute=([0.9861, 0.9699, 0.9383], [1e-6] * 3, [1.5, 1.9], [0.99, 0.93], "m"))
    polish(fig)
    _draw(fig)
    for ax in fig.axes:
        assert ax.yaxis.get_offset_text().get_text() == ""


def test_plot_exponent_residual_panel_b8():
    """B8: an exponent figure has a residual panel under the main one: data / fit - 1 with
    error bars (the theory curve relative to the fit too), so per-mille deviations show."""
    x = np.array([10.0, 20.0, 40.0, 80.0, 160.0])
    y = 3.0 * x * (1 + 0.002 * np.array([1, -1, 1, -1, 1]))
    r = fit(x, y, 0.001 * y)
    fig = plot_exponent(r, 1.0, "L", "T")
    main, resid = fig.axes[:2]
    assert main.get_xscale() == "log" and resid.get_xscale() == "log"
    pts = np.concatenate([ln.get_ydata() for ln in resid.get_lines()
                          if ln.get_marker() == "o"])
    assert np.allclose(np.sort(pts), np.sort(y / r.predict(x) - 1.0))
    assert "fit" in resid.get_ylabel()
    # a power+c fit (linear axes) gets one too
    rc = fit(x, 0.5 * x + 3 + 0.01 * np.array([1, -1, 1, -1, 1]), np.full(5, 0.02),
             model="power+c")
    assert len(plot_exponent(rc, 1.0, "t", "l").axes) == 2


def test_plot_ratio_groups_b6():
    """B6: points of different groups (e.g. N) are told apart by colour and marker, with a
    legend entry each."""
    ratio = weighted_ratio([0.5, 0.6, 0.5, 0.61], [0.01] * 4, [0.5, 0.6, 0.5, 0.6])
    fig = plot_ratio([0.3, 0.4, 0.3, 0.4], ratio, "f", logx=False, groups=["N = 10"] * 2
                     + ["N = 20"] * 2, absolute=([0.5, 0.6, 0.5, 0.61], [0.01] * 4, [0, 1],
                                                 [0, 1], "P"))
    for ax in fig.axes:
        labels = ax.get_legend_handles_labels()[1]
        assert "N = 10" in labels and "N = 20" in labels
    colours = {ln.get_color() for ln in fig.axes[1].get_lines() if ln.get_marker() not in
               ("None", "", None)}
    assert len(colours) >= 2


def test_save_figure_survives_a_polish_failure(tmp_path, monkeypatch):
    """polish() uses matplotlib internals; if it fails (another matplotlib version) the figure
    is saved unpolished with a warning instead of aborting the model's analysis."""
    import validation.analysis as an

    def broken(fig):
        raise AttributeError("no such private attribute")
    monkeypatch.setattr(an, "polish", broken)
    x = np.array([10.0, 20.0, 40.0, 80.0])
    r = fit(x, 2.0 * x, 0.02 * 2.0 * x)
    with pytest.warns(RuntimeWarning, match="polish"):
        assert an.save_figure(plot_exponent(r, 1.0, "N", "T"), tmp_path, "m.p") == "m.p"
    assert (tmp_path / "m.p.png").exists() and (tmp_path / "m.p.pdf").exists()


def _stripes_like_figure():
    """The full-scale majority.stripes figure (values of the 2026-12 cluster run): its legend
    is about as wide as the axes, which made polish() collapse the layout (rect width < 0)."""
    from odspy.plots.style import color, finish, new_fig
    sizes = np.array([16, 32, 64, 128, 256], float)
    fracs = [0.3221, 0.3354, 0.3363, 0.3414, 0.3356]
    errs = [0.0023, 0.0024, 0.0033, 0.0034, 0.0047]
    fig, axes = new_fig()
    ax = axes[0, 0]
    ax.errorbar(1 / sizes, fracs, yerr=errs, fmt="o", ms=4, color=color(0), capsize=0,
                label="simulation")
    ax.axhline(0.33883087, color=color(1), lw=1, label="percolation crossing P01 + P10 = 0.3388")
    ax.set(xlim=(0, 1.1 / 16), xlabel="1 / L", ylabel="fraction frozen in stripes")
    ax.legend()
    return finish(fig, None, "majority rule at T = 0, periodic L x L: frozen stripes")


def test_polish_keeps_a_wide_legend_inside(tmp_path):
    """A legend nearly as wide as its axes is wrapped and kept inside, over no data; the layout
    never collapses (no warning, rect sane) and the figure saves."""
    import warnings as w

    from validation.analysis import _data_px, _renderer, polish
    fig = _stripes_like_figure()
    with w.catch_warnings():
        w.simplefilter("error")
        polish(fig)
        assert save_figure(fig, tmp_path, "m.s") == "m.s"
    x0, y0, width, height = fig.get_layout_engine().get()["rect"]
    assert width > 0.5 and height > 0.5
    ax = fig.axes[0]
    leg = ax.get_legend()
    assert not getattr(leg, "_odsp_outside", False)
    r = _renderer(fig)
    box, ext = ax.get_window_extent(r), leg.get_window_extent(r)
    assert box.x0 <= ext.x0 and ext.x1 <= box.x1 and box.y0 <= ext.y0 and ext.y1 <= box.y1
    pts = _data_px(ax, False)
    under = ((pts[:, 0] >= ext.x0) & (pts[:, 0] <= ext.x1)
             & (pts[:, 1] >= ext.y0) & (pts[:, 1] <= ext.y1))
    assert not under.any()


@pytest.mark.filterwarnings("ignore:constrained_layout not applied")   # the drawing itself
def test_inside_never_collapses_the_layout():
    """_inside narrows the layout rect by the decorations' overflow, but never below half the
    figure: an outside legend wider than the figure cannot drive the width to zero or below."""
    from odspy.plots.style import new_fig

    from validation.analysis import _inside
    fig, axes = new_fig()
    ax = axes[0, 0]
    ax.plot([0, 1], [0, 1], label="x" * 120)
    leg = ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0))
    leg._odsp_outside = True
    _inside(fig)
    x0, y0, width, height = fig.get_layout_engine().get()["rect"]
    assert width >= 0.5 and height >= 0.5


def test_save_figure_saves_after_polish_broke_the_layout(tmp_path, monkeypatch):
    """If polish fails after damaging the layout (e.g. a collapsed rect), save_figure resets the
    layout and still saves the figure, with a warning."""
    import validation.analysis as an

    def breaks(fig):
        fig.get_layout_engine().set(rect=(0.0, 0.0, -0.6, 1.0))
        raise RuntimeError("layout collapsed")
    monkeypatch.setattr(an, "polish", breaks)
    x = np.array([10.0, 20.0, 40.0, 80.0])
    r = fit(x, 2.0 * x, 0.04 * x)
    with pytest.warns(RuntimeWarning, match="polish"):
        assert an.save_figure(plot_exponent(r, 1.0, "N", "T"), tmp_path, "m.q") == "m.q"
    assert (tmp_path / "m.q.png").exists() and (tmp_path / "m.q.pdf").exists()
