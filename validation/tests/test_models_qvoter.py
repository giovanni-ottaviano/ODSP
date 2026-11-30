"""The q-voter model's checks (validation/models/qvoter.py), at smoke scale."""

from __future__ import annotations

import pytest

from validation.models import MODELS
from validation.theory import qvoter_pc

from .smoke import expected_dof, run_smoke

CHECKS = ["qvoter.exact_finite_n", "qvoter.pc_q3", "qvoter.pc_q4"]


def test_qvoter_smoke(tmp_path, odsp_bin):
    assert "qvoter" in MODELS
    rows = run_smoke(tmp_path, odsp_bin, "qvoter", CHECKS)
    predicted = {r["check"]: float(r["predicted"]) for r in rows}
    assert all(float(r["dof"]) == expected_dof(r, 3) for r in rows)  # R16: 4 chains at smoke
    assert predicted["qvoter.exact_finite_n"] == 1.0
    assert predicted["qvoter.pc_q3"] == pytest.approx(qvoter_pc(3), abs=1e-12)   # 1/3
    assert predicted["qvoter.pc_q4"] == pytest.approx(qvoter_pc(4), abs=1e-12)   # 3/11


def test_exact_crossing_drifts_to_mean_field():
    """The exact chain's Binder crossing of N and 2N lies below p_c by ~0.6/N and halves when
    N doubles (the finite-N offset the pc checks report)."""
    from validation.models.qvoter import exact_crossing

    grid = [round(0.30 + 0.0025 * i, 6) for i in range(21)]
    off = [exact_crossing(N, 2 * N, 3, grid) - qvoter_pc(3) for N in (200, 400, 800)]
    assert all(-1.5 / N < o < -0.3 / N for o, N in zip(off, (200, 400, 800)))
    assert off[0] < off[1] < off[2] < 0


def test_crossing_rule_is_the_critical_one():
    """One crossing rule for every crossing row (validation/models/_critical.walk_pairs): each
    pair's crossing is the one nearest the previous pair's, starting from the centre of the
    smallest size's grid. Here the largest pair crosses twice, once near the earlier pairs'
    crossing (0.300) and once at mean-field p_c (1/3): the rule takes 0.300 (the old q-voter
    rule, nearest the predicted p_c, took 1/3) and the warning says the curves cross twice."""
    import numpy as np
    from odspy import SizeCurve, find_crossings

    from validation.models.qvoter import largest_crossing

    p = np.round(np.arange(0.26, 0.3601, 0.005), 6)
    e = np.full(p.size, 1e-4)

    def curve(N, y):
        return SizeCurve(N, "N", p, np.asarray(y, float), e, "p", "binder", f"N={N}")

    base = 0.6 - 2.0 * (p - 0.3)                       # every curve passes U = 0.6 at 0.3
    curves = [curve(100, base), curve(200, base - 1.0 * (p - 0.3)),
              curve(400, base - 2.0 * (p - 0.3)),
              # crosses N = 400 at 0.300 (steeper there) and again at ~1/3 (bends back)
              curve(800, base - 3.0 * (p - 0.3) + 30.0 * np.clip(p - 0.3, 0, None) ** 2)]
    crossings = find_crossings(curves, n_boot=200, seed=0)
    pair = [c for c in crossings if (c.size_a, c.size_b) == (400, 800) and c.found]
    assert len(pair) == 2 and any(abs(c.x - qvoter_pc(3)) < 0.002 for c in pair)
    best, warns = largest_crossing(curves[::-1], crossings)   # order of the curves irrelevant
    assert best.x == pytest.approx(0.300, abs=1e-6)
    assert any("cross 2 times" in w and "nearest the previous pair's" in w for w in warns)
