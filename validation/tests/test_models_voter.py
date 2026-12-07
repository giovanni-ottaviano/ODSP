"""The voter model's checks (validation/models/voter.py), at smoke scale."""

from __future__ import annotations

from validation.models import MODELS

from .smoke import run_smoke

CHECKS = ["voter.complete_time", "voter.exit_probability", "voter.lattice_1d",
          "voter.lattice_2d", "voter.lattice_3d", "voter.ba_heterogeneous", "voter.rho_2d",
          "voter.rho_2d_exponent"]


def test_voter_smoke(tmp_path, odsp_bin):
    assert "voter" in MODELS
    rows = run_smoke(tmp_path, odsp_bin, "voter", CHECKS)
    predicted = {r["check"]: float(r["predicted"]) for r in rows}
    assert predicted.pop("voter.lattice_1d") == 2.0           # T ~ L^2
    # the exact rho(t)'s exponent over a finite window: above 1, approaching it as ln t grows
    assert 1.0 < predicted.pop("voter.rho_2d_exponent") < 1.2
    assert set(predicted.values()) == {1.0}                   # ratios, and exponents 1
    rho = next(r for r in rows if r["check"] == "voter.rho_2d")
    assert "T^2/dof (Hotelling)" in rho["warnings"]           # correlated-point consistency


def test_refit_warnings_belong_to_their_fit_a4():
    """A4: the warnings of the plain T ~ N^b fit, carried onto the refit of T N / M_N, are
    attached to the fit they belong to: exclusions apply to both fits (the refit uses the
    points the plain fit used), anything else is labelled as the plain fit's."""
    import numpy as np

    from odspy import fit

    from validation.models.voter import refit_warnings
    x = np.array([10.0, 20.0, 40.0, 80.0])
    r = fit(np.append(x, 160.0), np.append(2 * x, np.nan), np.append(0.1 * x, 1.0))
    r.warnings.append("errors unknown (degenerate x values)")
    out = refit_warnings(r)
    excl = [w for w in out if "NaN" in w]
    assert len(excl) == 1 and "both fits" in excl[0]
    other = [w for w in out if "degenerate" in w]
    assert len(other) == 1 and other[0].startswith("plain fit of T against N")
