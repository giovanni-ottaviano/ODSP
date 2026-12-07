"""The smoke test every model task runs: the model's smoke-scale campaign, end to end."""

from __future__ import annotations

import csv
import math
import re
from pathlib import Path

from validation import campaign, paper
# CROSSING_CHECKS (ruling R17: crossing / threshold rows, value at the largest size(s), drift
# and residual-shift caveat in the warnings) lives in validation.core; run_smoke asserts it on
# each and the tests import it from here.
from validation.core import CROSSING_CHECKS, SCALES  # noqa: F401  (re-exported)

# How the rows state their drift: every pair's crossing (_critical, qvoter) or every size's
# value (bounded confidence, majority stripes).
_DRIFT = re.compile(r"crossings of every pair \((finite-size drift|drift towards)|"
                    r"at every [NL] \(drift\)")
# A crossing or threshold quantity: a Binder crossing (its location or U there), a half point
# P(...) = 1/2 at the largest size, or a fraction at the largest L.
_CROSSING = re.compile(r"crossing|P\(.*\) = 1/2 at the largest|at the largest L")


_FIT_NU = re.compile(r"fit: chi2/dof = [^/;]+/(\d+)")


def expected_dof(row: dict[str, str], points_dof: float) -> float:
    """The dof a row should carry (rulings R16, R16b, R16c): the points' dof, for a two-sided
    chi2-fit row too (its misfit is tested by fit_p); a one-sided chi2-fit row whose error
    odspy scaled for misfit keeps that stricter error with min(points' dof, nu) (R16c)."""
    nu = _FIT_NU.search(row["warnings"])
    if row.get("one_sided") and nu and "errors scaled by" in row["warnings"]:
        return min(points_dof, float(nu.group(1)))
    return points_dof


def is_fit_row(row: dict[str, str]) -> bool:
    """The row's error comes from an ordinary chi2 fit (its warnings carry the fit's
    'fit: chi2/dof = ...'), so ruling R16b gives it a goodness-of-fit p (fit_p)."""
    return bool(_FIT_NU.search(row["warnings"]))


def is_crossing_quantity(row: dict[str, str]) -> bool:
    """The row's quantity is a crossing or a threshold at the largest size(s)."""
    return bool(_CROSSING.search(row["quantity"]))


def assert_crossing_row(row: dict[str, str]) -> None:
    """A crossing / threshold row of summary.csv carries the drift over sizes and the R17
    caveat."""
    warnings = row["warnings"]
    assert _DRIFT.search(warnings), f"{row['check']}: no drift over sizes in the warnings"
    assert "residual finite-size shift may remain" in warnings, \
        f"{row['check']}: no residual finite-size shift caveat (R17) in the warnings"


def run_smoke(root: Path, odsp: Path, model: str, checks: list[str]) -> list[dict[str, str]]:
    """Run `campaign run --scale smoke --models <model>` into `root` and assert that it
    succeeded, that summary.csv holds exactly the listed checks of the model with finite
    measured and error, and that each check's figure exists as PDF and PNG. Returns the
    model's summary rows."""
    assert "smoke" in SCALES
    code = campaign.main(["run", "--scale", "smoke", "--models", model, "--root", str(root),
                          "--odsp", str(odsp)])
    scale_root = Path(root) / "smoke"
    log = (scale_root / "log.txt").read_text() if (scale_root / "log.txt").exists() else ""
    assert code == 0, f"campaign run failed:\n{log}"
    with open(scale_root / "summary.csv", newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["model"] == model]
    found = sorted(r["check"] for r in rows)
    assert found == sorted(checks), f"checks in summary.csv: {found}"
    for r in rows:
        assert (r["check"] in CROSSING_CHECKS) == is_crossing_quantity(r), \
            f"{r['check']}: crossing quantity and CROSSING_CHECKS disagree"
        if r["check"] in CROSSING_CHECKS:
            assert_crossing_row(r)
        # R16b: exactly the chi2-fit rows carry a goodness-of-fit p
        assert (r["fit_p"] != "") == is_fit_row(r), (r["check"], r["fit_p"])
        if r["fit_p"]:
            assert 0.0 <= float(r["fit_p"]) <= 1.0, r
        # the paper's Table 1 has a curated label for every check, and its sizes follow the row
        assert r["check"] in paper.LABELS, f"{r['check']}: no label in validation/paper.py"
        paper.observable(r, strict=True)
        assert math.isfinite(float(r["measured"])), r
        assert math.isfinite(float(r["error"])) and float(r["error"]) > 0, r
        assert r["figure"], f"{r['check']}: no figure"
        for ext in ("pdf", "png"):
            assert (scale_root / "figures" / f"{r['figure']}.{ext}").exists(), (r["check"], ext)
    return rows
