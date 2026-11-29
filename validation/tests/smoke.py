"""The smoke test every model task runs: the model's smoke-scale campaign, end to end."""

from __future__ import annotations

import csv
import math
import re
from pathlib import Path

from validation import campaign
from validation.core import SCALES

# Ruling R17 (user decision): every crossing or threshold row reports the value at the largest
# size(s) as measured, with every size's (or pair's) value as the drift and the caveat that a
# residual finite-size shift may remain (no extrapolation). run_smoke asserts it on each.
CROSSING_CHECKS = ("ising.tc", "potts.tc", "mv.qc", "qvoter.pc_q3", "qvoter.pc_q4",
                   "deffuant.threshold", "hk.threshold", "majority.stripes", "ising.binder",
                   "mv.binder")

# How the rows state their drift: every pair's crossing (_critical, qvoter) or every size's
# value (bounded confidence, majority stripes).
_DRIFT = re.compile(r"crossings of every pair \((finite-size drift|drift towards)|"
                    r"at every [NL] \(drift\)")
# A crossing or threshold quantity: a Binder crossing (its location or U there), a half point
# P(...) = 1/2 at the largest size, or a fraction at the largest L.
_CROSSING = re.compile(r"crossing|P\(.*\) = 1/2 at the largest|at the largest L")


_FIT_NU = re.compile(r"fit: chi2/dof = [^/;]+/(\d+)")


def expected_dof(row: dict[str, str], points_dof: float) -> float:
    """The dof a row should carry (rulings R16, R16a): the points' dof, or min(points' dof,
    the fit's nu) when its warnings say the fit's errors were scaled for misfit."""
    warnings = row["warnings"]
    nu = _FIT_NU.search(warnings)
    if "errors scaled by" in warnings and nu:
        return min(points_dof, float(nu.group(1)))
    return points_dof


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
        assert math.isfinite(float(r["measured"])), r
        assert math.isfinite(float(r["error"])) and float(r["error"]) > 0, r
        assert r["figure"], f"{r['check']}: no figure"
        for ext in ("pdf", "png"):
            assert (scale_root / "figures" / f"{r['figure']}.{ext}").exists(), (r["check"], ext)
    return rows
