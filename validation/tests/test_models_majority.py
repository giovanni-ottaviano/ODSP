"""Majority rule at T = 0 (validation/models/majority.py): frozen stripes and coarsening."""

from __future__ import annotations

import math
import os
import shutil
import subprocess
from pathlib import Path

from validation.core import _value
from validation.models import MODELS
from validation.theory import MAJORITY_STRIPE_PROBABILITY

from .smoke import run_smoke

CHECKS = ["majority.stripes", "majority.coarsening"]


def test_majority_smoke(tmp_path, odsp_bin):
    assert "majority" in MODELS
    rows = run_smoke(tmp_path, odsp_bin, "majority", CHECKS)
    by = {r["check"]: r for r in rows}
    s = by["majority.stripes"]
    assert float(s["predicted"]) == MAJORITY_STRIPE_PROBABILITY
    assert s["source"] == "majority_stripes"
    assert "binomial" in s["statistics"]
    assert "independent" in s["quantity"]              # R18: the T = infinity start of BKR
    # R17: the largest L is the measured value, every L as drift, residual-shift caveat
    assert "stripe fraction at every L" in s["warnings"]
    assert "residual finite-size shift" in s["warnings"]
    assert "capped" not in s["warnings"]               # every replica absorbed at smoke scale
    c = by["majority.coarsening"]
    assert float(c["predicted"]) == 0.5
    assert c["source"] == "majority_coarsening"
    # R19: l = 1/rho, l = A t^b + c over t in [100, L^2/32]; plain power and local slopes as
    # diagnostics; why `length` is not used, with its measured exponent
    assert "1/rho" in c["quantity"] and "A t^b + c" in c["quantity"]
    assert "t = 100..512 sweeps" in c["sizes"]          # smoke L = 128: L^2/32 = 512
    assert "fit window fixed before the full run" in c["warnings"]
    assert "early-time corrections" in c["warnings"]
    assert "diagnostic: plain power" in c["warnings"]
    assert "local slopes" in c["warnings"]
    # the driver's `length` of a current output: ensemble-centred, its exponent (jackknife over
    # the replica groups) next to 1/rho's
    assert "diagnostic: ensemble-centred `length`" in c["warnings"]
    assert "per-sample m^2 bias is removed" in c["warnings"]
    assert "jackknife over" in c["warnings"] and "(1/rho: b = " in c["warnings"]
    assert "`length` not used" not in c["warnings"]


def _per_configuration_copy(prefix: Path, dest: Path) -> Path:
    """The run as an older driver wrote it: no pairs file, length_mean the mean of the
    replicas' own lengths (the trajectories)."""
    import numpy as np

    from odspy import find_outputs
    dest.mkdir()
    for f in prefix.parent.glob(prefix.name + "_*"):
        if not f.name.endswith("_pairs.csv"):
            shutil.copy(f, dest / f.name)
    traj = find_outputs(dest / prefix.name).get("trajectories")
    rep, time = np.asarray(traj["replica"], float), np.asarray(traj["time"], float)
    order = np.lexsort((time, rep))
    V = np.asarray(traj["length"], float)[order].reshape(np.unique(rep).size, -1)
    path = dest / f"{prefix.name}_timeseries.csv"
    lines = path.read_text().splitlines()
    head = next(i for i, ln in enumerate(lines) if not ln.startswith("#"))
    col = lines[head].split(",").index("length_mean")
    for k, i in enumerate(range(head + 1, len(lines))):
        cells = lines[i].split(",")
        cells[col] = repr(float(V[:, k].mean()))
        lines[i] = ",".join(cells)
    path.write_text("\n".join(lines) + "\n")
    return dest / prefix.name


def test_majority_length_diagnostic_current_and_older_outputs(tmp_path, odsp_bin):
    """The `length` diagnostic: ensemble-centred b with its jackknife error for a current output;
    for an older output without a pairs file, the per-configuration estimator, biased low."""
    mod = MODELS["majority"]
    prefix = tmp_path / "run" / "coarsening"
    prefix.parent.mkdir()
    subprocess.run([str(odsp_bin), "--model", "majority", "--tie", "random", "--dims", "32x32",
                    "--init", "bernoulli", "--up", "0.5", "--task", "ensemble", "--replicas", "20",
                    "--steps", "64", "--log-times", "10", "--observables", "rho,length",
                    "--save-trajectories", "true", "--seed", "7", "--csv", str(prefix)],
                   check=True, capture_output=True, env=dict(os.environ, ODSP_MAX_THREADS="4"))
    new = mod._length_diagnostic(prefix, (4.0, 64.0), 0.5)
    assert new.startswith("diagnostic: ensemble-centred `length`")
    assert "per-sample m^2 bias is removed" in new and "jackknife over 20 replica groups" in new
    assert "(1/rho: b = 0.500)" in new
    old = mod._length_diagnostic(_per_configuration_copy(prefix, tmp_path / "old"), (4.0, 64.0),
                                 0.5)
    assert old.startswith("`length` not used")
    assert "per-configuration estimator" in old and "per-sample m^2" in old
    assert "biased low" in old and "(1/rho: b = 0.500)" in old


def test_majority_runs_match_the_cited_protocol():
    mod = MODELS["majority"]
    for scale in ("smoke", "small", "full"):
        sizes = [L for L, *_ in mod.SCALE[scale]["stripes"]]
        runs = {r.name: r for r in mod.runs(scale)}
        assert set(runs) == {f"stripes_L{L}" for L in sizes} | {"coarsening"}
        for r in runs.values():
            a = r.args
            # zero-temperature Glauber: majority with random tie-breaking, periodic L x L, from
            # independent +-1 spins with P(+1) = 1/2 (a quench from T = infinity, R18)
            assert _value(a, "--model") == "majority" and _value(a, "--tie") == "random"
            assert _value(a, "--boundary") == "periodic" and _value(a, "--init") == "bernoulli"
            assert _value(a, "--up") == "0.5" and _value(a, "--task") == "ensemble"
        for L, R, *_ in mod.SCALE[scale]["stripes"]:
            st = runs[f"stripes_L{L}"]
            assert L % 2 == 0 and _value(st.args, "--dims") == f"{L}x{L}"
            assert int(_value(st.args, "--steps")) == mod.stripes_cap(L, R, len(sizes))
            assert _value(st.args, "--observables") == "stripes"
        co = runs["coarsening"]
        L = mod.SCALE[scale]["coarsening"][0]
        assert _value(co.args, "--observables") == "rho,length"
        assert _value(co.args, "--save-trajectories") == "true"
        assert int(_value(co.args, "--steps")) == L * L // 32
    full = [L for L, *_ in mod.SCALE["full"]["stripes"]]
    assert len(full) >= 4 and max(full) >= 8 * min(full)


def test_stripes_cap_rule():
    mod = MODELS["majority"]
    # expected capped replicas over the run: sizes x R x P(diagonal) x exp(-cap / tau) <= 0.01,
    # tau = TAU_DIAG L^3 sweeps
    for L, R, n in ((64, 4000, 3), (256, 10000, 5)):
        cap = mod.stripes_cap(L, R, n)
        tau = mod.TAU_DIAG * L ** 3
        assert n * R * mod.P_DIAGONAL * math.exp(-cap / tau) <= 0.01
        assert n * R * mod.P_DIAGONAL * math.exp(-(cap - tau) / tau) > 0.01     # not wasteful
    # a normal job at L = 256 stays short: small replica blocks
    L, R, block, threads = mod.SCALE["full"]["stripes"][-1]
    assert L == 256 and block <= 25
