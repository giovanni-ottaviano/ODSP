"""odspy.merge: replica blocks run with --first-replica, joined back into one run."""
import math
import os
import subprocess
from pathlib import Path

import numpy as np
import pytest

from odspy.errors import InputError
from odspy.io import find_outputs, read_config, read_table
from odspy.merge import merge, recompute_ensemble_row, sweep_grid_size

ENV = dict(os.environ, ODSP_MAX_THREADS="4")

VOTER = ("--model voter --dims 8x8 --task ensemble --log-times 4 --observables rho,length,domains "
         "--save-trajectories true --save-states true --steps 200 --seed 4")


def _run(odsp_bin, prefix, args):
    proc = subprocess.run([str(odsp_bin), *args.split(), "--csv", str(prefix)], env=ENV,
                          capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
    return str(prefix)


def _blocks(odsp_bin, tmp_path, base, sizes):
    """The full run (all replicas) and its split into blocks of the given sizes."""
    full = _run(odsp_bin, tmp_path / "full", f"{base} --replicas {sum(sizes)}")
    parts, first = [], 0
    for b, size in enumerate(sizes):
        extra = f" --first-replica {first}" if first else ""
        parts.append(_run(odsp_bin, tmp_path / f"block{b}", f"{base} --replicas {size}{extra}"))
        first += size
    return full, parts


def _body(path):
    """The lines after the preamble: the header (the `# node,...` line of a states file) and
    the data lines."""
    lines = Path(path).read_text().splitlines()
    return [ln for ln in lines if not ln.startswith("#") or ln.startswith("# node,")]


def _same_body(full, out, kind):
    assert _body(f"{out}_{kind}.csv") == _body(f"{full}_{kind}.csv"), kind


def _close_table(full, out, kind, **tol):
    a, b = read_table(f"{full}_{kind}.csv"), read_table(f"{out}_{kind}.csv")
    assert a.names == b.names
    assert len(a) == len(b)
    for name in a.names:
        assert np.asarray(b[name], float) == pytest.approx(np.asarray(a[name], float), nan_ok=True,
                                                           **tol), (kind, name)


def test_merge_replica_blocks_equals_single_run(odsp_bin, tmp_path):
    full, parts = _blocks(odsp_bin, tmp_path, VOTER, [4, 6])
    out = tmp_path / "merged"
    merged = merge(out, parts[::-1])   # any order: blocks are sorted by first-replica
    assert merged.prefix == str(out)
    for kind in ("replicas", "trajectories", "domains", "states", "fixation"):
        _same_body(full, out, kind)
    _close_table(full, out, "timeseries", rel=1e-12, abs=1e-15)


def test_merge_first_passage_and_majority_columns(odsp_bin, tmp_path):
    nv = ("--model noisy-voter --noise 0.001 --dims 6x6 --task ensemble --steps 2000 --log-times 4 "
          "--observables rho --seed 5")
    full, parts = _blocks(odsp_bin, tmp_path / "nv", nv, [3, 7])
    out = tmp_path / "nv" / "merged"
    merge(out, parts)
    assert read_table(f"{out}_replicas.csv").has("consensus_time")
    _same_body(full, out, "replicas")
    _close_table(full, out, "timeseries", rel=1e-12, abs=1e-15)

    mj = ("--model majority --dims 8x8 --task ensemble --steps 200 --log-times 4 "
          "--observables rho,domains --seed 7")
    full, parts = _blocks(odsp_bin, tmp_path / "mj", mj, [4, 3, 3])
    out = tmp_path / "mj" / "merged"
    merge(out, parts)
    assert read_table(f"{out}_replicas.csv").has("freeze_time")
    for kind in ("replicas", "domains", "fixation"):
        _same_body(full, out, kind)
    _close_table(full, out, "timeseries", rel=1e-12, abs=1e-15)


def test_merge_clusters(odsp_bin, tmp_path):
    base = "--model deffuant --graph complete --n 60 --epsilon 0.3 --task ensemble --steps 60 --seed 6"
    full, parts = _blocks(odsp_bin, tmp_path, base, [2, 2])
    out = tmp_path / "merged"
    merge(out, parts)
    for kind in ("replicas", "clusters"):
        _same_body(full, out, kind)


def test_merge_correlation_ensemble(odsp_bin, tmp_path):
    base = ("--model voter --dims 12x12 --task ensemble --steps 100 --log-times 4 --correlation true "
            "--seed 2")
    full, parts = _blocks(odsp_bin, tmp_path, base, [3, 5])
    out = tmp_path / "merged"
    merge(out, parts)
    a, b = read_table(f"{full}_correlation.csv"), read_table(f"{out}_correlation.csv")
    assert b.kind == "correlation_ensemble"
    assert np.array_equal(a["time"], b["time"]) and np.array_equal(a["r"], b["r"])
    for name in ("G_mean", "G_err"):
        assert b[name] == pytest.approx(a[name], rel=1e-12), name


# ------------------------------------------------------------------ ensemble-centred length (pairs)

# The driver's majority coarsening ensemble (tests/test_ensemble_length.cpp), with --correlation:
# 40 replicas fill the 20 replica groups twice, and the blocks 0..12, 13..26, 27..39 split
# every group across two blocks.
MAJORITY = ("--model majority --dims 64x64 --init bernoulli --up 0.5 --task ensemble --steps 300 "
            "--log-times --observables rho,length --correlation true --seed 21")
# Deffuant on a lattice (continuous sums): replicas 0..8 and 9..22 share groups 0..2, whose
# pivots differ between the blocks; at t = 200 group 2 runs in the first block only (replica 2
# runs, replica 22 has stopped), so the second block's running sums are empty placeholders.
DEFFUANT = ("--model deffuant --epsilon 0.4 --dims 12x12 --task ensemble --steps 400 --log-times 20 "
            "--observables length --correlation true --seed 5")
LENGTH_COLUMNS = ("length_mean", "length_err", "length_mean_running")


def _pairs_values(path):
    """{(time, group, stat, index): (sum, sum_running)} of a pairs file."""
    out = {}
    lines = [ln for ln in Path(path).read_text().splitlines() if ln and not ln.startswith("#")]
    assert lines[0] == "time,group,stat,index,sum,sum_running"
    for ln in lines[1:]:
        t, g, stat, i, s, sr = ln.split(",")
        out[(int(t), int(g), stat, int(i))] = (float(s), float(sr))
    return out


def _check_length_merge(full, out, other_columns, other_rel=1e-12):
    """The merged time series and G(r) of a split run against the unsplit run: the
    ensemble-centred columns to 1e-9 relative, the other columns as before (`other_rel`)."""
    a, b = read_table(f"{full}_timeseries.csv"), read_table(f"{out}_timeseries.csv")
    assert a.names == b.names and len(a) == len(b)
    assert np.array_equal(a["time"], b["time"])
    for name in a.names:
        want, got = np.asarray(a[name], float), np.asarray(b[name], float)
        if name in LENGTH_COLUMNS:
            assert got == pytest.approx(want, rel=1e-9, abs=1e-12, nan_ok=True), name
        else:
            assert name in other_columns
            assert got == pytest.approx(want, rel=other_rel, abs=1e-15, nan_ok=True), name
    a, b = read_table(f"{full}_correlation.csv"), read_table(f"{out}_correlation.csv")
    assert b.kind == "correlation_ensemble"
    assert np.array_equal(a["time"], b["time"]) and np.array_equal(a["r"], b["r"])
    for name in ("G_mean", "G_err"):
        assert b[name] == pytest.approx(a[name], rel=1e-9, abs=1e-12), name
    # the merged pairs file holds the unsplit run's group sums
    pa, pb = _pairs_values(f"{full}_pairs.csv"), _pairs_values(f"{out}_pairs.csv")
    assert list(pa) == list(pb)
    for key, (s, sr) in pa.items():
        assert pb[key] == pytest.approx((s, sr), rel=1e-12, abs=1e-15), key


def test_merge_ensemble_length_from_pairs(odsp_bin, tmp_path):
    full, parts = _blocks(odsp_bin, tmp_path, MAJORITY, [13, 14, 13])
    # the blocks' lengths cannot be averaged: their replica-weighted mean is not the
    # ensemble length (this is what the merge must not do)
    blocks = [read_table(f"{p}_timeseries.csv") for p in parts]
    pooled = sum(r * np.asarray(t["length_mean"], float) for r, t in zip([13, 14, 13], blocks)) / 40
    want = np.asarray(read_table(f"{full}_timeseries.csv")["length_mean"], float)
    assert np.max(np.abs(pooled / want - 1)) > 1e-3
    out = tmp_path / "merged"
    merge(out, parts[::-1])
    # rho_err at t = 0 (variance ~1e-4 of mean^2): the driver's sum-of-squares sd is 2.3e-12
    # (relative) off the exact value, the merge's pooled deviations 1.8e-13 (checked with exact
    # fractions against the 40 trajectories), so the other columns agree to 1e-11 here
    rho = {"time", "running_fraction", "survival", "rho_mean", "rho_err", "rho_mean_running"}
    _check_length_merge(full, out, rho, other_rel=1e-11)
    # a merged run merges again (into another prefix) to the same numbers
    merge(tmp_path / "again", [out])
    _check_length_merge(full, tmp_path / "again", rho, other_rel=1e-11)


def test_merge_continuous_length_from_pairs(odsp_bin, tmp_path):
    full, parts = _blocks(odsp_bin, tmp_path, DEFFUANT, [9, 14])
    stats = {k[2] for k in _pairs_values(f"{full}_pairs.csv")}
    assert stats == {"count", "pivot", "dmean", "dmean_sq", "var", "cov", "edge", "dmean_edge"}
    p0, p1 = _pairs_values(f"{parts[0]}_pairs.csv"), _pairs_values(f"{parts[1]}_pairs.csv")
    assert p0[(200, 2, "count", 0)] == (1, 1) and p1[(200, 2, "count", 0)] == (1, 0)
    assert p0[(0, 0, "pivot", 0)][0] != p1[(0, 0, "pivot", 0)][0]
    out = tmp_path / "merged"
    merge(out, parts)
    _check_length_merge(full, out, {"time", "running_fraction", "survival"})
    ts = read_table(f"{out}_timeseries.csv")
    assert math.isnan(float(ts["length_mean_running"][-1]))   # every replica absorbed


def test_merge_length_after_absorption(odsp_bin, tmp_path):
    """Voter to absorption: late times with no running replica in a block (NaN running length,
    G = 1 at the whole ensemble's consensus) merge to the unsplit run."""
    base = ("--model voter --dims 8x8 --task ensemble --steps 400 --log-times 6 "
            "--observables rho,length --correlation true --seed 4")
    full, parts = _blocks(odsp_bin, tmp_path, base, [3, 22])
    out = tmp_path / "merged"
    merge(out, parts)
    _check_length_merge(full, out, {"time", "running_fraction", "survival", "rho_mean", "rho_err",
                                    "rho_mean_running"})


def test_merge_block_split_sweep_with_length_series(odsp_bin, tmp_path):
    base = ("--model voter --task ensemble --sweep dims=6x6,8x8 --steps 60 --log-times 4 "
            "--observables rho,length --correlation true --seed 3")
    full, parts = _blocks(odsp_bin, tmp_path, base, [9, 12])
    out = tmp_path / "merged"
    merge(out, parts)
    for i in (0, 1):
        _check_length_merge(f"{full}_point{i}", f"{out}_point{i}",
                            {"time", "running_fraction", "survival", "rho_mean", "rho_err",
                             "rho_mean_running"})


@pytest.mark.parametrize("which", ["one", "all"])
def test_merge_refuses_length_series_without_pairs(odsp_bin, tmp_path, which):
    _, parts = _blocks(odsp_bin, tmp_path, VOTER, [4, 6])
    gone = parts[1:] if which == "one" else parts
    for p in gone:
        Path(f"{p}_pairs.csv").unlink()
    with pytest.raises(InputError) as err:
        merge(tmp_path / "merged", parts)
    msg = str(err.value)
    assert f"{gone[0]}_pairs.csv" in msg and "length" in msg
    assert parts[0] in msg and parts[1] in msg
    assert "replica blocks of an ensemble time series" in msg
    assert "rerun those blocks with the current driver" in msg
    assert not list(tmp_path.glob("merged_*"))


def test_merge_single_block_without_pairs_keeps_its_rows(odsp_bin, tmp_path):
    """An older whole run (one block, no pairs file): nothing to add up, so its time series and
    G(r) rows are taken as written (as pooling one block did)."""
    one = _run(odsp_bin, tmp_path / "one", VOTER + " --correlation true --replicas 10")
    Path(f"{one}_pairs.csv").unlink()
    out = tmp_path / "merged"
    merge(out, [one])
    for kind in ("timeseries", "correlation", "replicas", "trajectories"):
        _same_body(one, out, kind)
    assert not Path(f"{out}_pairs.csv").exists()


def test_merge_points_without_pairs_keep_their_rows(odsp_bin, tmp_path):
    """An older sweep split only by --sweep-point: one block per point, no pairs files."""
    base = ("--model voter --task ensemble --sweep dims=6x6,8x8 --steps 60 --log-times 4 "
            "--observables rho,length --correlation true --replicas 6 --seed 3")
    full, jobs = _points(odsp_bin, tmp_path, base, 2)
    for j in jobs:
        for f in Path(j).parent.glob(Path(j).name + "_*pairs.csv"):
            f.unlink()
    out = tmp_path / "merged"
    merge(out, jobs)
    for i in (0, 1):
        for kind in ("timeseries", "correlation", "replicas"):
            _same_body(f"{full}_point{i}", f"{out}_point{i}", kind)
        assert not Path(f"{out}_point{i}_pairs.csv").exists()


def test_merge_refuses_correlation_without_pairs(odsp_bin, tmp_path):
    base = ("--model voter --dims 12x12 --task ensemble --steps 100 --log-times 4 --correlation true "
            "--seed 2")
    _, parts = _blocks(odsp_bin, tmp_path, base, [3, 5])
    Path(f"{parts[0]}_pairs.csv").unlink()
    with pytest.raises(InputError, match="pairs.csv") as err:
        merge(tmp_path / "merged", parts)
    assert "G(r)" in str(err.value)
    assert "rerun those blocks with the current driver" in str(err.value)
    assert not list(tmp_path.glob("merged_*"))


# ------------------------------------------------------------------ the estimator (odspy.pairs)

@pytest.mark.parametrize("args", [MAJORITY + " --replicas 40", DEFFUANT + " --replicas 23"])
def test_pairs_estimator_reproduces_the_driver(odsp_bin, tmp_path, args):
    """odspy.pairs rebuilds the driver's length columns and G(r) curves from its pairs file."""
    from odspy.pairs import group_estimate, read_pairs, running_length
    prefix = _run(odsp_bin, tmp_path / "run", args)
    sums = read_pairs(f"{prefix}_pairs.csv")
    ts = read_table(f"{prefix}_timeseries.csv")
    cv = read_table(f"{prefix}_correlation.csv")
    assert list(sums) == [int(t) for t in ts["time"]]
    for k, t in enumerate(sums):
        est = group_estimate({g: s[0] for g, s in sums[t].items()})
        run = running_length({g: s[1] for g, s in sums[t].items()})
        assert est.length == pytest.approx(float(ts["length_mean"][k]), rel=1e-12)
        assert est.length_err == pytest.approx(float(ts["length_err"][k]), rel=1e-12, abs=1e-15)
        assert run == pytest.approx(float(ts["length_mean_running"][k]), rel=1e-12, nan_ok=True)
        rows = np.asarray(cv["time"], float) == t
        assert np.asarray(est.G) == pytest.approx(np.asarray(cv["G_mean"], float)[rows], rel=1e-12)
        assert np.asarray(est.G_err) == pytest.approx(np.asarray(cv["G_err"], float)[rows], rel=1e-12,
                                                      abs=1e-15)


def _continuous(count, pivot, means, var, cov, edge):
    """Continuous EnsembleSums of configurations with the given means (one per replica), the
    deviation sums kept about `pivot`, and the given field sums."""
    from odspy.pairs import EnsembleSums
    d = [m - pivot for m in means]
    return EnsembleSums(count=count, continuous=True, pivot=pivot, dmean=sum(d),
                        dmean_sq=sum(x * x for x in d), var=var, cov=np.array(cov, float),
                        edge=np.array(edge, float),
                        dmean_edge=np.array([sum(x for x in d) * e / count for e in edge], float))


def test_ensemble_sums_rereference_continuous_pivots():
    """+= re-references the other accumulator's deviation sums to this pivot (the formulas of
    Correlations.hpp), and an empty accumulator contributes nothing / takes the other's pivot."""
    from odspy.pairs import EnsembleSums, ensemble_correlation
    a = _continuous(2, 10.0, [10.0, 10.5], 0.4, [0.4, 0.1, 0.05], [0.0, 0.02, 0.01])
    b = _continuous(3, 7.0, [7.0, 9.0, 11.5], 0.9, [0.9, 0.3, 0.1], [0.0, -0.01, 0.03])
    ab = EnsembleSums()
    ab += a
    ab += b
    delta = b.pivot - a.pivot
    assert ab.count == 5 and ab.pivot == a.pivot
    assert ab.dmean == pytest.approx(a.dmean + b.dmean + 3 * delta)
    assert ab.dmean_sq == pytest.approx(a.dmean_sq + b.dmean_sq + 2 * delta * b.dmean + 3 * delta ** 2)
    assert ab.dmean_edge == pytest.approx(a.dmean_edge + b.dmean_edge + delta * b.edge)
    assert ab.var == a.var + b.var and ab.cov == pytest.approx(a.cov + b.cov)
    # the deviations about one pivot: (10, 10.5, 7, 9, 11.5) - 10
    d = np.array([0.0, 0.5, -3.0, -1.0, 1.5])
    assert ab.dmean == pytest.approx(d.sum()) and ab.dmean_sq == pytest.approx((d * d).sum())
    # the order of the merge changes the pivot, not the estimate
    ba = EnsembleSums()
    ba += b
    ba += a
    assert ba.pivot == b.pivot
    assert ensemble_correlation(ba) == pytest.approx(ensemble_correlation(ab), rel=1e-12)
    # empty accumulators: placeholders (count 0, any pivot) contribute nothing
    empty = EnsembleSums(count=0, continuous=False, pivot=0.0)
    left = EnsembleSums()
    left += empty
    left += b
    assert left.pivot == b.pivot and left.count == 3 and left.dmean == b.dmean
    right = EnsembleSums()
    right += b
    right += empty
    assert right.pivot == b.pivot and right.count == 3 and right.dmean_sq == b.dmean_sq
    # discrete and continuous sums do not mix
    disc = EnsembleSums(count=1, same=np.array([1.0, 0.5]), shares={1: 0.5, -1: 0.5})
    with pytest.raises(ValueError, match="mix"):
        disc += b


def test_ensemble_correlation_consensus_and_coarsening_length():
    from odspy.pairs import EnsembleSums, coarsening_length, ensemble_correlation, group_estimate
    # the whole ensemble in consensus on one label: G = 1, length = r_max, no NaN
    cons = EnsembleSums(count=2, same=np.array([2.0, 2.0, 2.0, 2.0]), shares={1: 2.0})
    assert list(ensemble_correlation(cons)) == [1.0, 1.0, 1.0, 1.0]
    est = group_estimate({0: cons, 5: EnsembleSums(count=1, same=np.ones(4), shares={1: 1.0})})
    assert est.length == 3.0 and est.length_err == 0.0 and list(est.G_err) == [0.0] * 4
    # replicas absorbed at different labels: the ensemble shares stay mixed, G finite
    mixed = group_estimate({0: EnsembleSums(count=1, same=np.ones(4), shares={1: 1.0}),
                            1: EnsembleSums(count=1, same=np.ones(4), shares={-1: 1.0})})
    assert list(mixed.G) == [1.0, 1.0, 1.0, 1.0] and mixed.length == 3.0
    # (P_same - p2) / (1 - p2) with p2 = 0.5: the interpolated half-crossing
    s = EnsembleSums(count=1, same=np.array([1.0, 0.8, 0.7, 0.6]), shares={1: 0.5, -1: 0.5})
    G = ensemble_correlation(s)
    assert G == pytest.approx([1.0, 0.6, 0.4, 0.2])
    assert coarsening_length(G) == pytest.approx(1.5)
    assert coarsening_length(np.array([1.0, 0.9])) == 1.0 and coarsening_length(np.array([])) == 0.0
    # no non-empty group: NaN length
    assert math.isnan(group_estimate({}).length)
    assert math.isnan(group_estimate({3: EnsembleSums()}).length)


SWEEPS = {
    "voter": ("--model voter --task ensemble --sweep dims=6x6,8x8 --replicas 21 --steps 60 "
              "--threshold 0.9 --observables rho,length --seed 3"),
    "majority": ("--model majority --task ensemble --sweep dims=6x6,8x8 --replicas 20 --steps 30 "
                 "--threshold 0.9 --observables rho --seed 3"),
    "noisy-voter": ("--model noisy-voter --noise 0.001 --task ensemble --sweep dims=6x6,8x8 "
                    "--replicas 21 --steps 150 --observables rho --seed 3"),
}


@pytest.mark.parametrize("name", SWEEPS)
def test_recompute_ensemble_row_matches_driver(odsp_bin, tmp_path, name):
    prefix = _run(odsp_bin, tmp_path / "sw", SWEEPS[name])
    out = find_outputs(prefix)
    sweep = out.get("sweep")
    columns = sweep.names[1:]
    cap = float(read_config(prefix + "_config.txt")["steps"])
    for i in range(len(sweep)):
        pt = out.points[i]
        row = recompute_ensemble_row(pt.get("replicas"), pt.get("fixation"), columns, cap)
        assert list(row) == columns
        for c in columns:
            want = float(sweep[c][i])
            if c == "median_consensus_time":
                assert row[c] == want or (math.isnan(want) and math.isnan(row[c])), c
            else:
                assert row[c] == pytest.approx(want, rel=1e-12, nan_ok=True), (i, c)


def test_recompute_ensemble_row_refuses_unknown_column(odsp_bin, tmp_path):
    prefix = _run(odsp_bin, tmp_path / "sw", SWEEPS["voter"])
    pt = find_outputs(prefix).points[0]
    with pytest.raises(InputError, match="mean_magic"):
        recompute_ensemble_row(pt.get("replicas"), pt.get("fixation"), ["replicas", "mean_magic"], 60)


def test_merge_block_split_sweep(odsp_bin, tmp_path):
    """A whole sweep split into replica blocks: every point's files merged, every sweep row
    recomputed from the merged replicas."""
    full, parts = _blocks(odsp_bin, tmp_path, SWEEPS["voter"].replace(" --replicas 21", ""), [9, 12])
    out = tmp_path / "merged"
    merged = merge(out, parts)
    assert sorted(merged.points) == [0, 1]
    for i in (0, 1):
        _same_body(f"{full}_point{i}", f"{out}_point{i}", "replicas")
        _same_body(f"{full}_point{i}", f"{out}_point{i}", "fixation")
    a, b = read_table(f"{full}_sweep.csv"), read_table(f"{out}_sweep.csv")
    assert a.names == b.names and list(b["dims"]) == list(a["dims"])
    for c in a.names[1:]:
        assert b[c] == pytest.approx(a[c], rel=1e-12, nan_ok=True), c


def _copy_with_version(src, dst, commit):
    """Copy the outputs of prefix `src` to prefix `dst`, with another commit in the version line."""
    src = Path(src)
    for f in src.parent.iterdir():
        if f.name.startswith(src.name + "_"):
            text = f.read_text().splitlines(keepends=True)
            text = [("# ODSP 0.1.0, git " + commit + ", written " + ln.split(", written ", 1)[1])
                    if ln.startswith("# ODSP ") else ln for ln in text]
            (Path(dst).parent / (Path(dst).name + f.name[len(src.name):])).write_text("".join(text))
    return str(dst)


SMALL = "--model voter --dims 6x6 --task ensemble --steps 50 --seed 4"


@pytest.mark.parametrize("case", ["seed", "steps", "gap", "overlap", "version", "out"])
def test_merge_refuses_mismatched_inputs(odsp_bin, tmp_path, case):
    a = _run(odsp_bin, tmp_path / "a", SMALL + " --replicas 4")
    b_args = {
        "seed": SMALL.replace("--seed 4", "--seed 5") + " --replicas 5 --first-replica 4",
        "steps": SMALL.replace("--steps 50", "--steps 60") + " --replicas 5 --first-replica 4",
        "gap": SMALL + " --replicas 4 --first-replica 5",
        "overlap": SMALL + " --replicas 4 --first-replica 3",
        "version": SMALL + " --replicas 5 --first-replica 4",
        "out": SMALL + " --replicas 5 --first-replica 4",
    }[case]
    b = _run(odsp_bin, tmp_path / "b", b_args)
    if case == "version":
        b = _copy_with_version(b, tmp_path / "bv", "0000000")
    expect = {"seed": "seed", "steps": "steps", "gap": "0..3", "overlap": "3..6",
              "version": "0000000", "out": "output"}[case]
    out = b if case == "out" else tmp_path / "merged"
    with pytest.raises(InputError) as err:
        merge(out, [a, b])
    msg = str(err.value)
    assert expect in msg
    assert a in msg and b in msg
    assert not list(tmp_path.glob("merged_*"))   # nothing written


def test_merged_provenance(odsp_bin, tmp_path):
    full, parts = _blocks(odsp_bin, tmp_path, VOTER, [4, 6])
    out = tmp_path / "merged"
    merged = merge(out, parts)
    cfg = read_config(f"{out}_config.txt")
    assert cfg["replicas"] == "10" and "first-replica" not in cfg
    assert cfg["csv"] == str(out)
    # the single run's configuration, apart from csv and first-replica (the driver writes
    # first-replica = 0; the merge drops the key when it is 0)
    single = {k: v for k, v in read_config(f"{full}_config.txt").items() if k != "first-replica"}
    assert cfg == {**single, "csv": str(out)}
    prov = merged.provenance
    assert prov.version and prov.commit and prov.written
    assert prov.config["replicas"] == "10" and "first-replica" not in prov.config
    for f in Path(tmp_path).glob("merged_*"):
        lines = f.read_text().splitlines()
        assert lines[0].startswith("# ODSP ")
        assert lines[1] == f"# merged by odspy from: {parts[0]}, {parts[1]}", f
    # a single input: a copy, with the merged provenance line
    one = merge(tmp_path / "one", [parts[1]])
    assert one.provenance.config["first-replica"] == "4" and one.provenance.config["replicas"] == "6"
    _same_body(parts[1], tmp_path / "one", "replicas")


# ------------------------------------------------------------------ sweep points

SWEEP3 = ("--model voter --task ensemble --sweep dims=6x6,8x8,10x10 --steps 60 --threshold 0.9 "
          "--observables rho,length --seed 3")


def _points(odsp_bin, tmp_path, base, n, extra=None):
    """The full sweep and one --sweep-point job per point (`extra[i]`: more options for point i)."""
    full = _run(odsp_bin, tmp_path / "full", base)
    jobs = [_run(odsp_bin, tmp_path / f"job{i}", f"{base} --sweep-point {i} {(extra or {}).get(i, '')}")
            for i in range(n)]
    return full, jobs


def test_sweep_grid_size():
    assert sweep_grid_size({"sweep": "dims=8x8,16x16"}) == 2
    assert sweep_grid_size({"sweep": "temperature=2.1:2.4:0.05"}) == 7
    assert sweep_grid_size({"sweep": "temperature=2.1:2.4:0.05", "sweep2": "noise=0.1,0.2,0.3"}) == 21
    assert sweep_grid_size({"sweep": "dims=8x8,,16x16,"}) == 2
    assert sweep_grid_size({}) is None


def test_merge_points_equals_single_run(odsp_bin, tmp_path):
    full, jobs = _points(odsp_bin, tmp_path, SWEEP3 + " --replicas 10", 3)
    out = tmp_path / "merged"
    merged = merge(out, jobs[::-1])
    assert sorted(merged.points) == [0, 1, 2]
    assert _body(f"{out}_sweep.csv") == _body(f"{full}_sweep.csv")
    for i in range(3):
        _same_body(f"{full}_point{i}", f"{out}_point{i}", "replicas")
        _same_body(f"{full}_point{i}", f"{out}_point{i}", "fixation")
    assert "sweep-point" not in read_config(f"{out}_config.txt")
    assert not [ln for ln in Path(f"{out}_sweep.csv").read_text().splitlines()
                if ln.startswith("#   sweep-point")]


def test_merge_points_with_blocks(odsp_bin, tmp_path):
    base = SWEEP3 + " --replicas 12"
    full = _run(odsp_bin, tmp_path / "full", base)
    jobs = [_run(odsp_bin, tmp_path / "j0", base + " --sweep-point 0"),
            _run(odsp_bin, tmp_path / "j1a", SWEEP3 + " --replicas 5 --sweep-point 1"),
            _run(odsp_bin, tmp_path / "j1b",
                 SWEEP3 + " --replicas 7 --first-replica 5 --sweep-point 1"),
            _run(odsp_bin, tmp_path / "j2", base + " --sweep-point 2")]
    out = tmp_path / "merged"
    merge(out, jobs)
    for i in range(3):
        _same_body(f"{full}_point{i}", f"{out}_point{i}", "replicas")
    a, b = read_table(f"{full}_sweep.csv"), read_table(f"{out}_sweep.csv")
    assert a.names == b.names and list(b["dims"]) == list(a["dims"])
    for c in a.names[1:]:
        assert b[c] == pytest.approx(a[c], rel=1e-12, nan_ok=True), c


def test_merge_stationary_points(odsp_bin, tmp_path):
    base = ("--model ising --task stationary --sweep temperature=2.2,2.3,2.4 --dims 6x6 "
            "--replicas 2 --samples 20 --seed 3")
    full, jobs = _points(odsp_bin, tmp_path, base, 3)
    out = tmp_path / "merged"
    merged = merge(out, jobs)
    assert _body(f"{out}_sweep.csv") == _body(f"{full}_sweep.csv")
    assert len(read_table(f"{out}_sweep.csv")) == 3
    assert "sweep-point" not in read_config(f"{out}_config.txt")
    assert merged.get("sweep") is not None


def _drop_last_columns(prefix, k):
    """Rewrite the sweep table of `prefix` without its last k columns (an old driver's CSV)."""
    path = Path(f"{prefix}_sweep.csv")
    lines = [ln if ln.startswith("#") else ",".join(ln.split(",")[:-k])
             for ln in path.read_text().splitlines()]
    path.write_text("\n".join(lines) + "\n")


def test_merge_stationary_points_keep_sign_change_columns(odsp_bin, tmp_path):
    base = ("--model ising --task stationary --sweep temperature=2.2,2.3 --dims 6x6 "
            "--replicas 2 --samples 20 --seed 3")
    full, jobs = _points(odsp_bin, tmp_path, base, 2)
    merged = merge(tmp_path / "merged", jobs)
    t, ref = merged.get("sweep"), read_table(f"{full}_sweep.csv")
    assert t.names[-2:] == ["sign_changes", "sign_changes_min"] == ref.names[-2:]
    for c in ("sign_changes", "sign_changes_min"):
        assert np.asarray(t[c], float) == pytest.approx(np.asarray(ref[c], float))
    assert np.all(np.isfinite(np.asarray(t["sign_changes_min"], float)))


def test_merge_refuses_old_and_new_stationary_points(odsp_bin, tmp_path):
    """merge.py's rule for mismatched columns (_check_headers) applies: a point table written
    before the sign-change columns existed cannot be joined with one that has them."""
    base = ("--model ising --task stationary --sweep temperature=2.2,2.3 --dims 6x6 "
            "--replicas 2 --samples 20 --seed 3")
    _, jobs = _points(odsp_bin, tmp_path, base, 2)
    _drop_last_columns(jobs[0], 2)
    with pytest.raises(InputError, match="different columns") as err:
        merge(tmp_path / "m", jobs)
    assert "lacks columns the other has" in str(err.value) and "older driver" in str(err.value)
    assert not list(tmp_path.glob("m_*"))


def test_merge_single_stationary_run(odsp_bin, tmp_path):
    """A stationary run without --sweep (one job: samples, histogram, states) has nothing to
    join: its files are copied with the merged preamble; two such runs are refused."""
    base = ("--model ising --task stationary --temperature 2.3 --dims 6x6 --replicas 2 "
            "--samples 20 --save-states true --seed 3")
    run = _run(odsp_bin, tmp_path / "run", base)
    out = tmp_path / "merged"
    merged = merge(out, [run])
    for kind in ("samples", "histogram", "states"):
        _same_body(run, out, kind)
    assert read_config(f"{out}_config.txt")["csv"] == str(out)
    assert merged.get("samples") is not None and merged.get("histogram") is not None
    other = _run(odsp_bin, tmp_path / "other", base)
    with pytest.raises(InputError, match="one input"):
        merge(tmp_path / "m2", [run, other])
    assert not list(tmp_path.glob("m2_*"))


def test_merge_refuses_stationary_point_with_whole_run(odsp_bin, tmp_path):
    """A --sweep-point job and a whole run of the same stationary sweep are refused in either
    order (never one silently dropped)."""
    base = ("--model ising --task stationary --sweep temperature=2.2,2.3 --dims 6x6 "
            "--replicas 2 --samples 20 --seed 3")
    whole = _run(odsp_bin, tmp_path / "whole", base)
    point = _run(odsp_bin, tmp_path / "pt1", base + " --sweep-point 1")
    for inputs in ([point, whole], [whole, point]):
        with pytest.raises(InputError):
            merge(tmp_path / "m", inputs)
        assert not list(tmp_path.glob("m_*"))


def test_merge_points_missing_or_duplicate(odsp_bin, tmp_path):
    _, jobs = _points(odsp_bin, tmp_path, SWEEP3 + " --replicas 6", 3)
    with pytest.raises(InputError, match="point 1") as err:
        merge(tmp_path / "m", [jobs[0], jobs[2]])
    assert "missing" in str(err.value)
    twin = _run(odsp_bin, tmp_path / "twin", SWEEP3 + " --replicas 6 --sweep-point 1")
    with pytest.raises(InputError, match="point 1") as err:
        merge(tmp_path / "m", [*jobs, twin])
    assert "duplicated" in str(err.value)
    assert not list(tmp_path.glob("m_*"))


def test_merge_removes_stale_files(odsp_bin, tmp_path):
    base = VOTER + " --correlation true"
    a = _run(odsp_bin, tmp_path / "a", base + " --replicas 3")
    b = _run(odsp_bin, tmp_path / "b", base + " --replicas 3 --first-replica 3")
    out = tmp_path / "merged"
    assert (Path(f"{a}_correlation.csv")).exists()
    merge(out, [a, b])
    assert Path(f"{out}_correlation.csv").exists()
    (tmp_path / "merged_merge_report.txt").write_text("old")
    (tmp_path / "merged_notes.txt").write_text("keep")
    (tmp_path / "merged_other_replicas.csv").write_text("keep")   # another prefix's file
    plain = VOTER
    c = _run(odsp_bin, tmp_path / "c", plain + " --replicas 3")
    d = _run(odsp_bin, tmp_path / "d", plain + " --replicas 3 --first-replica 3")
    merge(out, [c, d])
    assert not Path(f"{out}_correlation.csv").exists()
    assert not (tmp_path / "merged_merge_report.txt").exists()
    assert (tmp_path / "merged_notes.txt").exists()
    assert (tmp_path / "merged_other_replicas.csv").exists()
    assert Path(f"{out}_replicas.csv").exists() and Path(f"{out}_config.txt").exists()


def test_merge_blocks_with_different_threads(odsp_bin, tmp_path):
    base = SMALL + " --replicas 4"
    a = _run(odsp_bin, tmp_path / "a", base + " --threads 1")
    b = _run(odsp_bin, tmp_path / "b",
             SMALL + " --replicas 5 --first-replica 4 --threads 3")
    full = _run(odsp_bin, tmp_path / "full", SMALL + " --replicas 9")
    merge(tmp_path / "m", [a, b])
    _same_body(full, tmp_path / "m", "replicas")


def test_merge_block_without_fixation_file(odsp_bin, tmp_path):
    # replica 0 of this run does not reach consensus within the cap, so its block writes no
    # fixation file; replica 1 does
    base = "--model voter --dims 8x8 --task ensemble --steps 100 --seed 4"
    full, parts = _blocks(odsp_bin, tmp_path, base, [1, 1, 1])
    assert not Path(f"{parts[0]}_fixation.csv").exists()
    assert Path(f"{parts[1]}_fixation.csv").exists()
    out = tmp_path / "m"
    merge(out, parts)
    _same_body(full, out, "fixation")
    _same_body(full, out, "replicas")


# ------------------------------------------------------------------ merged command line

def _command_args(path):
    """The '# command:' line of a file, split into its arguments (after 'odsp')."""
    import shlex
    line = next(ln for ln in Path(path).read_text().splitlines() if ln.startswith("# command: "))
    words = shlex.split(line[len("# command: "):])
    assert words[0] == "odsp"
    return words[1:]


def _without_csv(args):
    i = args.index("--csv")
    return args[:i] + args[i + 2:], args[i + 1]


def test_merged_command_is_the_merged_run(odsp_bin, tmp_path):
    """The merged output files' '# command:' line describes the merged run, not its first part: no
    --sweep-point, the total --replicas, no --first-replica (or the smallest start), --csv the
    merged prefix; i.e. the single run's command apart from --csv. The '# merged by odspy
    from:' line still lists the parts; odspy reads the command; merging again works."""
    full, parts = _blocks(odsp_bin, tmp_path, VOTER, [4, 6])
    out = tmp_path / "merged"
    merged = merge(out, parts)
    want, _ = _without_csv(_command_args(f"{full}_replicas.csv"))
    for f in Path(tmp_path).glob("merged_*.csv"):
        got, csv = _without_csv(_command_args(f))
        assert got == want and csv == str(out), f
    assert merged.provenance.command.startswith("odsp ") and "--first-replica" not in \
        merged.provenance.command
    # a later block alone keeps its start
    one = merge(tmp_path / "one", [parts[1]])
    args = _command_args(f"{tmp_path / 'one'}_replicas.csv")
    assert args[args.index("--first-replica") + 1] == "4" and args[args.index("--replicas") + 1] == "6"
    # sweep points (and blocks of points): no --sweep-point, total replicas
    base = SWEEP3 + " --replicas 12"
    fullp = _run(odsp_bin, tmp_path / "fullp", base)
    jobs = [_run(odsp_bin, tmp_path / "j0", base + " --sweep-point 0"),
            _run(odsp_bin, tmp_path / "j1a", SWEEP3 + " --replicas 5 --sweep-point 1"),
            _run(odsp_bin, tmp_path / "j1b", SWEEP3 + " --replicas 7 --first-replica 5 --sweep-point 1"),
            _run(odsp_bin, tmp_path / "j2", base + " --sweep-point 2")]
    outp = tmp_path / "mp"
    merge(outp, jobs)
    want, _ = _without_csv(_command_args(f"{fullp}_sweep.csv"))
    for f in Path(tmp_path).glob("mp_*.csv"):
        got, csv = _without_csv(_command_args(f))
        assert sorted(got) == sorted(want) and csv == str(outp), (f, got, want)
        assert "--sweep-point" not in got
    # a merged run merged again (e.g. into another prefix) keeps a true command
    again = merge(tmp_path / "again", [out])
    got, csv = _without_csv(_command_args(f"{tmp_path / 'again'}_replicas.csv"))
    assert got == _without_csv(_command_args(f"{full}_replicas.csv"))[0]
    assert csv == str(tmp_path / "again") and again.provenance.config["replicas"] == "10"


# ------------------------------------------------------------------ deferred minors (D1)

def test_merge_prefix_sharing_a_stem(odsp_bin, tmp_path):
    """A longer prefix that shares a stem (p1 / p10) is neither read as an input's file nor
    removed as a stale output: only files named for the exact prefix count."""
    _, jobs = _points(odsp_bin, tmp_path, SWEEP3 + " --replicas 6", 3)
    p1 = _run(odsp_bin, tmp_path / "p1", SWEEP3 + " --replicas 6 --sweep-point 1")
    p10 = _run(odsp_bin, tmp_path / "p10", SWEEP3 + " --replicas 6 --sweep-point 2")
    before = sorted(f.name for f in tmp_path.glob("p10_*"))
    assert before
    merged = merge(tmp_path / "m", [jobs[0], p1, jobs[2]])    # p1 is point 1 only
    assert sorted(merged.points) == [0, 1, 2]
    # an output prefix p1 over the inputs' folder: p10's files survive the stale clean-up
    merge(tmp_path / "p", [jobs[0], jobs[1], p10])
    merge(tmp_path / "p1x", [jobs[0], jobs[1], jobs[2]])
    out = tmp_path / "m1"
    (tmp_path / "m10_sweep.csv").write_text(Path(f"{p10}_sweep.csv").read_text())
    merge(out, jobs)
    assert (tmp_path / "m10_sweep.csv").exists()
    assert sorted(f.name for f in tmp_path.glob("p10_*")) == before


def test_merge_refuses_point_outside_the_grid(odsp_bin, tmp_path):
    """A --sweep-point beyond the sweep's grid is refused, naming the grid."""
    _, jobs = _points(odsp_bin, tmp_path, SWEEP3 + " --replicas 6", 3)
    cfg = Path(f"{jobs[2]}_config.txt")
    cfg.write_text(cfg.read_text().replace("sweep-point = 2", "sweep-point = 7")
                   .replace("sweep-point=2", "sweep-point=7"))
    assert "7" in read_config(cfg)["sweep-point"]
    with pytest.raises(InputError, match="outside the sweep"):
        merge(tmp_path / "m", jobs)
    assert not list(tmp_path.glob("m_*"))


def test_merge_refuses_ensemble_points_mixed_with_whole_run(odsp_bin, tmp_path):
    """Ensemble inputs with and without --sweep-point are refused in either order (a whole
    sweep is not merged with its points)."""
    whole = _run(odsp_bin, tmp_path / "whole", SWEEP3 + " --replicas 6")
    point = _run(odsp_bin, tmp_path / "pt", SWEEP3 + " --replicas 6 --sweep-point 1")
    for inputs in ([point, whole], [whole, point]):
        with pytest.raises(InputError, match="some inputs have a --sweep-point"):
            merge(tmp_path / "m", inputs)
        assert not list(tmp_path.glob("m_*"))
