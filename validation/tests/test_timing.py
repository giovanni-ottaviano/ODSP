"""The timing stage: throughput of every model and the rf-voter speed-up against rho."""

from __future__ import annotations

import csv
import math
import subprocess
import time
from pathlib import Path

import pytest

from validation import campaign
from validation.slurm import REPO
from validation.timing import (Window, _absorbed, _makefile_flags, _settled, _streamed_run,
                               regimes,
                               run_timing, speedup_table, stream_boundaries, switch_sweep,
                               windows)


def _catalog_models(odsp: Path) -> set[str]:
    """The model names `odsp --help models` lists ("  name: summary" lines)."""
    out = subprocess.run([str(odsp), "--help", "models"], capture_output=True, text=True,
                         check=True).stdout
    return {line.split(":")[0].strip() for line in out.splitlines()
            if line.startswith("  ") and not line.startswith("   ") and ":" in line}


def _read(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    lines = path.read_text(encoding="utf-8").splitlines()
    preamble = [l for l in lines if l.startswith("#")]
    rows = list(csv.DictReader(l for l in lines if not l.startswith("#")))
    return preamble, rows


def test_timing_quick(tmp_path, odsp_bin):
    stamp = REPO / "bin" / ".git_version"
    before = stamp.stat().st_mtime_ns if stamp.exists() else None
    path = run_timing(tmp_path, odsp_bin, quick=True)
    assert path == tmp_path / "timing.csv"
    after = stamp.stat().st_mtime_ns if stamp.exists() else None
    assert before == after, "the stage must not run make (it rewrites bin/.git_version)"
    preamble, rows = _read(path)
    text = "\n".join(preamble)
    for word in ("ODSP", "cpu", "load average", "idle", "-O2"):
        assert word in text, f"preamble lacks {word!r}:\n{text}"
    for col in ("model", "graph", "N", "sweeps", "seconds", "sweeps_per_second", "seconds_min",
                "cpu_seconds", "load_1min", "quote"):
        assert col in rows[0], col
    models = {r["model"] for r in rows}
    assert models == _catalog_models(odsp_bin), "every catalog model gets a throughput row"
    keys = [(r["model"], r["variant"], r["N"]) for r in rows]
    assert len(keys) == len(set(keys))
    assert {r["variant"] for r in rows if r["model"] == "hk"} >= {"synchronous", "ordered"}
    for r in rows:
        assert r["graph"] in ("lattice", "complete"), r
        assert int(r["sweeps"]) > 0 and int(r["N"]) > 0, r
        sps = float(r["sweeps_per_second"])
        assert math.isfinite(sps) and sps > 0, r
        assert math.isclose(sps, int(r["sweeps"]) / float(r["seconds"]), rel_tol=1e-6), r
        assert float(r["seconds_min"]) <= float(r["seconds"]) <= float(r["seconds_max"]), r
        assert float(r["cpu_seconds"]) > 0, r
    # at the quick size which regimes have labelled windows depends on the timing of the
    # writes, so the table may be short; every run's windows are kept
    lines = [l for l in (tmp_path / "timing_speedup.csv").read_text().splitlines()
             if not l.startswith("#")]
    assert {"regime", "rho_lo", "rho_hi", "speedup", "speedup_err"} <= set(lines[0].split(","))
    _, speed = _read(tmp_path / "timing_speedup.csv")
    assert {r["regime"] for r in speed} <= {"direct", "jump"}
    for model in ("voter", "rf-voter"):
        pre, ws = _read(tmp_path / "timing_runs" / f"{model}_L64_seed1_windows.csv")
        # how many writes the poller sees depends on the load, so the count is not asserted;
        # the windows that are there tile the run: contiguous, forward, within the run
        end = int(next(l for l in pre if "consensus (or cap) after" in l)
                  .split("after ")[1].split()[0])
        for a, b in zip(ws, ws[1:]):
            assert a["sweep_to"] == b["sweep_from"], (a, b)
        for w in ws:
            assert 0 <= int(w["sweep_from"]) < int(w["sweep_to"]) <= end, w
            assert float(w["seconds"]) >= 0 and 0 <= float(w["rho"]) <= 1, w
        assert {w["regime"] for w in ws} <= ({"voter"} if model == "voter" else
                                             {"direct", "mixed", "jump", "unknown"})
    for ext in ("pdf", "png"):
        assert (tmp_path / f"timing.{ext}").exists()
    assert not list(tmp_path.rglob("summary.csv")), "timings never enter summary.csv"


def test_switch_and_regimes():
    voter = [0.5, 0.3, 0.2, 0.15, 0.12, 0.09, 0.08]
    rf = [0.5, 0.3, 0.2, 0.15, 0.12, 0.10, 0.07, 0.06, 0.21, 0.1]
    assert switch_sweep(voter, rf) == 5                  # first sweep where they differ
    assert switch_sweep(voter, voter[:5]) is None        # identical as far as both go
    spans = [(0, 4), (4, 6), (6, 7), (7, 8), (8, 9)]
    # before the switch: direct; across it: mixed; after it: jump, until rho goes back
    # above 0.2 (the rf-voter may have left the jump regime: unknown from there on)
    assert regimes(spans, 5, rf, leave=0.2, enter=0.1) == [
        "direct", "mixed", "jump", "unknown", "unknown"]
    assert regimes(spans, None, rf) == ["direct"] * 5
    # a margin below 0.2 covers excursions within a sweep, between the recorded sweep ends
    assert regimes([(5, 6)], 5, rf, leave=0.2, enter=0.1, margin=0.15) == ["unknown"]
    # back in the jump regime for sure once a sweep ends below 0.1: jump from the next sweep
    rf2 = rf + [0.09, 0.08, 0.07]
    assert regimes([(8, 9), (9, 10), (10, 11), (11, 12)], 5, rf2, leave=0.2, enter=0.1) == [
        "unknown", "unknown", "jump", "jump"]


def test_sizes_seen_during_a_write_are_dropped():
    # a poll can catch the file in the middle of one buffer write: that size maps to an older
    # row of the buffer, so a size followed by another within min_gap is not a boundary
    stamps = [(1.000, 8192), (1.0101, 9000), (1.0103, 16384), (1.020, 24576), (1.0205, 24577)]
    assert _settled(stamps, min_gap=0.001) == [(1.000, 8192), (1.0103, 16384), (1.0205, 24577)]


def test_absorbed_parsing():
    assert _absorbed("x\nStopped after 12 sweeps in consensus.\n")
    assert _absorbed("Stopped after 9 sweeps, converged (no further change).\n")
    assert not _absorbed("Stopped after 9 sweeps (in consensus at this moment).\n")
    assert not _absorbed("Stopped after 9 sweeps.\n")
    assert not _absorbed("")


def test_streamed_run_fails_cleanly(tmp_path, odsp_bin):
    t0 = time.perf_counter()
    with pytest.raises(RuntimeError, match="failed"):
        _streamed_run(odsp_bin, ("--model", "no-such-model", "--csv", str(tmp_path / "x")),
                      tmp_path / "x_timeseries.csv", timeout=30)
    assert time.perf_counter() - t0 < 10


def test_makefile_flags_without_make():
    flags = _makefile_flags(REPO / "makefile")
    assert flags and "-O2" in flags and "-std=c++17" in flags and "ODSP_GIT_VERSION" not in flags


def test_windows_time_average_rho():
    # records every 10 sweeps; timings at 10, 20, 40 sweeps
    w = windows([10, 20, 40], [1.0, 1.5, 3.5], [0, 10, 20, 30, 40], [0.5, 0.4, 0.2, 0.2, 0.0])
    assert len(w) == 2
    assert w[0] == Window(rho=pytest.approx(0.3), sweeps=10, seconds=pytest.approx(0.5))
    assert w[1] == Window(rho=pytest.approx(0.15), sweeps=20, seconds=pytest.approx(2.0))


def test_stream_boundaries():
    text = b"# ODSP 0.1.0\nsweep,rho\n0,0.5\n1,0.4\n2,0.3\n3,0.25\n"
    cut1 = text.index(b"1,0.4\n") + len(b"1,0.4\n")     # flushed right after a whole row
    cut2 = text.index(b"3,0.25") + 2                      # flushed inside row 3
    chunks = [(1.0, text[:cut1]), (2.0, text[cut1:cut2]), (3.5, text[cut2:])]
    bounds, rec_s, rec_rho, comments = stream_boundaries(chunks)
    # a flush inside a row is timed at that row's sweep (it is being recorded)
    assert bounds == [(1, 1.0), (3, 2.0), (3, 3.5)]
    assert list(rec_s) == [0, 1, 2, 3] and list(rec_rho) == [0.5, 0.4, 0.3, 0.25]
    assert comments == ["# ODSP 0.1.0"]
    head = [(0.5, text[:10]), (1.0, text[10:])]           # a chunk of preamble only: no bound
    assert stream_boundaries(head)[0] == [(3, 1.0)]


def test_speedup_table_bins_by_rho():
    voter = [Window(0.30, 100, 0.10), Window(0.012, 200, 0.20)]
    rf = [Window(0.32, 100, 0.10), Window(0.015, 100, 0.02), Window(0.011, 100, 0.0)]
    rows = speedup_table(voter, rf, edges=(0.01, 0.02, 0.2, 0.4))
    assert [r["rho_lo"] for r in rows] == [0.01, 0.2]       # empty bins are left out
    low, high = rows
    assert low["speedup"] == pytest.approx((0.20 / 200) / (0.02 / 200))
    assert high["speedup"] == pytest.approx(1.0)
    assert low["rf_windows"] == 2 and low["voter_windows"] == 1
    assert math.isnan(low["speedup_err"])                 # one voter window: no spread
    only = speedup_table(voter[:1], rf[1:], edges=(0.01, 0.02, 0.2, 0.4))
    assert all(math.isnan(r["speedup"]) for r in only)   # a bin one model never visits


def _seeded(seed: int, rates: list[float]) -> list[Window]:
    return [Window(0.3, 100, 100 * r, "", seed) for r in rates]


def test_speedup_error_is_a_cluster_bootstrap_over_seeds():
    edges = (0.2, 0.4)
    voter = [w for k in (1, 2, 3) for w in _seeded(k, [1e-3] * 5)]
    # every seed has the same mix of fast and slow windows: resampling seeds changes nothing
    # (a bootstrap of independent windows would give a spread)
    same = [w for k in (1, 2, 3) for w in _seeded(k, [1e-4, 3e-4, 1e-4, 3e-4, 2e-4])]
    row = speedup_table(voter, same, edges)[0]
    assert row["speedup"] == pytest.approx(5.0) and row["speedup_err"] == pytest.approx(0, abs=1e-12)
    # seeds that differ give a spread
    differ = [w for k in (1, 2, 3) for w in _seeded(k, [k * 1e-4] * 5)]
    row = speedup_table(voter, differ, edges)[0]
    assert row["speedup_err"] > 0.1 * row["speedup"]
    # no error from a single seed, or from fewer than 5 windows of either model
    assert math.isnan(speedup_table(voter, _seeded(1, [1e-4] * 9), edges)[0]["speedup_err"])
    few = _seeded(1, [1e-4, 2e-4]) + _seeded(2, [1e-4, 2e-4])
    assert math.isnan(speedup_table(voter, few, edges)[0]["speedup_err"])


def test_campaign_timing_stage(tmp_path, monkeypatch):
    calls = []

    def fake(out_dir, odsp, quick=False):
        calls.append((Path(out_dir), Path(odsp), quick))
        return Path(out_dir) / "timing.csv"

    monkeypatch.setattr(campaign, "run_timing", fake)
    assert campaign.main(["timing", "--quick", "--root", str(tmp_path), "--odsp", "/x/odsp"]) == 0
    assert calls == [(tmp_path.resolve(), Path("/x/odsp"), True)]
    with pytest.raises(SystemExit):              # the other stages still need --scale
        campaign.main(["list"])


def test_quick_throughput_survives_a_startup_stall(monkeypatch):
    """The quick plan takes the fastest of >= 2 start-up runs, so one stalled start-up (here
    longer than the timed run itself) cannot make wall(n + 1) - wall(1) <= 0; the full plan
    keeps its single start-up run (what it measures is unchanged)."""
    import validation.timing as timing

    assert timing.QUICK.startup_runs >= 2 and timing.FULL.startup_runs == 1
    calls = {"start": 0}

    def fake(odsp, args, timeout=0.0):
        if args[args.index("--steps") + 1] == "1":
            calls["start"] += 1
            return (0.9 if calls["start"] % 2 else 0.05), 0.05, ""     # every other one stalls
        return 0.4, 0.4, "Stopped after 2 sweeps.\n"

    monkeypatch.setattr(timing, "_timed", fake)
    rows = timing.measure_throughput(Path("odsp"), timing.QUICK, log=lambda m: None)
    assert rows and all(r["seconds"] == pytest.approx(0.35) for r in rows)
    assert calls["start"] == timing.QUICK.startup_runs * sum(r["repeats"] for r in rows)
    # sized for >= ~0.3 s of timed work per row (the reason for the larger quick counts):
    # never fewer sweeps than the full plan's 64^2 rows, on a lattice 4x smaller
    for (model, variant, side), n in timing.QUICK.sweeps.items():
        assert n >= timing.FULL.sweeps[(model, variant, 64)], (model, variant)


def test_jump_thresholds_match_the_cpp_defaults():
    """The window labelling (regimes) and the speed-up bins use the rf-voter's regime
    thresholds: they must be RejectionFreeVoterModel's compiled defaults, so a retune of the
    header cannot silently desynchronise them."""
    import re

    import validation.timing as timing

    text = (REPO / "include" / "RejectionFreeVoterModel.hpp").read_text(encoding="utf-8")
    found = dict(re.findall(r"static\s+constexpr\s+double\s+(ENTER_JUMP_BELOW|LEAVE_JUMP_ABOVE)"
                            r"\s*=\s*([0-9.eE+-]+)\s*;", text))
    assert set(found) == {"ENTER_JUMP_BELOW", "LEAVE_JUMP_ABOVE"}
    assert timing.ENTER_JUMP == float(found["ENTER_JUMP_BELOW"])
    assert timing.LEAVE_JUMP == float(found["LEAVE_JUMP_ABOVE"])


def test_full_speedup_bins_have_an_edge_at_the_entry_threshold():
    """The full plan's rho bins have an edge at ENTER_JUMP: the rf-voter's jump windows begin
    there on the descent, so no bin mixes its direct and jump windows across it; the edges are
    strictly increasing from 0 to 1."""
    import validation.timing as timing

    edges = timing.FULL.edges
    assert timing.ENTER_JUMP in edges and timing.LEAVE_JUMP in edges
    assert edges[0] == 0.0 and edges[-1] == 1.0
    assert all(a < b for a, b in zip(edges[:-1], edges[1:]))
    # the short 64^2 rf-voter row is repeated as often as the voter row it mirrors
    assert (timing.FULL.more_repeats[("rf-voter", "default", 64)]
            == timing.FULL.more_repeats[("voter", "default", 64)])
