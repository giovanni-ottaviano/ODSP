"""Tests of the validation-campaign framework (split, local runner, merge, analyse, SLURM
arrays, summary) on the fake voter model of fake_model.py."""

from __future__ import annotations

import csv
import math
import os
import stat
import subprocess
import sys
from pathlib import Path

import pytest

from odspy import find_outputs

import validation.models
from validation import campaign
from validation.core import Check, Run, merged_prefix, split
from validation.report import write_summary
from validation.runner import is_done, run_jobs
from validation.slurm import read_conf, write_arrays

from . import fake_model


def opt(args: tuple[str, ...], key: str) -> str | None:
    """The value after `key` in an argument list (None when absent)."""
    return args[args.index(key) + 1] if key in args else None


def summary_rows(scale_root: Path) -> list[dict[str, str]]:
    with open(scale_root / "summary.csv", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


@pytest.fixture
def models(monkeypatch):
    """Replace the model registry by the given models for one test."""
    def use(*mods) -> None:
        monkeypatch.setattr(validation.models, "MODELS", {m.NAME: m for m in mods})
    return use


def run_campaign(stage: str, root: Path, odsp: Path, *extra: str) -> int:
    return campaign.main([stage, "--scale", "smoke", "--root", str(root), "--odsp", str(odsp),
                          *extra])


def test_split_points_and_blocks(tmp_path):
    runs = {r.name: r for r in fake_model.runs("smoke")}
    points = split("fake", runs["sweep"], tmp_path)
    assert [opt(j.args, "--sweep-point") for j in points] == ["0", "1", "2"]
    for i, j in enumerate(points):
        assert j.model == "fake" and j.run == "sweep" and j.threads == 1
        assert j.prefix == tmp_path / "fake" / "parts" / "sweep" / f"p{i}_b0"
        assert opt(j.args, "--csv") == str(j.prefix)
        assert opt(j.args, "--seed") == "1" and opt(j.args, "--threads") == "1"
        assert "--first-replica" not in j.args
    blocks = split("fake", runs["ens"], tmp_path)
    assert [(opt(j.args, "--replicas"), opt(j.args, "--first-replica")) for j in blocks] == [
        ("3", "0"), ("3", "3"), ("1", "6")]
    for j in blocks:
        assert j.args.count("--replicas") == 1 and "--sweep-point" not in j.args
        assert opt(j.args, "--seed") == "2"
    assert [j.prefix.name for j in blocks] == ["p0_b0", "p0_b3", "p0_b6"]
    assert merged_prefix(tmp_path, "fake", "ens") == tmp_path / "fake" / "ens"
    # models never pass what split sets, and block needs an ensemble
    with pytest.raises(ValueError, match="--seed"):
        split("fake", Run("x", ("--model", "voter", "--seed", "3"), seed=1), tmp_path)
    with pytest.raises(ValueError, match="ensemble"):
        split("fake", Run("x", ("--model", "voter", "--replicas", "4"), seed=1, block=2), tmp_path)


def test_run_merge_analyse_end_to_end(tmp_path, odsp_bin, models):
    models(fake_model)
    assert run_campaign("run", tmp_path, odsp_bin) == 0
    scale_root = tmp_path / "smoke"
    rows = summary_rows(scale_root)
    assert len(rows) == 1 and rows[0]["model"] == "fake" and rows[0]["check"] == "fake.exit"
    sweep = find_outputs(merged_prefix(scale_root, "fake", "sweep"))
    assert len(sweep.get("sweep")) == 3 and sorted(sweep.points) == [0, 1, 2]
    ens = find_outputs(merged_prefix(scale_root, "fake", "ens"))
    assert list(ens.get("replicas")["replica"]) == list(range(7))
    assert (scale_root / "summary.md").exists() and (scale_root / "log.txt").exists()


def test_rerun_skips_done_and_redoes_partial(tmp_path, odsp_bin, models):
    models(fake_model)
    assert run_campaign("run", tmp_path, odsp_bin) == 0
    scale_root = tmp_path / "smoke"
    jobs = [j for r in fake_model.runs("smoke") for j in split("fake", r, scale_root)]
    redo = jobs[4]                     # the second replica block of the ensemble
    others = [p for j in jobs if j is not redo
              for p in j.prefix.parent.glob(j.prefix.name + "[._]*")]
    before = {p: p.stat().st_mtime_ns for p in others}
    Path(f"{redo.prefix}.done").unlink()
    Path(f"{redo.prefix}_replicas.csv").write_text("garbage\n1,2\n")
    assert not is_done(redo)
    assert run_campaign("run", tmp_path, odsp_bin) == 0
    assert is_done(redo)
    assert {p: p.stat().st_mtime_ns for p in others} == before   # nothing else was rerun
    log = (scale_root / "log.txt").read_text()
    assert "1 job(s) to run" in log
    ens = find_outputs(merged_prefix(scale_root, "fake", "ens"))
    assert list(ens.get("replicas")["replica"]) == list(range(7))
    assert len(summary_rows(scale_root)) == 1


def test_failed_job_is_reported_and_skipped(tmp_path, odsp_bin, models):
    broken = fake_model.make_model("broken", bad=True)
    models(fake_model, broken)
    assert run_campaign("run", tmp_path, odsp_bin) != 0
    scale_root = tmp_path / "smoke"
    log = (scale_root / "log.txt").read_text()
    bad_job = split("broken", broken.runs("smoke")[0], scale_root)[0]
    assert str(bad_job.prefix) in log and "FAILED" in log
    assert not is_done(bad_job)
    # the other runs finished and merged, the broken model's analysis was skipped
    assert len(find_outputs(merged_prefix(scale_root, "broken", "ens")).get("replicas")) == 7
    assert len(find_outputs(merged_prefix(scale_root, "fake", "sweep")).get("sweep")) == 3
    rows = summary_rows(scale_root)
    assert [r["model"] for r in rows] == ["fake"]
    assert "skipped broken" in log


def test_analyse_with_missing_runs(tmp_path, odsp_bin, models):
    models(fake_model, fake_model.make_model("fake2"))
    assert run_campaign("run", tmp_path, odsp_bin) == 0
    scale_root = tmp_path / "smoke"
    assert len(summary_rows(scale_root)) == 2
    part = scale_root / "fake2" / "parts" / "ens"
    for f in part.glob("p0_b3[._]*"):
        f.unlink()
    assert run_campaign("analyse", tmp_path, odsp_bin) != 0
    rows = summary_rows(scale_root)
    assert [r["check"] for r in rows] == ["fake.exit"]
    log = (scale_root / "log.txt").read_text()
    assert "skipped fake2" in log and "ens" in log.split("skipped fake2", 1)[1].splitlines()[0]


CONF = {"partition": "short", "account": "proj42", "time": "01:00:00", "mem": "2G",
        "max_concurrent": "50", "setup": "module load gcc/12"}


def test_slurm_arrays(tmp_path, odsp_bin, models):
    from validation.runner import job_key
    sweep = Run("a", ("--model", "voter", "--graph", "complete", "--task", "ensemble",
                      "--replicas", "2", "--sweep", "n=10,20,30"), seed=1)
    ens = Run("b", ("--model", "voter", "--graph", "complete", "--n", "20", "--task", "ensemble",
                    "--replicas", "7"), seed=2, threads=4, block=3)
    jobs = split("m", sweep, tmp_path) + split("m", ens, tmp_path)
    out = tmp_path / "slurm"
    scripts = write_arrays(jobs, CONF, out)
    assert sorted(p.name for p in scripts) == ["array_t1.sbatch", "array_t4.sbatch"]
    text = (out / "array_t4.sbatch").read_text()
    for needle in ("--cpus-per-task=4", "--partition=short", "--account=proj42", "--time=01:00:00",
                   "--mem=2G", "--array=1-3%50", "module load gcc/12",
                   'sed -n "${SLURM_ARRAY_TASK_ID}p"'):
        assert needle in text, needle
    assert "jobs_t4.txt" not in text    # self-contained: the list file is only a copy
    assert "--cpus-per-task=1" in (out / "array_t1.sbatch").read_text()
    for t, js in ((1, jobs[:3]), (4, jobs[3:])):
        lines = (out / f"jobs_t{t}.txt").read_text().splitlines()
        assert len(lines) == len(js)
        script = (out / f"array_t{t}.sbatch").read_text()
        for line, j in zip(lines, js):
            # done-guard, then the job from the repository, marked done on success
            assert line.startswith(f'[ "$(head -n 1 {j.prefix}.done 2>/dev/null)" = '
                                   f'{job_key(j)} ] || {{ cd ') and " && bin/odsp " in line
            assert f"> {j.prefix}.done; }}" in line
            assert line in script.splitlines()      # the script carries its own job list
    with pytest.raises(FileNotFoundError, match="slurm.conf.example"):
        read_conf(tmp_path / "missing.conf")
    # the command: reads the conf, writes the arrays of the jobs not done
    conf = tmp_path / "slurm.conf"
    conf.write_text("# test\n" + "".join(f"{k} = {v}\n" for k, v in CONF.items()))
    models(fake_model)
    assert run_campaign("slurm", tmp_path, odsp_bin, "--conf", str(conf)) == 0
    lines = (tmp_path / "smoke" / "slurm" / "jobs_t1.txt").read_text().splitlines()
    assert len(lines) == 6
    assert run_campaign("slurm", tmp_path, odsp_bin, "--conf", str(tmp_path / "nope")) != 0


def resolve(script: Path, task: int | None) -> tuple[int, str]:
    """Run an array script as SLURM would for one task id, with every job already done (so
    the done-guard makes the job a no-op): the exit status and the job line it picked."""
    env = {k: v for k, v in os.environ.items() if k != "SLURM_ARRAY_TASK_ID"}
    if task is not None:
        env["SLURM_ARRAY_TASK_ID"] = str(task)
    p = subprocess.run(["bash", str(script)], env=env, capture_output=True, text=True)
    return p.returncode, p.stdout.strip()


def test_slurm_chunks_and_stable_scripts(tmp_path):
    from validation.runner import job_key, write_marker
    run = Run("s", ("--model", "voter", "--graph", "complete", "--task", "ensemble",
                    "--replicas", "2", "--sweep", "n=10,11,12,13,14,15,16"), seed=1)
    jobs = split("m", run, tmp_path / "res")
    for j in jobs:                      # done: the scripts only print what they would run
        j.prefix.parent.mkdir(parents=True, exist_ok=True)
        write_marker(j)
    conf = dict(CONF, max_array_size="3", setup="")
    out = tmp_path / "slurm"
    scripts = write_arrays(jobs, conf, out)
    assert [p.name for p in scripts] == ["array_t1_1.sbatch", "array_t1_2.sbatch",
                                         "array_t1_3.sbatch"]
    sizes = [3, 3, 1]
    resolved: dict[Path, list[str]] = {}
    for s, n in zip(scripts, sizes):
        assert f"--array=1-{n}%50" in s.read_text()
        resolved[s] = []
        for task in range(1, n + 1):
            rc, line = resolve(s, task)
            assert rc == 0, line
            resolved[s].append(line)
        assert resolve(s, n + 1)[0] != 0        # out of range fails loudly
        assert resolve(s, 0)[0] != 0
        assert resolve(s, None)[0] != 0         # not an array task
    lines = [l for ls in resolved.values() for l in ls]
    expected = [f'[ "$(head -n 1 {j.prefix}.done 2>/dev/null)" = {job_key(j)} ] || {{ cd '
                for j in jobs]
    assert len(lines) == len(jobs) and all(l.startswith(e) for l, e in zip(lines, expected))
    # a later call (fewer jobs left) must not change what the submitted scripts run: sbatch
    # keeps a copy of the script, so the copy taken now must still resolve the same way
    kept = tmp_path / "submitted"
    kept.mkdir()
    copies = {s: kept / s.name for s in scripts}
    for s, c in copies.items():
        c.write_text(s.read_text())
    later = write_arrays(jobs[4:], conf, out)
    assert [p.name for p in later] == ["array_t1.sbatch"]
    for s, c in copies.items():
        assert [resolve(c, t)[1] for t in range(1, len(resolved[s]) + 1)] == resolved[s]
    # max_array_size is optional (default 1000) and must be a positive integer
    path = tmp_path / "c.conf"
    path.write_text("".join(f"{k} = {v}\n" for k, v in CONF.items()))
    assert read_conf(path).get("max_array_size", "1000") == "1000"
    path.write_text(path.read_text() + "max_array_size = 0\n")
    with pytest.raises(ValueError, match="max_array_size"):
        read_conf(path)


def test_threads_budget(tmp_path, odsp_bin):
    times = tmp_path / "times"
    times.mkdir()
    wrapper = tmp_path / "odsp_wrapper"
    wrapper.write_text(f"""#!{sys.executable}
import os, subprocess, sys, time
start = time.monotonic()
rc = subprocess.call([{str(odsp_bin)!r}] + sys.argv[1:], stdout=subprocess.DEVNULL)
time.sleep(0.4)
with open(os.path.join({str(times)!r}, str(os.getpid())), "w") as f:
    f.write(f"{{start}} {{time.monotonic()}}")
sys.exit(rc)
""")
    wrapper.chmod(wrapper.stat().st_mode | stat.S_IXUSR)
    run = Run("s", ("--model", "voter", "--graph", "complete", "--task", "ensemble",
                    "--replicas", "2", "--sweep", "n=10,12,14,16,18"), seed=1, threads=2)
    jobs = split("m", run, tmp_path)
    assert run_jobs(jobs, 4, wrapper) == []
    assert all(is_done(j) for j in jobs)
    spans = [tuple(map(float, f.read_text().split())) for f in times.iterdir()]
    assert len(spans) == 5
    events = sorted([(s, 1) for s, _ in spans] + [(e, -1) for _, e in spans])
    running = peak = 0
    for _, d in events:
        running += d
        peak = max(peak, running)
    assert peak == 2


def test_summary_sigma(tmp_path):
    c = Check(model="m", check="m.x", quantity="x", measured=1.1, error=0.05, predicted=1.0,
              predicted_error=0.0, source="src", sizes="N=10", statistics="100 replicas",
              warnings=["a | b"], figure=None)
    assert c.sigma == pytest.approx(2.0)
    write_summary([c], tmp_path)
    rows = summary_rows(tmp_path)
    assert len(rows) == 1 and float(rows[0]["sigma"]) == pytest.approx(2.0)
    table = [l for l in (tmp_path / "summary.md").read_text().splitlines() if l.startswith("|")]
    assert len(table) == 3             # header, separator, one row


def test_one_sided_checks(tmp_path):
    def chk(measured, one_sided):
        return Check(model="m", check=f"m.{one_sided}{measured}", quantity="b", measured=measured,
                     error=0.1, predicted=0.0, predicted_error=0.0, source="src", sizes="L=8",
                     statistics="-", one_sided=one_sided)
    passed, failed, two = chk(-0.8, "below"), chk(0.1, "below"), chk(-0.8, None)
    assert not passed.flagged and failed.flagged and two.flagged     # sigma -8, +1, -8
    assert chk(-0.25, "below").flagged                               # sigma -2.5: not significant
    with pytest.raises(ValueError):
        chk(0.0, "above")
    write_summary([passed, failed, two], tmp_path)
    rows = {r["check"]: r for r in summary_rows(tmp_path)}
    assert rows[passed.check]["one_sided"] == "below" and rows[two.check]["one_sided"] == ""
    main, _, qualitative = (tmp_path / "summary.md").read_text().partition(
        "## Qualitative (one-sided) checks")
    md = {l.split("|")[2].strip(): l for l in qualitative.splitlines() if l.startswith("| m |")}
    assert set(md) == {passed.check, failed.check}               # the one-sided block
    assert " !" not in md[passed.check] and " !" in md[failed.check]
    two_row = next(l for l in main.splitlines() if l.startswith(f"| m | {two.check} |"))
    assert " !" in two_row


# --- R16: Student-t significance --------------------------------------------------------------

def check(measured: float, *, error: float = 1.0, dof: float | None = None,
          one_sided: str | None = None, name: str | None = None) -> Check:
    extra = {} if dof is None else {"dof": dof}
    return Check(model="m", check=name or f"m.x{measured}_{dof}_{one_sided}", quantity="x",
                 measured=measured, error=error, predicted=0.0, predicted_error=0.0, source="src",
                 sizes="L=8", statistics="-", one_sided=one_sided, **extra)


def test_student_t_p_value_and_flag():
    from scipy import stats
    # default: Gaussian errors (binomial / many replicas), dof = infinity
    c = check(2.5)
    assert c.dof == float("inf")
    assert c.p == pytest.approx(2 * stats.norm.sf(2.5))
    assert c.p_threshold == pytest.approx(2 * stats.norm.sf(3.0))          # 0.0027
    assert c.p_threshold == pytest.approx(0.0027, abs=1e-4)
    assert not c.flagged
    # 3.18 sigma: flagged as Gaussian, not with the 7 dof of 8 chains (t7: p ~ 0.016)
    assert check(3.18).flagged
    t = check(3.18, dof=7)
    assert t.p == pytest.approx(2 * stats.t.sf(3.18, 7))
    assert t.p > t.p_threshold and not t.flagged
    assert check(-6.0, dof=7).flagged                                       # p ~ 5e-4
    assert check(0.0, dof=7).p == pytest.approx(1.0)
    with pytest.raises(ValueError, match="dof"):
        check(1.0, dof=0)
    # one-sided ("below"): H0 measured >= predicted, p = P(T <= sigma), flagged when not small
    o = check(-8.0, one_sided="below")
    assert o.p == pytest.approx(stats.norm.cdf(-8.0)) and not o.flagged
    assert o.p_threshold == pytest.approx(stats.norm.sf(3.0))              # 0.00135
    assert check(-2.5, one_sided="below").flagged
    assert check(1.0, one_sided="below").flagged
    w = check(-4.0, dof=5, one_sided="below")
    assert w.p == pytest.approx(stats.t.cdf(-4.0, 5)) and w.flagged        # p ~ 0.005
    # the tolerance keeps its meaning: the Gaussian-equivalent sigma of the threshold
    loose = Check(**{**check(3.5).__dict__, "tolerance_sigma": 4.0})
    assert loose.p_threshold == pytest.approx(2 * stats.norm.sf(4.0)) and not loose.flagged


def test_summary_dof_p_and_one_sided_block(tmp_path):
    rows_in = [check(3.18, name="m.gauss"), check(3.18, dof=7, name="m.chains"),
               check(-8.0, one_sided="below", name="m.below_ok"),
               check(-1.0, dof=9, one_sided="below", name="m.below_bad")]
    write_summary(rows_in, tmp_path)
    rows = {r["check"]: r for r in summary_rows(tmp_path)}
    assert set(rows) == {c.check for c in rows_in}
    assert rows["m.gauss"]["dof"] == "inf" and float(rows["m.chains"]["dof"]) == 7
    for c in rows_in:
        assert float(rows[c.check]["p"]) == pytest.approx(c.p)
    text = (tmp_path / "summary.md").read_text()
    main, _, qualitative = text.partition("## Qualitative (one-sided) checks")
    assert qualitative, "no separate block for the one-sided checks"
    # the caption explains sigma, dof, p and the threshold
    for needle in ("dof", "Student", "p <", "0.0027"):
        assert needle in main, needle
    head = next(l for l in main.splitlines() if l.startswith("| model"))
    assert "| dof |" in head and "| p |" in head

    def row(block: str, name: str) -> str:
        return next(l for l in block.splitlines() if l.startswith(f"| m | {name} |"))

    assert " !" in row(main, "m.gauss") and " !" not in row(main, "m.chains")
    assert "| 7 |" in row(main, "m.chains") and "| ∞ |" in row(main, "m.gauss")
    assert "m.below_ok" not in main and "m.below_bad" not in main
    assert "m.gauss" not in qualitative
    qhead = next(l for l in qualitative.splitlines() if l.startswith("| model"))
    assert "one-sided p" in qhead and "| dof |" in qhead
    assert " !" in row(qualitative, "m.below_bad") and " !" not in row(qualitative, "m.below_ok")
    assert "| 9 |" in row(qualitative, "m.below_bad")
    assert "H0" in qualitative


def test_stored_checks_keep_dof(tmp_path, odsp_bin, models):
    models(fake_model)
    assert run_campaign("run", tmp_path, odsp_bin) == 0
    (row,) = summary_rows(tmp_path / "smoke")
    assert row["dof"] == "inf" and 0 <= float(row["p"]) <= 1


# --- done markers record the job's arguments ---------------------------------------------------

def test_done_marker_records_the_arguments(tmp_path, odsp_bin, models, capsys):
    from validation.runner import done_marker, is_stale, job_key, wall_seconds
    models(fake_model)
    assert run_campaign("run", tmp_path, odsp_bin) == 0
    scale_root = tmp_path / "smoke"
    jobs = [j for r in fake_model.runs("smoke") for j in split("fake", r, scale_root)]
    for j in jobs:
        lines = done_marker(j).read_text().splitlines()
        assert lines[0] == job_key(j)
        assert lines[2].startswith("wall_seconds ") and float(lines[2].split()[1]) >= 0
        assert is_done(j) and not is_stale(j)
    assert all(wall_seconds(j) is not None for j in jobs)
    # the key covers the arguments, not where the results live (--csv)
    moved = split("fake", fake_model.runs("smoke")[0], tmp_path / "elsewhere")[0]
    assert job_key(moved) == job_key(jobs[0])
    changed = Run("sweep", fake_model.runs("smoke")[0].args, seed=99)
    assert job_key(split("fake", changed, scale_root)[0]) != job_key(jobs[0])
    # a marker without the key (an older campaign) or with another key is stale, not done
    done_marker(jobs[0]).write_text("")
    assert not is_done(jobs[0]) and is_stale(jobs[0])
    # a model whose run arguments changed: those jobs rerun, `status` shows them as stale
    edited = fake_model.make_model("fake")
    base = edited.runs

    def runs(scale: str) -> list[Run]:
        out = base(scale)
        return [Run(r.name, r.args, seed=7, threads=r.threads, block=r.block)
                if r.name == "sweep" else r for r in out]

    edited.runs = runs
    models(edited)
    capsys.readouterr()
    assert run_campaign("status", tmp_path, odsp_bin) == 0
    out = capsys.readouterr().out
    assert "sweep: 0/3 job(s) done, 3 stale (arguments changed, or marker written before job keys)" in out
    assert "ens: 3/3 job(s) done" in out
    assert run_campaign("run", tmp_path, odsp_bin) == 0
    log = (scale_root / "log.txt").read_text().splitlines()
    assert any("3 job(s) to run (3 stale), 3 already done" in l for l in log)
    new = split("fake", runs("smoke")[0], scale_root)
    assert all(is_done(j) for j in new)


def test_slurm_job_line_writes_the_key(tmp_path, odsp_bin):
    from validation.runner import is_done, job_key, wall_seconds
    from validation.slurm import job_line
    run = Run("s", ("--model", "voter", "--graph", "complete", "--task", "ensemble",
                    "--replicas", "2", "--n", "10"), seed=1)
    (job,) = split("m", run, tmp_path)
    job.prefix.parent.mkdir(parents=True)
    line = job_line(job)
    assert job_key(job) in line
    subprocess.run(["bash", "-c", line], check=True, capture_output=True)
    assert is_done(job) and wall_seconds(job) is not None     # as the local runner writes it
    first = Path(f"{job.prefix}.done").stat().st_mtime_ns
    subprocess.run(["bash", "-c", line], check=True, capture_output=True)   # done: skipped
    assert Path(f"{job.prefix}.done").stat().st_mtime_ns == first


# --- SLURM time classes ------------------------------------------------------------------------

def test_slurm_time_parsing():
    from validation.slurm import slurm_hours
    assert slurm_hours("90") == pytest.approx(1.5)                 # minutes
    assert slurm_hours("30:00") == pytest.approx(0.5)              # minutes:seconds
    assert slurm_hours("04:00:00") == pytest.approx(4.0)
    assert slurm_hours("2-00:00:00") == pytest.approx(48.0)
    assert slurm_hours("1-12") == pytest.approx(36.0)              # days-hours
    assert slurm_hours("1-01:30") == pytest.approx(25.5)           # days-hours:minutes
    assert slurm_hours("UNLIMITED") == float("inf")
    for bad in ("", "abc", "1:2:3:4", "-5", "1-"):
        with pytest.raises(ValueError):
            slurm_hours(bad)


def test_run_hours_per_point():
    run = Run("s", ("--model", "voter", "--graph", "complete", "--task", "ensemble",
                    "--replicas", "4", "--sweep", "n=10,20,30"), seed=1, block=2,
              hours=(0.1, 0.2, 3.0), worst_hours=5.0)
    jobs = split("m", run, Path("/tmp/x"))
    assert [j.hours for j in jobs] == [0.1, 0.1, 0.2, 0.2, 3.0, 3.0]
    assert all(j.worst_hours == 5.0 for j in jobs)
    one = split("m", Run("t", run.args, seed=1, hours=0.5), Path("/tmp/x"))
    assert [(j.hours, j.worst_hours) for j in one] == [(0.5, 0.5)] * 3
    none = split("m", Run("u", run.args, seed=1), Path("/tmp/x"))
    assert all(j.hours is None and j.worst_hours is None for j in none)
    with pytest.raises(ValueError, match="hours"):
        split("m", Run("v", run.args, seed=1, hours=(0.1, 0.2)), Path("/tmp/x"))


def test_slurm_time_classes(tmp_path, odsp_bin, models):
    from validation.slurm import job_class
    short = Run("a", ("--model", "voter", "--graph", "complete", "--task", "ensemble",
                      "--replicas", "2", "--sweep", "n=10,20,30"), seed=1, hours=0.2)
    mixed = Run("b", ("--model", "voter", "--graph", "complete", "--task", "ensemble",
                      "--replicas", "2", "--sweep", "n=10,20"), seed=2, threads=4,
                hours=(0.5, 3.0))
    tail = Run("c", ("--model", "voter", "--graph", "complete", "--n", "20", "--task",
                     "ensemble", "--replicas", "4"), seed=3, threads=4, block=2, hours=0.3,
               worst_hours=6.0)
    unknown = Run("d", ("--model", "voter", "--graph", "complete", "--n", "20", "--task",
                        "ensemble", "--replicas", "2"), seed=4)
    jobs = [j for r in (short, mixed, tail, unknown) for j in split("m", r, tmp_path)]
    conf = dict(CONF, time="04:00:00", time_long="2-00:00:00", long_hours="1")
    # the class follows the worst-case estimate when there is one, else the expected one;
    # a job without an estimate is in the default class
    assert [job_class(j, conf) for j in jobs] == (["default"] * 3 + ["default", "long"]
                                                  + ["long"] * 2 + ["default"])
    out = tmp_path / "slurm"
    scripts = write_arrays(jobs, conf, out)
    assert sorted(p.name for p in scripts) == ["array_long_t4.sbatch", "array_t1.sbatch",
                                               "array_t4.sbatch"]
    longs = (out / "array_long_t4.sbatch").read_text()
    assert "--time=2-00:00:00" in longs and "--array=1-3%50" in longs
    assert "--job-name=odsp-long-t4" in longs
    assert len((out / "jobs_long_t4.txt").read_text().splitlines()) == 3
    assert "--time=04:00:00" in (out / "array_t4.sbatch").read_text()
    assert len((out / "jobs_t1.txt").read_text().splitlines()) == 4
    # without time_long every job is in the default class (one limit for all, as before)
    plain = dict(CONF)
    assert all(job_class(j, plain) == "default" for j in jobs)
    assert sorted(p.name for p in write_arrays(jobs, plain, out)) == ["array_t1.sbatch",
                                                                       "array_t4.sbatch"]
    assert not (out / "array_long_t4.sbatch").exists()          # an earlier call's arrays go
    # read_conf: time_long and long_hours are optional, checked when given
    path = tmp_path / "c.conf"
    path.write_text("".join(f"{k} = {v}\n" for k, v in conf.items()))
    assert read_conf(path)["time_long"] == "2-00:00:00"
    path.write_text("".join(f"{k} = {v}\n" for k, v in dict(conf, long_hours="x").items()))
    with pytest.raises(ValueError, match="long_hours"):
        read_conf(path)
    path.write_text("".join(f"{k} = {v}\n" for k, v in dict(conf, time_long="soon").items()))
    with pytest.raises(ValueError, match="time_long"):
        read_conf(path)
    # the command reports per array: class, jobs, threads, limit and the estimated CPU-h, and
    # warns when an estimate exceeds its class's limit
    fake = fake_model.make_model("fake")
    fake.runs = lambda scale: [short, tail, Run("e", unknown.args, seed=5, hours=60.0)]
    models(fake)
    path.write_text("".join(f"{k} = {v}\n" for k, v in conf.items()))
    assert run_campaign("slurm", tmp_path, odsp_bin, "--conf", str(path)) == 0
    log = (tmp_path / "smoke" / "log.txt").read_text()
    assert "array_long_t4.sbatch: 2 job(s) x 4 thread(s), class long, time 2-00:00:00" in log
    assert "array_t1.sbatch: 3 job(s) x 1 thread(s), class default, time 04:00:00" in log
    warning = next(l for l in log.splitlines() if "WARNING array_" in l)   # 60 h > 2 days
    assert "array_long_t1.sbatch" in warning and "60" in warning
    assert "estimated CPU-h" in log


# --- R17: every crossing / threshold row carries the drift and the residual-shift caveat ------

def test_crossing_rows_are_audited_in_every_smoke_test():
    """Every crossing row is named in smoke.CROSSING_CHECKS (run_smoke asserts the drift and
    the caveat on each), and every one of them is a check of some model's smoke test."""
    import importlib
    from .smoke import CROSSING_CHECKS
    assert set(CROSSING_CHECKS) == {"ising.tc", "potts.tc", "mv.qc", "qvoter.pc_q3",
                                    "qvoter.pc_q4", "deffuant.threshold", "hk.threshold",
                                    "majority.stripes", "ising.binder", "mv.binder"}
    named = set()
    for mod in ("ising", "potts", "majorityvote", "qvoter", "boundedconfidence", "majority"):
        m = importlib.import_module(f"validation.tests.test_models_{mod}")
        named |= set(getattr(m, "CHECKS", []))
    assert set(CROSSING_CHECKS) <= named


def test_crossing_rows_in_the_small_summary():
    """The R17 audit on the small-scale summary, when one exists (it is not tracked)."""
    from validation.campaign import DEFAULT_ROOT
    from .smoke import CROSSING_CHECKS, assert_crossing_row, is_crossing_quantity
    path = DEFAULT_ROOT / "small" / "summary.csv"
    if not path.exists():
        pytest.skip("no small-scale summary (run the small scale first)")
    rows = {r["check"]: r for r in summary_rows(path.parent)}
    missing = [c for c in CROSSING_CHECKS if c not in rows]
    assert not missing, f"crossing rows missing from {path}: {missing}"
    # every row whose quantity is a crossing or a threshold is in the list (the list is not
    # just checked against itself), and each carries the drift and the caveat
    found = {name for name, r in rows.items() if is_crossing_quantity(r)}
    assert found == set(CROSSING_CHECKS), found ^ set(CROSSING_CHECKS)
    for name in CROSSING_CHECKS:
        assert_crossing_row(rows[name])


def test_full_scale_estimates():
    """Every full-scale run carries the model's estimate of its jobs' wall time (Run.hours),
    and the jobs over an hour (the long class of slurm.conf.example) are the known ones: the
    finite-size-scaling points at the largest sizes, the L = 256 stripe blocks (worst case: a
    replica that runs to the step cap) and the voter's largest sizes (at the conservative
    UPDATE_RATE; the small run measured the voter at ~0.5x its estimate), and, since the
    recalibration on the cluster's wall times (C3, 2026-12-07), the HK fixed-order and
    random-order runs at N = 10000 (78-90 min a job on the cluster)."""
    long_runs = set()
    for name, mod in validation.models.MODELS.items():
        for r in mod.runs("full"):
            jobs = split(name, r, Path("/tmp/x"))
            assert all(j.hours is not None and j.hours > 0 for j in jobs), f"{name}/{r.name}"
            if max(j.worst_hours for j in jobs) > 1.0:
                long_runs.add(f"{name}/{r.name}")
    assert long_runs == {"ising/fss_L256", "potts/fss_L192", "mv/fss_L256",
                         "majority/stripes_L256", "voter/lattice_1d", "voter/lattice_2d",
                         "voter/lattice_3d", "voter/ba", "boundedconfidence/hk_threshold_N10000",
                         "boundedconfidence/hk_fresh_N10000"}


# --- fix round 1 -------------------------------------------------------------------------------

def test_caption_states_r16b_and_derived_levels(tmp_path):
    rows = [check(1.0, dof=7, name="m.a"), check(0.5, dof=15, name="m.b"), check(0.2, name="m.c")]
    write_summary(rows, tmp_path)
    text = (tmp_path / "summary.md").read_text()
    caption = text.split("| model", 1)[0]
    # R16b replaces R16a: two tests for a chi2-fit row, flagged by either; R16c for one-sided
    assert "R16b" in caption and "R16a" not in caption and "R16c" in caption
    assert "weak test" not in caption       # (min(points' dof, ν) now only for R16c rows)
    assert "min(points' dof, ν), and their fit p is shown but does not flag them" in caption
    for needle in ("unscaled", "goodness of fit", "F(ν, d)", "approximation", "either",
                   "fixed before the full-scale data", "user decision"):
        assert needle in caption, needle
    assert "kept (conservatively)" not in caption
    # the |sigma| of the threshold for each dof present, derived (t7: 4.53, t15: 3.59)
    assert "7 dof: |σ| > 4.53" in caption and "15 dof: |σ| > 3.59" in caption
    assert "a few p near 0.01" not in caption
    assert "below 0.05" in caption and "independent" in caption


def test_fit_p_flags_and_summary_column(tmp_path):
    """Ruling R16b: a chi2-fit row carries fit_p (the goodness of fit) and is flagged when p or
    fit_p is below the two-sided threshold (0.0027), or either is NaN; rows without a fit
    (fit_p None) are unchanged. summary.csv has a fit_p column (blank when None) and
    summary.md a "fit p" column with '!' on the failing test."""
    good = Check(**{**check(0.5, dof=7, name="m.good").__dict__, "fit_p": 0.4})
    misfit = Check(**{**check(0.0, dof=7, name="m.misfit").__dict__, "fit_p": 1e-4})
    nan_fit = Check(**{**check(0.0, dof=7, name="m.nanfit").__dict__, "fit_p": math.nan})
    off = Check(**{**check(9.0, dof=7, name="m.off").__dict__, "fit_p": 0.5})
    plain = check(0.5, dof=7, name="m.plain")
    assert plain.fit_p is None and not plain.flagged
    assert not good.flagged and misfit.flagged and nan_fit.flagged and off.flagged
    assert misfit.p == pytest.approx(1.0) and not misfit.p_flagged and misfit.fit_flagged
    assert off.p_flagged and not off.fit_flagged
    assert good.fit_p_threshold == pytest.approx(0.0027, abs=1e-4)
    # a one-sided fit row (ruling R16c): its fit p is computed and shown but never flags it
    side = Check(**{**check(-8.0, name="m.side", one_sided="below").__dict__, "fit_p": 0.002})
    assert not side.p_flagged and side.fit_fails and not side.fit_flagged and not side.flagged
    assert side.fit_p_threshold == pytest.approx(good.fit_p_threshold)
    nan_side = Check(**{**side.__dict__, "fit_p": math.nan})
    assert nan_side.fit_fails and not nan_side.flagged
    bad_side = Check(**{**check(1.0, name="m.badside", one_sided="below").__dict__,
                        "fit_p": 0.5})
    assert bad_side.flagged and not bad_side.fit_fails                 # its own test fails
    # two-sided rows keep R16b: a misfit flags them
    assert misfit.fit_fails and misfit.fit_flagged and misfit.flagged
    write_summary([good, misfit, plain, side], tmp_path)
    rows = {r["check"]: r for r in summary_rows(tmp_path)}
    assert float(rows["m.good"]["fit_p"]) == pytest.approx(0.4)
    assert rows["m.plain"]["fit_p"] == ""
    main, _, qualitative = (tmp_path / "summary.md").read_text().partition(
        "## Qualitative (one-sided) checks")
    head = next(l for l in main.splitlines() if l.startswith("| model"))
    assert "| p | fit p |" in head
    cells = {l.split("|")[2].strip(): [c.strip() for c in l.split("|")]
             for l in main.splitlines() if l.startswith("| m |")}
    col = [c.strip() for c in head.split("|")].index("fit p")
    pcol = [c.strip() for c in head.split("|")].index("p")
    assert cells["m.misfit"][col] == "0.0001 !" and not cells["m.misfit"][pcol].endswith("!")
    assert cells["m.good"][col] == "0.4" and cells["m.plain"][col] == ""
    qhead = next(l for l in qualitative.splitlines() if l.startswith("| model"))
    assert "fit p" in qhead
    qrow = next(l for l in qualitative.splitlines() if l.startswith("| m | m.side |"))
    assert "| 0.002 |" in qrow and " !" not in qrow                    # shown, not flagged
    assert "R16c" in qualitative.split("| model", 1)[0]
    # stored checks keep fit_p (checks.json round trip), and older files without it load
    import dataclasses
    assert Check(**dataclasses.asdict(misfit)).fit_p == 1e-4
    old = dataclasses.asdict(plain)
    del old["fit_p"]
    assert Check(**old).fit_p is None


def test_nan_two_sided_row_is_flagged():
    nan = Check(model="m", check="m.n", quantity="x", measured=math.nan, error=1.0, predicted=0.0,
                predicted_error=0.0, source="s", sizes="", statistics="")
    assert nan.flagged
    inf = Check(model="m", check="m.i", quantity="x", measured=1.0, error=0.0, predicted=0.0,
                predicted_error=0.0, source="s", sizes="", statistics="")
    assert inf.flagged                                   # sigma = inf, p = 0


def test_slurm_job_line_removes_the_old_marker(tmp_path, odsp_bin):
    from validation.runner import is_done, job_key
    from validation.slurm import job_line
    run = Run("s", ("--model", "voter", "--graph", "complete", "--task", "ensemble",
                    "--replicas", "2", "--n", "10", "--bogus-option", "1"), seed=1)
    (job,) = split("m", run, tmp_path)
    job.prefix.parent.mkdir(parents=True)
    done = Path(f"{job.prefix}.done")
    done.write_text("sha256:old\n")                       # a stale marker from other arguments
    line = job_line(job)
    assert f"rm -f {done}" in line and line.index("rm -f") < line.index("t0=$SECONDS")
    p = subprocess.run(["bash", "-c", line], capture_output=True)
    assert p.returncode != 0 and not done.exists()        # failed rerun: no stale marker left
    assert not is_done(job) and job_key(job) in line


def test_long_hours_without_time_long_warns(tmp_path):
    path = tmp_path / "c.conf"
    path.write_text("".join(f"{k} = {v}\n" for k, v in dict(CONF, long_hours="2").items()))
    with pytest.warns(UserWarning, match="time_long"):
        read_conf(path)


def test_stale_wording_in_the_run_log(tmp_path, odsp_bin, models):
    from validation.runner import done_marker
    models(fake_model)
    assert run_campaign("run", tmp_path, odsp_bin) == 0
    job = split("fake", fake_model.runs("smoke")[0], tmp_path / "smoke")[0]
    done_marker(job).write_text("")                       # a pre-key marker
    assert run_campaign("run", tmp_path, odsp_bin) == 0
    log = (tmp_path / "smoke" / "log.txt").read_text()
    assert "1 job(s) to run (1 stale), " in log and "changed arguments" not in log


def test_crossing_quantity_rule():
    """The rule that finds crossing / threshold rows from their quantity text (smoke.py), on
    the quantity texts the models write."""
    from .smoke import assert_crossing_row, is_crossing_quantity

    def q(text: str) -> dict[str, str]:
        return {"quantity": text}

    for text in ("T_c from the Binder crossing of L = 32 and 64",
                 "Binder cumulant U = 1 - <m^4>/(3 <m^2>^2) at the crossing of L = 32 and 64",
                 "eps where P(complete consensus) = 1/2 at the largest N (every opinion ...)",
                 "fraction of replicas frozen into flat stripes at the largest L, from ..."):
        assert is_crossing_quantity(q(text)), text
    for text in ("P(+1 consensus) from exactly N/2 nodes at +1, largest L",
                 "mean number of major clusters (more than eps N agents) at eps = 0.1938, "
                 "largest N", "1/nu from |dU/dT| at the exact T_c ~ L^(1/nu)"):
        assert not is_crossing_quantity(q(text)), text
    # the drift marker must be the rows' drift statement, not any use of the word
    row = {"check": "x.tc", "warnings": "no drift shown; a residual finite-size shift may remain"}
    with pytest.raises(AssertionError, match="drift"):
        assert_crossing_row(row)
    assert_crossing_row({"check": "x.tc", "warnings": "threshold at every N (drift): N=1 0.2; "
                                                     "a residual finite-size shift may remain"})


# --- final fix round ------------------------------------------------------------------------

def _fake_driver(path: Path, body: str) -> Path:
    path.write_text("#!/bin/bash\n" + body + "\n")
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return path


def test_slurm_warns_about_a_dirty_or_broken_driver(tmp_path, odsp_bin, models, monkeypatch):
    """`campaign slurm` warns (does not refuse) when the arrays' driver, bin/odsp, was built
    from a dirty tree (`--version` has -dirty) or cannot be run: merge refuses outputs of
    mixed versions, so the cluster binary must come from a clean commit and never be rebuilt
    mid-campaign."""
    import validation.slurm as slurm_mod
    from validation.slurm import driver_warning

    dirty = _fake_driver(tmp_path / "dirty", 'echo "ODSP 0.1.0, git 8b9af50-dirty"')
    clean = _fake_driver(tmp_path / "clean", 'echo "ODSP 0.1.0, git 8b9af50"')
    broken = _fake_driver(tmp_path / "broken", "exit 3")
    assert driver_warning(clean) is None
    w = driver_warning(dirty)
    assert w is not None and "-dirty" in w and "clean" in w and "8b9af50-dirty" in w
    assert "cannot be run" in driver_warning(broken)
    assert "cannot be run" in driver_warning(tmp_path / "missing")
    conf = tmp_path / "slurm.conf"
    conf.write_text("".join(f"{k} = {v}\n" for k, v in CONF.items()))
    models(fake_model)
    for driver, warned in ((dirty, True), (broken, True), (clean, False)):
        monkeypatch.setattr(slurm_mod, "DRIVER", driver)
        log = tmp_path / "smoke" / "log.txt"
        log.unlink(missing_ok=True)
        assert run_campaign("slurm", tmp_path, odsp_bin, "--conf", str(conf)) == 0
        text = log.read_text()
        assert ("WARNING" in text and str(driver) in text) == warned, text
        assert (tmp_path / "smoke" / "slurm" / "array_t1.sbatch").exists()


def test_slurm_job_line_removes_only_its_own_outputs(tmp_path, odsp_bin):
    """A SLURM job that runs removes what an earlier attempt of the same job left (outputs,
    marker), as the local runner does, and nothing of another job, also when one prefix is a
    prefix of another (p1_b1 / p1_b10 / p1_b100, p1_b1 / p11_b1)."""
    from validation.runner import _clear
    from validation.slurm import job_line
    from validation.core import Job
    folder = tmp_path / "parts" / "r"
    folder.mkdir(parents=True)
    names = ("p1_b1", "p1_b10", "p1_b100", "p11_b1", "p1_b11")
    files = {}
    for n in names:
        files[n] = [folder / f"{n}{s}" for s in ("_config.txt", "_replicas.csv", "_sweep.csv",
                                                 "_point1_replicas.csv", ".done", ".log")]
        for f in files[n]:
            f.write_text("old\n")
    args = ("--model", "voter", "--graph", "complete", "--n", "10", "--task", "ensemble",
            "--replicas", "2", "--bogus-option", "1")      # fails fast after the clean-up
    job = Job("m", "r", args + ("--csv", str(folder / "p1_b1")), folder / "p1_b1", 1)
    line = job_line(job)
    p = subprocess.run(["bash", "-c", line], capture_output=True)
    assert p.returncode != 0
    assert not any(f.exists() for f in files["p1_b1"]), [f for f in files["p1_b1"] if f.exists()]
    for n in names[1:]:
        assert all(f.exists() for f in files[n]), n
    # the local runner's clean-up removes the same set
    for f in files["p1_b1"]:
        f.write_text("old\n")
    _clear(job)
    assert not any(f.exists() for f in files["p1_b1"])
    for n in names[1:]:
        assert all(f.exists() for f in files[n]), n


def test_merge_stage_survives_an_unexpected_error(tmp_path, odsp_bin, models, monkeypatch):
    """An unexpected exception while merging one run is logged (run name, exception and
    traceback) to log.txt and stdout, the other runs are still merged, and the stage exits
    non-zero."""
    import validation.runner as runner
    models(fake_model)
    assert run_campaign("run", tmp_path, odsp_bin) == 0
    real = runner.merge

    def flaky(out, inputs):
        if Path(out).name == "sweep":
            raise ZeroDivisionError("boom in the merge")
        return real(out, inputs)

    monkeypatch.setattr(runner, "merge", flaky)
    assert run_campaign("merge", tmp_path, odsp_bin, "--force") == 1
    log = (tmp_path / "smoke" / "log.txt").read_text()
    assert "FAILED merge fake/sweep" in log and "ZeroDivisionError: boom in the merge" in log
    assert "Traceback" in log and "flaky" in log
    assert "1 run(s) merged" in log                         # the ensemble run still merged
    assert not list((tmp_path / "smoke" / "fake").glob("sweep_*"))   # no stale merge left


def test_one_sided_fit_rows_r16c():
    """Ruling R16c end to end on a one-sided row built from a misfit chi2 fit: the scaled
    (stricter) error and min(points' dof, nu); its fit p is shown, does not flag it, and the
    row's warnings say why. A two-sided row from the same fit is flagged by fit p (R16b)."""
    import numpy as np
    from odspy import fit

    from validation.analysis import (exponent_check, fit_p, one_sided_fit_error,
                                     one_sided_fit_warnings)
    x = 10.0 * 2.0 ** np.arange(8)
    y = 3.0 * x ** -0.7
    r = fit(x, y * (1 + 0.1 * np.array([1, -1] * 4)), 0.01 * y)        # gross misfit, nu = 6
    assert r.scaled and fit_p(r, math.inf) < 0.0027
    error, dof = one_sided_fit_error(r, "b", math.inf)
    assert error == r.errors["b"] and dof == 6.0
    one = Check(model="m", check="m.one", quantity="b < 0", measured=r.params["b"],
                error=error, predicted=0.0, predicted_error=0.0, source="s",
                sizes="", statistics="", one_sided="below", dof=dof, fit_p=fit_p(r))
    assert not one.p_flagged and not one.flagged and one.fit_fails
    (note,) = one_sided_fit_warnings(one)
    # the fit p value itself is stated once, by the fit-quality line (review minor 4)
    assert note == ("fit p below 0.0027: the line is a summary of the inequality, not a model; "
                    "the one-sided test uses the misfit-scaled error (ruling R16c)")
    ok = Check(**{**one.__dict__, "fit_p": 0.5})
    assert one_sided_fit_warnings(ok) == []
    two = exponent_check(r, r.params["b"], model="m", check="m.two", quantity="q", source="s",
                         sizes="", statistics="")
    assert two.flagged and two.fit_flagged and two.p == pytest.approx(1.0)


def test_remove_merged_removes_every_kind_merge_writes(tmp_path):
    """A failed merge leaves no merged output of the run behind, pair sums included (every
    kind odspy.merge writes, odspy.merge.FILE_KINDS), and nothing of another prefix."""
    from odspy.merge import FILE_KINDS

    from validation.runner import _remove_merged
    out = tmp_path / "coarsening"
    assert "pairs" in FILE_KINDS
    mine = [tmp_path / f"coarsening_{k}.csv" for k in FILE_KINDS]
    mine += [tmp_path / f"coarsening_point3_{k}.csv" for k in FILE_KINDS]
    mine += [tmp_path / "coarsening_config.txt", tmp_path / "coarsening_merge_report.txt"]
    other = [tmp_path / "coarsening2_pairs.csv", tmp_path / "coarsening_pairs.txt",
             tmp_path / "stripes_L64_pairs.csv"]
    for f in mine + other:
        f.write_text("x\n")
    _remove_merged(out)
    assert not [f for f in mine if f.exists()]
    assert all(f.exists() for f in other)
