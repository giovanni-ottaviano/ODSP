"""Run jobs on this machine within a thread budget, and merge each run's finished jobs.

A job is done when its `<prefix>.done` marker holds the job's key (job_key: a hash of its
arguments): the runner writes it only after odsp exits with 0, so a job killed or failed
midway is simply run again (its partial outputs are removed first), and a job whose arguments
changed since its marker was written (a model's settings edited) is stale, i.e. not done, and
runs again too. The driver's output and messages for each job go to `<prefix>.log`.
"""

from __future__ import annotations

import hashlib
import shlex
import subprocess
import time
import traceback
from collections.abc import Sequence
from pathlib import Path

from odspy import InputError
from odspy.merge import FILE_KINDS, merge

from .core import Job, Run, _without, merged_prefix, split

_POLL = 0.05    # seconds between checks of the running jobs


def done_marker(job: Job) -> Path:
    return Path(f"{job.prefix}.done")


def job_key(job: Job) -> str:
    """The key a job's done marker records: 'sha256:' and the SHA-256 of its odsp arguments
    without --csv (the output prefix says where the results live, not what was run, so a moved
    results root keeps its jobs done)."""
    args = _without(job.args, "--csv")
    return "sha256:" + hashlib.sha256("\0".join(args).encode("utf-8")).hexdigest()


def _marker_key(job: Job) -> str | None:
    """The first line of the job's done marker; None when there is no marker."""
    try:
        with open(done_marker(job), encoding="utf-8") as f:
            return f.readline().strip()
    except FileNotFoundError:
        return None


def is_done(job: Job) -> bool:
    """The `<prefix>.done` marker exists and records this job's key (job_key)."""
    return _marker_key(job) == job_key(job)


def is_stale(job: Job) -> bool:
    """A done marker exists but records another key (the job's arguments changed since it ran,
    or the marker predates job keys): the job is not done."""
    key = _marker_key(job)
    return key is not None and key != job_key(job)


def write_marker(job: Job, seconds: float | None = None) -> None:
    """Mark the job done: its key on the first line, then its arguments for reading, then
    'wall_seconds <s>' when the job's wall time is given (to compare with Run.hours)."""
    text = f"{job_key(job)}\n{shlex.join(job.args)}\n"
    if seconds is not None:
        text += f"wall_seconds {seconds:.3f}\n"
    done_marker(job).write_text(text, encoding="utf-8")


def wall_seconds(job: Job) -> float | None:
    """The wall time a done job's marker records; None when not done or not recorded."""
    if not is_done(job):
        return None
    for line in done_marker(job).read_text(encoding="utf-8").splitlines()[2:]:
        key, _, value = line.partition(" ")
        if key == "wall_seconds":
            try:
                return float(value)
            except ValueError:
                return None
    return None


def job_file_starts(job: Job) -> tuple[str, str]:
    """How the names of one job's files start, in its prefix's folder: '<name>_' (its outputs,
    <name>_config.txt, <name>_<kind>.csv, <name>_point<i>_<kind>.csv) and '<name>.' (marker,
    log). Prefixes are p<point>_b<first> with numbers without leading zeros (core.split), so
    these match only this job's files: 'p1_b1_' does not start 'p1_b10_...' nor 'p11_b1_...',
    and 'p1_b1.' does not start 'p1_b10.done'. The SLURM job line removes the same files
    (slurm.job_line)."""
    name = job.prefix.name
    return name + "_", name + "."


def _clear(job: Job) -> None:
    """Remove what an earlier attempt of this job left (marker, outputs, log), so a rerun
    starts clean: the files whose names start as job_file_starts says."""
    folder = job.prefix.parent
    if folder.is_dir():
        for f in folder.iterdir():
            if f.name.startswith(job_file_starts(job)):
                f.unlink()


def run_jobs(jobs: Sequence[Job], threads_budget: int, odsp: Path) -> list[Job]:
    """Run `jobs` with `odsp`, in order, starting the next job while the threads of the
    running jobs plus its own fit in `threads_budget` (a job wider than the budget runs
    alone), and mark every job that exits with 0 done (write_marker). Returns the jobs that
    failed (non-zero exit or could not start), in the given order."""
    if threads_budget < 1:
        raise ValueError(f"threads budget must be >= 1 (got {threads_budget})")
    pending = list(jobs)
    running: list[tuple[Job, subprocess.Popen, object, float]] = []
    failed: set[int] = set()
    try:
        while pending or running:
            used = sum(j.threads for j, *_ in running)
            while pending and (not running or used + pending[0].threads <= threads_budget):
                job = pending.pop(0)
                _clear(job)
                job.prefix.parent.mkdir(parents=True, exist_ok=True)
                log = open(f"{job.prefix}.log", "w", encoding="utf-8")
                try:
                    proc = subprocess.Popen([str(odsp), *job.args], stdout=log,
                                            stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
                except OSError as e:
                    log.write(f"could not start {odsp}: {e}\n")
                    log.close()
                    failed.add(id(job))
                    continue
                running.append((job, proc, log, time.monotonic()))
                used += job.threads
            time.sleep(_POLL)
            still = []
            for job, proc, log, start in running:
                rc = proc.poll()
                if rc is None:
                    still.append((job, proc, log, start))
                    continue
                log.close()
                if rc == 0:
                    write_marker(job, time.monotonic() - start)
                else:
                    failed.add(id(job))
            running = still
    finally:
        # interrupted (Ctrl-C): stop the children instead of leaving them running unmarked
        for _, proc, log, _ in running:
            proc.kill()
            proc.wait()
            log.close()
    return [j for j in jobs if id(j) in failed]


def is_merged(scale_root: Path, model: str, run: Run) -> bool:
    """The run's jobs are all done and its merged prefix exists and is newer than every job
    (a job rerun after the merge makes the merge stale)."""
    jobs = split(model, run, scale_root)
    cfg = Path(f"{merged_prefix(scale_root, model, run.name)}_config.txt")
    if not cfg.exists() or not all(is_done(j) for j in jobs):
        return False
    made = cfg.stat().st_mtime_ns
    return all(done_marker(j).stat().st_mtime_ns <= made for j in jobs)


def _remove_merged(out: Path) -> None:
    """Remove the merged outputs of one run (only files named for this exact prefix), so a
    failed merge never leaves an older merge to be analysed."""
    if not out.parent.is_dir():
        return
    stem = out.name + "_"
    # every kind merge writes (odspy's outputs and the pair sums)
    kinds = {f"{s}.csv" for s in FILE_KINDS} | {"config.txt", "merge_report.txt"}
    for f in out.parent.iterdir():
        rest = f.name[len(stem):]
        if f.name.startswith(stem) and (rest in kinds or (
                rest.startswith("point") and rest.partition("_")[0][5:].isdigit()
                and rest.partition("_")[2] in kinds)):
            f.unlink()


def merge_run(scale_root: Path, model: str, run: Run) -> bool:
    """Merge the jobs of `run` into merged_prefix(scale_root, model, run.name). False (and no
    merged outputs left) when a job is not done, odspy refuses the merge or the merge raises
    any other exception; merge_run_reason says why."""
    return merge_run_reason(scale_root, model, run) is None


def merge_run_reason(scale_root: Path, model: str, run: Run) -> str | None:
    """As merge_run, returning None on success and the reason of a failure otherwise: odspy's
    refusal, or for any unexpected exception its type, message and traceback (the merge stage
    logs it, goes on with the other runs and exits non-zero)."""
    jobs = split(model, run, scale_root)
    out = merged_prefix(scale_root, model, run.name)
    missing = [j for j in jobs if not is_done(j)]
    if missing:
        _remove_merged(out)
        return f"{len(missing)} of {len(jobs)} job(s) not done (first: {missing[0].prefix})"
    try:
        merge(out, [j.prefix for j in jobs])
    except (InputError, OSError) as e:      # a refusal (odspy names the inputs) or a file error
        _remove_merged(out)
        return str(e)
    except Exception as e:                  # anything else is a bug: report it with where
        _remove_merged(out)
        tb = "".join(traceback.format_exception(e)).rstrip()
        return f"unexpected {type(e).__name__}: {e}\n{tb}"
    return None
