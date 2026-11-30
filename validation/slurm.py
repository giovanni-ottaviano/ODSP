"""SLURM job arrays for the campaign's jobs.

Jobs are grouped by time class and thread count, and each group is cut into chunks of at most
max_array_size jobs (SLURM's MaxArraySize, 1001 by default, caps array indices). Each chunk
becomes an array script `array_[long_]t<threads>[_<k>].sbatch` whose task i runs job line i.
The job lines are embedded in the script itself, because sbatch keeps a copy of the script at
submission: a later `slurm` call rewriting the files cannot shift the lines under tasks that
are still queued. `jobs_[long_]t<threads>[_<k>].txt` is a readable copy of each chunk's lines.
Every line first checks the job's `.done` marker (its key, runner.job_key), so a task whose
job is already done does nothing. Cluster specifics (partition, account, time and memory
limits, module loads) come from the user-edited validation/slurm.conf, never from the code.

Time classes: a job whose estimated wall time (Job.worst_hours, from the model's Run.hours /
Run.worst_hours) exceeds the conf's long_hours goes into the long class, whose arrays request
time_long; every other job (and every job without an estimate) requests time. Without
time_long in the conf there is one class and `time` must cover every job.
"""

from __future__ import annotations

import math
import re
import shlex
import subprocess
import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from .core import Job
from .runner import job_file_starts, job_key

REPO = Path(__file__).resolve().parents[1]
DRIVER = REPO / "bin" / "odsp"   # what every job line runs (`cd <repo> && bin/odsp ...`)
DEFAULT_CONF = REPO / "validation" / "slurm.conf"
EXAMPLE_CONF = REPO / "validation" / "slurm.conf.example"
KEYS = ("partition", "account", "time", "mem", "max_concurrent", "setup")
DEFAULT_MAX_ARRAY_SIZE = 1000   # SLURM's default MaxArraySize is 1001: indices up to 1000
DEFAULT_LONG_HOURS = 1.0        # with time_long: jobs estimated above this go to the long class
_END = "ODSP_JOBS_END"          # heredoc delimiter of the embedded job list
_NUM = r"\d+"


def slurm_hours(text: str) -> float:
    """A SLURM time limit in hours: minutes, minutes:seconds, hours:minutes:seconds,
    days-hours, days-hours:minutes, days-hours:minutes:seconds, or UNLIMITED / infinite
    (infinity). ValueError for anything else."""
    t = text.strip()
    if t.lower() in ("unlimited", "infinite"):
        return math.inf
    days = 0
    m = re.fullmatch(rf"({_NUM})-({_NUM}(?::{_NUM}){{0,2}})", t)
    if m:
        days, rest = int(m.group(1)), [int(v) for v in m.group(2).split(":")]
        rest += [0] * (3 - len(rest))           # days-hours[:minutes[:seconds]]
        h, mi, se = rest
    elif re.fullmatch(rf"{_NUM}(?::{_NUM}){{0,2}}", t):
        parts = [int(v) for v in t.split(":")]
        h, mi, se = {1: (0, parts[0], 0), 2: (0, *parts), 3: tuple(parts)}[len(parts)]
    else:
        raise ValueError(f"not a SLURM time limit: '{text}' (minutes, HH:MM:SS or D-HH:MM:SS)")
    return days * 24.0 + h + mi / 60.0 + se / 3600.0


def read_conf(path: Path) -> dict[str, str]:
    """Read `key = value` lines ('#' starts a comment line, blank lines ignored). Every key of
    KEYS must be present (partition, account, mem, max_concurrent and setup may be empty);
    a missing file or key is an error pointing to validation/slurm.conf.example. The optional
    max_array_size (default 1000) must be a positive integer, the optional time_long a SLURM
    time limit (the long class's) and the optional long_hours (default 1) a positive number of
    hours."""
    path = Path(path)
    hint = f"copy {EXAMPLE_CONF.relative_to(REPO)} to {path} and edit it for your cluster"
    if not path.exists():
        raise FileNotFoundError(f"no SLURM configuration {path}: {hint}")
    conf: dict[str, str] = {}
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        key, eq, value = line.partition("=")
        if not eq or not key.strip():
            raise ValueError(f"{path}:{n}: expected 'key = value', got '{line}' ({hint})")
        conf[key.strip()] = value.strip()
    missing = [k for k in KEYS if k not in conf]
    if missing:
        raise ValueError(f"{path}: missing key(s) {', '.join(missing)} "
                         f"(see {EXAMPLE_CONF.relative_to(REPO)})")
    if not conf["time"]:
        raise ValueError(f"{path}: 'time' must be set (a SLURM time limit such as 04:00:00)")
    for key in ("time", "time_long"):
        if conf.get(key):
            try:
                slurm_hours(conf[key])
            except ValueError as e:
                raise ValueError(f"{path}: {key}: {e}") from None
    hours = conf.get("long_hours", "")
    try:
        ok = not hours or float(hours) > 0
    except ValueError:
        ok = False
    if not ok:
        raise ValueError(f"{path}: long_hours must be a positive number of hours (got '{hours}')")
    if hours and not conf.get("time_long"):
        warnings.warn(f"{path}: long_hours is set but time_long is not: without time_long "
                      "there is one class and long_hours has no effect", UserWarning,
                      stacklevel=2)
    if conf["max_concurrent"] and not (conf["max_concurrent"].isdigit()
                                       and int(conf["max_concurrent"]) > 0):
        raise ValueError(f"{path}: max_concurrent must be a positive integer or empty "
                         f"(got '{conf['max_concurrent']}')")
    size = conf.get("max_array_size", "")
    if size and not (size.isdigit() and int(size) > 0):
        raise ValueError(f"{path}: max_array_size must be a positive integer (got '{size}')")
    return conf


def driver_warning(odsp: Path | None = None) -> str | None:
    """A warning when the driver the arrays run (default DRIVER, bin/odsp) was built from a
    tree with uncommitted changes (`odsp --version` shows '-dirty') or cannot be run; None
    otherwise. Every output records the driver's version and commit and merge refuses to join
    outputs of different ones, so the cluster binary must be built once from a clean commit
    and not rebuilt until `campaign merge` is done (validation/README.md)."""
    odsp = Path(DRIVER if odsp is None else odsp)
    try:
        r = subprocess.run([str(odsp), "--version"], capture_output=True, text=True, timeout=30,
                           stdin=subprocess.DEVNULL)
        version = (r.stdout + r.stderr).strip()
        ok = r.returncode == 0 and bool(version)
    except (OSError, subprocess.SubprocessError) as e:
        version, ok = f"{type(e).__name__}: {e}", False
    if not ok:
        return (f"{odsp} --version cannot be run ({version or 'no output'}): build the driver "
                "(make -j10 bin/odsp) from a clean checkout of a commit before submitting")
    if "-dirty" in version:
        return (f"{odsp} reports '{version}': built from a tree with uncommitted changes. "
                "Commit, build from a clean checkout and do not rebuild until `campaign merge` "
                "is done (merge refuses outputs of different versions or commits)")
    return None


def job_class(job: Job, conf: dict[str, str]) -> str:
    """"long" when the conf has time_long and the job's worst-case estimate exceeds long_hours
    (default 1 h); "default" otherwise, also for a job without an estimate."""
    if not conf.get("time_long") or job.worst_hours is None:
        return "default"
    limit = float(conf.get("long_hours") or DEFAULT_LONG_HOURS)
    return "long" if job.worst_hours > limit else "default"


def class_time(cls: str, conf: dict[str, str]) -> str:
    """The SLURM time limit of a class: time_long for "long", time otherwise."""
    return conf["time_long"] if cls == "long" else conf["time"]


def job_line(job: Job) -> str:
    """The shell line of one job: nothing when it is already done (its marker records its
    key), otherwise remove what an earlier attempt left -- the stale marker and the job's
    outputs, the files runner.job_file_starts names (as the local runner's _clear does, so a
    failed rerun leaves no marker and a rerun whose arguments drop an output kind leaves no
    old file to be merged) --, run the job from the repository and, on success, write the
    marker as the local runner does (runner.write_marker: key, arguments, wall seconds)."""
    args = " ".join(shlex.quote(a) for a in job.args)
    done = shlex.quote(f"{job.prefix}.done")
    # '<folder>/<start>*': the quoted literal part, then the glob (no match: rm -f ignores it)
    old = " ".join(shlex.quote(str(job.prefix.parent / start)) + "*"
                   for start in job_file_starts(job))
    key = job_key(job)
    line = (f'[ "$(head -n 1 {done} 2>/dev/null)" = {key} ] || {{ cd {shlex.quote(str(REPO))} '
            f"&& rm -f {done} {old} && t0=$SECONDS && bin/odsp {args} && "
            f"printf '%s\\n%s\\nwall_seconds %s\\n' {key} "
            f'{shlex.quote(shlex.join(job.args))} "$((SECONDS - t0))" > {done}; }}')
    if "\n" in line:
        raise ValueError(f"{job.prefix}: a job's arguments must not contain line breaks")
    return line


def _script(threads: int, lines: list[str], conf: dict[str, str], logs: Path, name: str,
            time: str, job_name: str) -> str:
    limit = f"%{conf['max_concurrent']}" if conf.get("max_concurrent") else ""
    head = [
        "#!/bin/bash",
        f"#SBATCH --job-name={job_name}",
        f"#SBATCH --array=1-{len(lines)}{limit}",
        "#SBATCH --ntasks=1",
        f"#SBATCH --cpus-per-task={threads}",
    ]
    values = dict(conf, time=time)
    for key in ("partition", "account", "time", "mem"):
        if values.get(key):
            head.append(f"#SBATCH --{key}={values[key]}")
    head.append(f"#SBATCH --output={logs}/{name}_%A_%a.out")
    body = [
        "",
        "# Generated by python -m validation.campaign slurm. Task i runs job line i of the list",
        "# embedded below (sbatch keeps this copy, so later `slurm` calls cannot change it).",
        "set -eo pipefail",
        'case "${SLURM_ARRAY_TASK_ID:-}" in',
        f"    ''|*[!0-9]*|0) echo \"not a task of this array (1..{len(lines)}): "
        "'${SLURM_ARRAY_TASK_ID:-}'\" >&2; exit 2 ;;",
        "esac",
    ]
    if conf.get("setup"):
        body.append(conf["setup"])
    body += [f"line=$(sed -n \"${{SLURM_ARRAY_TASK_ID}}p\" <<'{_END}'", *lines, _END, ")"]
    body += [
        'if [ -z "$line" ]; then',
        f'    echo "no job line for task $SLURM_ARRAY_TASK_ID (this array has {len(lines)})" >&2',
        "    exit 2",
        "fi",
        'echo "$line"',
        'eval "$line"',
    ]
    return "\n".join(head + body) + "\n"


@dataclass
class Array:
    """One array script: its tag (the file names' array_<tag>.sbatch / jobs_<tag>.txt), time
    class, threads per task, time limit and jobs."""
    tag: str
    cls: str
    threads: int
    time: str
    jobs: list[Job]

    @property
    def cpu_hours(self) -> float:
        """The jobs' estimated CPU-h (hours x threads; jobs without an estimate count 0)."""
        return sum((j.hours or 0.0) * j.threads for j in self.jobs)

    @property
    def max_hours(self) -> float | None:
        """The largest worst-case estimate of its jobs; None when none has one."""
        known = [j.worst_hours for j in self.jobs if j.worst_hours is not None]
        return max(known) if known else None

    @property
    def unestimated(self) -> int:
        return sum(j.hours is None for j in self.jobs)


def plan_arrays(jobs: Sequence[Job], conf: dict[str, str]) -> list[Array]:
    """The arrays write_arrays writes for `jobs`: grouped by class (default first) and thread
    count, each group cut into chunks of at most max_array_size jobs (default 1000), in the
    jobs' order within a group."""
    size = int(conf.get("max_array_size") or DEFAULT_MAX_ARRAY_SIZE)
    groups: dict[tuple[str, int], list[Job]] = {}
    for j in jobs:
        groups.setdefault((job_class(j, conf), j.threads), []).append(j)
    out: list[Array] = []
    for (cls, threads), group in sorted(groups.items(), key=lambda g: (g[0][0] != "default",
                                                                      g[0][1])):
        chunks = [group[i:i + size] for i in range(0, len(group), size)]
        base = f"t{threads}" if cls == "default" else f"{cls}_t{threads}"
        for k, chunk in enumerate(chunks, 1):
            tag = base if len(chunks) == 1 else f"{base}_{k}"
            out.append(Array(tag, cls, threads, class_time(cls, conf), chunk))
    return out


def write_arrays(jobs: Sequence[Job], conf: dict[str, str], out_dir: Path) -> list[Path]:
    """Write array scripts (and readable job lists) into `out_dir` for `jobs`, replacing the
    scripts and lists of an earlier call (already submitted scripts are unaffected: they carry
    their own lines), and return the scripts. The arrays are those of plan_arrays: per time
    class and thread count array_t<n>.sbatch / jobs_t<n>.txt (default class) or
    array_long_t<n>.sbatch / jobs_long_t<n>.txt (long class), with _<k> = 1, 2, ... appended
    when a group has more jobs than max_array_size. Each script requests --cpus-per-task=<n>,
    its class's time limit (time or time_long) and the conf's partition, account and memory
    (an empty value leaves that line out), runs the conf's setup line and then job line
    ${SLURM_ARRAY_TASK_ID} (a missing or out-of-range task id exits 2); at most max_concurrent
    tasks run at once. Each job's output folder is created here, so the tasks need not."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in (*out_dir.glob("jobs_*.txt"), *out_dir.glob("array_*.sbatch")):
        old.unlink()
    logs = out_dir / "logs"
    logs.mkdir(exist_ok=True)
    scripts: list[Path] = []
    for a in plan_arrays(jobs, conf):
        for j in a.jobs:
            j.prefix.parent.mkdir(parents=True, exist_ok=True)
        lines = [job_line(j) for j in a.jobs]
        (out_dir / f"jobs_{a.tag}.txt").write_text("".join(l + "\n" for l in lines),
                                                    encoding="utf-8")
        script = out_dir / f"array_{a.tag}.sbatch"
        name = f"odsp-t{a.threads}" if a.cls == "default" else f"odsp-{a.cls}-t{a.threads}"
        script.write_text(_script(a.threads, lines, conf, logs, a.tag, a.time, name),
                          encoding="utf-8")
        scripts.append(script)
    return scripts
