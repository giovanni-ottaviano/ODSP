"""The paper's LaTeX tables (validation/paper.py, `campaign table`): number formats, escaping,
curated labels, the structure of the generated .tex and the stage's wiring."""

from __future__ import annotations

import csv
import math
import re
from pathlib import Path

import pytest

from validation import campaign, paper
from validation.core import Check
from validation.report import write_summary
from validation.timing import SPEEDUP_COLUMNS, THROUGHPUT_COLUMNS

from .smoke import CROSSING_CHECKS, run_smoke

# The 44 checks of the full-scale summary (2026-12-06): every one needs a curated label.
FULL_IDS = (
    "voter.complete_time", "voter.exit_probability", "voter.lattice_1d", "voter.lattice_2d",
    "voter.lattice_3d", "voter.ba_heterogeneous", "voter.rho_2d", "voter.rho_2d_exponent",
    "rfvoter.same_statistics", "noisy.stationary", "nonlinear.exit", "nonlinear.time",
    "qvoter.exact_finite_n", "qvoter.pc_q3", "qvoter.pc_q4", "sznajd.complete_exit",
    "sznajd.lattice_step", "sznajd.lattice_half", "majority.stripes", "majority.coarsening",
    "mv.qc", "mv.binder", "mv.inv_nu", "mv.gamma_nu", "mv.beta_nu", "ising.tc", "ising.binder",
    "ising.inv_nu", "ising.gamma_nu", "ising.beta_nu", "ising.collapse_tc", "ising.collapse_nu",
    "ising.energy", "ising.magnetization", "potts.tc", "potts.inv_nu", "potts.gamma_nu",
    "potts.beta_nu", "deffuant.threshold", "deffuant.clusters_n2", "deffuant.clusters_n4",
    "deffuant.clusters_n6", "hk.threshold", "hk.clusters")


# --- number formats --------------------------------------------------------------------------

@pytest.mark.parametrize("value, error, text", [
    (0.2695671, 3.655e-5, "$0.26957(4)$"),
    (1.0000002, 3.9e-6, "$1.000000(4)$"),         # leading digit 3: one digit
    (0.26724, 1.79e-4, "$0.26724(18)$"),          # leading digit 1: two digits
    (0.1985, 0.00202, "$0.1985(20)$"),            # leading digit 2: two digits
    (0.5, 0.00296, "$0.500(3)$"),                 # 2.96 rounds to 3.0: one digit
    (0.5, 0.096, "$0.50(10)$"),                   # 9.6 rounds to 10: leading 1, two digits
    (-0.1234441, 0.0040357, "$-0.123(4)$"),
    (2.0, 0.0005, "$2.0000(5)$"),
    (0.0, 0.003, "$0.000(3)$"),
    (1.23, 1.5, "$1.2(15)$"),
    (24.17, 5.96, "$24(6)$"),
    (12345.0, 230.0, "$12350(230)$"),
    (6.02214e23, 3e20, r"$6.022(3)\times10^{23}$"),
    (-6.0e6, 2e5, r"$-6.00(20)\times10^{6}$"),
    (1.234e-4, 4e-6, r"$1.23(4)\times10^{-4}$"),
    (2.0, 0.0, "$2$"),                            # no error: the value as an exact one
    (0.5, 0.0, "$1/2$"),
    (0.2695671, math.nan, "$0.2695671$ (--)"),
    (math.nan, 0.1, "--"),
])
def test_uncertainty_notation(value, error, text):
    assert paper.uncertainty(value, error) == text


@pytest.mark.parametrize("value, text", [
    (1.75, "$7/4$"), (-0.125, "$-1/8$"), (1.2, "$6/5$"), (26 / 15, "$26/15$"),
    (-2 / 15, "$-2/15$"), (1.0, "$1$"), (0.5, "$1/2$"), (2.0, "$2$"), (0.0, "$0$"),
    (1 / 3, "$1/3$"), (3 / 11, "$3/11$"), (-4.0, "$-4$"),
    (2.269185314213022, "$2.269185$"), (0.994972861071817, "$0.9949729$"),
    (1e-9, r"$1\times10^{-9}$"), (1.5e8, r"$1.5\times10^{8}$"), (math.nan, "--"),
])
def test_exact_values(value, text):
    assert paper.exact(value) == text


@pytest.mark.parametrize("p, text", [
    (0.46962, "$0.47$"), (1.0, "$1.0$"), (0.0027, "$0.0027$"), (0.001, "$0.0010$"),
    (0.0101597, "$0.010$"), (9.99e-4, r"$1.0\times10^{-3}$"),
    (1.9312e-37, r"$1.9\times10^{-37}$"), (1e-300, r"$1.0\times10^{-300}$"),
    (0.0, r"$<10^{-300}$"), (math.nan, "--"), (None, "--"),
])
def test_p_values(p, text):
    assert paper.p_cell(p) == text


@pytest.mark.parametrize("sigma, flagged, text", [
    (12.787276, False, "$+12.79$"), (-0.4999, False, "$-0.50$"), (0.0, False, "$+0.00$"),
    (0.74, True, r"$+0.74{}^{\dagger}$"), (math.inf, True, r"$+\infty{}^{\dagger}$"),
    (-math.inf, False, r"$-\infty$"), (math.nan, True, r"--${}^{\dagger}$"),
])
def test_sigma(sigma, flagged, text):
    assert paper.sigma_cell(sigma, flagged) == text


@pytest.mark.parametrize("dof, text", [(math.inf, r"$\infty$"), (15.0, "15"), (13, "13"),
                                       (7.5, "7.5")])
def test_dof(dof, text):
    assert paper.dof_cell(dof) == text


# --- escaping --------------------------------------------------------------------------------

@pytest.mark.parametrize("raw, text", [
    ("a & b", r"a \& b"), ("50%", r"50\%"), ("$5", r"\$5"), ("#1", r"\#1"),
    ("x_c", r"x\_c"), ("{a}", r"\{a\}"), ("T ~ N", r"T \ensuremath{\sim} N"),
    ("L^2", r"L\textasciicircum{}2"), ("a\\b", r"a\textbackslash{}b"),
    ("a < b", r"a \textless{} b"), ("a > b", r"a \textgreater{} b"),
    ("|x|", r"\textbar{}x\textbar{}"), ("±", r"\ensuremath{\pm}"), ("≥", r"\ensuremath{\geq}"),
    ("≤", r"\ensuremath{\leq}"), ("×", r"\ensuremath{\times}"), ("μ", r"\ensuremath{\mu}"),
    ("σ", r"\ensuremath{\sigma}"), ("ν", r"\ensuremath{\nu}"), ("ε", r"\ensuremath{\varepsilon}"),
    ("ρ", r"\ensuremath{\rho}"), ("∞", r"\ensuremath{\infty}"), ("−1", r"\ensuremath{-}1"),
    ("a–b", "a--b"), ("a—b", "a---b"), ("χ²", r"\ensuremath{\chi}\ensuremath{^{2}}"),
    ("→", r"\ensuremath{\to}"), ('"Title" and "x"', "``Title'' and ``x''"),
    ("d >= 2", r"d \ensuremath{\geq} 2"), ("d <= 2", r"d \ensuremath{\leq} 2"),
    ("+-1", r"\ensuremath{\pm}1"), ("T -> 0", r"T \ensuremath{\to} 0"),
])
def test_escape(raw, text):
    assert paper.escape(raw) == text


def test_escape_leaves_no_special_character():
    raw = "&%$#_{}~^\\<>|±≥≤×μσνερ∞−–—→\"²"
    out = paper.escape(raw)
    plain = re.sub(r"\\ensuremath\{(?:[^{}]|\{[^{}]*\})*\}|\\[a-zA-Z]+(\{\})?|\\[&%$#_{}]",
                   "", out)
    assert not set(plain) & set("&%$#_{}~^\\<>|"), plain
    assert all(ord(ch) < 128 for ch in out), out


# --- curated labels ---------------------------------------------------------------------------

def test_every_full_scale_check_has_a_label():
    assert set(paper.LABELS) == set(FULL_IDS)


def _row(check: str, quantity: str, sizes: str) -> dict[str, str]:
    return {"check": check, "quantity": quantity, "sizes": sizes}


@pytest.mark.parametrize("row, part", [
    (_row("ising.tc", "T_c from the Binder crossing of L = 128 and 256", "L=16,32,64,128,256"),
     "$L=128/256$"),
    (_row("ising.tc", "T_c from the Binder crossing of L = 16 and 24", "L=8,12,16,24"),
     "$L=16/24$"),
    (_row("qvoter.pc_q3", "p_c from the Binder crossing of N = 12800 and 25600 (q = 3, ...)",
          "N=800,1600"), "$N=12800/25600$"),
    (_row("ising.inv_nu", "1/nu", "L=16,32,64,128,256 (fit L >= 32)"), "$L=32$--$256$"),
    (_row("ising.collapse_nu", "nu", "L=8,12,16,24 (collapse L >= 12)"), "$L=12$--$24$"),
    (_row("deffuant.threshold", "eps", "N=2000,4000,8000,16000,32000 (measured at N=32000)"),
     "$N=32000$"),
    (_row("hk.clusters", "slope", "N=1250,2500,5000,10000 (fit at N=10000), 15 values of eps"),
     "$N=10000$"),
    (_row("voter.lattice_1d", "b", "L=128,256,512,1024,2048 (1D)"), "$L=128$--$2048$"),
    (_row("majority.stripes", "fraction at the largest L", "L=16,32,64,128,256"), "$L=256$"),
    (_row("deffuant.clusters_n4", "major clusters at eps = 0.1044 (Delta = 4.788)",
          "N=200,400 (measured at N=400); eps=0.1044"), r"$\varepsilon=0.1044$"),
])
def test_label_sizes_follow_the_row(row, part):
    assert part in paper.observable(row)


def test_label_without_its_sizes_falls_back_to_the_base():
    text = paper.observable(_row("ising.tc", "no pair here", "nothing"))
    assert text.startswith("$T_c$") and "L=" not in text


def test_strict_label_refuses_missing_sizes():
    with pytest.raises(ValueError):
        paper.observable(_row("ising.tc", "no pair here", "nothing"), strict=True)
    with pytest.raises(ValueError):
        paper.observable(_row("new_model.some_check", "q", ""), strict=True)


def test_unknown_check_gets_its_escaped_id():
    assert paper.observable(_row("new_model.some_check", "q", "")) == r"new\_model.some\_check"


# --- the generated .tex ----------------------------------------------------------------------

_MV_WARN = ("uncertainty of the cited q_c (± 3e-05) propagated: the exponent moves by {plus} "
            "for q_c + 3e-05 and by {minus} for q_c - 3e-05 (each size's value carried along); "
            "not in the error bar")
_DEFF_THRESHOLD_WARN = (
    "threshold at every N (drift): N=2000 0.2715 ± 0.00017, N=4000 0.2706 ± 9.9e-05, "
    "N=32000 0.2696 ± 3.7e-05; the largest N is the measured value (ruling R17: no "
    "extrapolation); a residual finite-size shift may remain; gap at the largest N (N=32000): "
    "+0.0023, +0.87% of eps*; the half point over N is monotone within errors (each step "
    "toward eps* or within 2 errors of zero); no published finite-N form; diagnostic, not "
    "compared, added after the full-scale data: the P(one major) curves of successive N cross "
    "(each curve linear between its grid points; the upward crossing nearest eps*) at "
    "N=2000/4000 0.2688, N=4000/32000 0.2687; no error is attached and no prediction is made "
    "for this crossing")
_DEFF_N4_WARN = (
    "count at every N (drift): N=2000 4.061 ± 0.0096, N=8000 4.096 ± 0.0074, N=32000 4.053 ± "
    "0.005; at N=32000: 0.948 of the replicas have exactly 4; Task 11 review: the excess is a "
    "finite-N branch -- the central cluster's mass is bimodal across replicas")
_DEFF_N6_WARN = ("count at every N (drift): N=2000 5.905 ± 0.013, N=16000 6.014 ± 0.01, "
                 "N=32000 6.034 ± 0.0099; the largest N is the measured value; share of the "
                 "replicas with BKR's count (6) exactly at every N: N=2000 0.666, N=16000 0.779, "
                 "N=32000 0.803; at N=32000: 0.803 of the replicas have exactly 6")


def _check(model: str, check: str, measured: float, error: float, predicted: float,
           source: str, quantity: str, sizes: str = "L=8,16", **kw) -> Check:
    return Check(model=model, check=check, quantity=quantity, measured=measured, error=error,
                 predicted=predicted, predicted_error=kw.pop("predicted_error", 0.0),
                 source=source, sizes=sizes, statistics="100 replicas & 5% #cut_x", **kw)


def synthetic_checks() -> list[Check]:
    """Rows in registry (alphabetical) order, not in the paper's model order; one row of each
    kind: passing, flagged by p, flagged by fit p only, one-sided passing / failing, crossing
    rows, the majority-vote q_c notes and flagged Deffuant rows."""
    return [
        _check("boundedconfidence", "deffuant.threshold", 0.26957, 3.7e-5, 0.26724,
               "deffuant_rate_equation", "eps where P(one major cluster) = 1/2 at the largest N",
               "N=2000,4000,32000 (measured at N=32000)", predicted_error=1.8e-4,
               warnings=[_DEFF_THRESHOLD_WARN]),
        _check("boundedconfidence", "deffuant.clusters_n4", 4.0525, 0.005, 4.0,
               "deffuant_rate_equation", "major clusters at eps = 0.1044 (Delta = 4.788)",
               "N=2000,8000,32000 (measured at N=32000); eps=0.1044", warnings=[_DEFF_N4_WARN]),
        _check("boundedconfidence", "deffuant.clusters_n6", 6.0335, 0.0099, 6.0,
               "deffuant_rate_equation", "major clusters at eps = 0.0718 (Delta = 6.967)",
               "N=2000,16000,32000 (measured at N=32000); eps=0.0718", warnings=[_DEFF_N6_WARN]),
        _check("boundedconfidence", "hk.clusters", 0.448, 0.011, 0.5, "hk_clusters",
               "one-sided: slope b", "N=1250,10000 (fit at N=10000), 15 values of eps",
               one_sided="below", dof=13.0, fit_p=0.0),
        _check("ising", "ising.tc", 2.2698, 7.9e-4, 2.269185314213022, "ising_tc",
               "T_c from the Binder crossing of L = 128 and 256", "L=16,32,64,128,256",
               dof=15.0),
        _check("ising", "ising.inv_nu", 0.9988, 0.031, 1.0, "ising_exponents", "1/nu",
               "L=16,32,64,128,256 (fit L >= 32)", dof=15.0, fit_p=1e-5),   # fit p flags it
        _check("mv", "mv.inv_nu", 0.9528, 0.0295, 1.0, "mv_exponents", "1/nu",
               "L=16,32,64,128,256 (fit L >= 32)", dof=15.0, fit_p=0.32,
               warnings=["slope from a line", _MV_WARN.format(plus="+0.02", minus="-0.02")]),
        _check("mv", "mv.beta_nu", -0.11496, 0.00365, -0.125, "mv_exponents", "-beta/nu",
               "L=16,32,64,128,256 (fit L >= 32)", dof=15.0, fit_p=0.44,
               warnings=[_MV_WARN.format(plus="-0.0052", minus="+0.0052")]),
        _check("sznajd", "sznajd.lattice_step", -0.10, 0.2, 0.0, "sznajd_lattice",
               "one-sided: b in w ~ L^b", "L=16,24,32 (fit L >= 24)", one_sided="below",
               dof=4.0, fit_p=0.2),                       # one-sided p not small: flagged
        _check("voter", "voter.complete_time", 1.0039, 0.0033, 1.0, "voter_complete",
               "mean consensus time / exact T(N/2)", "N=100,316,1000"),
        _check("voter", "voter.exit_probability", 0.9, 0.001, 1.0, "voter_exit",
               "P(+1) / initial fraction", "L=32 (2D)"),  # p flags it
        _check("voter", "voter.lattice_2d", 0.991, 0.0039, 1.0, "voter_lattice",
               "b in T N / M_N ~ N^b", "L=16,32,64,128,256 (2D)", fit_p=0.69),
        _check("voter", "voter.rho_2d_exponent", 1.0664, 0.0204, 1.0483356765208915,
               "voter_interface_2d", "diagnostic: b in 1/rho = A (ln t)^b + c",
               "L=512 (2D), t = 10..10000 sweeps"),
        _check("boundedconfidence", "hk.threshold", 0.20008, 9.2e-5, 0.1985, "hk_threshold",
               "eps where P(complete consensus) = 1/2 at the largest N",
               "N=1250,10000 (measured at N=10000)", predicted_error=0.00202),
        _check("qvoter", "qvoter.pc_q3", 0.33303, 0.000139, 1 / 3, "qvoter_independence",
               "p_c from the Binder crossing of N = 12800 and 25600 (q = 3)",
               "N=800,25600 (complete)", dof=49.0),
    ]


THROUGHPUT_HEADER = [
    "# ODSP timing stage (validation/timing.py, campaign.py timing)",
    "# date: 2026-12-07T20:43:30+01:00",
    "# odsp: /x/bin/odsp (ODSP 0.1.0, git 48997bb)",
    "# compiler: GCC: (GNU) 11.5.0 20240719 (Red Hat 11.5.0-15); GCC: (GNU) 13.3.0",
    "# flags (the makefile's release build, read from its text): g++ -std=c++17 -O2",
    "# cpu: Intel(R) Xeon(R) CPU E5-2643 v4 @ 3.40GHz; 12 logical CPUs; frequency governor: "
    "performance; Linux 5.14",
    "# method: seconds = median over the row's repeats (3, 5, 9; the outer loop) of "
    "wall(--steps sweeps + 1) - wall(--steps 1) (start-up removed); --threads 1",
]


def _throughput_row(model: str, variant: str, graph: str, n: int, sps: float, quote: str,
                    absorbed: bool = False) -> dict[str, str]:
    row = {k: "0" for k in THROUGHPUT_COLUMNS}
    row.update(model=model, variant=variant, graph=graph, N=str(n), sweeps_per_second=str(sps),
               updates_per_second=str(sps * n), quote=quote, absorbed=str(absorbed).lower(),
               repeats="3", options="--q 3")
    return row


def _write_csv(path: Path, header: list[str], columns, rows: list[dict[str, str]]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        f.write("".join(h + "\n" for h in header))
        w = csv.DictWriter(f, fieldnames=columns)
        w.writeheader()
        w.writerows(rows)


def write_timing(root: Path) -> None:
    rows = [   # not in the paper's model order: HK first
        _throughput_row("hk", "synchronous", "complete", 4096, 5818.1, "5800 (5700-5900) sweeps/s"),
        _throughput_row("voter", "default", "lattice", 4096, 8740.2, "8700 (8700-12000) sweeps/s"),
        _throughput_row("majority", "default", "lattice", 4096, 8260.3, "8300 (8200-8300) sweeps/s",
                        absorbed=True),
        _throughput_row("hk", "ordered", "complete", 4096, 135.9, "140 (140-140) sweeps/s", True),
        _throughput_row("voter", "default", "lattice", 1000000, 12.2, "12 (12-12) sweeps/s"),
        _throughput_row("majority", "default", "lattice", 1000000, 10.98, "11 (11-11) sweeps/s"),
        _throughput_row("hk", "ordered", "complete", 10000, 22.28, "22 (22-22) sweeps/s", True),
        _throughput_row("hk", "synchronous", "complete", 1000000, 20.4, "20 (20-20) sweeps/s"),
    ]
    _write_csv(root / "timing.csv", THROUGHPUT_HEADER, THROUGHPUT_COLUMNS, rows)
    speed_header = THROUGHPUT_HEADER + [
        "# rf-voter against voter: coarsening from a random +/-1 state on a periodic 128x128 "
        "lattice to consensus (at most 400000 sweeps), seeds 1, 2, 3, 4, 5, one run per model "
        "and seed",
        "# regime: the rf-voter's sampler in the window (direct until the first sweep where its "
        "rho differs from the voter's with the same seed, jump after it, unknown from a sweep "
        "ending above 0.075 minus 3 rms sweep-to-sweep steps of rho until a sweep ends below "
        "0.05); windows per rf-voter label: {'direct': 1} (mixed and unknown are left out)"]

    def srow(regime, lo, hi, s, err, seeds):
        row = {k: "0" for k in SPEEDUP_COLUMNS}
        row.update(regime=regime, rho_lo=lo, rho_hi=hi, speedup=s, speedup_err=err, seeds=seeds)
        return row
    _write_csv(root / "timing_speedup.csv", speed_header, SPEEDUP_COLUMNS, [
        srow("direct", "0.1", "0.15", "0.86605148", "0.00481031168", "5"),
        srow("jump", "0", "0.005", "24.1707472", "5.9631277", "3"),
        srow("jump", "0.005", "0.01", "9.93395736", "nan", "3")])


def _strip_comments(tex: str) -> str:
    return "\n".join(re.sub(r"(?<!\\)%.*", "", line) for line in tex.splitlines())


def assert_balanced(tex: str) -> None:
    """Braces balance (escaped \\{ \\} aside) and every \\begin{x} has its \\end{x}."""
    body = re.sub(r"\\[{}]", "", _strip_comments(tex))
    depth = 0
    for ch in body:
        depth += {"{": 1, "}": -1}.get(ch, 0)
        assert depth >= 0, "a } closes nothing"
    assert depth == 0, f"{depth} unclosed {{"
    stack: list[str] = []
    for kind, env in re.findall(r"\\(begin|end)\{([^}]*)\}", body):
        if kind == "begin":
            stack.append(env)
        else:
            assert stack and stack[-1] == env, f"\\end{{{env}}} does not close {stack}"
            stack.pop()
    assert not stack, f"unclosed environments {stack}"


def _columns(spec: str) -> int:
    """The number of columns of a tabular / longtable column spec (l, c, r, p{..})."""
    spec = re.sub(r"@\{[^}]*\}", "", spec)
    spec = re.sub(r"[pmb]\{[^}]*\}", "p", spec)
    return sum(spec.count(ch) for ch in "lcrp")


def _cells(row: str) -> int:
    """The columns a table row spans: its &-separated cells, \\multicolumn{n} counted n."""
    cells = re.split(r"(?<!\\)&", row)
    total = 0
    for c in cells:
        m = re.match(r"\s*\\multicolumn\{(\d+)\}", c)
        total += int(m.group(1)) if m else 1
    return total


def table_rows(tex: str, env: str) -> tuple[int, list[str]]:
    """The column count of the first `env` (longtable or tabular) and its rows (split at \\\\),
    rules and longtable markers removed."""
    body = _strip_comments(tex)
    m = re.search(r"\\begin\{" + env + r"\}(\[[^\]]*\])?\{((?:[^{}]|\{[^{}]*\})*)\}(.*?)\\end\{"
                  + env + r"\}", body, re.S)
    assert m, f"no {env}"
    rows = []
    for part in re.split(r"\\\\(?:\[[^\]]*\])?", m.group(3)):
        part = re.sub(r"\\(toprule|midrule|bottomrule|endfirsthead|endhead|endfoot|"
                      r"endlastfoot|addlinespace)(\[[^\]]*\])?|\\caption(\[[^\]]*\])?\{.*\}|"
                      r"\\label\{[^}]*\}",
                      "", part, flags=re.S).strip()
        if part:
            rows.append(part)
    return _columns(m.group(2)), rows


@pytest.fixture
def generated(tmp_path) -> tuple[Path, list[str]]:
    scale_root = tmp_path / "full"
    write_summary(synthetic_checks(), scale_root)
    write_timing(tmp_path)
    notes = paper.write_tables(scale_root, tmp_path)
    return scale_root / "paper", notes


def test_every_file_is_written(generated):
    out, _ = generated
    for name in ("validation_table.tex", "timing_table.tex", "speedup_table.tex",
                 "citations.tex", "README.txt"):
        assert (out / name).exists(), name
    readme = (out / "README.txt").read_text()
    assert r"\usepackage{booktabs,longtable,amsmath}" in readme
    assert "campaign table" in readme
    assert "starting point" in readme                     # the bibliography entries
    assert re.search(r"about \d+ ?pt wide", readme)        # Table 1's width estimate


@pytest.mark.parametrize("name, env", [("validation_table.tex", "longtable"),
                                       ("timing_table.tex", "tabular"),
                                       ("speedup_table.tex", "tabular")])
def test_tex_structure(generated, name, env):
    out, _ = generated
    tex = (out / name).read_text()
    assert_balanced(tex)
    ncols, rows = table_rows(tex, env)
    assert rows
    for row in rows:
        assert _cells(row) == ncols, (ncols, row)


def test_citations_resolve(generated):
    out, _ = generated
    tex = (out / "validation_table.tex").read_text()
    bib = (out / "citations.tex").read_text()
    assert_balanced(bib)
    cited = set(re.findall(r"\\cite\{([^}]*)\}", tex))
    items = re.findall(r"\\bibitem\{([^}]*)\}", bib)
    assert cited == set(items) and len(items) == len(set(items))
    assert cited == {c.source for c in synthetic_checks()}


# The keys the full-scale Table 1 cites: each needs a curated bibliography entry.
FULL_SOURCES = {
    "voter_complete", "voter_exit", "voter_lattice", "voter_heterogeneous", "voter_interface_2d",
    "rejection_free", "noisy_voter", "nonlinear_voter", "qvoter_independence", "sznajd_complete",
    "sznajd_lattice", "majority_stripes", "majority_coarsening", "mv_qc", "mv_binder",
    "mv_exponents", "ising_tc", "ising_binder", "ising_exponents", "ising_energy",
    "ising_magnetization", "potts_tc", "potts_exponents", "deffuant_rate_equation",
    "hk_threshold", "hk_clusters"}


def test_bibliography_is_curated():
    """Every cited key has a short curated reference built from theory.CITATIONS: each year it
    gives appears in that key's CITATIONS text (or in birth_death's, for the chain results),
    and no internal identifier (file, function, key, audit note) leaks into the paper."""
    from validation.theory import CITATIONS
    assert FULL_SOURCES <= set(paper.BIBLIOGRAPHY) <= set(CITATIONS)
    for key, text in paper.BIBLIOGRAPHY.items():
        source = CITATIONS[key] + CITATIONS["birth_death"]
        for year in re.findall(r"\b(1[89]\d\d|20\d\d)\b", text):
            assert year in source, (key, year)
        assert re.search(r"\b(1[89]|20)\d\d\)", text), key   # at least one dated reference
        assert not re.search(r"\.py|\w_\w|\w\(\)|verified|Task \d|ruling|theory\.", text), (key, text)


def test_citations_file_has_no_internal_notes(generated):
    out, _ = generated
    bib = (out / "citations.tex").read_text()
    body = _strip_comments(bib)
    items = re.findall(r"\\bibitem\{[^}]*\}(.*)", body)
    assert items
    for item in items:
        assert not re.search(r"\.py|\\_|verified|Task \d|ruling|theory\.", item), item


def _body_rows(out: Path) -> dict[str, str]:
    """The table body's rows keyed by check id (found by each row's rendered label)."""
    _, rows = table_rows((out / "validation_table.tex").read_text(), "longtable")
    found = {}
    for c in synthetic_checks():
        label = paper.observable({"check": c.check, "quantity": c.quantity, "sizes": c.sizes})
        match = [r for r in rows if r.startswith(paper.RAGGED + label)]
        assert len(match) == 1, (c.check, label)
        found[c.check] = match[0]
    return found


def test_flagged_rows_carry_the_dagger(generated):
    out, _ = generated
    rows = _body_rows(out)
    for c in synthetic_checks():
        assert (r"{}^{\dagger}" in rows[c.check]) == c.flagged, c.check
    flagged = {c.check for c in synthetic_checks() if c.flagged}
    # p, fit p and a one-sided p that is not small each flag a row; a one-sided row's failing
    # fit does not
    assert {"voter.exit_probability", "ising.inv_nu", "sznajd.lattice_step"} <= flagged
    assert "hk.clusters" not in flagged


def test_table_one_content(generated):
    out, _ = generated
    tex = (out / "validation_table.tex").read_text()
    rows = _body_rows(out)
    # values in concise notation; exact predictions as fractions
    assert "$0.26957(4)$ & $0.26724(18)$" in rows["deffuant.threshold"]
    assert r"\cite{deffuant_rate_equation}" in rows["deffuant.threshold"]
    assert r"$\geq 1/2$" in rows["hk.clusters"] and "$<10^{-300}$" in rows["hk.clusters"]
    # model order of the paper, not the registry's: voter first, bounded confidence last
    order = [tex.index(name) for name in ("{Voter}", "{Majority vote}", "{Ising (Metropolis)}",
                                          "{Deffuant / Hegselmann--Krause}")]
    assert order == sorted(order)
    # one-sided rows in their own block, after every two-sided row
    block = tex.index("Qualitative checks (one-sided)")
    assert tex.index(rows["hk.clusters"]) > block and tex.index(rows["sznajd.lattice_step"]) > block
    assert tex.index(rows["voter.exit_probability"]) < block
    # footnotes: letters in order of first use, each explained once below the table
    notes = _footnotes(tex)
    assert list(notes) == list("abcdefghij"[:len(notes)])
    crossing = _letter(notes, "Crossing, threshold or largest-size value")
    flagged = _letter(notes, "Deffuant rows flagged")
    qc = _letter(notes, "Evaluated at the cited $q_c$")
    for check in ("ising.tc", "deffuant.threshold", "qvoter.pc_q3", "hk.threshold"):
        assert crossing in _markers(rows[check]), check
    for check in ("deffuant.threshold", "deffuant.clusters_n4", "deffuant.clusters_n6"):
        assert flagged in _markers(rows[check]), check
    for check in ("mv.inv_nu", "mv.beta_nu"):
        assert _markers(rows[check]) == [qc], check
    assert not _markers(rows["voter.complete_time"])
    assert "no extrapolation" in notes[crossing]
    assert "relative to the cited" in notes[qc]
    assert r"\pm0.02" in notes[qc] and r"\mp0.0052" in notes[qc] and r"3\times10^{-5}" in notes[qc]
    # flagged Deffuant rows: one factual sentence each, numbers from the warnings
    text = notes[flagged]
    assert "0.87" in text and "N=8000" in text.replace(" ", "")      # n4: peak at N = 8000
    assert "0.2688" in text and "diagnostic" in text                 # crossings of successive N
    n4 = text[text.index("4 major clusters"):text.index("6 major clusters")]
    n6 = text[text.index("6 major clusters"):]
    assert "finite-$N$ branch" in n4
    assert "branch" not in n6 and "deviation" not in n6 and "excess" not in n6
    assert "rises monotonically" in n6 and "5.905" in n6 and "6.034" in n6
    assert "80.3" in n6 and "66.6" in n6 and "not resolved" in n6
    # definitions and how the predictions are built
    m_n = _letter(notes, "$M_N=")
    assert m_n in _markers(rows["voter.lattice_2d"]) and "hitting time" in notes[m_n]
    rho = _letter(notes, "Predicted: the same unweighted fit")
    assert rho in _markers(rows["voter.rho_2d_exponent"]) and "exact" in notes[rho]
    bkr = _letter(notes, "Major cluster")
    for check in ("deffuant.threshold", "deffuant.clusters_n4"):
        assert bkr in _markers(rows[check]), check
    assert "1.871" in notes[bkr] and "integration mesh" in notes[bkr]
    hk = _letter(notes, "Predicted: the midpoint")
    assert hk in _markers(rows["hk.threshold"]) and r"\sqrt{3}" in notes[hk]
    # labels name the graph
    assert "complete graph" in rows["qvoter.pc_q3"].split("&")[0]
    assert "square lattice" in rows["sznajd.lattice_step"].split("&")[0]
    # the caption states the flag levels from the checks' own thresholds, and p_1
    caption = tex[tex.index(r"\caption"):tex.index(r"\endfirsthead")]
    assert "0.0027" in caption and "0.00135" in caption and "number of chains minus 1" in caption
    assert "$p_1" in caption and r"one-sided $p$" not in tex.split(r"\endlastfoot")[1]
    assert r"\setlength{\LTcapwidth}{\linewidth}" in tex


def _footnotes(tex: str) -> dict[str, str]:
    """Table 1's footnotes (in the last foot), letter -> text."""
    foot = tex[tex.index(r"\bottomrule"):tex.index(r"\endlastfoot")]
    return dict(re.findall(r"\\textsuperscript\{([a-z])\}~(.*?)(?=\\par |\}\\\\\s*$)", foot,
                           re.S))


def _letter(notes: dict[str, str], start: str) -> str:
    (letter,) = [k for k, v in notes.items() if v.startswith(start)]
    return letter


def _markers(row: str) -> list[str]:
    """The footnote letters after a row's label."""
    m = re.search(r"\\textsuperscript\{([a-z](?:,[a-z])*)\}", row.split("&")[0])
    return m.group(1).split(",") if m else []


def test_timing_tables(generated):
    out, _ = generated
    timing = (out / "timing_table.tex").read_text()
    assert "8700 (8700--12000)" in timing and "Xeon" in timing and "48997bb" in timing
    assert "performance" in timing and "2026-12-07" in timing and "-O2" in timing
    _, rows = table_rows(timing, "tabular")
    (hk,) = [r for r in rows if "ordered" in r]
    assert hk.startswith("HK (ordered)")
    cells = hk.split("&")
    assert r"{}^{\dagger}" in cells[3] and r"{}^{\dagger}" in cells[4]   # large N is 10^4: marked
    assert r"\dagger}$~at $N=10^{4}$" in timing or r"{}^{\dagger}$ at $N=10^{4}$" in timing
    # rows in Table 1's model order, short names and graphs
    body = [r for r in rows if r.split("&")[0].strip() and "Model" not in r.split("&")[0]]
    names = [r.split("&")[0].strip() for r in body]
    assert names == ["Voter", "Majority rule", "HK (sync.)", "HK (ordered)"]
    assert all(r.split("&")[1].strip() in ("lattice", "complete") for r in body)
    # the compiler that built ODSP (the newest named in the binary), not the system's crt one
    assert "13.3.0" in timing and "11.5.0" not in timing
    speed = (out / "speedup_table.tex").read_text()
    assert r"$24\pm6$" in speed and r"$0.866\pm0.005$" in speed
    _, rows = table_rows(speed, "tabular")
    (nan_row,) = [r for r in rows if "0.005, 0.01" in r]
    assert "--" in nan_row.split("&")[2]
    assert "128" in speed and "5 seeds" in speed
    # the caption describes both regimes as they are (the direct regime keeps no bookkeeping)
    # and gives the thresholds the CSV's run used
    assert "bookkeeping" not in speed and "drawn as the voter's" in speed
    assert r"entered when $\rho$ falls below 0.05 and left when it exceeds 0.075" in speed


def test_speedup_caption_without_regime_line(tmp_path):
    """A speed-up CSV whose preamble has no regime line (or another wording) gets the caption
    without thresholds, rather than wrong ones."""
    path = tmp_path / "timing_speedup.csv"
    row = {k: "1" for k in SPEEDUP_COLUMNS}
    row.update(regime="jump", rho_lo="0", rho_hi="0.005", speedup="20", speedup_err="nan")
    _write_csv(path, ["# rf-voter against voter: on a periodic 64x64 lattice"],
               SPEEDUP_COLUMNS, [row])
    speed = paper.speedup_table(path, "small")
    assert "drawn as the voter's" in speed and "falls below" not in speed
    assert_balanced(speed)


def test_missing_timing_is_skipped_with_a_note(tmp_path):
    scale_root = tmp_path / "small"
    write_summary(synthetic_checks(), scale_root)
    notes = paper.write_tables(scale_root, tmp_path)
    out = scale_root / "paper"
    assert (out / "validation_table.tex").exists()
    assert not (out / "timing_table.tex").exists() and not (out / "speedup_table.tex").exists()
    assert any("timing.csv" in n and "skipped" in n for n in notes)


def test_missing_summary_fails(tmp_path):
    with pytest.raises(FileNotFoundError):
        paper.write_tables(tmp_path / "full", tmp_path)


def test_full_summary_renders():
    """The local full-scale summary (not tracked), when present: every row has its label and
    renders once, with the dagger exactly on the rows the summary flags."""
    path = campaign.DEFAULT_ROOT / "full" / "summary.csv"
    if not path.exists():
        pytest.skip("no full-scale summary")
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    tex = paper.validation_table(rows, "full")
    assert_balanced(tex)
    ncols, body = table_rows(tex, "longtable")
    assert all(_cells(r) == ncols for r in body)
    for r in rows:
        assert r["check"] in paper.LABELS
        label = paper.observable(r)
        # the same label can head rows of two models (U* of Ising and of the majority vote)
        (line,) = [b for b in body if b.startswith(paper.RAGGED + label)
                   and paper.uncertainty(float(r["measured"]), float(r["error"])) in b]
        c = paper.check_from_row(r)
        assert (r"{}^{\dagger}" in line) == c.flagged, r["check"]
        letter = _letter(_footnotes(tex), "Crossing, threshold or largest-size value")
        assert (letter in _markers(line)) == (r["check"] in CROSSING_CHECKS), r["check"]
        assert r["source"] in paper.BIBLIOGRAPHY, r["source"]


# --- the stage -------------------------------------------------------------------------------

def test_table_stage(tmp_path, odsp_bin):
    run_smoke(tmp_path, odsp_bin, "rfvoter", ["rfvoter.same_statistics"])
    run_smoke(tmp_path, odsp_bin, "nonlinear", ["nonlinear.exit", "nonlinear.time"])
    code = campaign.main(["table", "--scale", "smoke", "--root", str(tmp_path)])
    assert code == 0
    out = tmp_path / "smoke" / "paper"
    tex = (out / "validation_table.tex").read_text()
    assert_balanced(tex)
    assert "Rejection-free voter" in tex and "Nonlinear voter" in tex
    log = (tmp_path / "smoke" / "log.txt").read_text()
    assert "[table]" in log and "validation_table.tex" in log
    assert "timing.csv" in log                         # absent here: skipped with a note


def test_crossing_checks_live_in_core():
    import inspect
    from validation import core
    from . import smoke
    assert smoke.CROSSING_CHECKS is core.CROSSING_CHECKS
    assert ".tests" not in inspect.getsource(paper)       # no production import of test code


@pytest.mark.parametrize("content", ["", "model,check\n", "model,check\nvoter,voter.exit\n"])
def test_table_stage_refuses_a_bad_summary(tmp_path, content):
    """An empty summary (no rows) and one missing columns are refused: FAILED in log.txt."""
    (tmp_path / "smoke").mkdir()
    (tmp_path / "smoke" / "summary.csv").write_text(content)
    assert campaign.main(["table", "--scale", "smoke", "--root", str(tmp_path)]) == 1
    assert "FAILED" in (tmp_path / "smoke" / "log.txt").read_text()


def test_table_stage_without_summary(tmp_path):
    assert campaign.main(["table", "--scale", "smoke", "--root", str(tmp_path)]) == 1
    assert "FAILED" in (tmp_path / "smoke" / "log.txt").read_text()


def test_speedup_cell_without_error_keeps_three_significant_figures():
    """A bin without an error bar (too few windows or seeds) still shows how far the speed-up is
    from 1: three significant figures, trailing zeros kept (1.03, not 1; 1.00, not 1)."""
    from validation.paper import _speedup_cell
    assert _speedup_cell("1.0296628", "nan") == r"$1.03\pm{}$--"
    assert _speedup_cell("1.0001", "") == r"$1.00\pm{}$--"
    assert _speedup_cell("32.6038964", "nan") == r"$32.6\pm{}$--"
    assert _speedup_cell("7.81482828", "nan") == r"$7.81\pm{}$--"
    assert _speedup_cell("123.4", "nan") == r"$123\pm{}$--"
    assert _speedup_cell("nan", "nan") == "--"
