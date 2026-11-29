"""The campaign's summary table: one row per check, as CSV and as a Markdown table."""

from __future__ import annotations

import csv
import math
from collections.abc import Sequence
from pathlib import Path

from scipy import stats

from .core import Check

COLUMNS = ("model", "check", "quantity", "measured", "error", "predicted", "predicted_error",
           "source", "sigma", "dof", "p", "tolerance_sigma", "one_sided", "sizes", "statistics",
           "warnings", "figure")


def _num(x: float) -> str:
    """Round-trip form for the CSV ('nan' and 'inf' as such)."""
    x = float(x)
    if math.isnan(x) or math.isinf(x):
        return str(x)
    return repr(x)


def _short(x: float, digits: int = 4) -> str:
    return f"{float(x):.{digits}g}"


def _dof(x: float) -> str:
    return "∞" if math.isinf(x) else f"{x:g}"


def _cell(text: str) -> str:
    """A Markdown table cell: '|' escaped, line breaks flattened."""
    return " ".join(str(text).split()).replace("|", "\\|")


def _table(head: Sequence[str], rows: Sequence[Sequence[str]]) -> list[str]:
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    lines += ["| " + " | ".join(_cell(v) for v in row) + " |" for row in rows]
    return lines


def _predicted(c: Check) -> str:
    text = _short(c.predicted)
    if c.predicted_error:
        text += f" ± {_short(c.predicted_error, 2)}"
    return text


def _row(c: Check, predicted: str) -> tuple[str, ...]:
    return (c.model, c.check, c.quantity, f"{_short(c.measured)} ± {_short(c.error, 2)}",
            predicted, c.source, f"{c.sigma:+.2f}", _dof(c.dof),
            f"{c.p:.2g}" + (" !" if c.flagged else ""), c.sizes, c.statistics,
            "; ".join(c.warnings) or "-")


def write_summary(checks: Sequence[Check], out_dir: Path) -> None:
    """Write summary.csv (full precision, the columns of COLUMNS; warnings joined by '; ')
    and summary.md into `out_dir`. summary.md has a caption explaining sigma, dof and p, the
    table of the two-sided checks (measured ± error, predicted ± error, sigma, dof, p, and '!'
    after p when the check is flagged, p below its threshold) and a separate block of the
    one-sided (qualitative) checks with the one-sided p of their null hypothesis, '!' when
    that p is not small (ruling R16)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(COLUMNS)
        for c in checks:
            w.writerow([c.model, c.check, c.quantity, _num(c.measured), _num(c.error),
                        _num(c.predicted), _num(c.predicted_error), c.source, _num(c.sigma),
                        _num(c.dof), _num(c.p), _num(c.tolerance_sigma), c.one_sided or "",
                        c.sizes, c.statistics, "; ".join(c.warnings), c.figure or ""])
    two = [c for c in checks if not c.one_sided]
    one = [c for c in checks if c.one_sided]
    tol = sorted({c.tolerance_sigma for c in checks}) or [3.0]
    levels = ", ".join(f"p < {2 * stats.norm.sf(t):.2g} (Gaussian {t:g}σ)" for t in tol)
    head = ("model", "check", "quantity", "measured", "predicted", "source", "σ", "dof", "p",
            "sizes", "statistics", "warnings")
    rows = [_row(c, _predicted(c)) for c in two]
    thr = 2 * stats.norm.sf(tol[0])
    dofs = sorted({c.dof for c in two if math.isfinite(c.dof)})
    examples = "; ".join(f"{d:g} dof: |σ| > {stats.t.isf(thr / 2, d):.3g}" for d in dofs)
    text = ["# Validation summary", "",
            f"{len(checks)} check(s): {len(two)} compared with a predicted value, {len(one)} "
            "qualitative (one-sided). σ = (measured − predicted) / hypot(error, predicted "
            "error). dof: the degrees of freedom of the error (rulings R16, R16a) — ∞ "
            "(Gaussian) for binomial errors and errors over many independent replicas; "
            "chains − 1 for leave-one-chain-out errors of a few Markov chains, and the same for "
            "the crossings, collapses, ratios and unscaled fits built on such points; a fit "
            "whose errors were scaled by √(χ²/ν) for misfit has min(points' dof, ν), ν its "
            "residual degrees of freedom (a weak test when ν ≤ 2, said in its warnings); "
            "bootstrap time-series fits (Hotelling) keep the points' dof. p: the two-sided "
            "p-value of σ under Student's t with that dof (the normal law for ∞), the "
            "probability of a deviation at least this large if the prediction holds. '!' marks "
            f"a check to investigate, {levels}"
            + (f" (in σ for the dofs in this table: ∞: |σ| > {tol[0]:g}; {examples})"
               if examples else "")
            + f". Each p is a single test: if every prediction holds, about "
            f"{0.05 * len(two):.1f} of these {len(two)} rows are expected to have p below "
            f"0.05 and {0.01 * len(two):.1f} below 0.01 (fewer or more, since the rows are not "
            "all independent: some share runs).", ""]
    text += _table(head, rows)
    if one:
        tails = ", ".join(f"{stats.norm.sf(t):.3g}" for t in tol)
        qhead = ("model", "check", "quantity", "measured", "H0", "source", "σ", "dof",
                 "one-sided p", "sizes", "statistics", "warnings")
        qrows = [_row(c, f"≥ {_predicted(c)}") for c in one]
        text += ["", "## Qualitative (one-sided) checks", "",
                 "Inequalities where no value is predicted (e.g. an exponent that must be "
                 "negative). H0: the measured quantity is at least the bound in column H0 "
                 "(the inequality fails); one-sided p = P(T ≤ σ) under Student's t with the "
                 "row's dof. The check passes when that p is small; '!' marks a row whose "
                 f"one-sided p is not below {tails} (the one-sided Gaussian 3σ level).", ""]
        text += _table(qhead, qrows)
    (out_dir / "summary.md").write_text("\n".join(text) + "\n", encoding="utf-8")
