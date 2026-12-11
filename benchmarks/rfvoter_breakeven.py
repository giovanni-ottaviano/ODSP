"""Tabulate the rf-voter break-even benchmark (benchmarks/rfvoter_breakeven.cpp).

    python/.venv/bin/python benchmarks/rfvoter_breakeven.py breakeven.csv [more.csv ...]

Reads the benchmark's CSV rows (system,model,seed,rho_lo,rho_hi,sweeps,seconds; a header line
and the older 6-column layout without rho_hi are accepted), pools the sweeps and seconds of all
seeds per system, model and rho bin, and prints a Markdown table of the voter's microseconds
per sweep and the ratios voter / rf-direct and voter / rf-jump (seconds per sweep; > 1 means
the rf-voter is faster). Then, per system, the break-even of the jump regime: where
voter / rf-jump crosses 1 going up in rho, by linear interpolation between bin centres; and
the smallest voter / rf-direct ratio over bins with at least MIN_SWEEPS voter sweeps (the
direct regime must not be slower). Finally the constants that the rule used for
RejectionFreeVoterModel suggests: LEAVE_JUMP_ABOVE = the smallest break-even rounded DOWN to a
multiple of 0.005 (never above the break-even, so the jump regime never runs where it is slower),
ENTER_JUMP_BELOW = 0.7 x that, rounded to the nearest 0.005 (and never above LEAVE_JUMP_ABOVE).
"""
from __future__ import annotations

import csv
import sys
from collections import defaultdict

import numpy as np

MIN_SWEEPS = 100      # bins with fewer voter sweeps are too noisy for the direct-regime check
MODELS = ("voter", "rf-direct", "rf-jump")


def read(paths: list[str]) -> dict[tuple[str, str, float, float], list[float]]:
    """(system, model, rho_lo, rho_hi) -> [sweeps, seconds], pooled over seeds and files."""
    rows: list[tuple[str, str, float, float | None, int, float]] = []
    for path in paths:
        with open(path, newline="") as f:
            for r in csv.reader(f):
                if not r or r[0] in ("system", "dim") or r[0].startswith("#"):
                    continue
                if len(r) == 7:
                    rows.append((r[0], r[1], float(r[3]), float(r[4]), int(r[5]), float(r[6])))
                elif len(r) == 6:     # older layout: no rho_hi
                    rows.append((r[0], r[1], float(r[3]), None, int(r[4]), float(r[5])))
                else:
                    raise ValueError(f"{path}: expected 6 or 7 columns, got {r}")
    # without rho_hi a bin ends at the next lower edge seen anywhere in the input (else at 1)
    lows = sorted({r[2] for r in rows})
    agg: dict[tuple[str, str, float, float], list[float]] = defaultdict(lambda: [0, 0.0])
    for system, model, lo, hi, sweeps, seconds in rows:
        if hi is None:
            hi = next((x for x in lows if x > lo), 1.0)
        a = agg[(system, model, lo, hi)]
        a[0] += sweeps
        a[1] += seconds
    return agg


def break_even(centres: np.ndarray, ratio: np.ndarray) -> float:
    """First rho (going up) where ratio crosses from > 1 to <= 1, interpolated linearly between
    bin centres; nan if it never does."""
    for j in range(len(ratio) - 1):
        if ratio[j] > 1.0 >= ratio[j + 1]:
            return float(centres[j] + (ratio[j] - 1.0) * (centres[j + 1] - centres[j])
                         / (ratio[j] - ratio[j + 1]))
    return float("nan")


def round_to(x: float, step: float = 0.005) -> float:
    return round(round(x / step) * step, 6)


def floor_to(x: float, step: float = 0.005) -> float:
    """x rounded down to a multiple of step (a value already on the grid, up to floating-point
    error, stays where it is)."""
    return round(np.floor(x / step + 1e-9) * step, 6)


def main(paths: list[str]) -> int:
    if not paths:
        print(__doc__)
        return 2
    agg = read(paths)
    systems = sorted({k[0] for k in agg})
    print("| system | rho bin | sweeps (voter) | voter us/sweep | voter/rf-direct | voter/rf-jump |")
    print("|---|---|---|---|---|---|")
    found: list[tuple[str, float, float]] = []    # system, break-even, worst direct ratio
    for s in systems:
        bins = sorted({(k[2], k[3]) for k in agg if k[0] == s})
        centres, jump, direct, voter_sweeps = [], [], [], []
        for lo, hi in bins:
            per = {m: agg.get((s, m, lo, hi)) for m in MODELS}
            if not all(per.values()):
                continue
            sps = {m: per[m][1] / per[m][0] for m in MODELS}
            rd, rj = sps["voter"] / sps["rf-direct"], sps["voter"] / sps["rf-jump"]
            print(f"| {s} | [{lo:g}, {hi:g}) | {per['voter'][0]} | {sps['voter'] * 1e6:.1f} | "
                  f"{rd:.3f} | {rj:.3f} |")
            centres.append(0.5 * (lo + hi))
            jump.append(rj)
            direct.append(rd)
            voter_sweeps.append(per["voter"][0])
        if centres:
            be = break_even(np.array(centres), np.array(jump))
            ok = np.array(voter_sweeps) >= MIN_SWEEPS
            worst = float(np.min(np.array(direct)[ok])) if ok.any() else float("nan")
            found.append((s, be, worst))
    print()
    for s, be, worst in found:
        print(f"{s}: jump-regime break-even rho = {be:.4f}; smallest voter/rf-direct over bins "
              f"with >= {MIN_SWEEPS} voter sweeps = {worst:.3f}")
    finite = [be for _, be, _ in found if np.isfinite(be)]
    if finite:
        leave = floor_to(min(finite))
        enter = min(round_to(0.7 * leave), leave)
        print(f"smallest break-even {min(finite):.4f}: suggests LEAVE_JUMP_ABOVE = {leave:g}, "
              f"ENTER_JUMP_BELOW = {enter:g} (include/RejectionFreeVoterModel.hpp; keep "
              "validation/timing.py's LEAVE_JUMP / ENTER_JUMP equal to them)")
    else:
        print("no break-even found: rho never crossed it in these runs (longer caps or smaller "
              "systems)")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
