"""The noisy voter model's check (validation/models/noisy.py), at smoke scale."""

from __future__ import annotations

from validation.models import MODELS

from .smoke import run_smoke


def test_noisy_smoke(tmp_path, odsp_bin):
    assert "noisy" in MODELS
    (row,) = run_smoke(tmp_path, odsp_bin, "noisy", ["noisy.stationary"])
    assert float(row["predicted"]) == 1.0          # <m^2>_sim / <m^2>_exact
    assert float(row["dof"]) == 7                   # R16: 8 chains at smoke, chains - 1


def test_bin_index_one_lattice_value_per_bin():
    """With --bins N + 1 over [-1, 1] each bin holds exactly one m = (2n - N)/N, and the
    driver's floor rule (upper edge in the last bin) is reproduced."""
    import numpy as np

    from validation.models.noisy import bin_index

    for N in (32, 100, 256):
        assert list(bin_index(N, -1.0, 1.0, N + 1)) == list(range(N + 1))
    # a range that does not reach +-1: values outside are clamped to the end bins
    idx = bin_index(10, -0.6, 0.6, 3)
    assert idx[0] == 0 and idx[-1] == 2 and np.all(np.diff(idx) >= 0)


def test_footer_names_every_panel_b5():
    """B5: the footer of the three-panel figure describes every panel's run (each noise), not
    only the first."""
    import dataclasses

    from odspy.io import Provenance

    from validation.models.noisy import footer_provenance
    base = Provenance(version="0.1.0", commit="abc", config={"model": "noisy-voter", "n": "256"})
    provs = [dataclasses.replace(base, config={**base.config, "noise": v})
             for v in ("0.001171875", "0.00390625", "0.01171875")]
    text = footer_provenance(provs).caption()
    for v in ("0.001171875", "0.00390625", "0.01171875"):
        assert v in text
    assert "ODSP 0.1.0" in text and "n=256" in text


def test_footer_lists_commits_of_mixed_runs():
    """A cosmetic footer must not stop the analysis: runs from different commits are listed,
    not refused (review minor 2)."""
    import dataclasses

    from odspy.io import Provenance

    from validation.models.noisy import footer_provenance
    base = Provenance(version="0.1.0", commit="abc", config={"model": "noisy-voter", "noise": "1"})
    other = dataclasses.replace(base, commit="def")
    text = footer_provenance([base, other]).caption()
    assert "abc" in text and "def" in text
