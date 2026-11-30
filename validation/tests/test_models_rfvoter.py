"""The rejection-free voter model's check (validation/models/rfvoter.py), at smoke scale."""

from __future__ import annotations

from validation.models import MODELS

from .smoke import run_smoke


def test_rfvoter_smoke(tmp_path, odsp_bin):
    assert "rfvoter" in MODELS
    (row,) = run_smoke(tmp_path, odsp_bin, "rfvoter", ["rfvoter.same_statistics"])
    assert float(row["predicted"]) == 1.0


def test_rfvoter_runs_have_their_own_seeds():
    """The voter and the rf-voter runs use different fixed seeds: with one seed the rf-voter's
    direct regime draws as the voter does, so the two means would be correlated."""
    for scale in ("smoke", "small", "full"):
        runs = {r.name: r for r in MODELS["rfvoter"].runs(scale)}
        assert set(runs) == {"voter", "rfvoter"}
        assert runs["voter"].seed != runs["rfvoter"].seed
        assert runs["voter"].seed == 611                 # the voter's runs are unchanged
