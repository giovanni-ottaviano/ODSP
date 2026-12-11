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


def test_rfvoter_rings_reach_the_jump_regime():
    """Every scale's ring is long enough that 2 domain walls (rho = 2/L) lie below the rf-voter's
    entry threshold, so the check exercises its jump regime, not only its direct regime (which
    is the voter's code)."""
    from validation.models import rfvoter
    from validation.timing import ENTER_JUMP

    for scale in ("smoke", "small", "full"):
        L = rfvoter.SCALE[scale][0]
        assert 2 / L < ENTER_JUMP, (scale, L)
