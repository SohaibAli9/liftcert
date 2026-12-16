import numpy as np
import pytest

from conftest import naive_distance, steane, tiny_gb_codes
from liftcert.cert import (
    block_orbits,
    brute_force_distance,
    certify,
    detector,
    is_nontrivial_logical,
    milp_distance,
    milp_has_logical_below,
    ris_upper_bound,
    symmetry_cases,
)
from liftcert.recover import cycles, find_cyclic_automorphism

CODES = tiny_gb_codes()


def test_fixture_set_is_nontrivial():
    assert len(CODES) >= 5
    assert len({t.build().n for t in CODES}) >= 3


def test_symmetry_cases_partition():
    orbits = block_orbits(3, 4)
    cases = symmetry_cases(orbits)
    assert cases[0] == (0, [])
    assert cases[2] == (8, list(range(8)))


def test_steane():
    c = steane()
    for side in "XZ":
        assert brute_force_distance(c, side)[0] == 3
        assert milp_distance(c, side)[0] == 3


@pytest.mark.parametrize("idx", range(len(CODES)))
def test_exact_distance_matches_definition(idx):
    """Brute force, MILP, and both with orbit reduction, against the naive definition."""
    t = CODES[idx]
    code = t.build()
    orbits = block_orbits(t.n_blocks, t.m)
    for side in "XZ":
        d = naive_distance(code, side)
        assert brute_force_distance(code, side)[0] == d
        assert brute_force_distance(code, side, orbits=orbits)[0] == d
        dm, wit, exact, _, _ = milp_distance(code, side)
        assert exact and dm == d and is_nontrivial_logical(code, side, wit)
        dr, wit, exact, _, _ = milp_distance(code, side, orbits=orbits)
        assert exact and dr == d and is_nontrivial_logical(code, side, wit)
        assert milp_has_logical_below(code, side, d - 1, orbits)[0] == "UNSAT"
        assert milp_has_logical_below(code, side, d, orbits)[0] == "SAT"


def test_orbit_reduction_enumerates_fewer_supports():
    t = CODES[-1]
    code = t.build()
    full = brute_force_distance(code, "X")
    red = brute_force_distance(code, "X", orbits=block_orbits(t.n_blocks, t.m))
    assert full[0] == red[0] and red[2] < full[2]


def test_reduction_with_searched_automorphism():
    """Orbits from a discovered automorphism (scrambled qubits) give the same d."""
    t = CODES[-1]
    code = t.build()
    rng = np.random.default_rng(5)
    from liftcert.css import permute_qubits

    scr = permute_qubits(code, rng.permutation(code.n))
    sig = find_cyclic_automorphism(scr)
    assert sig is not None
    d = naive_distance(scr, "X")
    assert milp_distance(scr, "X", orbits=cycles(sig))[0] == d


def test_detector_spans_k_classes():
    for t in CODES:
        c = t.build()
        for side in "XZ":
            assert detector(c, side).shape[0] == c.k


def test_ris_is_an_upper_bound():
    for t in CODES:
        c = t.build()
        ub = ris_upper_bound(c, trials=20, seed=0)
        d = min(naive_distance(c, "X"), naive_distance(c, "Z"))
        assert ub.weight >= d
        assert is_nontrivial_logical(c, ub.side, ub.support)


def test_certify_exact_and_partial():
    t = CODES[-1]
    c = t.build()
    wit = {s: milp_distance(c, s)[1] for s in "XZ"}
    cert = certify(c, wit, orbits=block_orbits(t.n_blocks, t.m))
    d = min(len(w) for w in wit.values())
    assert cert["d"] == d and cert["d_exact"] is True and cert["d_lower"] == d
    assert all(rung["status"] == "UNSAT" for s in cert["sides"].values() for rung in s["ladder"])
    # a heavier (non-minimal) witness: the ladder refutes it and lowers d to the truth
    x = wit["X"]
    heavier = sorted(set(x) ^ set(np.flatnonzero(c.hx[0]).tolist()))
    if is_nontrivial_logical(c, "X", heavier) and len(heavier) > len(x):
        cert2 = certify(c, {"X": heavier, "Z": wit["Z"]}, orbits=block_orbits(t.n_blocks, t.m))
        assert cert2["sides"]["X"]["status"] == "SAT" and cert2["sides"]["X"]["value"] == len(x)


def test_certify_rejects_bad_witness():
    c = steane()
    with pytest.raises(ValueError):
        certify(c, {"X": [0], "Z": [0, 1, 2]})


def test_certify_timeout_is_not_exact():
    t = CODES[-1]
    c = t.build()
    wit = {s: milp_distance(c, s)[1] for s in "XZ"}
    cert = certify(c, wit, time_limit=1e-6)
    assert cert["d_exact"] is False
