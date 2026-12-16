import json

import numpy as np
import pytest

from conftest import steane, tiny_gb_codes
from liftcert import CSSCode, InvalidCodeError, from_challenge_json, inspect, to_challenge_json, validate
from liftcert.css import checks_digest, direct_sum, permute_qubits
from liftcert.gf2 import nullspace, rank


def test_gf2_rank_and_nullspace():
    rng = np.random.default_rng(0)
    for _ in range(20):
        M = rng.integers(0, 2, size=(rng.integers(1, 12), rng.integers(1, 20)), dtype=np.uint8)
        N = nullspace(M)
        assert not ((M.astype(int) @ N.T.astype(int)) % 2).any()
        assert N.shape[0] == M.shape[1] - rank(M)


def test_steane_parameters():
    rep = validate(steane())
    assert (rep.n, rep.k, rep.w, rep.components) == (7, 1, 4, 1)


def test_non_commuting_pair_is_rejected():
    hx = np.array([[1, 1, 0, 0]])
    hz = np.array([[1, 0, 1, 0]])
    c = CSSCode(hx, hz)
    assert not c.is_orthogonal()
    with pytest.raises(InvalidCodeError, match="commute"):
        validate(c)


def test_column_mismatch_rejected():
    with pytest.raises(InvalidCodeError):
        CSSCode(np.zeros((1, 3)), np.zeros((1, 4)))


def test_disjoint_copies_are_rejected():
    t = tiny_gb_codes()[0]
    one = t.build()
    two = direct_sum(one, one)
    assert two.k == 2 * one.k and two.check_weight() == one.check_weight()
    assert one.n_components() == 1 and two.n_components() == 2
    with pytest.raises(InvalidCodeError, match="disjoint copies"):
        validate(two)
    assert validate(two, require_connected=False).components == 2
    # a qubit relabeling does not hide the split
    perm = np.random.default_rng(1).permutation(two.n)
    assert permute_qubits(two, perm).n_components() == 2


def test_isolated_qubit_counts_as_component():
    c = steane()
    hx = np.hstack([c.hx, np.zeros((3, 1), dtype=np.uint8)])
    hz = np.hstack([c.hz, np.zeros((3, 1), dtype=np.uint8)])
    assert CSSCode(hx, hz).n_components() == 2


def test_zero_k_rejected():
    hx = np.array([[1, 1]])
    hz = np.array([[1, 1]])
    with pytest.raises(InvalidCodeError, match="k = 0"):
        validate(CSSCode(hx, hz))


def test_challenge_json_round_trip(tmp_path):
    c = tiny_gb_codes()[1].build()
    doc = to_challenge_json(c, name="demo")
    p = tmp_path / "c.json"
    p.write_text(json.dumps(doc))
    back = from_challenge_json(p)
    assert checks_digest(back) == checks_digest(c)
    assert doc["k"] == c.k and doc["code_type"] == "CSS"


def test_challenge_json_bad_qubit_index():
    with pytest.raises(InvalidCodeError):
        from_challenge_json({"n": 3, "checks": {"X": [[0, 5]], "Z": []}})


def test_inspect_580(code580):
    rep = inspect(code580)
    assert (rep.n, rep.k, rep.w, rep.components, rep.orthogonal) == (580, 116, 6, 1, True)
