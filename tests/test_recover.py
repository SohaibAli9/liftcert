import numpy as np
import pytest

from conftest import tiny_gb_codes
from liftcert import InvalidCodeError, LiftTemplate, recover
from liftcert.css import checks_digest, permute_qubits
from liftcert.data import base_template_580, pr11408_template
from liftcert.recover import (
    block_shift,
    find_cyclic_automorphism,
    is_automorphism,
    template_from_automorphism,
    template_from_block_layout,
)


def scramble(code, seed):
    rng = np.random.default_rng(seed)
    perm = rng.permutation(code.n)
    c = permute_qubits(code, perm)
    c.hx = c.hx[rng.permutation(c.hx.shape[0])]
    c.hz = c.hz[rng.permutation(c.hz.shape[0])]
    return c, perm


def test_block_shift_is_automorphism_of_any_lift():
    t = pr11408_template()
    code = t.build()
    assert is_automorphism(code, block_shift(t.n_blocks, t.m))
    bad = np.arange(code.n)
    bad[[0, 1]] = bad[[1, 0]]
    assert not is_automorphism(code, bad)


def test_block_layout_round_trip_is_identity():
    t = pr11408_template()
    rec = template_from_block_layout(t.build(), t.m)
    assert rec.verify(t.build())
    assert checks_digest(rec.template.build()) == checks_digest(t.build())


def test_multishift_cells_round_trip():
    for t in tiny_gb_codes()[:5]:
        code = t.build()
        rec = template_from_block_layout(code, t.m)
        assert rec.verify(code)
        assert not rec.template.is_cpm or t.is_cpm


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_recover_scrambled_lift(seed):
    """Template recovery from a code whose qubits and checks were shuffled."""
    t = pr11408_template()
    code = t.build()
    scr, perm = scramble(code, seed)
    rec = recover(scr)
    assert rec.verify(scr)
    assert rec.template.m == 30 and rec.template.n_blocks == 20
    assert len(rec.template.E) == 8 and len(rec.template.D) == 8 and rec.template.is_cpm
    # the rebuilt template is the same code up to the recovered relabeling
    assert rec.template.build().k == code.k == 120


def test_recover_580_from_public_entry(code580):
    rec = recover(code580)
    assert rec.verify(code580)
    t = rec.template
    assert (t.m, t.n_blocks, len(t.E), len(t.D), t.is_cpm) == (29, 20, 8, 8, True)
    # the bundled base template is exactly what recover() returns
    assert t.to_json() == base_template_580().to_json()


def test_recover_with_given_order_and_automorphism(code580):
    sig = find_cyclic_automorphism(code580, order=29)
    assert sig is not None and is_automorphism(code580, sig)
    rec = template_from_automorphism(code580, sig)
    assert rec.verify(code580)


def test_non_automorphism_rejected(code580):
    with pytest.raises(InvalidCodeError):
        template_from_automorphism(code580, np.arange(code580.n)[::-1])


def test_template_json_round_trip():
    t = LiftTemplate.generalized_bicycle(7, (0, 1, 3), (0, 2))
    back = LiftTemplate.from_json(t.to_json())
    assert back == t
    spec = {"constructor": "external:relift.H_of", "params": pr11408_template().to_json()}
    assert LiftTemplate.from_json(spec) == pr11408_template()
