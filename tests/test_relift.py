import random

import pytest

from liftcert.data import base_template_580, pr11408_template, pr11409_template
from liftcert.recover import LiftTemplate
from liftcert.relift import (
    draw,
    has_block_4cycle,
    has_equal_block_columns,
    integer_nullspace,
    pair_partition,
    pairing_equations,
    relift,
    satisfies_pairing,
    solution_dimension,
)


def test_pairing_system_of_580_template():
    assert solution_dimension(base_template_580()) == (96, 56, 40)


def test_integer_nullspace_solves_system():
    rows, idx = pairing_equations(base_template_580())
    for b in integer_nullspace(rows, len(idx)):
        assert all(sum(x * y for x, y in zip(r, b)) == 0 for r in rows)


def test_merged_entries_are_relifts_of_the_580_template():
    base = base_template_580()
    assert satisfies_pairing(base, pr11408_template())
    assert satisfies_pairing(base, pr11409_template())


def test_perturbed_template_fails_pairing():
    t = pr11408_template()
    E = [dict(e) for e in t.E]
    l0 = next(iter(E[0]))
    E[0][l0] = ((E[0][l0][0] + 1) % t.m,)
    bad = LiftTemplate(t.m, t.n_blocks, E, t.D)
    assert not satisfies_pairing(base_template_580(), bad)
    assert not bad.build().is_orthogonal()


@pytest.mark.parametrize("m", [7, 11, 16, 30, 31, 37])
def test_every_draw_commutes(m):
    base = base_template_580()
    rows, idx = pairing_equations(base)
    basis = integer_nullspace(rows, len(idx))
    rng = random.Random(m)
    for _ in range(3):
        t = draw(base, m, basis, idx, rng)
        assert t.build().is_orthogonal()
        assert pair_partition(t)  # a commuting CPM template always has a pair partition


def test_screens():
    m = 10
    assert has_block_4cycle([{0: 0, 1: 0}, {0: 3, 1: 3}], m)
    assert not has_block_4cycle([{0: 0, 1: 0}, {0: 3, 1: 4}], m)
    assert has_equal_block_columns([{0: 1, 1: 4}, {0: 2, 1: 5}], m, 2)
    assert not has_equal_block_columns([{0: 1, 1: 4}, {0: 2, 1: 6}], m, 2)


def test_relift_sweep_keeps_only_connected_valid_codes():
    cands, stats = relift(base_template_580(), [13], draws=6, seed=1, ub_trials=5)
    assert stats[0].drawn == 6
    for c in cands:
        code = c.template.build()
        assert code.is_orthogonal() and code.is_connected() and code.k == c.k > 0
        assert c.w == 6 and c.d_upper is not None
        assert c.to_json()["d_exact"] is False
