"""PR #11408 [[600,120,8]] and PR #11409 [[620,124,8]], from the bundled templates."""

import json

import pytest

from conftest import DATA
from liftcert import from_challenge_json, validate
from liftcert.cert import is_nontrivial_logical
from liftcert.css import checks_digest
from liftcert.data import pr11408_template, pr11409_template

CASES = [
    (pr11408_template, "600-120-8.json", 600, 120, 30),
    (pr11409_template, "620-124-8.json", 620, 124, 31),
]


@pytest.mark.parametrize("loader,fname,n,k,m", CASES)
def test_reproduces_merged_entry(loader, fname, n, k, m):
    t = loader()
    assert t.m == m and t.n_blocks == 20 and t.is_cpm
    code = t.build()
    rep = validate(code)  # orthogonal, k > 0, one Tanner component
    assert (rep.n, rep.k, rep.w, rep.components) == (n, k, 6, 1)
    merged = from_challenge_json(DATA / fname)
    assert checks_digest(code) == checks_digest(merged)


@pytest.mark.parametrize("loader,fname,n,k,m", CASES)
def test_merged_witnesses_are_weight_8_logicals(loader, fname, n, k, m):
    doc = json.loads((DATA / fname).read_text())
    code = loader().build()
    for side in "XZ":
        w = doc["distance"][side]["witness"]
        assert len(w) == 8 and is_nontrivial_logical(code, side, w)
        assert doc["distance"][side]["confidence"] == "upper_bound"
