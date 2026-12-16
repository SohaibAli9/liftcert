import itertools
from pathlib import Path

import numpy as np
import pytest

from liftcert import LiftTemplate
from liftcert.gf2 import nullspace, rref

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "examples" / "data"


def span(rows):
    """All vectors in the GF(2) span of ``rows`` as a set of bytes (tiny codes only)."""
    R, _ = rref(rows) if len(rows) else (np.zeros((0, 0), dtype=np.uint8), [])
    out = set()
    for bits in itertools.product((0, 1), repeat=R.shape[0]):
        v = np.zeros(R.shape[1], dtype=np.uint8)
        for b, r in zip(bits, R):
            if b:
                v ^= r
        out.add(v.tobytes())
    return out


def naive_distance(code, side):
    """d_side from the definition: min weight of ker(H) minus rowspace(S). Independent of liftcert.cert."""
    H, S = (code.hz, code.hx) if side == "X" else (code.hx, code.hz)
    stab = span(S)
    K = nullspace(H)
    best = None
    for bits in itertools.product((0, 1), repeat=K.shape[0]):
        v = np.zeros(code.n, dtype=np.uint8)
        for b, r in zip(bits, K):
            if b:
                v ^= r
        if v.tobytes() in stab:
            continue
        w = int(v.sum())
        best = w if best is None else min(best, w)
    return best


TINY_GB = [  # (m, a, b): generalized-bicycle codes [[2m, k, d_X]], all connected, k > 0
    (6, (0, 3), (0, 1, 2)),     # [[12,4,2]]
    (7, (0, 1, 3), (0, 1, 3)),  # [[14,6,2]]
    (9, (0, 1, 2), (0, 1, 2)),  # [[18,4,2]]
    (9, (0, 3), (0, 1, 2)),     # [[18,4,3]]
    (9, (0, 1, 2), (0, 1, 5)),  # [[18,4,4]]
    (12, (0, 3), (0, 4, 8)),    # [[24,4,2]]
    (12, (0, 3), (0, 1, 2)),    # [[24,4,3]]
    (12, (0, 3), (0, 1, 5)),    # [[24,4,4]]
]


def tiny_gb_codes():
    return [LiftTemplate.generalized_bicycle(m, a, b) for m, a, b in TINY_GB]


def steane():
    h = np.array([[1, 0, 1, 0, 1, 0, 1], [0, 1, 1, 0, 0, 1, 1], [0, 0, 0, 1, 1, 1, 1]], dtype=np.uint8)
    from liftcert import CSSCode

    return CSSCode(h, h, name="Steane")


@pytest.fixture(scope="session")
def code580():
    from liftcert import from_challenge_json

    return from_challenge_json(DATA / "580-116-10.json")
