"""Relift a CPM (single-shift) template to other cyclic lift sizes Z_m.

For a CPM template the X row block i and Z row block j commute iff, over the
column blocks l they share, the shift differences e_i[l] - f_j[l] (mod m)
come in equal pairs: P^a + P^a = 0 over GF(2). A recovered template fixes
*which* blocks pair up in every cell (its "pair partition", the structure of
Okada and Kasai, arXiv:2607.14091). Each pair (u, v) gives one linear equation

    e_i[u] - e_i[v] - f_j[u] + f_j[v] = 0

in the shifts. We solve these over Q, take an integer basis of the solution
space, and reduce random integer combinations mod m: every such draw commutes
for every m by construction. Draws are then screened for block 4-cycles, equal
block columns, Tanner connectivity (no disjoint copies), k, and a cheap
randomized distance upper bound. The bound is a screen only; it is never a
distance claim.
"""

from __future__ import annotations

import itertools
import random
from collections import defaultdict
from dataclasses import dataclass, field
from fractions import Fraction
from math import lcm

from .cert import ris_upper_bound
from .recover import LiftTemplate

Pair = tuple[int, int]


def _single(t: LiftTemplate):
    if not t.is_cpm:
        raise ValueError("relifting needs a CPM template (one shift per cell)")
    E = [{l: v[0] for l, v in e.items()} for e in t.E]
    D = [{l: v[0] for l, v in e.items()} for e in t.D]
    return E, D


def pair_partition(t: LiftTemplate) -> dict[tuple[int, int], list[Pair]]:
    """The column-block pairing of every (X block, Z block) cell of ``t``."""
    E, D = _single(t)
    P = {}
    for i, e in enumerate(E):
        for j, f in enumerate(D):
            groups = defaultdict(list)
            for l in sorted(set(e) & set(f)):
                groups[(e[l] - f[l]) % t.m].append(l)
            pairs = []
            for v, ls in groups.items():
                if len(ls) % 2:
                    raise ValueError(f"cell ({i},{j}) does not commute: difference {v} on blocks {ls}")
                pairs += [(ls[a], ls[a + 1]) for a in range(0, len(ls), 2)]
            P[(i, j)] = pairs
    return P


def _unknowns(E, D) -> dict[tuple[str, int, int], int]:
    idx = {}
    for i, e in enumerate(E):
        for l in sorted(e):
            idx[("X", i, l)] = len(idx)
    for j, f in enumerate(D):
        for l in sorted(f):
            idx[("Z", j, l)] = len(idx)
    return idx


def pairing_equations(t: LiftTemplate):
    """(rows, index): integer equation rows A with A x = 0 for valid shifts."""
    E, D = _single(t)
    idx = _unknowns(E, D)
    rows = []
    for (i, j), pairs in pair_partition(t).items():
        for u, v in pairs:
            r = [0] * len(idx)
            r[idx[("X", i, u)]] += 1
            r[idx[("X", i, v)]] -= 1
            r[idx[("Z", j, u)]] -= 1
            r[idx[("Z", j, v)]] += 1
            rows.append(r)
    return rows, idx


def integer_nullspace(rows: list[list[int]], ncols: int) -> list[list[int]]:
    """Integer basis of the rational nullspace (exact Fraction arithmetic)."""
    A = [[Fraction(x) for x in r] for r in rows]
    piv = []
    r = 0
    for c in range(ncols):
        p = next((i for i in range(r, len(A)) if A[i][c] != 0), None)
        if p is None:
            continue
        A[r], A[p] = A[p], A[r]
        inv = 1 / A[r][c]
        A[r] = [x * inv for x in A[r]]
        for i in range(len(A)):
            if i != r and A[i][c] != 0:
                f = A[i][c]
                A[i] = [a - f * b for a, b in zip(A[i], A[r])]
        piv.append(c)
        r += 1
        if r == len(A):
            break
    pivset = set(piv)
    basis = []
    for f in (c for c in range(ncols) if c not in pivset):
        v = [Fraction(0)] * ncols
        v[f] = Fraction(1)
        for i, p in enumerate(piv):
            v[p] = -A[i][f]
        den = lcm(*(x.denominator for x in v))
        basis.append([int(x * den) for x in v])
    return basis


def satisfies_pairing(base: LiftTemplate, child: LiftTemplate) -> bool:
    """True when ``child`` has the mask of ``base`` and solves its pairing equations mod child.m."""
    Eb, Db = _single(base)
    Ec, Dc = _single(child)
    if [set(e) for e in Eb] != [set(e) for e in Ec] or [set(f) for f in Db] != [set(f) for f in Dc]:
        return False
    rows, idx = pairing_equations(base)
    x = [0] * len(idx)
    for (side, i, l), k in idx.items():
        x[k] = (Ec if side == "X" else Dc)[i][l]
    return all(sum(a * b for a, b in zip(r, x)) % child.m == 0 for r in rows)


# ------------------------------------------------------------------ screens --

def has_block_4cycle(rows: list[dict[int, int]], m: int) -> bool:
    """Two row blocks sharing two column blocks with equal shift differences."""
    for e, f in itertools.combinations(rows, 2):
        dif = [(e[l] - f[l]) % m for l in sorted(set(e) & set(f))]
        if len(set(dif)) < len(dif):
            return True
    return False


def has_equal_block_columns(rows: list[dict[int, int]], m: int, n_blocks: int) -> bool:
    """Two column blocks that are the same up to one global shift (duplicated qubits)."""
    pat = defaultdict(list)
    for l in range(n_blocks):
        pat[tuple(l in e for e in rows)].append(l)
    for ls in pat.values():
        for a, b in itertools.combinations(ls, 2):
            if len({(e[a] - e[b]) % m for e in rows if a in e}) <= 1:
                return True
    return False


@dataclass
class Candidate:
    template: LiftTemplate
    n: int
    k: int
    w: int
    d_upper: int | None
    d_upper_side: str | None = None
    d_upper_witness: list[int] = field(default_factory=list)

    def to_json(self) -> dict:
        return {
            "m": self.template.m,
            "n": self.n,
            "k": self.k,
            "w": self.w,
            "d_upper": self.d_upper,
            "d_exact": False,
            "d_upper_side": self.d_upper_side,
            "d_upper_witness": self.d_upper_witness,
            "template": self.template.to_json(),
        }


@dataclass
class SweepStats:
    m: int
    drawn: int = 0
    rejected_4cycle: int = 0
    rejected_equal_columns: int = 0
    rejected_disconnected: int = 0
    rejected_k: int = 0
    kept: int = 0


def draw(base: LiftTemplate, m: int, basis, idx, rng: random.Random) -> LiftTemplate:
    """One random relift of ``base`` over Z_m from the integer solution basis."""
    coeff = [rng.randrange(m) for _ in basis]
    x = [sum(c * b[t] for c, b in zip(coeff, basis)) % m for t in range(len(idx))]
    E = [dict() for _ in base.E]
    D = [dict() for _ in base.D]
    for (side, i, l), k in idx.items():
        (E if side == "X" else D)[i][l] = (x[k],)
    return LiftTemplate(m, base.n_blocks, E, D)


def relift(
    base: LiftTemplate,
    sizes: list[int],
    draws: int = 50,
    seed: int = 0,
    ub_trials: int = 200,
    min_k: int = 1,
):
    """Sweep lift sizes; return (candidates, stats) of screened relifts."""
    rows, idx = pairing_equations(base)
    basis = integer_nullspace(rows, len(idx))
    rng = random.Random(seed)
    out: list[Candidate] = []
    stats: list[SweepStats] = []
    for m in sizes:
        st = SweepStats(m)
        for _ in range(draws):
            st.drawn += 1
            t = draw(base, m, basis, idx, rng)
            E, D = _single(t)
            if has_block_4cycle(E, m) or has_block_4cycle(D, m):
                st.rejected_4cycle += 1
                continue
            if has_equal_block_columns(E, m, t.n_blocks) or has_equal_block_columns(D, m, t.n_blocks):
                st.rejected_equal_columns += 1
                continue
            code = t.build()
            if not code.is_orthogonal():  # impossible by construction; keep as a tripwire
                raise AssertionError("relift broke commutation: pairing equations are wrong")
            if not code.is_connected():
                st.rejected_disconnected += 1
                continue
            k = code.k
            if k < min_k:
                st.rejected_k += 1
                continue
            cand = Candidate(t, code.n, k, code.check_weight(), None)
            if ub_trials > 0:
                ub = ris_upper_bound(code, trials=ub_trials, seed=rng.randrange(2**31))
                cand.d_upper, cand.d_upper_side, cand.d_upper_witness = ub.weight, ub.side, ub.support
            st.kept += 1
            out.append(cand)
        stats.append(st)
    return out, stats


def solution_dimension(base: LiftTemplate) -> tuple[int, int, int]:
    """(unknowns, equations, nullity) of the pairing system."""
    rows, idx = pairing_equations(base)
    return len(idx), len(rows), len(integer_nullspace(rows, len(idx)))


__all__ = [
    "Candidate",
    "SweepStats",
    "draw",
    "has_block_4cycle",
    "has_equal_block_columns",
    "integer_nullspace",
    "pair_partition",
    "pairing_equations",
    "relift",
    "satisfies_pairing",
    "solution_dimension",
]
