"""Recover the cyclic-lift (quasi-cyclic) template of a CSS code.

A *cyclic lift* over Z_m of a base template replaces every nonzero cell of a
small base matrix by an m x m circulant. We store the template as

    LiftTemplate(m, n_blocks, E, D)

where ``E[i]`` (one dict per X row block) maps a column block ``l`` to the
tuple of shifts in that cell, and ``D`` does the same for Z. A cell with one
shift is a circulant permutation matrix (CPM); the Okada and Kasai
pair-partition codes use only CPM cells. The matrix convention is

    H[i*m + t, l*m + (s + t) % m] = 1   for every shift s in cell (i, l).

Such a code is invariant under the block shift sigma: (l, u) -> (l, u + 1).
Conversely, if a code in *any* qubit order has a fixed-point-free
automorphism whose column and row orbits all have the same length m, the
orbits are the blocks and the template can be read off. This module does that,
and, when no automorphism is supplied, searches for one by propagation from a
row-to-row seed (pure NumPy and Python, no graph-automorphism library).
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .css import CSSCode, InvalidCodeError

Cell = tuple[int, ...]


@dataclass
class LiftTemplate:
    m: int
    n_blocks: int
    E: list[dict[int, Cell]]
    D: list[dict[int, Cell]]

    @property
    def is_cpm(self) -> bool:
        return all(len(v) == 1 for rows in (self.E, self.D) for e in rows for v in e.values())

    @property
    def n(self) -> int:
        return self.m * self.n_blocks

    def matrix(self, side: str) -> np.ndarray:
        rows = self.E if side == "X" else self.D
        m = self.m
        H = np.zeros((len(rows) * m, self.n_blocks * m), dtype=np.uint8)
        t = np.arange(m)
        for i, e in enumerate(rows):
            for l, shifts in e.items():
                for s in shifts:
                    H[i * m + t, l * m + (s + t) % m] ^= 1
        return H

    def build(self, name: str = "") -> CSSCode:
        return CSSCode(self.matrix("X"), self.matrix("Z"), name=name)

    @classmethod
    def generalized_bicycle(cls, m: int, a, b) -> "LiftTemplate":
        """GB code: H_X = [A | B], H_Z = [B^T | A^T] with A, B circulants of shifts a, b."""
        neg = lambda v: tuple(sorted((-s) % m for s in v))  # noqa: E731
        return cls(m, 2, [{0: tuple(sorted(a)), 1: tuple(sorted(b))}], [{0: neg(b), 1: neg(a)}])

    # -- JSON: the same shape as the qldpc-challenge relift spec params --
    def to_json(self) -> dict:
        def enc(rows):
            return [{str(l): (v[0] if len(v) == 1 else list(v)) for l, v in sorted(e.items())} for e in rows]

        return {"m": self.m, "L": self.n_blocks, "E": enc(self.E), "D": enc(self.D)}

    @classmethod
    def from_json(cls, src) -> "LiftTemplate":
        doc = json.loads(Path(src).read_text()) if isinstance(src, (str, Path)) else src
        if "params" in doc:  # a challenge *.spec.json
            doc = doc["params"]

        def dec(rows):
            out = []
            for e in rows:
                out.append({int(l): tuple(v) if isinstance(v, list) else (int(v),) for l, v in e.items()})
            return out

        return cls(int(doc["m"]), int(doc["L"]), dec(doc["E"]), dec(doc["D"]))


@dataclass
class Recovery:
    """A recovered template plus the qubit relabeling that maps onto it.

    ``column_map[c]`` is the index, in ``template.build()``, of qubit ``c`` of
    the input code. Rebuilding and relabeling reproduces the input exactly
    (``recovery.verify(code)``).
    """

    template: LiftTemplate
    column_map: np.ndarray
    automorphism: np.ndarray

    def verify(self, code: CSSCode) -> bool:
        rebuilt = self.template.build()
        for side in ("X", "Z"):
            H = code.hx if side == "X" else code.hz
            want = {frozenset(int(self.column_map[c]) for c in np.flatnonzero(r)) for r in H}
            got = {frozenset(np.flatnonzero(r).tolist()) for r in (rebuilt.hx if side == "X" else rebuilt.hz)}
            if want != got or H.shape[0] != len(got):
                return False
        return True


# ------------------------------------------------------------ automorphisms --

def block_shift(n_blocks: int, m: int) -> np.ndarray:
    """sigma[(l, u)] = (l, u + 1 mod m) in the block layout c = l*m + u."""
    c = np.arange(n_blocks * m)
    return (c // m) * m + (c % m + 1) % m


def _rowsets(code: CSSCode) -> dict[str, list[frozenset]]:
    return {
        "X": [frozenset(np.flatnonzero(r).tolist()) for r in code.hx],
        "Z": [frozenset(np.flatnonzero(r).tolist()) for r in code.hz],
    }


def is_automorphism(code: CSSCode, perm, _rows=None) -> bool:
    """True when the qubit permutation maps X checks to X checks and Z to Z."""
    perm = np.asarray(perm)
    if sorted(perm.tolist()) != list(range(code.n)):
        return False
    rows = _rows or _rowsets(code)
    for side in ("X", "Z"):
        S = set(rows[side])
        if any(frozenset(int(perm[c]) for c in r) not in S for r in rows[side]):
            return False
    return True


def cycles(perm) -> list[list[int]]:
    perm = np.asarray(perm)
    seen = np.zeros(perm.size, dtype=bool)
    out = []
    for c in range(perm.size):
        if seen[c]:
            continue
        cyc = [c]
        seen[c] = True
        x = int(perm[c])
        while x != c:
            cyc.append(x)
            seen[x] = True
            x = int(perm[x])
        out.append(cyc)
    return out


def template_from_automorphism(code: CSSCode, sigma) -> Recovery:
    """Read the template off a fixed-point-free automorphism with uniform orbits."""
    sigma = np.asarray(sigma)
    rows = _rowsets(code)
    if not is_automorphism(code, sigma, rows):
        raise InvalidCodeError("sigma is not an automorphism of the code")
    blocks = cycles(sigma)
    m = len(blocks[0])
    if m < 2 or any(len(b) != m for b in blocks):
        raise InvalidCodeError(f"orbit lengths {sorted({len(b) for b in blocks})} are not uniform >= 2")
    where = {}
    for l, orb in enumerate(blocks):
        for t, c in enumerate(orb):
            where[c] = (l, t)
    column_map = np.array([where[c][0] * m + where[c][1] for c in range(code.n)])

    def side_template(side):
        rs = rows[side]
        index = {r: i for i, r in enumerate(rs)}
        done = set()
        T = []
        for r in rs:
            if r in done:
                continue
            orb = [r]
            cur = r
            while True:
                cur = frozenset(int(sigma[c]) for c in cur)
                if cur == r:
                    break
                orb.append(cur)
            if len(orb) != m or any(o not in index for o in orb):
                raise InvalidCodeError(f"{side} row orbit of length {len(orb)} (expected {m})")
            done.update(orb)
            cell: dict[int, list[int]] = {}
            for c in r:
                l, t = where[c]
                cell.setdefault(l, []).append(t)
            T.append({l: tuple(sorted(v)) for l, v in sorted(cell.items())})
        return T

    tmpl = LiftTemplate(m, len(blocks), side_template("X"), side_template("Z"))
    return Recovery(tmpl, column_map, sigma)


def template_from_block_layout(code: CSSCode, m: int) -> Recovery:
    """Template of a code whose qubits are already laid out as c = block*m + offset."""
    if code.n % m:
        raise InvalidCodeError(f"n = {code.n} is not a multiple of m = {m}")
    return template_from_automorphism(code, block_shift(code.n // m, m))


# ---------------------------------------------- automorphism search (no igraph) --

class _Search:
    """Backtracking search for qubit automorphisms with constraint propagation.

    State: a partial qubit map ``sig`` and a partial check map ``rmap``.
    Propagation rules, applied to a fixpoint:

    * a check with at least two mapped qubits has as image a check of the same
      type and weight containing all their images; if exactly one candidate
      remains, the check map is forced;
    * an unmapped qubit must map into the image of every mapped check that
      contains it, minus images already used; one candidate forces it.

    When propagation stalls the search branches on the unmapped qubit with the
    fewest candidates. Pure Python; adequate for codes up to a few thousand
    qubits whose Tanner graph has few 4-cycles.
    """

    def __init__(self, code: CSSCode):
        self.n = code.n
        self.rows = _rowsets(code)
        self.sides = [s for s in ("X", "Z") if self.rows[s]]
        self.col_rows = {s: [[] for _ in range(self.n)] for s in ("X", "Z")}
        for s in ("X", "Z"):
            for i, r in enumerate(self.rows[s]):
                for c in r:
                    self.col_rows[s][c].append(i)
        self.col_rowsets = {s: [set(v) for v in self.col_rows[s]] for s in ("X", "Z")}
        self.nodes = 0

    def _propagate(self, sig, used, rmap, rused, dirty_cols, dirty_rows):
        rows, col_rows, col_rowsets = self.rows, self.col_rows, self.col_rowsets
        while dirty_cols or dirty_rows:
            while dirty_rows:
                s, i = dirty_rows.pop()
                if (s, i) in rmap:
                    continue
                r = rows[s][i]
                known = [c for c in r if sig[c] >= 0]
                if len(known) < 2:
                    continue
                cand = set.intersection(*(col_rowsets[s][int(sig[c])] for c in known))
                cand = [j for j in cand if len(rows[s][j]) == len(r) and (s, j) not in rused]
                if not cand:
                    return False
                if len(cand) == 1:
                    rmap[(s, i)] = cand[0]
                    rused.add((s, cand[0]))
                    dirty_cols.update(c for c in r if sig[c] < 0)
            while dirty_cols:
                c = dirty_cols.pop()
                if sig[c] >= 0:
                    continue
                cand = None
                for s in self.sides:
                    for i in col_rows[s][c]:
                        j = rmap.get((s, i))
                        if j is None:
                            continue
                        img = rows[s][j]
                        cand = set(img) if cand is None else cand & img
                if cand is None:
                    continue
                cand = [y for y in cand if not used[y]]
                if not cand:
                    return False
                if len(cand) == 1:
                    sig[c] = cand[0]
                    used[cand[0]] = True
                    for s in self.sides:
                        for i in col_rows[s][c]:
                            j = rmap.get((s, i))
                            if j is not None and cand[0] not in rows[s][j]:
                                return False
                            dirty_rows.add((s, i))
        return True

    def _candidates(self, sig, used, rmap, c):
        cand = None
        for s in self.sides:
            for i in self.col_rows[s][c]:
                j = rmap.get((s, i))
                if j is not None:
                    img = self.rows[s][j]
                    cand = set(img) if cand is None else cand & img
        if cand is None:
            return None
        return sorted(y for y in cand if not used[y])

    def solutions(self, seed_rows: dict, max_nodes: int):
        """Yield complete automorphisms extending a seed check map."""
        sig = np.full(self.n, -1, dtype=np.int64)
        used = np.zeros(self.n, dtype=bool)
        rmap = dict(seed_rows)
        rused = set((s, j) for (s, _), j in seed_rows.items())
        dirty_cols = set()
        for (s, i) in seed_rows:
            dirty_cols.update(self.rows[s][i])
        stack = [(sig, used, rmap, rused, dirty_cols, set())]
        while stack:
            sig, used, rmap, rused, dc, dr = stack.pop()
            self.nodes += 1
            if self.nodes > max_nodes:
                return
            if not self._propagate(sig, used, rmap, rused, dc, dr):
                continue
            unknown = np.flatnonzero(sig < 0)
            if unknown.size == 0:
                yield sig
                continue
            best = None
            for c in unknown:
                cand = self._candidates(sig, used, rmap, int(c))
                if cand is None:
                    continue
                if best is None or len(cand) < len(best[1]):
                    best = (int(c), cand)
                    if len(cand) <= 1:
                        break
            if best is None or not best[1]:
                continue
            c, cand = best
            for y in reversed(cand):
                s2, u2 = sig.copy(), used.copy()
                s2[c] = y
                u2[y] = True
                dr2 = {(s, i) for s in self.sides for i in self.col_rows[s][c]}
                stack.append((s2, u2, dict(rmap), set(rused), set(), dr2))


def _uniform_order(sig, rows) -> int:
    """m if every qubit orbit and every check orbit of ``sig`` has length m, else 0."""
    lens = {len(c) for c in cycles(sig)}
    if len(lens) != 1:
        return 0
    m = lens.pop()
    for side in ("X", "Z"):
        for r in rows[side]:
            cur, length = r, 0
            while True:
                cur = frozenset(int(sig[c]) for c in cur)
                length += 1
                if cur == r or length > m:
                    break
            if length != m:
                return 0
    return m


def find_cyclic_automorphism(
    code: CSSCode,
    order: int | None = None,
    seed_row: int = 0,
    time_limit: float = 120.0,
    nodes_per_target: int = 5_000,
) -> np.ndarray | None:
    """Search for a fixed-point-free automorphism with uniform orbits.

    Seeds the check map with X check ``seed_row`` -> X check j for every j
    and backtracks (see ``_Search``), keeping the first automorphism found per
    target whose qubit and check orbits all have one length m >= 2. Stops at
    the first with m == ``order`` when given, else at the first with
    m^2 >= n, else returns the largest m seen before the time limit, or None. For highly symmetric codes an automorphism from an external tool
    (nauty, igraph) can be passed to ``template_from_automorphism`` instead.
    """
    search = _Search(code)
    deadline = time.monotonic() + time_limit
    w = len(search.rows["X"][seed_row])
    best, best_m = None, 0
    for j in range(len(search.rows["X"])):
        if time.monotonic() > deadline:
            break
        if j == seed_row or len(search.rows["X"][j]) != w:
            continue
        search.nodes = 0
        for sig in search.solutions({("X", seed_row): j}, nodes_per_target):
            m = _uniform_order(sig, search.rows)
            if m < 2 or (order is not None and m != order):
                if time.monotonic() > deadline:
                    break
                continue
            if m > best_m and is_automorphism(code, sig, search.rows):
                best, best_m = sig, m
            break
        if order is not None and best is not None:
            break
        if best_m * best_m >= code.n:  # typical lifts have m >= number of blocks; good enough
            break
    return best


def recover(code: CSSCode, m: int | None = None, sigma=None, time_limit: float = 120.0) -> Recovery:
    """Recover a cyclic-lift template.

    Order of attempts: the supplied automorphism ``sigma``; the natural block
    layout with lift size ``m``; a propagation search for a cyclic automorphism.
    """
    if sigma is not None:
        return template_from_automorphism(code, sigma)
    if m is not None and code.n % m == 0:
        shift = block_shift(code.n // m, m)
        if is_automorphism(code, shift):
            return template_from_automorphism(code, shift)
    found = find_cyclic_automorphism(code, order=m, time_limit=time_limit)
    if found is None:
        raise InvalidCodeError("no cyclic automorphism found; pass one explicitly")
    return template_from_automorphism(code, found)
