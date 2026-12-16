"""Dense linear algebra over GF(2) on numpy uint8 arrays.

Sizes in this project are a few hundred to a few thousand columns, where a
plain row-reduction with vectorized row XORs is fast enough and easy to audit.
"""

from __future__ import annotations

import numpy as np


def as_gf2(M) -> np.ndarray:
    """Return a fresh 2-D uint8 copy of ``M`` reduced mod 2."""
    A = np.asarray(M)
    if A.ndim == 1:
        A = A[None, :]
    return (A.astype(np.int64) % 2).astype(np.uint8)


def rref(M) -> tuple[np.ndarray, list[int]]:
    """Reduced row echelon form over GF(2).

    Returns ``(R, pivots)`` where ``R`` holds only the nonzero rows and
    ``pivots[i]`` is the pivot column of ``R[i]``.
    """
    A = as_gf2(M)
    nrows, ncols = A.shape
    r = 0
    pivots: list[int] = []
    for c in range(ncols):
        if r == nrows:
            break
        nz = np.flatnonzero(A[r:, c])
        if nz.size == 0:
            continue
        p = r + int(nz[0])
        if p != r:
            A[[r, p]] = A[[p, r]]
        hit = np.flatnonzero(A[:, c])
        hit = hit[hit != r]
        if hit.size:
            A[hit] ^= A[r]
        pivots.append(c)
        r += 1
    return A[:r], pivots


def rank(M) -> int:
    A = np.asarray(M)
    if A.size == 0:
        return 0
    return len(rref(A)[1])


def nullspace(M) -> np.ndarray:
    """Basis (as rows) of ``{x : M x = 0 mod 2}``."""
    A = as_gf2(M)
    n = A.shape[1]
    R, piv = rref(A)
    free = [c for c in range(n) if c not in set(piv)]
    B = np.zeros((len(free), n), dtype=np.uint8)
    for j, f in enumerate(free):
        B[j, f] = 1
        for i, p in enumerate(piv):
            B[j, p] = R[i, f]
    return B


class EchelonBasis:
    """Incrementally grown echelon basis: test membership and extend a span."""

    def __init__(self, n: int):
        self.n = n
        self.rows: dict[int, np.ndarray] = {}

    def reduce(self, v) -> np.ndarray:
        v = as_gf2(v)[0].copy()
        # Each stored row's lowest set bit is its key, so XOR-ing it only
        # touches columns >= key: one ascending pass reduces v completely.
        for c in sorted(self.rows):
            if v[c]:
                v ^= self.rows[c]
        return v

    def add(self, v) -> bool:
        """Add ``v`` to the span; return True if it was independent."""
        r = self.reduce(v)
        nz = np.flatnonzero(r)
        if nz.size == 0:
            return False
        self.rows[int(nz[0])] = r
        return True

    def __len__(self) -> int:
        return len(self.rows)


def complement_basis(span_rows, candidates, want: int | None = None) -> np.ndarray:
    """Rows of ``candidates`` that extend ``span(span_rows)``, independently.

    Used to pick logical operators: candidates from ker(H_Z), span = rowspace(H_X).
    Stops after ``want`` rows when given.
    """
    span_rows = as_gf2(span_rows)
    eb = EchelonBasis(span_rows.shape[1])
    R, _ = rref(span_rows)
    for row in R:
        eb.add(row)
    out = []
    for v in as_gf2(candidates):
        if eb.add(v):
            out.append(v.copy())
            if want is not None and len(out) == want:
                break
    if not out:
        return np.zeros((0, span_rows.shape[1]), dtype=np.uint8)
    return np.array(out, dtype=np.uint8)
