"""CSS codes: validation, parameters, Tanner connectivity, challenge JSON I/O.

A CSS code is a pair of binary matrices (H_X, H_Z) on the same n qubits with
H_X H_Z^T = 0 mod 2. Its parameters are

* n: number of qubits (columns),
* k = n - rank(H_X) - rank(H_Z) logical qubits,
* w: the check weight, the largest row weight of H_X or H_Z.

The Tanner graph has one node per qubit and per check and an edge for every
nonzero entry. A code whose Tanner graph splits into components is a direct
sum of smaller codes ("disjoint copies"); its parameters are not a new point,
so ``validate(require_connected=True)`` rejects it.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from . import gf2


class InvalidCodeError(ValueError):
    """Raised when a matrix pair fails a CSS validity check."""


class CSSCode:
    """A CSS code given by its two parity-check matrices."""

    def __init__(self, hx, hz, name: str = ""):
        self.hx = gf2.as_gf2(hx)
        self.hz = gf2.as_gf2(hz)
        if self.hx.shape[1] != self.hz.shape[1]:
            raise InvalidCodeError(
                f"H_X has {self.hx.shape[1]} columns but H_Z has {self.hz.shape[1]}"
            )
        self.name = name
        self._k: int | None = None

    @property
    def n(self) -> int:
        return int(self.hx.shape[1])

    @property
    def k(self) -> int:
        if self._k is None:
            self._k = self.n - gf2.rank(self.hx) - gf2.rank(self.hz)
        return self._k

    def is_orthogonal(self) -> bool:
        """True when H_X H_Z^T = 0 mod 2."""
        prod = self.hx.astype(np.int64) @ self.hz.T.astype(np.int64)
        return not (prod % 2).any()

    def check_weight(self) -> int:
        """w: the largest number of qubits any single check acts on."""
        return int(max(self.hx.sum(1).max(initial=0), self.hz.sum(1).max(initial=0)))

    def qubit_degree(self) -> int:
        """The largest number of checks (X and Z together) acting on one qubit."""
        return int((self.hx.sum(0) + self.hz.sum(0)).max(initial=0))

    def tanner_components(self) -> np.ndarray:
        """Component label of every qubit in the Tanner graph (X and Z checks)."""
        n = self.n
        H = np.vstack([self.hx, self.hz])
        r, c = np.nonzero(H)
        N = n + H.shape[0]
        adj = coo_matrix((np.ones(r.size, dtype=np.int8), (c, n + r)), shape=(N, N))
        _, labels = connected_components(adj, directed=False)
        # renumber so qubit components are 0..C-1 (isolated checks are ignored)
        _, qlabels = np.unique(labels[:n], return_inverse=True)
        return qlabels

    def n_components(self) -> int:
        return int(self.tanner_components().max(initial=-1)) + 1

    def is_connected(self) -> bool:
        return self.n_components() == 1

    def supports(self, side: str) -> list[list[int]]:
        H = self.hx if side == "X" else self.hz
        return [np.flatnonzero(row).tolist() for row in H]

    def __repr__(self) -> str:
        return f"CSSCode(n={self.n}, rX={self.hx.shape[0]}, rZ={self.hz.shape[0]}, name={self.name!r})"


@dataclass(frozen=True)
class CodeReport:
    n: int
    k: int
    w: int
    qubit_degree: int
    orthogonal: bool
    components: int

    @property
    def params(self) -> str:
        return f"[[{self.n},{self.k}]] w={self.w}"


def inspect(code: CSSCode) -> CodeReport:
    return CodeReport(
        n=code.n,
        k=code.k,
        w=code.check_weight(),
        qubit_degree=code.qubit_degree(),
        orthogonal=code.is_orthogonal(),
        components=code.n_components(),
    )


def validate(code: CSSCode, require_connected: bool = True, require_k_positive: bool = True) -> CodeReport:
    """Check that ``code`` is a valid, connected CSS code; raise otherwise."""
    rep = inspect(code)
    if not rep.orthogonal:
        raise InvalidCodeError("H_X H_Z^T != 0 mod 2: the checks do not commute")
    if require_k_positive and rep.k <= 0:
        raise InvalidCodeError(f"k = {rep.k}: the code encodes no logical qubit")
    if require_connected and rep.components != 1:
        raise InvalidCodeError(
            f"Tanner graph has {rep.components} connected components: this is a direct sum "
            "of smaller codes (disjoint copies), not a new code"
        )
    return rep


def direct_sum(*codes: CSSCode) -> CSSCode:
    """Block-diagonal sum: ``len(codes)`` disjoint codes side by side."""

    def blockdiag(mats):
        rows = sum(m.shape[0] for m in mats)
        cols = sum(m.shape[1] for m in mats)
        out = np.zeros((rows, cols), dtype=np.uint8)
        r = c = 0
        for m in mats:
            out[r : r + m.shape[0], c : c + m.shape[1]] = m
            r += m.shape[0]
            c += m.shape[1]
        return out

    return CSSCode(blockdiag([c.hx for c in codes]), blockdiag([c.hz for c in codes]))


def permute_qubits(code: CSSCode, perm) -> CSSCode:
    """Relabel qubits: old column c becomes new column perm[c]."""
    perm = np.asarray(perm)
    inv = np.empty_like(perm)
    inv[perm] = np.arange(perm.size)
    return CSSCode(code.hx[:, inv], code.hz[:, inv], code.name)


# ----------------------------------------------------------------- JSON I/O --

def _matrix(rows: list[list[int]], n: int) -> np.ndarray:
    H = np.zeros((len(rows), n), dtype=np.uint8)
    for i, r in enumerate(rows):
        for c in r:
            if not 0 <= c < n:
                raise InvalidCodeError(f"check {i} touches qubit {c} outside 0..{n - 1}")
            H[i, c] ^= 1
    return H


def from_challenge_json(src) -> CSSCode:
    """Load a code from the ``unitaryfoundation/qldpc-challenge`` JSON format.

    ``src`` is a path or an already-parsed dict with ``n`` and
    ``checks: {"X": [[qubits...], ...], "Z": [...]}``.
    """
    doc = json.loads(Path(src).read_text()) if isinstance(src, (str, Path)) else src
    if doc.get("code_type", "CSS") != "CSS":
        raise InvalidCodeError(f"code_type {doc.get('code_type')!r} is not CSS")
    n = int(doc["n"])
    checks = doc["checks"]
    return CSSCode(_matrix(checks["X"], n), _matrix(checks["Z"], n), name=doc.get("name", ""))


def to_challenge_json(code: CSSCode, name: str | None = None, **extra) -> dict:
    """Export in the challenge's code format (``checks`` as sorted supports).

    This is the matrix part only. A board submission also needs a distance
    block with witnesses and provenance, which the challenge's own
    ``qldpc submit`` tooling fills and validates.
    """
    doc = {
        "schema_version": "0.2",
        "name": name or code.name or f"[[{code.n},{code.k}]]",
        "code_type": "CSS",
        "n": code.n,
        "k": code.k,
        "checks": {"X": code.supports("X"), "Z": code.supports("Z")},
    }
    doc.update(extra)
    return doc


def checks_digest(code: CSSCode) -> str:
    """sha256 of the row-order-independent check supports.

    LiftCert's own fingerprint for "same matrices up to row order". It is not
    the challenge's ``checks_sha256``, which hashes its own canonical form.
    """
    canon = {s: sorted(code.supports(s)) for s in ("X", "Z")}
    return hashlib.sha256(json.dumps(canon, separators=(",", ":")).encode()).hexdigest()
