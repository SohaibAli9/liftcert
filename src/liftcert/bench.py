"""Unreduced vs cyclic-orbit-reduced exact distance on small lifted codes.

Two measurements, both exact:

1. Enumeration count (deterministic): supports a brute-force search visits
   before it proves d_X, with and without one fixed representative per orbit.
2. HiGHS MILP wall time to prove "no X logical of weight <= d_X - 1",
   as one model versus the per-orbit cases.

MILP times on codes this small are dominated by solver overheads and vary
run to run; they show the pipeline works, not the n ~ 600 speedup, which is
the measurement the LiftCert roadmap is about.
"""

from __future__ import annotations

import random
import time
from dataclasses import dataclass

from .cert import block_orbits, brute_force_distance, milp_distance, milp_has_logical_below, ris_upper_bound
from .recover import LiftTemplate
from .relift import draw, integer_nullspace, pairing_equations


@dataclass
class EnumRow:
    label: str
    n: int
    k: int
    d: int
    full: int
    reduced: int
    secs_full: float
    secs_reduced: float


@dataclass
class MilpRow:
    label: str
    n: int
    k: int
    d: int
    secs_full: float
    secs_reduced: float
    cases: int
    both_unsat: bool


def small_relifts(base: LiftTemplate, sizes=(3, 5, 6), seed: int = 3) -> list[LiftTemplate]:
    """Deterministic small relifts of ``base`` used by the benchmark."""
    rows, idx = pairing_equations(base)
    basis = integer_nullspace(rows, len(idx))
    rng = random.Random(seed)
    out = []
    for m in range(min(sizes), max(sizes) + 1):
        t = draw(base, m, basis, idx, rng)  # draw every m so each size's draw is fixed by the seed
        if m in sizes:
            out.append(t)
    return out


def enumeration_rows() -> list[EnumRow]:
    rows = []
    for m, a, b in ((14, (0, 1, 10), (0, 1, 3)), (15, (0, 2, 8), (0, 1, 4))):
        t = LiftTemplate.generalized_bicycle(m, a, b)
        code = t.build()
        t0 = time.perf_counter()
        d, _, full = brute_force_distance(code, "X")
        t1 = time.perf_counter()
        d2, _, red = brute_force_distance(code, "X", orbits=block_orbits(t.n_blocks, m))
        t2 = time.perf_counter()
        assert d == d2
        rows.append(EnumRow(f"GB Z_{m} a={a} b={b}", code.n, code.k, d, full, red, t1 - t0, t2 - t1))
    return rows


def milp_rows(base: LiftTemplate, sizes=(3, 5, 6)) -> list[MilpRow]:
    rows = []
    for t in small_relifts(base, sizes):
        code = t.build()
        orbits = block_orbits(t.n_blocks, t.m)
        d = ris_upper_bound(code, trials=30, seed=0, sides=("X",)).weight
        if milp_has_logical_below(code, "X", d - 1, orbits)[0] != "UNSAT":  # bound not tight: solve exactly
            d, _, exact, _, _ = milp_distance(code, "X", orbits=orbits)
            assert exact
        full = milp_has_logical_below(code, "X", d - 1)
        red = milp_has_logical_below(code, "X", d - 1, orbits)
        rows.append(
            MilpRow(
                f"relift Z_{t.m}", code.n, code.k, d, full[2], red[2], red[3],
                full[0] == "UNSAT" and red[0] == "UNSAT",
            )
        )
    return rows


def format_tables(enum: list[EnumRow], mil: list[MilpRow]) -> str:
    out = ["Exact d_X by support enumeration (deterministic count):",
           f"  {'code':34s} {'[[n,k,d]]':>12s} {'unreduced':>10s} {'reduced':>9s} {'ratio':>6s}"]
    for r in enum:
        out.append(f"  {r.label:34s} {f'[[{r.n},{r.k},{r.d}]]':>12s} {r.full:>10d} {r.reduced:>9d} {r.full / r.reduced:>6.2f}")
    out.append("")
    out.append("HiGHS MILP, prove no X logical of weight <= d_X - 1 (wall seconds, noisy at this size):")
    out.append(f"  {'code':34s} {'[[n,k,d_X]]':>13s} {'unreduced':>10s} {'reduced':>9s} {'cases':>6s} {'UNSAT':>6s}")
    for r in mil:
        out.append(
            f"  {r.label:34s} {f'[[{r.n},{r.k},{r.d}]]':>13s} {r.secs_full:>10.3f} {r.secs_reduced:>9.3f} {r.cases:>6d} {str(r.both_unsat):>6s}"
        )
    return "\n".join(out)
