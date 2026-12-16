# LiftCert

Open tools to **recover**, **relift** and **certify** cyclic-lift (quasi-cyclic) CSS qLDPC codes.

Lifted qLDPC codes are among the best known codes on the
[Unitary QEC Challenge](https://github.com/unitaryfoundation/qldpc-challenge) board, but
published entries rarely ship the recipe that makes new sizes, and exact distance is rarely
proved near n = 600. LiftCert is a small, pure NumPy + SciPy library that attacks both:

1. **recover** a code's cyclic-lift template (base matrix of circulant shifts) directly from its
   parity checks, by finding a cyclic qubit automorphism with a built-in backtracking search
   (no graph-automorphism library needed);
2. **relift** a pair-partition CPM template to any lift size Z_m, keeping commutation by
   construction and screening every draw (block 4-cycles, duplicated columns, Tanner
   connectivity, k, a randomized distance upper bound);
3. **certify** exact distance with a cyclic-orbit symmetry reduction: one representative qubit is
   fixed per Z_m orbit, which splits one large integer program into n/m smaller ones. Output is
   a certificate in the challenge's `certs/*.json` shape that separates exact results
   (`d_exact: true`) from bounds (`d_exact: false`).

Status: v0.1.0 prototype, MIT licensed. Proposed for a Unitary Foundation microgrant (see
[Roadmap](#roadmap)).

## Install

```bash
git clone <this repo> liftcert && cd liftcert
uv sync                       # Python >= 3.10; only numpy and scipy at runtime
uv run pytest                 # 59 tests
```

## Quickstart

```bash
uv run liftcert inspect examples/data/600-120-8.json        # n, k, w, H_X H_Z^T = 0, Tanner components
uv run liftcert recover examples/data/580-116-10.json -o base.json   # template over Z_29
uv run liftcert relift  base.json --sizes 30,31 --draws 20 -o relifts.json
uv run liftcert build   src/liftcert/data/pr11408_600_120_8_Z30.json -o code.json
uv run liftcert certify examples/data/600-120-8.json --lift 30 -o cert.json
uv run liftcert certify-demo                                # unreduced vs reduced micro-benchmark
```

Python:

```python
from liftcert import from_challenge_json, recover, validate
from liftcert.cert import certify, cycles

code = from_challenge_json("examples/data/580-116-10.json")
print(validate(code))                 # raises on non-commuting checks, k = 0, or disjoint copies
rec = recover(code)                   # finds a Z_29 automorphism, reads off the 8 x 20 template
assert rec.verify(code)               # rebuild + relabel reproduces the input exactly
print(rec.template.to_json())
```

## Worked example: PR #11408 and PR #11409

Two entries built with this pipeline were merged into the QEC Challenge on Dec 15, 2026 as
Pareto-frontier entries in the weight-6 cells:

| PR | code | lift | w | kd^2/n |
|---|---|---|---|---|
| [#11408](https://github.com/unitaryfoundation/qldpc-challenge/pull/11408) | [[600,120,8]] | Z_30 | 6 | 12.80 |
| [#11409](https://github.com/unitaryfoundation/qldpc-challenge/pull/11409) | [[620,124,8]] | Z_31 | 6 | 12.80 |

Both are new lift sizes of a known template, not a new code family. The template is the
8 x 20 pair-partition CPM template of @brunosag's [[580,116,10]] entry
(`codes/580-116-10.json`), a construction of Okada and Kasai (arXiv:2607.14091).

```bash
uv run python examples/reproduce_pr11408_pr11409.py
```

Output (live run, Dec 16, 2026):

```text
base: [[580,116]] (@brunosag) -> 8x20 CPM template over Z_29 recovered in 0.07s; pairing system 96 unknowns, 56 equations, nullity 40

PR #11408: relift over Z_30
  solves base pairing equations mod 30: True
  H_X H_Z^T = 0 mod 2: True
  [[n,k]] = [[600,120]], check weight w = 6, Tanner components = 1
  identical to merged codes/600-120-8.json checks: True
  weight-8 witnesses are nontrivial logicals: X True, Z True
  kd^2/n = 12.80

PR #11409: relift over Z_31
  solves base pairing equations mod 31: True
  H_X H_Z^T = 0 mod 2: True
  [[n,k]] = [[620,124]], check weight w = 6, Tanner components = 1
  identical to merged codes/620-124-8.json checks: True
  weight-8 witnesses are nontrivial logicals: X True, Z True
  kd^2/n = 12.80

HONEST NOTE: d <= 8 is witness-backed. The merged board certificates say d_exact: false,
d_lower: 2 (no weight-1 logical). Exact-distance certification at n ~ 600, in a form the
challenge verifier accepts, is the core milestone of LiftCert. The README reports a
prototype run of `liftcert certify` on these codes; it is a solver verdict (HiGHS, no proof
log) and is not a merged board certificate.

total 0.33s
```

### What is and is not proved about d = 8

* **On the board today:** d <= 8 is witness-backed (explicit weight-8 X and Z logicals). The
  merged board certificates say `d_exact: false`, `d_lower: 2`.
* **LiftCert prototype run (this repo, not a board certificate):**

  | code | side | top rung | all rungs W = 1..7 | result |
  |---|---|---|---|---|
  | [[600,120,8]] | X | W = 7 UNSAT, 57.0 s | 88.7 s | d_X = 8 |
  | [[600,120,8]] | Z | W = 7 UNSAT, 172.5 s | 364.6 s | d_Z = 8 |
  | [[620,124,8]] | X | W = 7 UNSAT, 65.0 s | 113.2 s | d_X = 8 |
  | [[620,124,8]] | Z | W = 7 UNSAT, 282.2 s | 475.9 s | d_Z = 8 |

  `liftcert certify examples/data/600-120-8.json --lift 30` (and `--lift 31` for 620), 20 orbit
  cases per rung, one process each on a shared 8-vCPU VPS: 7 min 36 s and 9 min 51 s wall,
  peak RSS 171 MB and 200 MB.

  HiGHS reports no nontrivial logical of weight <= 7 on either side, which together with the
  weight-8 witnesses gives `d_exact: true` **at the solver-verdict level**: a MILP
  infeasibility verdict with no independently checkable proof log (the challenge's
  `verification.level: "solver"`). Certificates are in `examples/certs/`. They have not been
  reviewed or merged on the board, and the board's `checks_sha256` binding still has to be
  added with the challenge's own tooling. Turning these runs into proof-logged certificates
  the challenge verifier accepts is milestone 2 of the roadmap.

## How the symmetry reduction works

If sigma is a qubit automorphism of the code, its cycles split the qubits into orbits
O_0, O_1, .... Every nonzero logical x has a first orbit O_b that meets its support, and a power
of sigma moves one of those support qubits onto the representative r_b without touching the
earlier orbits. Powers of sigma map nontrivial logicals to nontrivial logicals of the same
weight. So "is there a nontrivial logical of weight <= W" is decided by the cases

    x[r_b] = 1  and  x = 0 on O_0, ..., O_{b-1},      b = 0, 1, ...

each a smaller problem. For a cyclic lift over Z_m the orbits are the n/m column blocks
(20 cases for the 600 and 620 codes). The integer program per case is

    H x - 2 s = 0,  L x - 2 t - y = 0,  sum(y) >= 1,  sum(x) <= W,  x, y binary,

where L has exactly k rows that detect nontrivial logicals; the code asserts L spans all k
logical classes, since a short L would make every UNSAT meaningless.

### Micro-benchmark (live run, `examples/benchmark_symmetry_cert.py`)

```text
Exact d_X by support enumeration (deterministic count):
  code                                  [[n,k,d]]  unreduced   reduced  ratio
  GB Z_14 a=(0, 1, 10) b=(0, 1, 3)     [[28,6,4]]       3698       487   7.59
  GB Z_15 a=(0, 2, 8) b=(0, 1, 4)      [[30,8,4]]       4589       606   7.57

HiGHS MILP, prove no X logical of weight <= d_X - 1 (wall seconds, noisy at this size):
  code                                 [[n,k,d_X]]  unreduced   reduced  cases  UNSAT
  relift Z_3                           [[60,12,4]]      0.212     0.144     20   True
  relift Z_5                          [[100,20,4]]      0.389     0.194     20   True
  relift Z_6                          [[120,24,4]]      0.300     0.106     20   True

total 1.84s
wall 2.45 s, peak RSS 86488 KB
```

Peak memory under 90 MB.

At this size MILP times are dominated by solver overheads and vary run to run; the
deterministic number is the enumeration count: 7.6 times fewer supports on these two codes. The measurement
that matters is at n ~ 600:

Same code, same rung, same session, back to back (`[[600,120,8]]`, X side, "is there a
nontrivial X logical of weight <= 7"):

| formulation | HiGHS verdict | wall time | peak RSS |
|---|---|---|---|
| unreduced, one MILP | UNSAT | 1424.1 s | 264 MB (whole run) |
| Z_30 orbit-reduced, 20 cases | UNSAT | 12.7 s | (same process) |

That is about 112 times faster on this rung. One run on a shared, loaded VPS, so read it as an
order of magnitude, not a precise ratio; repeated, controlled timings across lift sizes are
milestone 3 of the roadmap.

### Correctness checks

* **Against the definition:** on 8 small generalized-bicycle codes the brute-force search, the
  MILP, and both with orbit reduction, all agree with d computed from the definition
  (min weight of ker H_Z outside rowspace H_X) by full enumeration (`tests/test_cert.py`).
* **Against the board:** `examples/crosscheck_board.py` takes a local checkout of the
  challenge, finds a cyclic automorphism of each exact-certified lifted entry, and re-certifies
  it with the orbit-reduced MILP at W = d - 1.

  Live run on Dec 16, 2026 against challenge commit `eea9cc4a`: lifted families
  (pair-partition CPM, lifted product, generalized and bivariate bicycle, quasi-cyclic) with
  `d_exact: true` and 3 <= d, n <= 140, given 300 s to 600 s per code, stopped after about
  one hour of wall time (the [[580,116,10]] entry at the end of the list was not reached):

  | outcome | codes |
  |---|---|
  | LiftCert proves the same exact d as the board | 175 |
  | LiftCert proves a different d | **0** |
  | time limit hit at W = d - 1 (66-4-12 and 72-6-12, both d = 12; witness d matches) | 2 |
  | skipped: the built-in search found no cyclic automorphism | 93 |

  The agreeing codes reach d = 11 (84-10-11, Z_14 orbits, 140 s). The skips are the main
  limitation of the automorphism search today; passing an automorphism from nauty or igraph
  covers them.

## Package layout

| module | contents |
|---|---|
| `liftcert.css` | `CSSCode`, GF(2) rank and k, `H_X H_Z^T = 0` check, check weight, Tanner components (rejects disjoint copies), challenge JSON import/export |
| `liftcert.recover` | `LiftTemplate`, automorphism checks, backtracking cyclic-automorphism search, template recovery with an exact relabeling |
| `liftcert.relift` | pair partition, pairing equations, exact integer nullspace, random relifts mod m, screens |
| `liftcert.cert` | detector matrix, RIS upper bound, brute force, HiGHS MILP with orbit cases, challenge-format certificates |
| `liftcert.bench` | the unreduced vs reduced micro-benchmark |
| `liftcert.cli` | `liftcert inspect / recover / relift / build / certify / certify-demo` |

## Roadmap

The four-month plan proposed to the Unitary Foundation microgrant:

1. **Template recovery and relifting as a library (month 1).** Harden `recover` and `relift`,
   re-derive the lifted entries on the board from their checks, and publish the table.
2. **Exact distance with certificates the board accepts (months 2 and 3).** Feed the orbit
   cases to the solvers already used on the board (CryptoMiniSat, kissat with DRAT proof logs,
   HiGHS), emit `proof_log`-level certificates with the board's `checks_sha256`, and certify the
   two merged codes above.
3. **Benchmarks (month 3).** Symmetry-reduced vs unreduced runtime on the same codes, across
   lift sizes, published with logs.
4. **Relift sweeps (month 4).** Generate and screen new lift sizes; anything that reaches the
   frontier goes through the challenge's normal submission gate.

Measured by: exact distance proved for the two merged codes; number of board entries
re-derived and certified; frontier entries from sweeps; the runtime table; outside use.

## Honest limitations

* MILP verdicts are solver-level evidence. A proof-logged SAT path is roadmap work.
* The automorphism search is a heuristic backtracking search. It recovers the 580, 600 and 620
  codes in well under a second, but it gave up on 93 of 270 small board entries in the
  cross-check; for those, pass an automorphism from nauty or igraph to
  `template_from_automorphism` (or `liftcert recover --aut`).
* `relift` needs a CPM template (one shift per cell). Multi-shift cells (generalized bicycle,
  lifted product) are supported by `recover`, `build` and `certify`, not by `relift`.
* The randomized upper bound in `relift` is a screen, never a distance claim.

## Credits and AI use

* @brunosag: the [[580,116,10]] entry and its template (`codes/580-116-10.json`).
* Okada and Kasai, pair-partition CPM construction, arXiv:2607.14091.
* The Unitary Foundation QEC Challenge maintainers, for the board, verifier and data formats.
  Three challenge entries are vendored in `examples/data/` under Apache-2.0 (see its README).

Most of this code was written with AI coding agents (Claude) under my direction; I checked the
results, and every claim above comes from a run of the code in this repository.

## License

MIT, Copyright (c) 2026 Sohaib Ali.
