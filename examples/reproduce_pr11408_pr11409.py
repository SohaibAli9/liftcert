"""Reproduce the two merged Unitary QEC Challenge entries from their lift templates.

    PR #11408  [[600,120,8]]  relift over Z_30
    PR #11409  [[620,124,8]]  relift over Z_31

Both are relifts of the 8 x 20 pair-partition CPM template (Okada and Kasai,
arXiv:2607.14091) of @brunosag's [[580,116,10]] entry (codes/580-116-10.json).
This script:

1. recovers that base template from the public 580 entry (no graph library),
2. checks that each merged template has the base mask and solves the base's
   pairing equations mod its lift size,
3. builds each code and checks H_X H_Z^T = 0, n, k, w = 6, one Tanner
   component, and equality with the merged checks (row order aside),
4. checks the merged weight-8 X and Z witnesses are nontrivial logicals.

usage: uv run python examples/reproduce_pr11408_pr11409.py
"""

import json
import time
from pathlib import Path

from liftcert import from_challenge_json, recover, validate
from liftcert.cert import is_nontrivial_logical
from liftcert.css import checks_digest
from liftcert.data import base_template_580, pr11408_template, pr11409_template
from liftcert.relift import satisfies_pairing, solution_dimension

DATA = Path(__file__).parent / "data"


def main():
    t0 = time.perf_counter()
    src = from_challenge_json(DATA / "580-116-10.json")
    rec = recover(src)
    base = rec.template
    assert rec.verify(src) and base.to_json() == base_template_580().to_json()
    nu, ne, nd = solution_dimension(base)
    print(f"base: [[580,116]] (@brunosag) -> {len(base.E)}x{base.n_blocks} CPM template over Z_{base.m} "
          f"recovered in {time.perf_counter() - t0:.2f}s; pairing system {nu} unknowns, {ne} equations, nullity {nd}")
    print()
    for pr, loader, fname in (("#11408", pr11408_template, "600-120-8.json"),
                              ("#11409", pr11409_template, "620-124-8.json")):
        t = loader()
        code = t.build()
        rep = validate(code)
        merged_doc = json.loads((DATA / fname).read_text())
        merged = from_challenge_json(merged_doc)
        same = checks_digest(code) == checks_digest(merged)
        wit = {s: merged_doc["distance"][s]["witness"] for s in "XZ"}
        wit_ok = {s: len(w) == 8 and is_nontrivial_logical(code, s, w) for s, w in wit.items()}
        print(f"PR {pr}: relift over Z_{t.m}")
        print(f"  solves base pairing equations mod {t.m}: {satisfies_pairing(base, t)}")
        print(f"  H_X H_Z^T = 0 mod 2: {rep.orthogonal}")
        print(f"  [[n,k]] = [[{rep.n},{rep.k}]], check weight w = {rep.w}, Tanner components = {rep.components}")
        print(f"  identical to merged codes/{fname} checks: {same}")
        print(f"  weight-8 witnesses are nontrivial logicals: X {wit_ok['X']}, Z {wit_ok['Z']}")
        print(f"  kd^2/n = {rep.k * 64 / rep.n:.2f}")
        assert satisfies_pairing(base, t) and same and all(wit_ok.values())
        assert rep.w == 6 and rep.components == 1
        print()
    print("HONEST NOTE: d <= 8 is witness-backed. The merged board certificates say d_exact: false,")
    print("d_lower: 2 (no weight-1 logical). Exact-distance certification at n ~ 600, in a form the")
    print("challenge verifier accepts, is the core milestone of LiftCert. The README reports a")
    print("prototype run of `liftcert certify` on these codes; it is a solver verdict (HiGHS, no proof")
    print("log) and is not a merged board certificate.")
    print(f"\ntotal {time.perf_counter() - t0:.2f}s")


if __name__ == "__main__":
    main()
