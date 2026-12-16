"""Cross-check LiftCert's symmetry-reduced certifier against the board's exact certificates.

For every CSS entry of a local ``unitaryfoundation/qldpc-challenge`` checkout
whose certificate says ``d_exact: true`` and whose family is a cyclic lift,
this script finds a cyclic automorphism with liftcert (no igraph), certifies
the board's witnesses with the orbit-reduced MILP, and compares d.

usage: uv run python examples/crosscheck_board.py PATH/TO/qldpc-challenge [--max-n 140] [--time-limit 300]
"""

import argparse
import json
import time
from pathlib import Path

from liftcert.cert import certify
from liftcert.css import from_challenge_json
from liftcert.recover import InvalidCodeError, cycles, recover

FAMILIES = ("pair-partition-cpm", "lifted-product", "generalized-bicycle", "quasi-cyclic", "bivariate-bicycle")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("repo")
    ap.add_argument("--max-n", type=int, default=140)
    ap.add_argument("--also", nargs="*", default=[], help="extra slugs to include regardless of n")
    ap.add_argument("--time-limit", type=float, default=300.0)
    a = ap.parse_args()
    repo = Path(a.repo)
    rows = []
    for cf in sorted((repo / "certs").glob("*.json")):
        cert = json.loads(cf.read_text())
        code_path = repo / "codes" / cf.name
        if not cert.get("d_exact") or not code_path.exists():
            continue
        doc = json.loads(code_path.read_text())
        slug = cf.stem
        if doc.get("code_type") != "CSS" or doc.get("family") not in FAMILIES:
            continue
        if doc["n"] > a.max_n and slug not in a.also:
            continue
        if cert["d"] < 3:
            continue
        rows.append((doc["n"], slug, doc, cert))
    rows.sort(key=lambda r: r[0])
    agree = disagree = skipped = 0
    for n, slug, doc, cert in rows:
        code = from_challenge_json(doc)
        try:
            rec = recover(code, time_limit=30)
        except InvalidCodeError:
            print(f"{slug:28s} skip: no cyclic automorphism found")
            skipped += 1
            continue
        orbits = cycles(rec.automorphism)
        wit = {s: doc["distance"][s]["witness"] for s in ("X", "Z")}
        t0 = time.perf_counter()
        mine = certify(code, wit, orbits=orbits, time_limit=a.time_limit, ladder=False)
        secs = time.perf_counter() - t0
        ok = mine["d_exact"] and mine["d"] == cert["d"]
        agree += ok
        disagree += (mine["d_exact"] and mine["d"] != cert["d"])
        print(f"{slug:28s} Z_{rec.template.m:<3d} board d={cert['d']:<3d} liftcert d={mine['d']:<3d} "
              f"exact={mine['d_exact']!s:5s} {secs:7.2f}s  [{cert['solver'][:30]}]", flush=True)
    print(f"\nagree {agree}, disagree {disagree}, skipped {skipped}, total {len(rows)}")


if __name__ == "__main__":
    main()
