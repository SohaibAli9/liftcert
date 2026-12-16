"""liftcert command line: inspect, recover, relift, build, certify, certify-demo."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from . import __version__
from .cert import block_orbits, certify, ris_upper_bound
from .css import CSSCode, InvalidCodeError, from_challenge_json, inspect, to_challenge_json
from .recover import LiftTemplate, cycles, recover


def _load_code(path: str) -> tuple[CSSCode, dict, LiftTemplate | None]:
    doc = json.loads(Path(path).read_text())
    if "checks" in doc:
        return from_challenge_json(doc), doc, None
    t = LiftTemplate.from_json(doc)
    return t.build(), doc, t


def _dump(obj, out: str | None):
    text = json.dumps(obj, indent=1)
    if out:
        Path(out).write_text(text + "\n")
        print(f"wrote {out}")
    else:
        print(text)


def cmd_inspect(a) -> int:
    code, _, t = _load_code(a.code)
    rep = inspect(code)
    info = {
        "n": rep.n,
        "k": rep.k,
        "w": rep.w,
        "qubit_degree": rep.qubit_degree,
        "orthogonal": rep.orthogonal,
        "tanner_components": rep.components,
        "valid": rep.orthogonal and rep.k > 0 and rep.components == 1,
    }
    if t is not None:
        info["lift"] = {"m": t.m, "blocks": t.n_blocks, "cpm": t.is_cpm}
    if a.json:
        print(json.dumps(info, indent=1))
    else:
        print(f"[[{rep.n},{rep.k}]]  w={rep.w}  qubit degree={rep.qubit_degree}")
        print(f"H_X H_Z^T = 0 mod 2: {rep.orthogonal}")
        print(f"Tanner graph components: {rep.components}" + ("" if rep.components == 1 else "  (disjoint copies: REJECTED)"))
        if t is not None:
            print(f"cyclic lift over Z_{t.m}, {t.n_blocks} column blocks, CPM={t.is_cpm}")
    return 0 if info["valid"] else 1


def cmd_recover(a) -> int:
    code, _, _ = _load_code(a.code)
    sigma = json.loads(Path(a.aut).read_text()) if a.aut else None
    t0 = time.perf_counter()
    rec = recover(code, m=a.lift, sigma=sigma, time_limit=a.time_limit)
    secs = time.perf_counter() - t0
    ok = rec.verify(code)
    t = rec.template
    print(f"recovered cyclic lift over Z_{t.m}: {len(t.E)} X row blocks, {len(t.D)} Z row blocks, "
          f"{t.n_blocks} column blocks, CPM={t.is_cpm}  ({secs:.3f}s)")
    print(f"rebuild + relabel reproduces the input exactly: {ok}")
    doc = t.to_json()
    doc["column_map"] = rec.column_map.tolist()
    _dump(doc, a.out)
    return 0 if ok else 1


def cmd_relift(a) -> int:
    from .relift import relift, solution_dimension

    base = LiftTemplate.from_json(json.loads(Path(a.template).read_text()))
    nu, ne, nd = solution_dimension(base)
    print(f"pairing system: {nu} unknown shifts, {ne} equations, {nd}-dimensional integer solution space")
    sizes = [int(s) for s in a.sizes.split(",")]
    cands, stats = relift(base, sizes, draws=a.draws, seed=a.seed, ub_trials=a.ub_trials, min_k=a.min_k)
    for st in stats:
        print(f"Z_{st.m}: drawn {st.drawn}, 4-cycle {st.rejected_4cycle}, equal-columns {st.rejected_equal_columns}, "
              f"disconnected {st.rejected_disconnected}, k<{a.min_k} {st.rejected_k}, kept {st.kept}")
    cands.sort(key=lambda c: (-(c.d_upper or 0), -c.k, c.n))
    for c in cands[: a.show]:
        print(f"  [[{c.n},{c.k},<={c.d_upper}]] w={c.w} over Z_{c.template.m}  (d is an RIS upper bound, d_exact: false)")
    if a.out:
        _dump([c.to_json() for c in cands], a.out)
    return 0


def cmd_build(a) -> int:
    t = LiftTemplate.from_json(json.loads(Path(a.template).read_text()))
    code = t.build()
    _dump(to_challenge_json(code), a.out)
    return 0


def _orbits_for(code: CSSCode, t: LiftTemplate | None, a):
    if a.no_symmetry:
        return None
    if t is not None:
        return block_orbits(t.n_blocks, t.m)
    rec = recover(code, m=a.lift, time_limit=a.time_limit)
    return cycles(rec.automorphism)


def cmd_certify(a) -> int:
    code, doc, t = _load_code(a.code)
    orbits = _orbits_for(code, t, a)
    if orbits is not None:
        print(f"symmetry: {len(orbits)} qubit orbits of size {len(orbits[0])}")
    wit = {}
    dist = doc.get("distance", {}) if isinstance(doc, dict) else {}
    for side in ("X", "Z"):
        if isinstance(dist.get(side), dict) and dist[side].get("witness"):
            wit[side] = dist[side]["witness"]
    if len(wit) < 2:
        print("no witnesses in the input: taking the lightest logical from a random information-set search")
        for side in ("X", "Z"):
            if side not in wit:
                wit[side] = ris_upper_bound(code, trials=a.ub_trials, seed=1, sides=(side,)).support
    cert = certify(code, wit, orbits=orbits, time_limit=a.time_limit, ladder=not a.top_only)
    for s, v in cert["sides"].items():
        print(f"{s}: witness weight {v['value']}, proved d_{s} >= {v['proved_min']}, exact={v['exact']} "
              f"({v['status']}, {v['secs']:.2f}s)")
    print(f"d = {cert['d']}, d_lower = {cert['d_lower']}, d_exact: {str(cert['d_exact']).lower()}  "
          f"(evidence level: solver verdict, no proof log)")
    _dump(cert, a.out)
    return 0


def cmd_demo(a) -> int:
    from .bench import enumeration_rows, format_tables, milp_rows

    base = LiftTemplate.from_json(json.loads(Path(a.template).read_text())) if a.template else _bundled_base()
    t0 = time.perf_counter()
    text = format_tables(enumeration_rows(), milp_rows(base))
    print(text)
    print(f"\ntotal {time.perf_counter() - t0:.2f}s")
    return 0


def _bundled_base() -> LiftTemplate:
    from .data import base_template_580

    return base_template_580()


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="liftcert", description=__doc__)
    p.add_argument("--version", action="version", version=f"liftcert {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("inspect", help="n, k, w, H_X H_Z^T = 0, Tanner connectivity")
    s.add_argument("code", help="challenge code JSON or lift template JSON")
    s.add_argument("--json", action="store_true")
    s.set_defaults(func=cmd_inspect)

    s = sub.add_parser("recover", help="recover the cyclic-lift template of a code")
    s.add_argument("code")
    s.add_argument("--lift", type=int, help="lift size m, if known")
    s.add_argument("--aut", help="JSON list: a qubit automorphism to use instead of searching")
    s.add_argument("--time-limit", type=float, default=120.0)
    s.add_argument("-o", "--out")
    s.set_defaults(func=cmd_recover)

    s = sub.add_parser("relift", help="relift a CPM template to other cyclic sizes and screen")
    s.add_argument("template")
    s.add_argument("--sizes", required=True, help="comma-separated lift sizes, e.g. 30,31")
    s.add_argument("--draws", type=int, default=20)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--ub-trials", type=int, default=50, help="RIS trials per side for the d upper bound (0 = skip)")
    s.add_argument("--min-k", type=int, default=1)
    s.add_argument("--show", type=int, default=10)
    s.add_argument("-o", "--out")
    s.set_defaults(func=cmd_relift)

    s = sub.add_parser("build", help="build a template into challenge code JSON (checks only)")
    s.add_argument("template")
    s.add_argument("-o", "--out")
    s.set_defaults(func=cmd_build)

    s = sub.add_parser("certify", help="exact-distance certificate (challenge cert format)")
    s.add_argument("code")
    s.add_argument("--lift", type=int)
    s.add_argument("--no-symmetry", action="store_true")
    s.add_argument("--top-only", action="store_true", help="only the W = d - 1 rung, no ladder")
    s.add_argument("--time-limit", type=float, default=600.0, help="seconds per side")
    s.add_argument("--ub-trials", type=int, default=200)
    s.add_argument("-o", "--out")
    s.set_defaults(func=cmd_certify)

    s = sub.add_parser("certify-demo", help="unreduced vs symmetry-reduced exact distance on small lifts")
    s.add_argument("--template", help="CPM base template (default: the bundled 580 template)")
    s.set_defaults(func=cmd_demo)

    a = p.parse_args(argv)
    try:
        return a.func(a)
    except InvalidCodeError as e:
        print(f"invalid: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
