"""Micro-benchmark: unreduced vs cyclic-orbit-reduced exact distance on small lifts.

Fast (a few seconds, well under 500 MB). Same tables as `liftcert certify-demo`.

usage: uv run python examples/benchmark_symmetry_cert.py
"""

import time

from liftcert.bench import enumeration_rows, format_tables, milp_rows
from liftcert.data import base_template_580

if __name__ == "__main__":
    t0 = time.perf_counter()
    print(format_tables(enumeration_rows(), milp_rows(base_template_580())))
    print(f"\ntotal {time.perf_counter() - t0:.2f}s")
