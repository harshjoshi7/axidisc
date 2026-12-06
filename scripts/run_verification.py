"""Run all verification benchmarks and print a table."""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from axidisc.verification import BENCHMARKS, run_benchmark  # noqa: E402

if __name__ == "__main__":
    for k in BENCHMARKS:
        t = time.time()
        r = run_benchmark(k)
        print(f"{k:40s} error={r['error']:.2e} tol={r['tolerance']:.0e} "
              f"{'PASS' if r['passed'] else 'FAIL'}  fe={r['fe_max']:.5g} ref={r['ref_max']:.5g} "
              f"({time.time() - t:.1f} s)")
