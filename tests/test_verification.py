"""Verification of the axisymmetric FE solver against closed-form solutions.

Each test prints computed vs reference values; tolerances are stated in BENCHMARKS.
"""
import numpy as np
import pytest

from axidisc.verification import BENCHMARKS, run_benchmark


@pytest.mark.parametrize("key", list(BENCHMARKS))
def test_benchmark(key):
    res = run_benchmark(key)
    assert res["error"] <= res["tolerance"], res
