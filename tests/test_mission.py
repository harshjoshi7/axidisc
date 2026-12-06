from collections import Counter

import numpy as np

from axidisc.lifing import RUNOUT, lcf_life, mission_damage
from axidisc.materials import TI64
from axidisc.rainflow import rainflow
from axidisc.transient import run_mission


def test_rainflow_astm_e1049_example():
    """ASTM E1049-85, rainflow counting example: ranges 3, 4, 6, 8, 9 with counts
    0.5, 1.5, 0.5, 1.0, 0.5."""
    c = Counter()
    for rng, _, n, _, _ in rainflow([-2, 1, -3, 5, -1, 3, -4, 4, -2]):
        c[float(rng)] += n
    assert dict(c) == {3.0: 0.5, 4.0: 1.5, 6.0: 0.5, 8.0: 1.0, 9.0: 0.5}


def test_single_major_cycle_matches_steady_lcf():
    """A plain 0 -> peak -> 0 history must give the same life as the steady LCF method."""
    peak = 900e6
    d = mission_damage(np.array([0.0, peak, 0.0]), TI64)
    assert np.isclose(d.missions, lcf_life(peak, TI64).cycles, rtol=1e-6)


def test_runout_cycles_do_not_damage():
    base = np.array([0.0, 900e6, 0.0])
    noisy = np.array([0.0, 400e6, 400.5e6, 400e6, 400.5e6, 900e6, 0.0])
    assert np.isclose(mission_damage(noisy, TI64).missions, mission_damage(base, TI64).missions, rtol=1e-6)
    assert mission_damage(np.array([0.0, 1e6, 0.0]), TI64).missions == RUNOUT


def test_mission_time_step_convergence():
    a, b = run_mission(dt=5.0), run_mission(dt=2.5)
    for k in a.histories:
        assert abs(a.histories[k].max() / b.histories[k].max() - 1) < 2e-3
        assert abs(a.damage[k].missions / b.damage[k].missions - 1) < 1e-2
