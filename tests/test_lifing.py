import numpy as np

from axidisc.analysis import _section_average
from axidisc.fem import StructuralLoads, solve_structural
from axidisc.geometry import UniformDisc, build_mesh
from axidisc.lifing import burst_speed_ratio, kirsch_hole_peak, lcf_life, neuber
from axidisc.materials import TI64


def test_kirsch_limits():
    assert kirsch_hole_peak(100.0, 0.0) == 300.0      # uniaxial: Kt = 3
    assert kirsch_hole_peak(100.0, 100.0) == 200.0    # equibiaxial: Kt = 2
    assert kirsch_hole_peak(0.0, 100.0) == 300.0      # radial stress dominant


def test_burst_ratio_definition():
    assert np.isclose(burst_speed_ratio(0.8 * TI64.Su, TI64.Su, eta=0.8), 1.0)
    assert np.isclose(burst_speed_ratio(0.2 * TI64.Su, TI64.Su, eta=0.8), 2.0)


def test_average_hoop_stress_equals_half_disc_equilibrium():
    """For a free uniform disc, equilibrium of a half disc gives the radial mean of the
    hoop stress exactly: rho*omega^2*(a^2 + a*b + b^2)/3."""
    a, b, w = 0.05, 0.2, 1000.0
    m = build_mesh(UniformDisc(a, b, 0.001), 0.002, 0.002, 1)
    res = solve_structural(m, TI64, StructuralLoads(omega=w), fix_z=m.sym_nodes)
    ref = TI64.rho * w**2 * (a * a + a * b + b * b) / 3
    assert abs(_section_average(m, res.stress[:, 2]) / ref - 1) < 1e-3


def test_neuber_elastic_limit_and_product():
    sl = TI64.strain_life
    s, e = neuber(50e6, TI64.E, sl.K_cyc, sl.n_cyc)
    assert abs(s / 50e6 - 1) < 1e-4                    # elastic for low stress
    s, e = neuber(1200e6, TI64.E, sl.K_cyc, sl.n_cyc)
    assert s < 1200e6 and np.isclose(s * e, 1200e6**2 / TI64.E, rtol=1e-8)


def test_lcf_life_satisfies_swt_and_is_monotonic():
    sl, E = TI64.strain_life, TI64.E
    r = lcf_life(800e6, TI64)
    n2 = 2 * r.cycles
    lhs = r.sigma_max * r.eps_amp
    rhs = sl.sigma_f**2 / E * n2 ** (2 * sl.b) + sl.sigma_f * sl.eps_f * n2 ** (sl.b + sl.c)
    assert np.isclose(lhs, rhs, rtol=1e-6)
    lives = [lcf_life(s * 1e6, TI64).cycles for s in (600, 700, 800, 900, 1000)]
    assert all(x > y for x, y in zip(lives, lives[1:]))
