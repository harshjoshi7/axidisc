import numpy as np

from axidisc.analysis import analyse
from axidisc.fracture import F_hole_tada, K_edge, K_hole, assess, grow
from axidisc.probabilistic import Scatter, monte_carlo
from axidisc.shaft import ShaftGeometry, analyse_shaft


def test_hole_crack_factor_limits():
    # small crack at a hole: 1.1215 x Kt (Kt = 3); decreasing with crack length
    assert np.isclose(F_hole_tada(1e-9, 0.004), 3 * 1.1215, rtol=1e-3)
    F = F_hole_tada(np.array([0.1, 0.5, 1.0, 2.0]) * 0.004, 0.004)
    assert np.all(np.diff(F) < 0)
    # biaxial correction reproduces the Kirsch small-crack limit 1.1215 (3 s1 - s2)
    a = 1e-9
    assert np.isclose(K_hole(400, 300, a, 0.004, biaxial=True) / np.sqrt(np.pi * a), 1.1215 * (1200 - 300), rtol=1e-3)


def test_crack_growth_properties():
    # higher stress -> shorter life; below threshold -> no growth
    g1 = grow(lambda a: K_edge(300, a), 0.38e-3)
    g2 = grow(lambda a: K_edge(400, a), 0.38e-3)
    assert g2.cycles < g1.cycles and g2.a_crit < g1.a_crit
    assert grow(lambda a: K_edge(50, a), 1e-5).below_threshold


def test_damage_tolerance_runs_and_web_thickness_helps():
    def hole_life(w):
        st, sr = analyse(__import__("axidisc.geometry", fromlist=["x"]).DiscGeometry(w_web=w)).locations["web hole"].membrane
        return assess({"h": ("hole", sr / 1e6, st / 1e6)})["h"].growth.cycles
    assert hole_life(0.011) > hole_life(0.008)


def test_shaft_kt_falls_with_fillet_radius_and_converges():
    g = ShaftGeometry()
    k = [analyse_shaft(g.with_(rho=r)).Kt_axial for r in (0.002, 0.004, 0.008)]
    assert k[0] > k[1] > k[2] > 1
    fine = analyse_shaft(g, h_fine=0.0001, nr=16).Kt_axial
    assert abs(k[1] / fine - 1) < 5e-3


def test_monte_carlo_zero_scatter_reproduces_deterministic():
    det = min(l.lcf.cycles for l in analyse().locations.values())
    r = monte_carlo(n=500, sc=Scatter(0, 0, 0, 1e-9, 0, 0))
    assert np.allclose(r.life, det, rtol=1e-3)


def test_monte_carlo_is_reproducible():
    a, b = monte_carlo(n=2000, seed=3), monte_carlo(n=2000, seed=3)
    assert np.array_equal(a.life, b.life)
