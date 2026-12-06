"""Burst margin, stress concentration at an axial web hole, and LCF crack-initiation estimate.

These are textbook engineering estimates for teaching and early design screening.
They are not an industrial or certification lifing method.

References:
  Burst - average tangential (hoop) stress method: burst occurs when the area-averaged
      hoop stress of the meridional section reaches eta * Su, eta = material utilisation
      factor (assumed). Because mechanical stresses scale with omega^2,
      N_burst / N = sqrt(eta * Su / sigma_theta_avg).
      Robinson, E.L. (1944), "Bursting tests of steam-turbine disk wheels", Trans. ASME 66.
  Hole - Kirsch solution for a small circular hole in a wide plate under biaxial
      membrane stress: peak tangential stress at the hole edge = 3*sigma_1 - sigma_2.
      Pilkey, W.D. and Pilkey, D.F. (2008), Peterson's Stress Concentration Factors, 3rd ed.
  LCF - Neuber's rule with a Ramberg-Osgood cyclic curve and Masing unloading, then
      Smith-Watson-Topper (SWT) mean-stress-corrected strain-life equation.
      Neuber, H. (1961), J. Appl. Mech. 28; Smith, Watson & Topper (1970), J. Materials 5.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq

from .materials import Material

ETA_UTILISATION = 0.80  # assumed material utilisation factor for the burst estimate
RUNOUT = 1e7            # lives above this are reported as runout


def burst_speed_ratio(sigma_theta_avg: float, Su: float, eta: float = ETA_UTILISATION) -> float:
    if sigma_theta_avg <= 0:
        return np.inf
    return float(np.sqrt(eta * Su / sigma_theta_avg))


def kirsch_hole_peak(sigma_hoop: float, sigma_radial: float) -> float:
    """Peak tangential stress at the edge of a small axial hole in a biaxial membrane field
    (sigma_hoop, sigma_radial are principal there): 3*sigma_1 - sigma_2 with sigma_1 the
    larger. In a thin web carrying a heavy rim the radial stress can exceed the hoop stress."""
    s1, s2 = max(sigma_hoop, sigma_radial), min(sigma_hoop, sigma_radial)
    return 3.0 * s1 - s2


def cyclic_yield(mat: Material) -> float:
    """0.2 % offset cyclic yield stress K' * 0.002^n'."""
    sl = mat.strain_life
    return sl.K_cyc * 0.002**sl.n_cyc


def _ramberg_osgood(s, E, K, n):
    return s / E + np.sign(s) * (abs(s) / K) ** (1.0 / n)


def neuber(sigma_elastic: float, E: float, K: float, n: float) -> tuple[float, float]:
    """Solve sigma * eps = sigma_e^2 / E on the curve eps = s/E + (s/K)^(1/n)."""
    target = sigma_elastic**2 / E
    if target == 0:
        return 0.0, 0.0
    f = lambda s: s * _ramberg_osgood(s, E, K, n) - target
    se = abs(sigma_elastic)
    if (se / K) ** (1.0 / n) <= 1e-9 * se / E:  # plastic strain negligible: elastic answer
        return se, se / E
    s = brentq(f, 0.0, se)  # f(0) < 0 < f(sigma_e) since eps > s/E
    return s, _ramberg_osgood(s, E, K, n)


@dataclass
class LCFResult:
    sigma_elastic: float  # peak elastic local stress (max principal) [Pa]
    sigma_max: float      # local elastic-plastic stress at max load (Neuber) [Pa]
    sigma_min: float      # local stress after unloading [Pa]
    eps_amp: float        # local strain amplitude [-]
    cycles: float         # crack-initiation cycles (mean-curve estimate)
    plastic: bool         # local yielding predicted on first loading


def swt_cycles(sigma_max_local: float, eps_amp: float, mat: Material) -> float:
    """Cycles to crack initiation from the Smith-Watson-Topper equation (capped at RUNOUT)."""
    sl, E = mat.strain_life, mat.E
    swt = sigma_max_local * eps_amp
    if swt <= 0:
        return RUNOUT

    def g(log2N):
        n2 = 10.0**log2N
        return sl.sigma_f**2 / E * n2 ** (2 * sl.b) + sl.sigma_f * sl.eps_f * n2 ** (sl.b + sl.c) - swt

    hi = np.log10(2 * RUNOUT)
    if g(hi) > 0:
        return RUNOUT
    if g(0.0) < 0:
        return 0.5
    return min(0.5 * 10.0 ** brentq(g, 0.0, hi), RUNOUT)


@dataclass
class MissionDamage:
    cycles: list            # rainflow cycles (range, mean, count, s_min, s_max) of elastic stress [Pa]
    residual: float         # local residual stress from the first major cycle [Pa]
    damage: float           # Miner damage per mission
    missions: float         # 1 / damage (capped at RUNOUT)
    major_share: float      # fraction of the damage from the largest cycle


def mission_damage(history: np.ndarray, mat: Material) -> MissionDamage:
    """Miner damage of one mission from an elastic stress history at one location.

    Assumption: the first major cycle may yield locally (Neuber on the cyclic curve);
    afterwards the location shakes down elastically, so the local stress is the elastic
    stress plus a constant residual stress. Each rainflow cycle's strain range follows
    from Masing-Neuber, its local maximum stress from the elastic maximum plus the residual.
    """
    from .rainflow import rainflow

    sl, E = mat.strain_life, mat.E
    peak = float(np.max(history))
    if peak <= 0:
        return MissionDamage([], 0.0, 0.0, RUNOUT, 0.0)
    s_max_local, _ = neuber(peak, E, sl.K_cyc, sl.n_cyc)
    residual = s_max_local - peak
    cycles = rainflow(history)
    r_max = max(c[0] for c in cycles)
    dmg = d_major = 0.0
    for rng, mean, count, s_lo, s_hi in cycles:
        if rng <= 0:
            continue
        ds, de_half = neuber(rng / 2.0, E, sl.K_cyc, sl.n_cyc)
        eps_a = de_half  # (2 * de_half) / 2
        n = swt_cycles(s_hi + residual, eps_a, mat)
        if n >= RUNOUT:
            continue  # below the runout level: treated as non-damaging
        d = count / n
        dmg += d
        if rng >= 0.9 * r_max:  # the main 0 -> max -> 0 cycle (often two half cycles)
            d_major += d
    missions = RUNOUT if dmg <= 0 else min(1.0 / dmg, RUNOUT)
    return MissionDamage(cycles, residual, dmg, missions, d_major / dmg if dmg > 0 else 0.0)


def lcf_life(sigma_elastic: float, mat: Material) -> LCFResult:
    """Zero-max-zero cycle at a location whose linear-elastic peak stress is sigma_elastic."""
    sl = mat.strain_life
    if sl is None:
        raise ValueError(f"no strain-life data for {mat.name}")
    E = mat.E
    if sigma_elastic <= 0:
        return LCFResult(sigma_elastic, sigma_elastic, 0.0, 0.0, RUNOUT, False)
    s_max, e_max = neuber(sigma_elastic, E, sl.K_cyc, sl.n_cyc)
    # Masing: the unloading branch is the cyclic curve scaled by 2
    ds, de_half = neuber(sigma_elastic / 2.0, E, sl.K_cyc, sl.n_cyc)
    d_sigma, d_eps = 2 * ds, 2 * de_half
    s_min = s_max - d_sigma
    eps_a = d_eps / 2
    swt = s_max * eps_a
    if swt <= 0:
        return LCFResult(sigma_elastic, s_max, s_min, eps_a, RUNOUT, False)

    def g(log2N):
        n2 = 10.0**log2N
        return sl.sigma_f**2 / E * n2 ** (2 * sl.b) + sl.sigma_f * sl.eps_f * n2 ** (sl.b + sl.c) - swt

    lo, hi = 0.0, np.log10(2 * RUNOUT)
    if g(hi) > 0:
        N = RUNOUT
    elif g(lo) < 0:
        N = 0.5
    else:
        N = 0.5 * 10.0 ** brentq(g, lo, hi)
    plastic = s_max > cyclic_yield(mat)
    return LCFResult(sigma_elastic, s_max, s_min, eps_a, min(N, RUNOUT), plastic)
