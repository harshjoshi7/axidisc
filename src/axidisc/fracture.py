"""Damage tolerance: fatigue crack growth from an assumed initial flaw (linear elastic
fracture mechanics, Paris law), critical crack size from K_IC, and an inspection interval.

Stress intensity factors K = sigma * sqrt(pi a) * F:
  - centre crack in an infinite plate: F = 1 (verification);
  - edge crack (bore surface, through the axial length, conservative): F = 1.122;
  - through crack from one side of a circular hole of radius R, crack perpendicular to
    sigma_1: Tada, H., Paris, P.C., Irwin, G.R. (2000), The Stress Analysis of Cracks Handbook,
    3rd ed., ASME Press (crack emanating from a circular hole, one crack). The crack-parallel
    stress sigma_2 is ignored by default (conservative when sigma_2 > 0).

Crack growth data for Ti-6Al-4V (bimodal forged plate, room air):
  da/dN = 5.2e-12 dK^2.5 Kmax^0.67  [m/cycle, MPa sqrt(m)]
  Ritchie, R.O., Boyce, B.L., Campbell, J.P., Roder, O. "High-cycle fatigue of turbine engine
  alloys", Fatigue Symposium of the Society of Materials Science, Japan, 1998 (summary at
  www2.lbl.gov/ritchie). For the 0 -> max -> 0 flight cycle (R = 0, Kmax = dK): C = 5.2e-12,
  m = 3.17. Threshold for naturally initiated small cracks at R = 0.1: about 2.9 MPa sqrt(m).
Fracture toughness K_IC = 50 MPa sqrt(m) is ASSUMED (published values for annealed Ti-6Al-4V
span roughly 40 to 60 MPa sqrt(m) and depend on processing and orientation).
Initial flaw a0 = 0.38 mm is ASSUMED (a size commonly used for damage tolerance assessments).

Not modelled: crack closure, residual stresses, notch-root plasticity (LEFM is used even where
the elastic notch stress exceeds yield), ligaments between neighbouring holes, crack shape.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

SQRT_PI = np.sqrt(np.pi)


@dataclass(frozen=True)
class CrackGrowthData:
    C: float = 5.2e-12        # m/cycle per (MPa sqrt m)^m
    m: float = 3.17
    K_IC: float = 50.0        # MPa sqrt m (assumed)
    dK_th: float = 2.9        # MPa sqrt m
    source: str = "Ritchie et al. 1998 (Ti-6Al-4V, R = 0 form of the two-parameter fit); K_IC assumed"


TI64_CRACK = CrackGrowthData()


def K_center(sigma_MPa, a):
    return sigma_MPa * np.sqrt(np.pi * a)


def K_edge(sigma_MPa, a):
    return 1.122 * sigma_MPa * np.sqrt(np.pi * a)


def F_hole_tada(a, R):
    """Geometry factor for one through crack at a circular hole in an infinite plate under
    uniaxial stress normal to the crack (Tada, Paris & Irwin 2000, crack emanating from a
    circular hole): F = 0.5 (3 - s) [1 + 1.243 (1 - s)^3], s = a / (R + a).
    Small-crack limit F = 3.364 = 1.1215 * Kt with Kt = 3."""
    s = a / (R + a)
    return 0.5 * (3 - s) * (1 + 1.243 * (1 - s) ** 3)


def K_hole(s1_MPa, s2_MPa, a, R, biaxial=False):
    """Through crack from one side of a hole, crack normal to sigma_1 (s1 >= s2).
    biaxial=False (default, conservative): the crack-parallel stress s2 is ignored.
    biaxial=True: APPROXIMATE correction F * [1 - (s2/s1)/3 * (1 - s)], which reproduces the
    small-crack limit 1.1215 (3 s1 - s2) and vanishes for long cracks; not a handbook solution."""
    F = F_hole_tada(a, R)
    if biaxial:
        s = a / (R + a)
        F = F * (1 - (s2_MPa / s1_MPa) / 3 * (1 - s))
    return F * s1_MPa * np.sqrt(np.pi * a)


@dataclass
class GrowthResult:
    a: np.ndarray          # crack length [m]
    N: np.ndarray          # cycles to reach a
    K: np.ndarray          # K_max at a [MPa sqrt m]
    a_crit: float          # critical crack size (K_max = K_IC) [m]
    cycles: float          # cycles from a0 to a_crit
    below_threshold: bool  # initial dK below threshold: no growth predicted


def grow(K_of_a, a0: float, data: CrackGrowthData = TI64_CRACK, a_max: float = 0.05,
         n: int = 4000) -> GrowthResult:
    """Integrate dN = da / (C dK^m) for a 0 -> max -> 0 cycle (dK = Kmax) from a0 to the
    critical crack size (or a_max). Trapezoidal rule on a logarithmic grid."""
    a = np.geomspace(a0, a_max, n)
    K = K_of_a(a)
    if K[0] < data.dK_th:
        return GrowthResult(a[:1], np.zeros(1), K[:1], np.nan, np.inf, True)
    crit = np.where(K >= data.K_IC)[0]
    if crit.size:
        i = crit[0]
        if i == 0:  # already critical
            return GrowthResult(a[:1], np.zeros(1), K[:1], a0, 0.0, False)
        # interpolate the critical size between the grid points (K increasing there)
        a_c = np.exp(np.interp(np.log(data.K_IC), np.log(K[i - 1:i + 1]), np.log(a[i - 1:i + 1])))
        a = np.r_[a[:i], a_c]
        K = np.r_[K[:i], data.K_IC]
    else:
        a_c = np.nan
    rate = data.C * K ** data.m
    N = np.r_[0.0, np.cumsum(0.5 * (1 / rate[1:] + 1 / rate[:-1]) * np.diff(a))]
    return GrowthResult(a, N, K, a_c, float(N[-1]), False)


def paris_closed_form_center(sigma_MPa, a0, data: CrackGrowthData = TI64_CRACK):
    """Cycles for a centre crack (F = 1) from a0 to a_c = (K_IC / sigma)^2 / pi."""
    a_c = (data.K_IC / sigma_MPa) ** 2 / np.pi
    m, C = data.m, data.C
    e = 1 - m / 2
    return a_c, (a_c**e - a0**e) / (C * (sigma_MPa * SQRT_PI) ** m * e)


@dataclass
class DamageTolerance:
    location: str
    growth: GrowthResult
    a0: float
    inspection_interval: float   # half the crack growth life (a common choice)


def assess(locations: dict, a0: float = 0.38e-3, data: CrackGrowthData = TI64_CRACK,
           hole_radius: float = 0.004, biaxial: bool = False):
    """locations: name -> ('hole', s1, s2) or ('edge', s) with membrane/surface stresses in
    MPa at the flight-cycle maximum. Hole radius 4 mm is ASSUMED."""
    out = {}
    for name, spec in locations.items():
        if spec[0] == "hole":
            s1, s2 = max(spec[1], spec[2]), min(spec[1], spec[2])
            f = lambda a, s1=s1, s2=s2: K_hole(s1, s2, a, hole_radius, biaxial)
        else:
            f = lambda a, s=spec[1]: K_edge(s, a)
        g = grow(f, a0, data)
        out[name] = DamageTolerance(name, g, a0, 0.5 * g.cycles)
    return out
