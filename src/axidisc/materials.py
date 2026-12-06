"""Material data.

All values are typical room-temperature handbook values, rounded, and are used
for illustration only. Temperature dependence of properties is not modelled.

Sources:
  Ti-6Al-4V (Grade 5, annealed): ASM Aerospace Specification Metals data sheet,
      "Titanium Ti-6Al-4V (Grade 5), Annealed" (via MatWeb).
  Inconel 718 (solution treated + aged): Special Metals Corp. "INCONEL alloy 718"
      publication SMC-045; strength values are AMS 5662/5663 minimums (150/180 ksi).
  Cyclic and strain-life parameters for Ti-6Al-4V are ESTIMATED with the Uniform
      Material Law for titanium and aluminium alloys:
      Baeumel, A. and Seeger, T. (1990), Materials Data for Cyclic Loading,
      Supplement 1, Elsevier.  sigma_f' = 1.67 Su, b = -0.095, eps_f' = 0.35,
      c = -0.69, K' = 1.61 Su, n' = 0.11.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class StrainLife:
    sigma_f: float  # fatigue strength coefficient [Pa]
    b: float        # fatigue strength exponent [-]
    eps_f: float    # fatigue ductility coefficient [-]
    c: float        # fatigue ductility exponent [-]
    K_cyc: float    # cyclic strength coefficient K' [Pa]
    n_cyc: float    # cyclic strain hardening exponent n' [-]
    source: str


@dataclass(frozen=True)
class Material:
    name: str
    rho: float      # density [kg/m^3]
    E: float        # Young's modulus [Pa]
    nu: float       # Poisson's ratio [-]
    alpha: float    # thermal expansion coefficient [1/K]
    k: float        # thermal conductivity [W/(m K)]
    Sy: float       # 0.2 % yield strength [Pa]
    Su: float       # ultimate tensile strength [Pa]
    strain_life: Optional[StrainLife] = None
    cp: float = 500.0  # specific heat [J/(kg K)]


def uniform_material_law_ti_al(Su: float) -> StrainLife:
    return StrainLife(
        sigma_f=1.67 * Su, b=-0.095, eps_f=0.35, c=-0.69,
        K_cyc=1.61 * Su, n_cyc=0.11,
        source="Uniform Material Law (Ti/Al alloys), Baeumel & Seeger 1990 - estimate",
    )


TI64 = Material(
    name="Ti-6Al-4V (annealed)",
    rho=4430.0, E=113.8e9, nu=0.342, alpha=8.6e-6, k=6.7,
    Sy=880e6, Su=950e6,
    strain_life=uniform_material_law_ti_al(950e6), cp=526.0,
)

IN718 = Material(
    name="Inconel 718 (aged)",
    rho=8190.0, E=200e9, nu=0.294, alpha=13.0e-6, k=11.4,
    Sy=1034e6, Su=1241e6,
    strain_life=None,  # no published estimation law used; LCF not evaluated
    cp=435.0,
)

MATERIALS = {"Ti-6Al-4V": TI64, "IN718": IN718}
