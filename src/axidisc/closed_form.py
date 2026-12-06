"""Closed-form reference solutions used for verification.

References:
  Timoshenko, S.P. and Goodier, J.N. (1970), Theory of Elasticity, 3rd ed., McGraw-Hill:
    rotating disc of uniform thickness (plane stress), Sec. 32;
    thermal stress in a thin circular disc (plane stress), Sec. 151;
    thick-walled cylinder under internal pressure (Lame), Sec. 28.
"""
from __future__ import annotations

import numpy as np
from scipy.integrate import quad


def rotating_annular_disc(r, a, b, rho, omega, nu):
    """Plane-stress (sigma_r, sigma_theta) for a free annular disc rotating at omega."""
    r = np.asarray(r, float)
    k = (3 + nu) / 8 * rho * omega**2
    s_r = k * (a**2 + b**2 - a**2 * b**2 / r**2 - r**2)
    s_t = k * (a**2 + b**2 + a**2 * b**2 / r**2 - (1 + 3 * nu) / (3 + nu) * r**2)
    return s_r, s_t


def annulus_rim_traction(r, a, b, p):
    """Lame solution for an annulus with outward radial traction p at r = b, free bore."""
    r = np.asarray(r, float)
    c = p * b**2 / (b**2 - a**2)
    return c * (1 - a**2 / r**2), c * (1 + a**2 / r**2)


def lame_internal_pressure(r, a, b, p):
    """Lame thick cylinder, internal pressure p, external pressure 0."""
    r = np.asarray(r, float)
    c = p * a**2 / (b**2 - a**2)
    return c * (1 - b**2 / r**2), c * (1 + b**2 / r**2)


def log_temperature(r, a, b, Ta, Tb):
    """Steady radial conduction in an annulus with fixed T at both radii."""
    return Ta + (Tb - Ta) * np.log(np.asarray(r, float) / a) / np.log(b / a)


def thermal_disc_stress(r, a, b, T_of_r, E, alpha):
    """Plane-stress thermal stresses in a free annular disc with radial T(r) (T measured
    from the stress-free state)."""
    r = np.atleast_1d(np.asarray(r, float))
    I_ab = quad(lambda x: T_of_r(x) * x, a, b)[0]
    s_r, s_t = np.empty_like(r), np.empty_like(r)
    for i, x in enumerate(r):
        I_ar = quad(lambda y: T_of_r(y) * y, a, x)[0]
        s_r[i] = alpha * E * ((x**2 - a**2) / ((b**2 - a**2) * x**2) * I_ab - I_ar / x**2)
        s_t[i] = alpha * E * ((x**2 + a**2) / ((b**2 - a**2) * x**2) * I_ab + I_ar / x**2 - T_of_r(x))
    return s_r, s_t
