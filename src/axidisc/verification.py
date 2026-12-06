"""Verification benchmarks: FE results against closed-form solutions.

Error measure: max |FE - reference| over the sampled nodes, divided by max |reference|.
"""
from __future__ import annotations

import numpy as np

from . import closed_form as cf
from .fem import StructuralLoads, solve_structural, solve_thermal
from .geometry import UniformDisc, build_mesh
from .materials import TI64

A, B = 0.05, 0.20
THIN = UniformDisc(A, B, 0.001)       # half-thickness 1 mm: thin disc -> plane stress
OMEGA = 1000.0                          # rad/s
P = 100e6                               # Pa


def _thin_mesh():
    return build_mesh(THIN, h_coarse=0.002, h_fine=0.002, nz=1)


def _mid(mesh):
    idx = mesh.sym_nodes
    return idx, mesh.nodes[idx, 0]


def _err(fe, ref):
    return float(np.max(np.abs(fe - ref)) / np.max(np.abs(ref)))


def b1_conduction():
    m = _thin_mesh()
    fixed = {**{i: 100.0 for i in m.bore_nodes}, **{i: 300.0 for i in m.rim_nodes}}
    T = solve_thermal(m, TI64.k, fixed)
    ref = cf.log_temperature(m.nodes[:, 0], A, B, 100.0, 300.0)
    # error relative to the temperature rise across the disc
    return {"quantity": "T(r)", "fe_max": T.max(), "ref_max": ref.max(),
            "error": float(np.max(np.abs(T - ref)) / 200.0), "tolerance": 1e-4}


def b2_rotating_disc():
    m = _thin_mesh()
    res = solve_structural(m, TI64, StructuralLoads(omega=OMEGA), fix_z=m.sym_nodes)
    idx, r = _mid(m)
    s_r, s_t = cf.rotating_annular_disc(r, A, B, TI64.rho, OMEGA, TI64.nu)
    e = max(_err(res.stress[idx, 2], s_t), _err(res.stress[idx, 0], s_r))
    return {"quantity": "sigma_theta, sigma_r", "fe_max": res.stress[idx, 2].max(),
            "ref_max": s_t.max(), "error": e, "tolerance": 5e-3}


def b3_rim_traction():
    m = _thin_mesh()
    res = solve_structural(m, TI64, StructuralLoads(p_rim=P), fix_z=m.sym_nodes)
    idx, r = _mid(m)
    s_r, s_t = cf.annulus_rim_traction(r, A, B, P)
    e = max(_err(res.stress[idx, 2], s_t), _err(res.stress[idx, 0], s_r))
    return {"quantity": "sigma_theta, sigma_r", "fe_max": res.stress[idx, 2].max(),
            "ref_max": s_t.max(), "error": e, "tolerance": 5e-3}


def b4_thermal_stress():
    m = _thin_mesh()
    Ta, Tb, Tref = 120.0, 320.0, 20.0
    fixed = {**{i: Ta for i in m.bore_nodes}, **{i: Tb for i in m.rim_nodes}}
    T = solve_thermal(m, TI64.k, fixed)
    res = solve_structural(m, TI64, StructuralLoads(T=T, T_ref=Tref), fix_z=m.sym_nodes)
    idx, r = _mid(m)
    s_r, s_t = cf.thermal_disc_stress(r, A, B, lambda x: cf.log_temperature(x, A, B, Ta, Tb) - Tref,
                                      TI64.E, TI64.alpha)
    e = max(_err(res.stress[idx, 2], s_t), _err(res.stress[idx, 0], s_r))
    return {"quantity": "sigma_theta, sigma_r", "fe_max": res.stress[idx, 2].max(),
            "ref_max": s_t.max(), "error": e, "tolerance": 5e-3}


def b5_lame_cylinder():
    cyl = UniformDisc(A, B, 0.05)
    m = build_mesh(cyl, h_coarse=0.0025, h_fine=0.0025, nz=4)
    top = m.top_nodes
    res = solve_structural(m, TI64, StructuralLoads(p_bore=P),
                           fix_z=np.concatenate([m.sym_nodes, top]))  # plane strain
    idx, r = _mid(m)
    s_r, s_t = cf.lame_internal_pressure(r, A, B, P)
    e = max(_err(res.stress[idx, 2], s_t), _err(res.stress[idx, 0], s_r))
    return {"quantity": "sigma_theta, sigma_r", "fe_max": res.stress[idx, 2].max(),
            "ref_max": s_t.max(), "error": e, "tolerance": 2e-3}


def _lame_bore_error(hsz):
    cyl = UniformDisc(A, B, 0.05)
    m = build_mesh(cyl, h_coarse=hsz, h_fine=hsz, nz=4)
    res = solve_structural(m, TI64, StructuralLoads(p_bore=P),
                           fix_z=np.concatenate([m.sym_nodes, m.top_nodes]))
    idx, r = _mid(m)
    _, s_t = cf.lame_internal_pressure(r, A, B, P)
    nu, E = TI64.nu, TI64.E
    u_exact = (1 + nu) * P * A**2 / (E * (B**2 - A**2)) * ((1 - 2 * nu) * A + B**2 / A)
    return _err(res.stress[idx, 2], s_t), abs(res.u[m.bore_nodes[0], 0] / u_exact - 1)


def b7_convergence_rate():
    """Peak hoop stress error must fall at least as fast as h^1.8 when the mesh is halved
    (Q8 with Gauss-point recovery is expected to converge at about h^2)."""
    e1, _ = _lame_bore_error(0.005)
    e2, du = _lame_bore_error(0.0025)
    order = np.log2(e1 / e2)
    return {"quantity": "observed order of stress convergence", "fe_max": order, "ref_max": 2.0,
            "error": max(0.0, 1.8 - order) + du, "tolerance": 1e-4}


def b6_equilibrium():
    """Free rotating disc: with no axial load, the axial reactions on the symmetry plane
    must sum to zero (global equilibrium of the assembled system)."""
    m = _thin_mesh()
    res = solve_structural(m, TI64, StructuralLoads(omega=OMEGA), fix_z=m.sym_nodes)
    # reference scale: total centrifugal body force magnitude
    scale = TI64.rho * OMEGA**2 * 2 * np.pi * (B**3 - A**3) / 3 * 0.001
    return {"quantity": "axial reaction / body force", "fe_max": res.reaction_z, "ref_max": 0.0,
            "error": abs(res.reaction_z) / scale, "tolerance": 1e-9}


BENCHMARKS = {
    "B1 steady conduction, annulus": b1_conduction,
    "B2 rotating annular disc": b2_rotating_disc,
    "B3 annulus with rim traction": b3_rim_traction,
    "B4 thermal stress in a disc": b4_thermal_stress,
    "B5 Lame thick cylinder (plane strain)": b5_lame_cylinder,
    "B6 equilibrium of a free disc": b6_equilibrium,
    "B7 mesh convergence rate": b7_convergence_rate,
}

REFERENCES = {
    "B1 steady conduction, annulus": "T = Ta + (Tb-Ta) ln(r/a)/ln(b/a)",
    "B2 rotating annular disc": "Timoshenko & Goodier, Sec. 32",
    "B3 annulus with rim traction": "Lame, plane stress",
    "B4 thermal stress in a disc": "Timoshenko & Goodier, Sec. 151",
    "B5 Lame thick cylinder (plane strain)": "Timoshenko & Goodier, Sec. 28",
    "B6 equilibrium of a free disc": "sum of axial reactions = 0",
    "B7 mesh convergence rate": "order >= 1.8 and exact bore displacement (Lame)",
}


def run_benchmark(key):
    out = BENCHMARKS[key]()
    out["name"] = key
    out["reference"] = REFERENCES[key]
    out["passed"] = out["error"] <= out["tolerance"]
    return out
