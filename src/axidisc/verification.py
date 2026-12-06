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


def b8_convection_steady():
    """Annulus with convection at bore and rim, insulated faces: T = A + B ln r with
    k B/a = h_b (T(a) - T_b) and -k B/b = h_r (T(b) - T_r)."""
    from .transient import Mission, thermal_system
    m = _thin_mesh()
    hb, hr, Tb, Tr = 200.0, 1500.0, 80.0, 350.0
    ms = Mission(h_bore=hb, h_rim=hr, h_side=0.0)
    T = thermal_system(m, TI64, ms, A, B).steady(Tr, Tb)
    k = TI64.k
    M = np.array([[hb, hb * np.log(A) - k / A], [hr, hr * np.log(B) + k / B]])
    Ac, Bc = np.linalg.solve(M, [hb * Tb, hr * Tr])
    ref = Ac + Bc * np.log(m.nodes[:, 0])
    return {"quantity": "T(r) with convection", "fe_max": T.max(), "ref_max": ref.max(),
            "error": float(np.max(np.abs(T - ref)) / (Tr - Tb)), "tolerance": 1e-4}


def b9_lumped_transient():
    """Thin disc (Biot number 0.015) cooled by uniform air: lumped-capacity solution
    T = T_air + (T0 - T_air) exp(-t / tau), tau = rho cp V / (h A). Backward Euler, dt = 0.02 s."""
    import scipy.sparse.linalg as spla
    from .transient import Mission, thermal_system
    m = _thin_mesh()
    h, H = 100.0, 0.001
    ms = Mission(h_bore=h, h_rim=h, h_side=h)
    ths = thermal_system(m, TI64, ms, A, B)
    dt, T0, Ta = 0.02, 300.0, 20.0
    lu = spla.splu((ths.C / dt + ths.K + ths.H).tocsc())
    T = np.full(len(m.nodes), T0)
    V = np.pi * (B**2 - A**2) * H
    area = np.pi * (B**2 - A**2) + 2 * np.pi * (A + B) * H
    tau = TI64.rho * TI64.cp * V / (h * area)
    errs = []
    for i in range(1, int(round(2 * tau / dt)) + 1):
        T = lu.solve(ths.C @ T / dt + ths.load(Ta, Ta))
        if i % 100 == 0:
            ref = Ta + (T0 - Ta) * np.exp(-i * dt / tau)
            errs.append(abs(T.mean() - ref) / (T0 - Ta))
    return {"quantity": "mean T(t), 0 to 2 tau", "fe_max": tau, "ref_max": tau,
            "error": float(max(errs)), "tolerance": 1e-2}


def b10_fast_thermoelastic():
    """The precomputed thermo-elastic solver used for missions equals the reference solver."""
    from .geometry import DiscGeometry
    from .transient import ThermoElastic
    m = build_mesh(DiscGeometry(), 0.003, 0.0008, 6)
    fixed = {**{i: 150.0 for i in m.bore_nodes}, **{i: 300.0 for i in m.rim_nodes}}
    T = solve_thermal(m, TI64.k, fixed)
    ref = solve_structural(m, TI64, StructuralLoads(T=T), fix_z=m.sym_nodes).stress
    fast = ThermoElastic(m, TI64).thermal_stress(T)[0]
    return {"quantity": "nodal stresses", "fe_max": float(np.abs(fast).max()), "ref_max": float(np.abs(ref).max()),
            "error": float(np.abs(fast - ref).max() / np.abs(ref).max()), "tolerance": 1e-9}


def b11_crack_growth():
    """Paris-law integration for a centre crack against the closed-form cycle count."""
    from .fracture import K_center, grow, paris_closed_form_center
    s, a0 = 300.0, 0.38e-3
    a_c, N_ref = paris_closed_form_center(s, a0)
    g = grow(lambda a: K_center(s, a), a0)
    return {"quantity": "cycles a0 -> a_c", "fe_max": g.cycles, "ref_max": N_ref,
            "error": float(max(abs(g.cycles / N_ref - 1), abs(g.a_crit / a_c - 1))), "tolerance": 1e-4}


def _long_shaft():
    from .shaft import ShaftGeometry, build_shaft_mesh, section_props
    g = ShaftGeometry(L1=0.40)
    m = build_shaft_mesh(g, h_fine=0.0004, nr=8)
    sel = (m.nodes[:, 1] > 0.02) & (m.nodes[:, 1] < 0.15)
    return g, m, sel, section_props(g), section_props(g, g.r2)


def b12_shaft_tension():
    """Tube under axial force, far from the shoulder: sigma_z = F / A."""
    from .shaft import solve_axial
    g, m, sel, (A, J, I), (Ae, Je, _) = _long_shaft()
    s, _ = solve_axial(m, TI64, 50e3, 0.0, Ae)
    ref = 50e3 / A
    return {"quantity": "sigma_z in the tube", "fe_max": float(s[sel, 1].max()), "ref_max": ref,
            "error": float(np.abs(s[sel, 1] - ref).max() / ref), "tolerance": 1e-4}


def b13_shaft_torsion():
    """Tube under torque, far from the shoulder: tau = T r / J (axisymmetric torsion solver)."""
    from .shaft import solve_torsion
    g, m, sel, (A, J, I), (Ae, Je, _) = _long_shaft()
    t, _ = solve_torsion(m, TI64, 15e3, Je)
    ref = 15e3 * m.nodes[sel, 0] / J
    return {"quantity": "tau_theta_z in the tube", "fe_max": float(t[sel, 1].max()), "ref_max": float(ref.max()),
            "error": float(np.abs(t[sel, 1] - ref).max() / ref.max()), "tolerance": 1e-4}


BENCHMARKS = {
    "B1 steady conduction, annulus": b1_conduction,
    "B2 rotating annular disc": b2_rotating_disc,
    "B3 annulus with rim traction": b3_rim_traction,
    "B4 thermal stress in a disc": b4_thermal_stress,
    "B5 Lame thick cylinder (plane strain)": b5_lame_cylinder,
    "B6 equilibrium of a free disc": b6_equilibrium,
    "B7 mesh convergence rate": b7_convergence_rate,
    "B8 steady conduction with convection": b8_convection_steady,
    "B9 transient cooling, lumped limit": b9_lumped_transient,
    "B10 fast vs reference thermal-stress solver": b10_fast_thermoelastic,
    "B11 Paris-law crack growth": b11_crack_growth,
    "B12 shaft under axial force": b12_shaft_tension,
    "B13 shaft under torque": b13_shaft_torsion,
}

REFERENCES = {
    "B1 steady conduction, annulus": "T = Ta + (Tb-Ta) ln(r/a)/ln(b/a)",
    "B2 rotating annular disc": "Timoshenko & Goodier, Sec. 32",
    "B3 annulus with rim traction": "Lame, plane stress",
    "B4 thermal stress in a disc": "Timoshenko & Goodier, Sec. 151",
    "B5 Lame thick cylinder (plane strain)": "Timoshenko & Goodier, Sec. 28",
    "B6 equilibrium of a free disc": "sum of axial reactions = 0",
    "B7 mesh convergence rate": "order >= 1.8 and exact bore displacement (Lame)",
    "B8 steady conduction with convection": "T = A + B ln r with Robin conditions",
    "B9 transient cooling, lumped limit": "exponential decay, tau = rho cp V / (h A)",
    "B10 fast vs reference thermal-stress solver": "B4-type solve, identical results",
    "B11 Paris-law crack growth": "closed-form integral, centre crack",
    "B12 shaft under axial force": "sigma_z = F / A",
    "B13 shaft under torque": "tau = T r / J",
}


def run_benchmark(key):
    out = BENCHMARKS[key]()
    out["name"] = key
    out["reference"] = REFERENCES[key]
    out["passed"] = out["error"] <= out["tolerance"]
    return out
