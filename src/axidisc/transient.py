"""Transient thermal and thermomechanical analysis of a flight cycle (mission).

Heat transfer:   C dT/dt + (K + H) T = F_conv(t)
    C: heat capacity  int rho cp N N^T dV
    K: conduction     int k grad(N)^T grad(N) dV
    H, F_conv: convection h (T_air - T) on the bore face, the rim face and the side face.
Time integration: backward (implicit) Euler, unconditionally stable.

Stress:  linear elasticity with superposition at every time step,
    sigma(t) = (N(t)/N_max)^2 * sigma_mech(N_max) + sigma_thermal(T(t)).
The structural stiffness matrix is factorised once; thermal load vectors and stresses are
evaluated with precomputed element arrays.

The mission profile, air temperatures and heat transfer coefficients are illustrative
assumptions, not data for any engine.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from .analysis import OperatingPoint
from .fem import (GAUSS3, TWO_PI, _B, _EXTRAP, _GAUSS2_SHAPES, _SHAPES, StructuralLoads,
                  _geom, elasticity_matrix, solve_structural)
from .geometry import DiscGeometry, Mesh, build_mesh
from .lifing import kirsch_hole_peak, mission_damage
from .materials import TI64, Material


@dataclass(frozen=True)
class Mission:
    """Piecewise-linear schedule: time [s], speed fraction of max [-], rim gas temperature
    and bore air temperature [degC]. Side-face air varies linearly in radius between them."""
    t: tuple = (0, 30, 600, 620, 800, 820, 2000, 2100, 6000, 6300, 7000, 7060, 7400, 7420, 9000)
    speed: tuple = (0, .55, .55, 1.0, 1.0, .92, .92, .85, .85, .60, .60, .55, .55, 0, 0)
    T_rim_gas: tuple = (20, 120, 120, 330, 330, 300, 300, 270, 270, 150, 150, 120, 120, 40, 20)
    T_bore_air: tuple = (20, 40, 60, 80, 110, 120, 140, 140, 140, 120, 100, 90, 80, 60, 25)
    h_rim: float = 1500.0   # W/(m^2 K), rim face (blade root gas)
    h_side: float = 250.0   # W/(m^2 K), disc side faces (cavity air)
    h_bore: float = 100.0   # W/(m^2 K), bore face (bore cooling air)

    def at(self, time):
        return (np.interp(time, self.t, self.speed), np.interp(time, self.t, self.T_rim_gas),
                np.interp(time, self.t, self.T_bore_air))

    @property
    def phases(self):
        return [(0, 30, "start"), (30, 600, "taxi"), (600, 820, "take-off"), (820, 2000, "climb"),
                (2000, 6000, "cruise"), (6000, 7060, "descent"), (7060, 7400, "taxi"),
                (7400, 9000, "shutdown")]


# ----- thermal system ----------------------------------------------------------------------------
def _edge_terms(nodes, edges, h, weight, n):
    """Convection matrix and load vectors for edges: H = int h N N^T, f = int h w(r) N."""
    rows, cols, vals = [], [], []
    f = np.zeros(n)
    for tri in edges:
        xy = nodes[tri]
        He = np.zeros((3, 3))
        fe = np.zeros(3)
        for s, w in GAUSS3:
            N = np.array([0.5 * s * (s - 1), 1 - s**2, 0.5 * s * (s + 1)])
            dN = np.array([s - 0.5, -2 * s, s + 0.5])
            r = N @ xy[:, 0]
            ds = np.hypot(dN @ xy[:, 0], dN @ xy[:, 1])
            c = h * TWO_PI * r * ds * w
            He += c * np.outer(N, N)
            fe += c * weight(r) * N
        rows.append(np.repeat(tri, 3)); cols.append(np.tile(tri, 3)); vals.append(He.ravel())
        f[tri] += fe
    H = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n))
    return H, f


@dataclass
class ThermalSystem:
    K: sp.csr_matrix
    C: sp.csr_matrix
    H: sp.csr_matrix
    f_bore: np.ndarray   # multiplies T_bore_air
    f_rim: np.ndarray    # multiplies T_rim_gas

    def load(self, T_rim, T_bore):
        return self.f_bore * T_bore + self.f_rim * T_rim

    def steady(self, T_rim, T_bore):
        return spla.spsolve((self.K + self.H).tocsc(), self.load(T_rim, T_bore))


def thermal_system(mesh: Mesh, mat: Material, mission: Mission, geom_a: float, geom_b: float):
    n = len(mesh.nodes)
    rk, ck, vk, vc = [], [], [], []
    for conn in mesh.elems:
        xy = mesh.nodes[conn]
        Ke, Ce = np.zeros((8, 8)), np.zeros((8, 8))
        for (N, dN), w in _SHAPES:
            r, detJ, dNx = _geom(xy, N, dN)
            dV = TWO_PI * r * detJ * w
            Ke += mat.k * (dNx.T @ dNx) * dV
            Ce += mat.rho * mat.cp * np.outer(N, N) * dV
        rk.append(np.repeat(conn, 8)); ck.append(np.tile(conn, 8)); vk.append(Ke.ravel()); vc.append(Ce.ravel())
    rk, ck = np.concatenate(rk), np.concatenate(ck)
    K = sp.csr_matrix((np.concatenate(vk), (rk, ck)), shape=(n, n))
    C = sp.csr_matrix((np.concatenate(vc), (rk, ck)), shape=(n, n))
    xi = lambda r: (r - geom_a) / (geom_b - geom_a)  # 0 at bore, 1 at rim
    one = lambda r: 1.0
    Hb, fb = _edge_terms(mesh.nodes, mesh.bore_edges, mission.h_bore, one, n)
    Hr, fr = _edge_terms(mesh.nodes, mesh.rim_edges, mission.h_rim, one, n)
    Hs, fs_b = _edge_terms(mesh.nodes, mesh.top_edges, mission.h_side, lambda r: 1 - xi(r), n)
    _, fs_r = _edge_terms(mesh.nodes, mesh.top_edges, mission.h_side, xi, n)
    return ThermalSystem(K, C, Hb + Hr + Hs, fb + fs_b, fr + fs_r)


# ----- fast thermo-elastic system ------------------------------------------------------------------
class ThermoElastic:
    """Factorised stiffness and precomputed element arrays for repeated thermal-stress solves."""

    def __init__(self, mesh: Mesh, mat: Material, T_ref: float = 20.0):
        self.mesh, self.mat, self.T_ref = mesh, mat, T_ref
        n = len(mesh.nodes)
        D = elasticity_matrix(mat.E, mat.nu)
        m0 = np.array([1.0, 1.0, 1.0, 0.0])
        Dm0 = D @ m0
        ne = len(mesh.elems)
        self.dofs = np.empty((ne, 16), dtype=int)
        self.dofs[:, 0::2] = 2 * mesh.elems
        self.dofs[:, 1::2] = 2 * mesh.elems + 1
        G = np.zeros((ne, 9, 16))     # B^T D m0 alpha dV at 3x3 points
        N3 = np.zeros((ne, 9, 8))
        DB2 = np.zeros((ne, 4, 4, 16))  # D B at 2x2 points
        N2 = np.zeros((ne, 4, 8))
        rows, cols, vals = [], [], []
        for e, conn in enumerate(mesh.elems):
            xy = mesh.nodes[conn]
            Ke = np.zeros((16, 16))
            for g, ((N, dN), w) in enumerate(_SHAPES):
                r, detJ, dNx = _geom(xy, N, dN)
                B = _B(N, dNx, r)
                dV = TWO_PI * r * detJ * w
                Ke += B.T @ D @ B * dV
                G[e, g] = B.T @ Dm0 * mat.alpha * dV
                N3[e, g] = N
            for g, (N, dN) in enumerate(_GAUSS2_SHAPES):
                r, _, dNx = _geom(xy, N, dN)
                DB2[e, g] = D @ _B(N, dNx, r)
                N2[e, g] = N
            rows.append(np.repeat(self.dofs[e], 16)); cols.append(np.tile(self.dofs[e], 16)); vals.append(Ke.ravel())
        K = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                          shape=(2 * n, 2 * n))
        fixed = 2 * mesh.sym_nodes + 1
        self.free = np.setdiff1d(np.arange(2 * n), fixed)
        self.lu = spla.splu(K[self.free][:, self.free].tocsc())
        self.G, self.N3, self.DB2, self.N2, self.Dm0 = G, N3, DB2, N2, Dm0
        self.count = np.bincount(mesh.elems.ravel(), minlength=n).astype(float)
        self.n = n

    def thermal_stress(self, T: np.ndarray):
        """Nodal stresses (n, 4) and displacements (n, 2) for a temperature field."""
        Te = T[self.mesh.elems]                                   # (ne, 8)
        th3 = np.einsum("egk,ek->eg", self.N3, Te) - self.T_ref   # (ne, 9)
        Fe = np.einsum("egi,eg->ei", self.G, th3)                 # (ne, 16)
        F = np.zeros(2 * self.n)
        np.add.at(F, self.dofs.ravel(), Fe.ravel())
        U = np.zeros(2 * self.n)
        U[self.free] = self.lu.solve(F[self.free])
        ue = U[self.dofs]                                         # (ne, 16)
        th2 = np.einsum("egk,ek->eg", self.N2, Te) - self.T_ref   # (ne, 4)
        sg = np.einsum("egij,ej->egi", self.DB2, ue) - self.mat.alpha * th2[..., None] * self.Dm0
        se = np.einsum("kg,egi->eki", _EXTRAP, sg)                # (ne, 8, 4)
        acc = np.zeros((self.n, 4))
        np.add.at(acc, self.mesh.elems.ravel(), se.reshape(-1, 4))
        return acc / self.count[:, None], U.reshape(self.n, 2)


def _principal_max(s):
    c = 0.5 * (s[..., 0] + s[..., 1])
    rad = np.sqrt((0.5 * (s[..., 0] - s[..., 1])) ** 2 + s[..., 3] ** 2)
    return np.maximum(c + rad, s[..., 2])


def _von_mises(s):
    return np.sqrt(0.5 * ((s[..., 0] - s[..., 1]) ** 2 + (s[..., 1] - s[..., 2]) ** 2 +
                          (s[..., 2] - s[..., 0]) ** 2) + 3 * s[..., 3] ** 2)


@dataclass
class MissionResult:
    time: np.ndarray
    speed: np.ndarray
    T_rim_gas: np.ndarray
    T_bore_air: np.ndarray
    T_nodes: dict                 # location -> temperature history at its node
    T_spread: np.ndarray          # max minus min metal temperature [K]
    histories: dict               # location -> elastic sigma_1 history [Pa]
    location_nodes: dict
    max_s1_nodes: np.ndarray      # max over the mission of sigma_1 at each node [Pa]
    max_vm_nodes: np.ndarray
    damage: dict = field(default_factory=dict)
    steady_takeoff: dict = field(default_factory=dict)  # location -> sigma_1 at held take-off [Pa]
    peak_time: dict = field(default_factory=dict)
    T_at_peak: np.ndarray = None  # temperature field at the time of the overall peak
    thermal_histories: dict = field(default_factory=dict)  # location -> thermal-only sigma_1 [Pa]
    steady_thermal: dict = field(default_factory=dict)     # location -> thermal-only sigma_1 at steady take-off
    steady_spread: float = 0.0                             # metal temperature spread at steady take-off [K]
    T_at_max_spread: np.ndarray = None                     # temperature field at the largest spread
    t_max_spread: float = 0.0
    mesh: Mesh = None


def mission_times(t_end: float, dt: float) -> np.ndarray:
    """Output times 0, dt, 2 dt, ... ending exactly at t_end: when dt does not divide the mission
    the last step is shorter (it used to stop up to dt short of the end, e.g. 8996 s for dt = 13).
    For dt dividing t_end this is identical to the previous np.arange(0, t_end + dt/2, dt)."""
    if not (np.isfinite(dt) and dt > 0):
        raise ValueError(f"time step dt must be a positive finite number of seconds (got {dt})")
    if not (np.isfinite(t_end) and t_end > 0):
        raise ValueError(f"mission duration must be positive (got {t_end})")
    if dt > t_end:
        raise ValueError(f"time step dt = {dt} s is longer than the mission ({t_end} s)")
    n = int(np.floor(t_end / dt + 1e-9))
    times = np.arange(n + 1) * float(dt)
    if times[-1] > t_end:                      # within the 1e-9 tolerance: land on the end exactly
        times[-1] = t_end
    elif t_end - times[-1] > 1e-9 * t_end:
        times = np.append(times, float(t_end))
    return times


def run_mission(geom: DiscGeometry = DiscGeometry(), op: OperatingPoint = OperatingPoint(),
                mat: Material = TI64, mission: Mission = Mission(), dt: float = 5.0,
                h_coarse=0.003, h_fine=0.0004, nz=8, z_bias=1.6) -> MissionResult:
    op.validate()
    mesh = build_mesh(geom, h_coarse, h_fine, nz, z_bias)
    nodes = mesh.nodes
    ths = thermal_system(mesh, mat, mission, geom.a, geom.b)
    te = ThermoElastic(mesh, mat, op.T_ref)
    mech = solve_structural(mesh, mat, StructuralLoads(omega=op.omega, p_rim=op.p_rim), fix_z=mesh.sym_nodes)
    S_mech = mech.stress

    # location node sets
    top = mesh.top_nodes
    regions = {"bore": mesh.bore_nodes}
    for name, (lo, hi) in geom.fillet_ranges().items():
        pad = 0.25 * (hi - lo)
        regions[name] = top[(nodes[top, 0] >= lo - pad) & (nodes[top, 0] <= hi + pad)]
    r_cols = np.unique(nodes[:, 0])
    r_col = r_cols[np.argmin(np.abs(r_cols - op.r_hole))]
    hole_nodes = np.where(np.isclose(nodes[:, 0], r_col))[0]

    times = mission_times(mission.t[-1], dt)
    nt = len(times)
    # backward Euler (C/h + K + H) T_i = C T_{i-1} / h + f(t_i); one factorisation per distinct step h
    # (the regular dt and, when dt does not divide the mission, the shorter final step)
    _lu = {}

    def lu_for(h):
        key = round(h, 12)
        if key not in _lu:
            _lu[key] = spla.splu((ths.C / h + ths.K + ths.H).tocsc())
        return _lu[key]
    T = np.full(len(nodes), mission.T_bore_air[0], dtype=float)

    region_s1 = {k: np.zeros((nt, len(v))) for k, v in regions.items()}
    region_th = {k: np.zeros((nt, len(v))) for k, v in regions.items()}
    hole_th = np.zeros(nt)
    hole_hist = np.zeros(nt)
    max_s1 = np.full(len(nodes), -np.inf)
    max_vm = np.zeros(len(nodes))
    spread = np.zeros(nt)
    sp_, tr_, tb_ = mission.at(times)
    T_store = np.zeros((nt, len(nodes)))
    for i, t in enumerate(times):
        if i > 0:
            h = times[i] - times[i - 1]
            T = lu_for(h).solve(ths.C @ T / h + ths.load(tr_[i], tb_[i]))
        S_th, _ = te.thermal_stress(T)
        S = sp_[i] ** 2 * S_mech + S_th
        s1 = _principal_max(S)
        max_s1 = np.maximum(max_s1, s1)
        max_vm = np.maximum(max_vm, _von_mises(S))
        s1_th = _principal_max(S_th)
        for k, idx in regions.items():
            region_s1[k][i] = s1[idx]
            region_th[k][i] = s1_th[idx]
        hole_hist[i] = kirsch_hole_peak(S[hole_nodes, 2].mean(), S[hole_nodes, 0].mean())
        hole_th[i] = kirsch_hole_peak(S_th[hole_nodes, 2].mean(), S_th[hole_nodes, 0].mean())
        spread[i] = T.max() - T.min()
        T_store[i] = T

    res = MissionResult(times, sp_, tr_, tb_, {}, spread, {}, {}, max_s1, max_vm, mesh=mesh)
    for k, idx in regions.items():
        j = int(np.argmax(region_s1[k].max(axis=0)))
        res.histories[k] = region_s1[k][:, j]
        res.location_nodes[k] = int(idx[j])
        res.T_nodes[k] = T_store[:, idx[j]]
        res.thermal_histories[k] = region_th[k][:, j]
    res.histories["web hole"] = hole_hist
    res.thermal_histories["web hole"] = hole_th
    res.location_nodes["web hole"] = int(hole_nodes[0])
    res.T_nodes["web hole"] = T_store[:, hole_nodes].mean(axis=1)

    # reference: take-off conditions held until thermal steady state
    T_ss = ths.steady(mission.T_rim_gas[3], mission.T_bore_air[4])
    S_ss_th = te.thermal_stress(T_ss)[0]
    S_ss = S_ss_th + S_mech
    s1_ss = _principal_max(S_ss)
    s1_ss_th = _principal_max(S_ss_th)
    for k in regions:
        res.steady_takeoff[k] = float(s1_ss[res.location_nodes[k]])
        res.steady_thermal[k] = float(s1_ss_th[res.location_nodes[k]])
    res.steady_thermal["web hole"] = float(kirsch_hole_peak(S_ss_th[hole_nodes, 2].mean(), S_ss_th[hole_nodes, 0].mean()))
    res.steady_spread = float(T_ss.max() - T_ss.min())
    res.steady_takeoff["web hole"] = float(kirsch_hole_peak(S_ss[hole_nodes, 2].mean(), S_ss[hole_nodes, 0].mean()))

    for k, h in res.histories.items():
        res.peak_time[k] = float(times[int(np.argmax(h))])
        if mat.strain_life is not None:
            res.damage[k] = mission_damage(h, mat)
    k_sp = int(np.argmax(spread))
    res.T_at_max_spread, res.t_max_spread = T_store[k_sp], float(times[k_sp])
    crit = max(res.histories, key=lambda k: res.histories[k].max())
    res.T_at_peak = T_store[int(np.argmax(res.histories[crit]))]
    return res
