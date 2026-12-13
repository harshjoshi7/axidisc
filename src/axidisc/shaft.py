"""Hollow stepped shaft with a shoulder fillet: axisymmetric FE for axial load, rotation and
torque, stress concentration factors, and fatigue checks.

Geometry (illustrative): bore radius ri, small outer radius r1, large outer radius r2, a 45 deg
conical shoulder joined to the small section by a circular fillet of radius rho.
Axis along z; the meridional section is meshed with Q8 elements (x = r, y = z).

Loads and solution:
  - axial force F and rotation (centrifugal) with the axisymmetric solver of fem.py;
  - torque T with a separate axisymmetric torsion solve for the circumferential displacement
    u_theta(r, z) (torsion decouples from the r-z problem for an isotropic body of revolution):
    gamma_r_theta = du/dr - u/r, gamma_theta_z = du/dz, tau = G gamma.
  Boundary conditions: end z = 0 fixed axially and in rotation; loads on the end z = L as
  tractions (axial: F/A, torsion: T r / J). The shoulder is far enough from both ends for
  Saint-Venant's principle to hold.
  - Bending is not axisymmetric and is not solved by FE. Its stress concentration is taken
    equal to the axial (tension) value, which is conservative for shoulder fillets (Peterson's
    charts give lower Kt in bending than in tension).

Fatigue (Ti-6Al-4V, Uniform Material Law constants as in materials.py):
  - high-cycle fatigue of the rotating shaft: bending is fully reversed once per revolution;
    axial load and torque are steady. Goodman criterion with von Mises combination of the
    notch stresses (Kf = Kt, i.e. full notch sensitivity, conservative):
        sigma_a = Kt_b sigma_b,   sigma_m = sqrt((Kt_a sigma_ax)^2 + 3 (Kt_s tau)^2),
        n = 1 / (sigma_a / S_e + sigma_m / S_u),  S_e = sigma_f' (2e7)^b (smooth, 1e7 cycles);
  - low-cycle fatigue of the flight cycle (0 -> F, T -> 0) with the peak max principal stress
    at the fillet, Neuber + SWT as for the disc.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from .fem import GAUSS3, TWO_PI, _EXTRAP, _GAUSS2_SHAPES, _SHAPES, _geom, elasticity_matrix
from .geometry import Mesh, require, require_finite
from .lifing import lcf_life
from .materials import TI64, Material


@dataclass(frozen=True)
class ShaftGeometry:
    ri: float = 0.030      # bore radius [m]
    r1: float = 0.045      # small section outer radius [m]
    r2: float = 0.060      # large section outer radius [m]
    rho: float = 0.004     # shoulder fillet radius [m]
    L1: float = 0.150      # length of the small section up to the shoulder corner [m]
    L2: float = 0.120      # length of the large section [m]
    shoulder_deg: float = 45.0  # shoulder cone angle from the axis [deg]

    def with_(self, **kw):
        return replace(self, **kw)

    def _fillet(self):
        phi = np.radians(self.shoulder_deg)
        t = self.rho * np.tan(phi / 2)          # tangent length from the corner (r1, L1)
        z0 = self.L1 - t                         # tangent point on the small cylinder
        z1 = self.L1 + t * np.cos(phi)           # tangent point on the cone
        return z0, z1, z0, self.r1 + self.rho    # z-range, centre (z, r)

    @property
    def z_cone_end(self):
        return self.L1 + (self.r2 - self.r1) / np.tan(np.radians(self.shoulder_deg))

    @property
    def L(self):
        return self.z_cone_end + self.L2

    def validate(self):
        require_finite(self)
        require(0 < self.ri < self.r1 < self.r2 and self.rho > 0, "shaft needs 0 < ri < r1 < r2 and fillet radius rho > 0")
        require(self.L1 > 0 and self.L2 > 0, "shaft section lengths L1, L2 must be > 0")
        require(0 < self.shoulder_deg < 90, "shoulder cone angle must be between 0 and 90 deg")
        z0, z1, *_ = self._fillet()
        require(z0 > 0.3 * self.L1 and z1 < self.z_cone_end, "fillet too large")

    def R(self, z):
        z = np.asarray(z, float)
        z0, z1, zc, rc = self._fillet()
        out = np.empty_like(z)
        slope = np.tan(np.radians(self.shoulder_deg))
        for i, x in np.ndenumerate(z):
            if x <= z0:
                v = self.r1
            elif x <= z1:
                v = rc - np.sqrt(max(self.rho**2 - (x - zc) ** 2, 0.0))
            elif x < self.z_cone_end:
                v = self.r1 + (x - self.L1) * slope
            else:
                v = self.r2
            out[i] = v
        return out

    def breakpoints(self):
        z0, z1, *_ = self._fillet()
        return sorted({0.0, z0, z1, self.z_cone_end, self.L})

    def fine_zone(self):
        z0, z1, *_ = self._fillet()
        return z0, z1


def build_shaft_mesh(g: ShaftGeometry, h_coarse=0.004, h_fine=0.0004, nr=8, r_bias=1.6):
    """Structured Q8 mesh: stations along z, element rows across the wall from ri to R(z).
    r_bias > 1 concentrates elements toward the outer surface."""
    g.validate()
    lo, hi = g.fine_zone()
    bps = g.breakpoints()

    def size(z):
        d = 0.0 if lo <= z <= hi else min(abs(z - lo), abs(z - hi))
        return min(h_coarse, h_fine + 0.25 * d)

    zs = [bps[0]]
    for a, b in zip(bps[:-1], bps[1:]):
        pts, x = [a], a
        while True:
            x += size(x)
            if x >= b - 1e-12:
                break
            pts.append(x)
        n = len(pts)
        s = np.interp(np.linspace(0, n, n + 1), np.arange(n + 1), np.array(pts + [b]))
        zs.extend(s[1:].tolist())
    zc = np.array(zs)
    nzs = len(zc) - 1
    zg = np.empty(2 * nzs + 1)
    zg[0::2], zg[1::2] = zc, 0.5 * (zc[:-1] + zc[1:])
    Rg = g.R(zg)
    t = 1.0 - (1.0 - np.linspace(0, 1, nr + 1)) ** r_bias
    tg = np.empty(2 * nr + 1)
    tg[0::2], tg[1::2] = t, 0.5 * (t[:-1] + t[1:])

    ni, nj = 2 * nr + 1, 2 * nzs + 1      # i across the wall (r), j along z
    gid = -np.ones((ni, nj), dtype=int)
    coords = []
    for i in range(ni):
        for j in range(nj):
            if i % 2 == 1 and j % 2 == 1:
                continue
            gid[i, j] = len(coords)
            coords.append((g.ri + (Rg[j] - g.ri) * tg[i], zg[j]))
    nodes = np.array(coords)
    elems = []
    for er in range(nr):
        for ez in range(nzs):
            i, j = 2 * er, 2 * ez  # corners (r_i, z_j) (r_i+1, z_j) (r_i+1, z_j+1) (r_i, z_j+1): CCW
            elems.append([gid[i, j], gid[i + 2, j], gid[i + 2, j + 2], gid[i, j + 2],
                          gid[i + 1, j], gid[i + 2, j + 1], gid[i + 1, j + 2], gid[i, j + 1]])
    elems = np.array(elems)
    end0 = gid[:, 0][gid[:, 0] >= 0]
    endL = gid[:, -1][gid[:, -1] >= 0]
    outer = gid[-1, :]
    endL_edges = np.array([[gid[2 * k, -1], gid[2 * k + 1, -1], gid[2 * k + 2, -1]] for k in range(nr)])
    m = Mesh(nodes, elems, gid[0, :], outer, end0, outer, endL_edges, endL_edges, top_order=outer)
    m.endL = endL
    return m


def _edge_integral(nodes, edges, func):
    """Consistent nodal loads for a traction f(r) on edges: int N f(r) 2 pi r ds."""
    F = np.zeros(len(nodes))
    for tri in edges:
        xy = nodes[tri]
        for s, w in GAUSS3:
            N = np.array([0.5 * s * (s - 1), 1 - s**2, 0.5 * s * (s + 1)])
            dN = np.array([s - 0.5, -2 * s, s + 0.5])
            r = N @ xy[:, 0]
            ds = np.hypot(dN @ xy[:, 0], dN @ xy[:, 1])
            F[tri] += N * func(r) * TWO_PI * r * ds * w
    return F


def _recover(mesh, elem_values):
    """Average element nodal values (ne, 8, k) to nodes."""
    n = len(mesh.nodes)
    acc = np.zeros((n, elem_values.shape[2]))
    np.add.at(acc, mesh.elems.ravel(), elem_values.reshape(-1, elem_values.shape[2]))
    cnt = np.bincount(mesh.elems.ravel(), minlength=n)
    return acc / cnt[:, None]


def solve_axial(mesh, mat: Material, F: float, omega: float = 0.0, A: float = None):
    """Axial traction F/A on the end z = L, end z = 0 fixed axially. Returns nodal
    (sigma_r, sigma_z, sigma_theta, tau_rz)."""
    from .fem import _B
    n = len(mesh.nodes)
    D = elasticity_matrix(mat.E, mat.nu)
    rows, cols, vals = [], [], []
    Fv = np.zeros(2 * n)
    for conn in mesh.elems:
        xy = mesh.nodes[conn]
        dofs = np.empty(16, dtype=int)
        dofs[0::2], dofs[1::2] = 2 * conn, 2 * conn + 1
        Ke = np.zeros((16, 16))
        for (N, dN), w in _SHAPES:
            r, detJ, dNx = _geom(xy, N, dN)
            B = _B(N, dNx, r)
            dV = TWO_PI * r * detJ * w
            Ke += B.T @ D @ B * dV
            if omega:
                Fv[dofs[0::2]] += N * mat.rho * omega**2 * r * dV
        rows.append(np.repeat(dofs, 16)); cols.append(np.tile(dofs, 16)); vals.append(Ke.ravel())
    K = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(2 * n, 2 * n))
    if F:
        Fv[1::2] += _edge_integral(mesh.nodes, mesh.rim_edges, lambda r: F / A)
    fixed = 2 * mesh.sym_nodes + 1
    free = np.setdiff1d(np.arange(2 * n), fixed)
    U = np.zeros(2 * n)
    U[free] = spla.spsolve(K[free][:, free].tocsc(), Fv[free])
    se = np.zeros((len(mesh.elems), 8, 4))
    for e, conn in enumerate(mesh.elems):
        xy = mesh.nodes[conn]
        ue = np.empty(16)
        ue[0::2], ue[1::2] = U[2 * conn], U[2 * conn + 1]
        sg = np.array([D @ _B(N, _geom(xy, N, dN)[2], _geom(xy, N, dN)[0]) @ ue for N, dN in _GAUSS2_SHAPES])
        se[e] = _EXTRAP @ sg
    return _recover(mesh, se), U.reshape(n, 2)


def solve_torsion(mesh, mat: Material, T: float, J: float):
    """Axisymmetric torsion: unknown u_theta per node. End z = 0 held (u_theta = 0); shear
    traction tau = T r / J on the end z = L. Returns nodal (tau_r_theta, tau_theta_z)."""
    n = len(mesh.nodes)
    G = mat.E / (2 * (1 + mat.nu))
    rows, cols, vals = [], [], []

    def bmat(N, dNx, r):
        return np.vstack([dNx[0] - N / r, dNx[1]])  # gamma_r_theta, gamma_theta_z

    for conn in mesh.elems:
        xy = mesh.nodes[conn]
        Ke = np.zeros((8, 8))
        for (N, dN), w in _SHAPES:
            r, detJ, dNx = _geom(xy, N, dN)
            b = bmat(N, dNx, r)
            Ke += G * (b.T @ b) * TWO_PI * r * detJ * w
        rows.append(np.repeat(conn, 8)); cols.append(np.tile(conn, 8)); vals.append(Ke.ravel())
    K = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n))
    # virtual work of the shear traction tau(r) = T r / J on the end face: F_i = int N_i tau dA
    # (its moment int tau r dA equals T)
    Fv = _edge_integral(mesh.nodes, mesh.rim_edges, lambda r: T * r / J)
    fixed = mesh.sym_nodes
    free = np.setdiff1d(np.arange(n), fixed)
    u = np.zeros(n)
    u[free] = spla.spsolve(K[free][:, free].tocsc(), Fv[free])
    se = np.zeros((len(mesh.elems), 8, 2))
    for e, conn in enumerate(mesh.elems):
        xy = mesh.nodes[conn]
        sg = np.array([G * bmat(N, _geom(xy, N, dN)[2], _geom(xy, N, dN)[0]) @ u[conn] for N, dN in _GAUSS2_SHAPES])
        se[e] = _EXTRAP @ sg
    return _recover(mesh, se), u


def full_stress(s4, t2):
    """3x3 stress tensors from (sigma_r, sigma_z, sigma_theta, tau_rz) and (tau_rt, tau_tz)."""
    n = len(s4)
    S = np.zeros((n, 3, 3))
    S[:, 0, 0], S[:, 1, 1], S[:, 2, 2] = s4[:, 0], s4[:, 2], s4[:, 1]  # r, theta, z
    S[:, 0, 2] = S[:, 2, 0] = s4[:, 3]
    S[:, 0, 1] = S[:, 1, 0] = t2[:, 0]
    S[:, 1, 2] = S[:, 2, 1] = t2[:, 1]
    return S


def principal_max(S):
    return np.linalg.eigvalsh(S)[:, -1]


def von_mises3(S):
    s = S
    return np.sqrt(0.5 * ((s[:, 0, 0] - s[:, 1, 1]) ** 2 + (s[:, 1, 1] - s[:, 2, 2]) ** 2 +
                          (s[:, 2, 2] - s[:, 0, 0]) ** 2) + 3 * (s[:, 0, 1] ** 2 + s[:, 1, 2] ** 2 + s[:, 0, 2] ** 2))


@dataclass(frozen=True)
class ShaftLoads:
    F: float = 50e3        # axial force (thrust) [N]
    T: float = 15e3        # torque [N m]
    M: float = 2e3         # bending moment [N m] (rotating: fully reversed per revolution)
    rpm: float = 8000.0


# Reference loads for the stress concentration solves. Kt is a property of the geometry: it is
# found from these nonzero unit cases and the actual stresses are the reference fields scaled by
# the actual loads (the solves are linear), so zero thrust or zero torque never gives 0/0.
REF_F = 50e3     # N
REF_T = 15e3     # N m

# hcf_state values
HCF_ASSESSED = "assessed"
HCF_NO_DEMAND = "no fatigue demand"   # bending, thrust and torque all zero: Goodman n is infinite


@dataclass
class ShaftResult:
    mesh: Mesh
    s_axial: np.ndarray       # nodal stresses from F (+ rotation)
    t_torsion: np.ndarray     # nodal shear stresses from T
    Kt_axial: float
    Kt_torsion: float
    nominal: dict
    fillet_node: int
    hcf_safety: float         # math.inf when hcf_state == HCF_NO_DEMAND
    Se: float
    lcf: object
    peak_s1: float
    peak_vm: float
    hcf_state: str = HCF_ASSESSED

    def hcf_text(self, fmt="{:.2f}"):
        """Safety factor for display and export: a number, or the explicit no-demand state."""
        return HCF_NO_DEMAND if self.hcf_state == HCF_NO_DEMAND else fmt.format(self.hcf_safety)


def section_props(g: ShaftGeometry, ro: float = None):
    """Area, polar and bending second moments of the tube ri..ro (default: small section r1)."""
    ro = g.r1 if ro is None else ro
    A = np.pi * (ro**2 - g.ri**2)
    J = np.pi / 2 * (ro**4 - g.ri**4)
    return A, J, J / 2


def analyse_shaft(g: ShaftGeometry = ShaftGeometry(), loads: ShaftLoads = ShaftLoads(),
                  mat: Material = TI64, h_fine=0.0002, nr=12) -> ShaftResult:
    for name in ("F", "T", "M", "rpm"):
        v = getattr(loads, name)
        if not np.isfinite(v):
            raise ValueError(f"shaft load {name} must be finite (got {v})")
    if loads.rpm < 0:
        raise ValueError(f"shaft speed must be >= 0 rpm (got {loads.rpm})")
    m = build_shaft_mesh(g, h_fine=h_fine, nr=nr)
    A, J, I = section_props(g)
    A_end, J_end, _ = section_props(g, g.r2)  # loads act on the end face of the large section
    # unit (reference) solves: Kt from these, actual fields by linear scaling
    s_ax_ref, _ = solve_axial(m, mat, REF_F, 0.0, A_end)
    t_to_ref, _ = solve_torsion(m, mat, REF_T, J_end)
    lo, hi = g.fine_zone()
    out = m.top_order
    zone = out[(m.nodes[out, 1] >= lo - 0.5 * (hi - lo)) & (m.nodes[out, 1] <= hi + 0.5 * (hi - lo))]
    j_ax = zone[np.argmax(s_ax_ref[zone, 1])]
    Kt_a = float(s_ax_ref[j_ax, 1] / (REF_F / A))
    tz = np.abs(t_to_ref[:, 1])
    j_t = zone[np.argmax(tz[zone])]
    Kt_s = float(np.hypot(t_to_ref[j_t, 0], t_to_ref[j_t, 1]) / (REF_T * g.r1 / J))
    s_ax = s_ax_ref * (loads.F / REF_F)
    t_to = t_to_ref * (loads.T / REF_T)
    sig_ax_nom = loads.F / A
    tau_nom = loads.T * g.r1 / J
    sig_b_nom = loads.M * g.r1 / I
    # flight-cycle peak (axial + torque + rotation), combined stress state
    if loads.rpm:
        s_rot, _ = solve_axial(m, mat, 0.0, loads.rpm * np.pi / 30, A_end)
        s_tot = s_ax + s_rot
    else:
        s_tot = s_ax
    S = full_stress(s_tot, t_to)
    s1 = principal_max(S)
    vm = von_mises3(S)
    j = zone[np.argmax(s1[zone])]
    sl = mat.strain_life
    Se = sl.sigma_f * (2e7) ** sl.b
    sa = abs(Kt_a * sig_b_nom)         # bending Kt taken equal to axial Kt (conservative); amplitude >= 0
    sm = np.sqrt((Kt_a * sig_ax_nom) ** 2 + 3 * (Kt_s * tau_nom) ** 2)
    demand = sa / Se + sm / mat.Su
    if demand > 0:
        n_hcf, state = 1.0 / demand, HCF_ASSESSED
    else:                              # no bending, thrust or torque: nothing to assess in HCF
        n_hcf, state = float("inf"), HCF_NO_DEMAND
    lcf = lcf_life(float(s1[j]), mat)
    return ShaftResult(m, s_tot, t_to, Kt_a, Kt_s,
                       {"axial_MPa": sig_ax_nom / 1e6, "torsion_MPa": tau_nom / 1e6, "bending_MPa": sig_b_nom / 1e6},
                       int(j), float(n_hcf), float(Se), lcf, float(s1[j]), float(vm[zone].max()), state)
