"""Axisymmetric finite element solver with 8-node serendipity quadrilaterals (Q8).

Steady heat conduction:   div(k grad T) = 0
Linear thermo-elasticity: div(sigma) + rho*omega^2*r e_r = 0,
                          sigma = D (eps - alpha (T - T_ref) [1 1 1 0])

Strain vector  eps = [eps_r, eps_z, eps_theta, gamma_rz]
               eps_r = du/dr, eps_z = dw/dz, eps_theta = u/r, gamma_rz = du/dz + dw/dr
All integrals carry the axisymmetric volume element 2*pi*r dr dz.
Stiffness and loads use 3x3 Gauss integration; edge loads 3-point Gauss.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from .geometry import Mesh
from .materials import Material

TWO_PI = 2.0 * np.pi

# ----- Q8 shape functions -------------------------------------------------------------
_XI = np.array([-1, 1, 1, -1, 0, 1, 0, -1], dtype=float)
_ETA = np.array([-1, -1, 1, 1, -1, 0, 1, 0], dtype=float)


def shape(xi: float, eta: float):
    """Return N (8,) and dN/d(xi, eta) (2, 8)."""
    N = np.empty(8)
    dN = np.empty((2, 8))
    for k in range(4):
        a, b = _XI[k], _ETA[k]
        N[k] = 0.25 * (1 + a * xi) * (1 + b * eta) * (a * xi + b * eta - 1)
        dN[0, k] = 0.25 * a * (1 + b * eta) * (2 * a * xi + b * eta)
        dN[1, k] = 0.25 * b * (1 + a * xi) * (a * xi + 2 * b * eta)
    for k in (4, 6):  # eta = -1 / +1 edges, xi = 0
        b = _ETA[k]
        N[k] = 0.5 * (1 - xi**2) * (1 + b * eta)
        dN[0, k] = -xi * (1 + b * eta)
        dN[1, k] = 0.5 * b * (1 - xi**2)
    for k in (5, 7):  # xi = +1 / -1 edges, eta = 0
        a = _XI[k]
        N[k] = 0.5 * (1 + a * xi) * (1 - eta**2)
        dN[0, k] = 0.5 * a * (1 - eta**2)
        dN[1, k] = -(1 + a * xi) * eta
    return N, dN


_g3 = np.sqrt(0.6)
GAUSS3 = [(-_g3, 5 / 9), (0.0, 8 / 9), (_g3, 5 / 9)]
GAUSS2D = [((x, y), wx * wy) for x, wx in GAUSS3 for y, wy in GAUSS3]
_SHAPES = [(shape(x, y), w) for (x, y), w in GAUSS2D]
_NODE_SHAPES = [shape(_XI[k], _ETA[k]) for k in range(8)]


def elasticity_matrix(E: float, nu: float) -> np.ndarray:
    c = E / ((1 + nu) * (1 - 2 * nu))
    return c * np.array([
        [1 - nu, nu, nu, 0],
        [nu, 1 - nu, nu, 0],
        [nu, nu, 1 - nu, 0],
        [0, 0, 0, (1 - 2 * nu) / 2],
    ])


def _geom(xy: np.ndarray, N: np.ndarray, dN: np.ndarray):
    J = dN @ xy                      # 2x2
    detJ = np.linalg.det(J)
    if detJ <= 0:
        raise ValueError("non-positive Jacobian: distorted or inverted element")
    dNx = np.linalg.solve(J, dN)     # d/dr, d/dz
    r = N @ xy[:, 0]
    return r, detJ, dNx


def _B(N, dNx, r):
    B = np.zeros((4, 16))
    B[0, 0::2] = dNx[0]
    B[1, 1::2] = dNx[1]
    B[2, 0::2] = N / r
    B[3, 0::2] = dNx[1]
    B[3, 1::2] = dNx[0]
    return B


# ----- thermal ----------------------------------------------------------------------------
def solve_thermal(mesh: Mesh, k: float, fixed: dict) -> np.ndarray:
    """Steady conduction with prescribed nodal temperatures {node: T}; other faces adiabatic."""
    n = len(mesh.nodes)
    rows, cols, vals = [], [], []
    for conn in mesh.elems:
        xy = mesh.nodes[conn]
        Ke = np.zeros((8, 8))
        for (N, dN), w in _SHAPES:
            r, detJ, dNx = _geom(xy, N, dN)
            Ke += k * (dNx.T @ dNx) * TWO_PI * r * detJ * w
        rows.append(np.repeat(conn, 8)); cols.append(np.tile(conn, 8)); vals.append(Ke.ravel())
    K = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n))
    T = np.zeros(n)
    fix = np.array(sorted(fixed))
    T[fix] = [fixed[i] for i in fix]
    free = np.setdiff1d(np.arange(n), fix)
    rhs = -K[free][:, fix] @ T[fix]
    T[free] = spla.spsolve(K[free][:, free].tocsc(), rhs)
    return T


# ----- structural -------------------------------------------------------------------------
@dataclass
class StructuralLoads:
    omega: float = 0.0                      # rotational speed [rad/s]
    T: Optional[np.ndarray] = None          # nodal temperatures [degC]
    T_ref: float = 20.0                     # stress-free temperature [degC]
    p_rim: float = 0.0                      # radial traction on r = b, + = outward pull [Pa]
    p_bore: float = 0.0                     # internal pressure on r = a [Pa]


@dataclass
class StructuralResult:
    u: np.ndarray            # (n, 2) displacements u_r, u_z [m]
    stress: np.ndarray       # (n, 4) nodal-averaged sigma_r, sigma_z, sigma_theta, tau_rz [Pa]
    reaction_z: float        # total axial reaction on the constrained nodes [N]

    @property
    def von_mises(self):
        s = self.stress
        return np.sqrt(0.5 * ((s[:, 0] - s[:, 1]) ** 2 + (s[:, 1] - s[:, 2]) ** 2 +
                              (s[:, 2] - s[:, 0]) ** 2) + 3 * s[:, 3] ** 2)

    @property
    def max_principal(self):
        s = self.stress
        c = 0.5 * (s[:, 0] + s[:, 1])
        rad = np.sqrt((0.5 * (s[:, 0] - s[:, 1])) ** 2 + s[:, 3] ** 2)
        return np.maximum(c + rad, s[:, 2])


def _edge_load(mesh_nodes, edges, traction_r: float, F: np.ndarray):
    """Consistent nodal forces for a uniform radial traction on quadratic edges."""
    for tri in edges:
        xy = mesh_nodes[tri]
        for s, w in GAUSS3:
            N = np.array([0.5 * s * (s - 1), 1 - s**2, 0.5 * s * (s + 1)])
            dN = np.array([s - 0.5, -2 * s, s + 0.5])
            r = N @ xy[:, 0]
            ds = np.hypot(dN @ xy[:, 0], dN @ xy[:, 1])
            F[2 * tri] += N * traction_r * TWO_PI * r * ds * w


def solve_structural(mesh: Mesh, mat: Material, loads: StructuralLoads,
                     fix_z: Sequence[int], fix_r: Sequence[int] = ()) -> StructuralResult:
    n = len(mesh.nodes)
    D = elasticity_matrix(mat.E, mat.nu)
    m0 = np.array([1.0, 1.0, 1.0, 0.0])
    F = np.zeros(2 * n)
    rows, cols, vals = [], [], []
    for conn in mesh.elems:
        xy = mesh.nodes[conn]
        dofs = np.empty(16, dtype=int)
        dofs[0::2], dofs[1::2] = 2 * conn, 2 * conn + 1
        Ke = np.zeros((16, 16))
        Fe = np.zeros(16)
        Te = loads.T[conn] if loads.T is not None else None
        for (N, dN), w in _SHAPES:
            r, detJ, dNx = _geom(xy, N, dN)
            B = _B(N, dNx, r)
            dV = TWO_PI * r * detJ * w
            Ke += B.T @ D @ B * dV
            if loads.omega:
                Fe[0::2] += N * mat.rho * loads.omega**2 * r * dV
            if Te is not None:
                eps0 = mat.alpha * (N @ Te - loads.T_ref) * m0
                Fe += B.T @ (D @ eps0) * dV
        rows.append(np.repeat(dofs, 16)); cols.append(np.tile(dofs, 16)); vals.append(Ke.ravel())
        F[dofs] += Fe
    K = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                      shape=(2 * n, 2 * n))
    if loads.p_rim:
        _edge_load(mesh.nodes, mesh.rim_edges, loads.p_rim, F)
    if loads.p_bore:
        _edge_load(mesh.nodes, mesh.bore_edges, loads.p_bore, F)

    fixed = np.unique(np.concatenate([2 * np.asarray(fix_z, dtype=int) + 1,
                                      2 * np.asarray(fix_r, dtype=int)]))
    free = np.setdiff1d(np.arange(2 * n), fixed)
    U = np.zeros(2 * n)
    U[free] = spla.spsolve(K[free][:, free].tocsc(), F[free])
    reaction = K @ U - F
    reaction_z = reaction[2 * np.asarray(fix_z, dtype=int) + 1].sum()

    # nodal stresses: evaluate at each element's nodes, average over elements
    acc = np.zeros((n, 4))
    cnt = np.zeros(n)
    for conn in mesh.elems:
        xy = mesh.nodes[conn]
        ue = np.empty(16)
        ue[0::2], ue[1::2] = U[2 * conn], U[2 * conn + 1]
        sg = np.empty((4, 4))
        for g, (N, dN) in enumerate(_GAUSS2_SHAPES):
            r, _, dNx = _geom(xy, N, dN)
            eps = _B(N, dNx, r) @ ue
            if loads.T is not None:
                eps = eps - mat.alpha * (N @ loads.T[conn] - loads.T_ref) * m0
            sg[g] = D @ eps
        se = _EXTRAP @ sg  # (8, 4) nodal values for this element
        acc[conn] += se
        cnt[conn] += 1
    return StructuralResult(U.reshape(n, 2), acc / cnt[:, None], reaction_z)


# Stress recovery: evaluate at the 2x2 Gauss points (the superconvergent points of Q8),
# extrapolate bilinearly to the corners, take mid-side nodes as the mean of their corners.
_g2 = 1.0 / np.sqrt(3.0)
_G2PTS = [(-_g2, -_g2), (_g2, -_g2), (_g2, _g2), (-_g2, _g2)]
_GAUSS2_SHAPES = [shape(x, y) for x, y in _G2PTS]


def _extrapolation_matrix():
    s = np.sqrt(3.0)
    E = np.zeros((8, 4))
    for k in range(4):  # corner k at (s*xi_k, s*eta_k) in Gauss-point coordinates
        x, y = s * _XI[k], s * _ETA[k]
        for g, (gx, gy) in enumerate(_G2PTS):
            E[k, g] = 0.25 * (1 + x * gx * s) * (1 + y * gy * s)
    for m, (c1, c2) in zip(range(4, 8), [(0, 1), (1, 2), (2, 3), (3, 0)]):
        E[m] = 0.5 * (E[c1] + E[c2])
    return E


_EXTRAP = _extrapolation_matrix()
