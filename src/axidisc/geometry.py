"""Disc geometry and structured 8-node quadrilateral mesh of the half meridional section.

Coordinates: r = radius, z = axial. The disc is symmetric about the mid-plane z = 0,
so only z >= 0 is modelled (symmetry condition u_z = 0 on z = 0).

The upper surface is a single-valued function z = h(r):

    hub flat   [a, r1]            h = w_hub
    hub taper  [r1, r1 + L1]      linear w_hub -> w_web, concave fillet at the web end
    web        [r1 + L1, r2 - L2] h = w_web
    rim taper  [r2 - L2, r2]      linear w_web -> w_rim, concave fillet at the web end
    rim flat   [r2, b]            h = w_rim

The mesh uses vertical columns of elements, one column per radial station, with the
element height following h(r). Mid-side nodes sit on the true surface, so the curved
fillets are represented to second order.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Callable, List, Tuple

import numpy as np


def require(cond, msg: str):
    """Input check that stays active with python -O (unlike assert)."""
    if not cond:
        raise ValueError(msg)


def require_finite(obj):
    """Every numeric dataclass field of obj must be a finite number."""
    from dataclasses import fields
    for f in fields(obj):
        v = getattr(obj, f.name)
        if isinstance(v, (int, float, np.floating, np.integer)) and not isinstance(v, bool) and not np.isfinite(v):
            raise ValueError(f"{type(obj).__name__}.{f.name} must be a finite number (got {v})")

@dataclass(frozen=True)
class DiscGeometry:
    a: float = 0.050        # bore radius [m]
    r1: float = 0.085       # end of hub flat [m]
    L1: float = 0.020       # radial length of hub taper [m]
    r2: float = 0.190       # start of rim flat [m]
    L2: float = 0.015       # radial length of rim taper [m]
    b: float = 0.215        # outer (rim) radius [m]
    w_hub: float = 0.030    # hub half-width [m]
    w_web: float = 0.008    # web half-width [m]
    w_rim: float = 0.020    # rim half-width [m]
    R_fillet: float = 0.006  # web fillet radius [m]

    def with_(self, **kw) -> "DiscGeometry":
        return replace(self, **kw)

    # ----- fillet construction ---------------------------------------------------------
    def _fillet(self, side: str) -> Tuple[float, float, float, float]:
        """Return (r_start, r_end, r_centre, z_centre) of a concave web fillet."""
        if side == "hub":
            rc, dw, L = self.r1 + self.L1, self.w_hub - self.w_web, self.L1
        else:
            rc, dw, L = self.r2 - self.L2, self.w_rim - self.w_web, self.L2
        phi = np.arctan2(dw, L)
        t = self.R_fillet * np.tan(phi / 2.0)  # tangent length from the corner
        if side == "hub":
            return rc - t * np.cos(phi), rc + t, rc + t, self.w_web + self.R_fillet
        return rc - t, rc + t * np.cos(phi), rc - t, self.w_web + self.R_fillet

    def validate(self) -> None:
        """ValueError (not assert, so it also runs with python -O) for an impossible profile."""
        require_finite(self)
        require(0 < self.a < self.r1 < self.r1 + self.L1 < self.r2 - self.L2 < self.r2 < self.b,
                "radii must satisfy 0 < a < r1 < r1 + L1 < r2 - L2 < r2 < b")
        require(self.w_hub > self.w_web > 0 and self.w_rim > self.w_web, "widths must satisfy w_hub > w_web > 0 and w_rim > w_web")
        require(self.R_fillet > 0, "fillet radius must be > 0")
        h0, h1, *_ = self._fillet("hub")
        r0, r1_, *_ = self._fillet("rim")
        require(h0 > self.r1 and r1_ < self.r2, "fillet too large for taper")
        require(self._fillet("hub")[1] < r0, "fillets overlap on the web")

    # ----- profile ---------------------------------------------------------------------
    def h(self, r: np.ndarray) -> np.ndarray:
        r = np.asarray(r, dtype=float)
        out = np.empty_like(r)
        fh = self._fillet("hub")
        fr = self._fillet("rim")
        for i, x in np.ndenumerate(r):
            if x <= self.r1:
                v = self.w_hub
            elif x < fh[0]:
                v = self.w_hub + (self.w_web - self.w_hub) * (x - self.r1) / self.L1
            elif x <= fh[1]:
                v = fh[3] - np.sqrt(max(self.R_fillet**2 - (x - fh[2]) ** 2, 0.0))
            elif x < fr[0]:
                v = self.w_web
            elif x <= fr[1]:
                v = fr[3] - np.sqrt(max(self.R_fillet**2 - (x - fr[2]) ** 2, 0.0))
            elif x < self.r2:
                v = self.w_web + (self.w_rim - self.w_web) * (x - (self.r2 - self.L2)) / self.L2
            else:
                v = self.w_rim
            out[i] = v
        return out

    def breakpoints(self) -> List[float]:
        fh, fr = self._fillet("hub"), self._fillet("rim")
        return sorted({self.a, self.r1, fh[0], fh[1], fr[0], fr[1], self.r2, self.b})

    def fine_zones(self) -> List[Tuple[float, float]]:
        fh, fr = self._fillet("hub"), self._fillet("rim")
        return [(fh[0], fh[1]), (fr[0], fr[1])]

    def fillet_ranges(self) -> dict:
        fh, fr = self._fillet("hub"), self._fillet("rim")
        return {"hub fillet": (fh[0], fh[1]), "rim fillet": (fr[0], fr[1])}


@dataclass(frozen=True)
class UniformDisc:
    """Annular disc or cylinder of constant half-width H (used for verification)."""
    a: float
    b: float
    H: float

    def h(self, r):
        return np.full_like(np.asarray(r, dtype=float), self.H)

    def breakpoints(self):
        return [self.a, self.b]

    def fine_zones(self):
        return []

    def validate(self):
        require_finite(self)
        require(0 < self.a < self.b and self.H > 0, "uniform disc needs 0 < a < b and H > 0")


@dataclass
class Mesh:
    nodes: np.ndarray          # (n, 2) r, z
    elems: np.ndarray          # (ne, 8) Q8 connectivity, counter-clockwise, corners then mids
    bore_nodes: np.ndarray     # nodes on r = a
    rim_nodes: np.ndarray      # nodes on r = b
    sym_nodes: np.ndarray      # nodes on z = 0
    top_nodes: np.ndarray      # nodes on the upper surface z = h(r)
    rim_edges: np.ndarray      # (k, 3) edge node triples on r = b (bottom -> top)
    bore_edges: np.ndarray     # (k, 3) edge node triples on r = a
    top_order: np.ndarray = field(default=None)  # surface nodes ordered by radius
    top_edges: np.ndarray = field(default=None)  # (k, 3) edge node triples on z = h(r)


def radial_stations(geom, h_coarse: float, h_fine: float, growth: float = 0.25) -> np.ndarray:
    """Corner-node radii, graded from h_fine inside fillet zones to h_coarse elsewhere."""
    bps = geom.breakpoints()
    zones = geom.fine_zones()

    def size(r):
        if not zones:
            return h_coarse
        d = min(0.0 if lo <= r <= hi else min(abs(r - lo), abs(r - hi)) for lo, hi in zones)
        return min(h_coarse, h_fine + growth * d)

    stations = [bps[0]]
    for lo, hi in zip(bps[:-1], bps[1:]):
        pts = [lo]
        x = lo
        while True:
            x = x + size(x)
            if x >= hi - 1e-12:
                break
            pts.append(x)
        # redistribute so the last element is not a sliver
        n = max(len(pts), 1)
        s = np.array(pts + [hi])
        s = np.interp(np.linspace(0, n, n + 1), np.arange(len(s)), s)
        stations.extend(s[1:].tolist())
    return np.array(stations)


def build_mesh(geom, h_coarse: float = 0.004, h_fine: float = 0.0008, nz: int = 6,
               z_bias: float = 1.0) -> Mesh:
    """Structured Q8 mesh. z_bias > 1 concentrates elements toward the upper surface."""
    geom.validate()
    rc = radial_stations(geom, h_coarse, h_fine)
    nr = len(rc) - 1
    # full node-grid radii: corners plus mid stations
    rg = np.empty(2 * nr + 1)
    rg[0::2] = rc
    rg[1::2] = 0.5 * (rc[:-1] + rc[1:])
    hg = geom.h(rg)
    # through-thickness parameter for corner rows, mid rows at parametric middle
    t = np.linspace(0.0, 1.0, nz + 1)
    t = 1.0 - (1.0 - t) ** z_bias  # bias toward the surface (t = 1)
    sg = np.empty(2 * nz + 1)
    sg[0::2] = t
    sg[1::2] = 0.5 * (t[:-1] + t[1:])

    ni, nj = 2 * nr + 1, 2 * nz + 1
    gid = -np.ones((ni, nj), dtype=int)
    coords = []
    for i in range(ni):
        for j in range(nj):
            if i % 2 == 1 and j % 2 == 1:
                continue  # Q8 has no centre node
            gid[i, j] = len(coords)
            coords.append((rg[i], hg[i] * sg[j]))
    nodes = np.array(coords)

    elems = []
    for ei in range(nr):
        for ej in range(nz):
            i, j = 2 * ei, 2 * ej
            elems.append([gid[i, j], gid[i + 2, j], gid[i + 2, j + 2], gid[i, j + 2],
                          gid[i + 1, j], gid[i + 2, j + 1], gid[i + 1, j + 2], gid[i, j + 1]])
    elems = np.array(elems)

    bore = gid[0, :]
    rim = gid[-1, :]
    sym = gid[:, 0]
    top = gid[:, -1]
    rim_edges = np.array([[gid[-1, 2 * k], gid[-1, 2 * k + 1], gid[-1, 2 * k + 2]] for k in range(nz)])
    bore_edges = np.array([[gid[0, 2 * k], gid[0, 2 * k + 1], gid[0, 2 * k + 2]] for k in range(nz)])
    top_edges = np.array([[gid[2 * k, -1], gid[2 * k + 1, -1], gid[2 * k + 2, -1]] for k in range(nr)])
    return Mesh(nodes, elems, bore, rim, sym[sym >= 0], top[top >= 0], rim_edges, bore_edges,
                top_order=top, top_edges=top_edges)
