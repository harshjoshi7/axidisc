"""Design-point analysis of a parametric disc: temperature, stress, critical locations,
burst margin, web-hole stress concentration and LCF estimate."""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Optional

import numpy as np

from .fem import StructuralLoads, StructuralResult, solve_structural, solve_thermal
from .geometry import DiscGeometry, Mesh, build_mesh, require, require_finite
from .lifing import LCFResult, burst_speed_ratio, kirsch_hole_peak, lcf_life
from .materials import TI64, Material


@dataclass(frozen=True)
class OperatingPoint:
    rpm: float = 12500.0       # design (max) speed
    T_bore: float = 150.0      # degC, prescribed on the bore face
    T_rim: float = 300.0       # degC, prescribed on the rim face
    T_ref: float = 20.0        # degC, stress-free assembly temperature
    p_rim: float = 120e6       # Pa, blade + attachment dead load as radial traction at r = b
    r_hole: float = 0.150      # m, radius of the axial web holes (Kirsch estimate)

    @property
    def omega(self):
        return self.rpm * 2 * np.pi / 60

    def validate(self):
        """Speed, temperatures (degC), rim load and hole radius must be physical numbers."""
        require_finite(self)
        require(self.rpm >= 0, f"speed must be >= 0 rpm (got {self.rpm})")
        for name in ("T_bore", "T_rim", "T_ref"):
            require(getattr(self, name) > -273.15, f"{name} must be above absolute zero (-273.15 degC)")
        require(self.p_rim >= 0, f"rim load p_rim must be >= 0 Pa (got {self.p_rim})")
        require(self.r_hole > 0, f"web hole radius must be > 0 m (got {self.r_hole})")


@dataclass(frozen=True)
class MeshSettings:
    h_coarse: float = 0.003
    h_fine: float = 0.0004
    nz: int = 8
    z_bias: float = 1.6


@dataclass
class Location:
    name: str
    r: float
    z: float
    sigma_vm: float
    sigma_1: float
    sigma_theta: float
    lcf: Optional[LCFResult] = None


@dataclass
class CaseResult:
    mesh: Mesh
    T: np.ndarray
    total: StructuralResult
    mechanical: StructuralResult
    thermal_only: StructuralResult
    sigma_theta_avg: float
    burst_ratio: float
    locations: dict = field(default_factory=dict)
    max_vm: float = 0.0
    max_vm_at: tuple = (0.0, 0.0)

    def summary(self) -> dict:
        out = {
            "max_von_mises_MPa": self.max_vm / 1e6,
            "max_von_mises_r_mm": self.max_vm_at[0] * 1e3,
            "max_von_mises_z_mm": self.max_vm_at[1] * 1e3,
            "avg_hoop_mech_MPa": self.sigma_theta_avg / 1e6,
            "burst_speed_ratio": self.burst_ratio,
        }
        for k, loc in self.locations.items():
            key = k.replace(" ", "_")
            out[f"{key}_vm_MPa"] = loc.sigma_vm / 1e6
            out[f"{key}_s1_MPa"] = loc.sigma_1 / 1e6
            if loc.lcf is not None:
                out[f"{key}_life_cycles"] = loc.lcf.cycles
        return out


def _section_average(mesh: Mesh, field_nodal: np.ndarray) -> float:
    """Area average over the meridional section (plain dA = dr dz, as in Robinson's method)."""
    from .fem import _SHAPES, _geom
    num = den = 0.0
    for conn in mesh.elems:
        xy = mesh.nodes[conn]
        fe = field_nodal[conn]
        for (N, dN), w in _SHAPES:
            _, detJ, _ = _geom(xy, N, dN)
            num += (N @ fe) * detJ * w
            den += detJ * w
    return num / den


def analyse(geom: DiscGeometry = DiscGeometry(), op: OperatingPoint = OperatingPoint(),
            mat: Material = TI64, ms: MeshSettings = MeshSettings()) -> CaseResult:
    op.validate()
    mesh = build_mesh(geom, ms.h_coarse, ms.h_fine, ms.nz, ms.z_bias)
    fixed = {**{i: op.T_bore for i in mesh.bore_nodes}, **{i: op.T_rim for i in mesh.rim_nodes}}
    T = solve_thermal(mesh, mat.k, fixed)
    sym = mesh.sym_nodes
    mech = solve_structural(mesh, mat, StructuralLoads(omega=op.omega, p_rim=op.p_rim), fix_z=sym)
    therm = solve_structural(mesh, mat, StructuralLoads(T=T, T_ref=op.T_ref), fix_z=sym)
    # linear superposition of mechanical and thermal fields
    total = StructuralResult(mech.u + therm.u, mech.stress + therm.stress,
                             mech.reaction_z + therm.reaction_z)

    s_avg = _section_average(mesh, mech.stress[:, 2])
    res = CaseResult(mesh, T, total, mech, therm, s_avg, burst_speed_ratio(s_avg, mat.Su))

    vm, s1 = total.von_mises, total.max_principal
    i = int(np.argmax(vm))
    res.max_vm, res.max_vm_at = float(vm[i]), tuple(mesh.nodes[i])

    def add(name, idx):
        j = idx[int(np.argmax(s1[idx]))]
        loc = Location(name, *mesh.nodes[j], float(vm[j]), float(s1[j]), float(total.stress[j, 2]))
        if mat.strain_life is not None:
            loc.lcf = lcf_life(loc.sigma_1, mat)
        res.locations[name] = loc

    nodes = mesh.nodes
    add("bore", mesh.bore_nodes)
    top = mesh.top_nodes
    for name, (lo, hi) in geom.fillet_ranges().items():
        pad = 0.25 * (hi - lo)
        sel = top[(nodes[top, 0] >= lo - pad) & (nodes[top, 0] <= hi + pad)]
        add(name, sel)

    # web hole: through-thickness mean membrane stresses at r_hole, Kirsch peak
    col = np.argmin(np.abs(np.unique(nodes[:, 0]) - op.r_hole))
    r_col = np.unique(nodes[:, 0])[col]
    on = np.where(np.isclose(nodes[:, 0], r_col))[0]
    s_t, s_r = total.stress[on, 2].mean(), total.stress[on, 0].mean()
    peak = kirsch_hole_peak(s_t, s_r)
    loc = Location("web hole", r_col, 0.0, peak, peak, s_t)
    loc.membrane = (float(s_t), float(s_r))
    if mat.strain_life is not None:
        loc.lcf = lcf_life(peak, mat)
    res.locations["web hole"] = loc
    return res
