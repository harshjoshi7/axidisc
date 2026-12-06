"""Probabilistic crack-initiation life and burst margin by Monte Carlo simulation.

Linear elasticity makes the stress field a linear combination of unit load cases:
    sigma = omega^2 S_w + p_rim S_p + (T_bore - T_ref) S_b + (T_rim - T_ref) S_r
(the fixed-temperature thermal field is linear in the two boundary temperatures). The unit
cases are solved once for three web thicknesses and interpolated in between, so each Monte
Carlo sample costs only a few arithmetic operations. Crack-initiation life uses the same
Neuber + SWT model as the deterministic analysis through a precomputed life table, multiplied
by a lognormal material scatter factor.

ALL input distributions below are assumptions for illustration, not engine data:
    max speed            normal, 1.0 % standard deviation
    rim (blade) load     normal, 3 % standard deviation
    bore / rim temperature  normal, 10 K standard deviation each
    web half-width       uniform, +-0.3 mm (manufacturing tolerance)
    ultimate strength    normal, 3 % standard deviation (burst)
    life scatter         log10(N) normal, standard deviation 0.2 (typical LCF test scatter)
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.stats import spearmanr

from .analysis import OperatingPoint, _section_average
from .fem import StructuralLoads, solve_structural, solve_thermal
from .geometry import DiscGeometry, build_mesh
from .lifing import ETA_UTILISATION, RUNOUT, kirsch_hole_peak, lcf_life
from .materials import TI64, Material


@dataclass(frozen=True)
class Scatter:
    rpm_cov: float = 0.01
    p_rim_cov: float = 0.03
    T_sd: float = 10.0
    w_web_tol: float = 0.0003
    Su_cov: float = 0.03
    log10_life_sd: float = 0.2


def _unit_cases(geom: DiscGeometry, op: OperatingPoint, mat: Material, ms):
    """Location stress components (sigma_r, sigma_z, sigma_theta, tau_rz) for each unit case
    at the hub fillet node, the bore node and the web-hole membrane; plus the mechanical
    average hoop stress per unit omega^2 and per unit rim load."""
    from .analysis import analyse
    res = analyse(geom, op, mat, ms)  # nominal solve also fixes the evaluation nodes
    m = res.mesh
    sym = m.sym_nodes
    nodes = m.nodes

    def idx(name):
        loc = res.locations[name]
        return int(np.argmin(np.hypot(nodes[:, 0] - loc.r, nodes[:, 1] - loc.z)))

    j_hub, j_bore = idx("hub fillet"), idx("bore")
    cols = np.unique(nodes[:, 0])
    hole = np.where(np.isclose(nodes[:, 0], cols[np.argmin(np.abs(cols - op.r_hole))]))[0]
    out = {}
    cases = {
        "w": StructuralLoads(omega=1.0),
        "p": StructuralLoads(p_rim=1.0),
    }
    for k, ld in cases.items():
        s = solve_structural(m, mat, ld, fix_z=sym).stress
        out[k] = s
    for k, (tb, tr) in {"b": (1.0, 0.0), "r": (0.0, 1.0)}.items():
        T = solve_thermal(m, mat.k, {**{i: tb for i in m.bore_nodes}, **{i: tr for i in m.rim_nodes}})
        out[k] = solve_structural(m, mat, StructuralLoads(T=T, T_ref=0.0), fix_z=sym).stress
    loc = {}
    for k, s in out.items():
        loc[k] = {"hub": s[j_hub], "bore": s[j_bore], "hole": s[hole].mean(axis=0)}
    avg = {k: _section_average(m, out[k][:, 2]) for k in ("w", "p")}
    return loc, avg


def _s1(s):
    """Max principal stress of axisymmetric stress vectors (..., 4)."""
    c = 0.5 * (s[..., 0] + s[..., 1])
    rad = np.sqrt((0.5 * (s[..., 0] - s[..., 1])) ** 2 + s[..., 3] ** 2)
    return np.maximum(c + rad, s[..., 2])


@dataclass
class MCResult:
    inputs: dict
    life: np.ndarray              # crack-initiation life (min over locations), with scatter
    life_median_det: float        # life of the nominal inputs without material scatter
    critical_share: dict          # fraction of samples in which each location governs
    burst_ratio: np.ndarray
    spearman: dict = field(default_factory=dict)

    def quantile(self, p):
        return float(np.quantile(self.life, p))


def monte_carlo(n: int = 200_000, seed: int = 7, geom: DiscGeometry = DiscGeometry(),
                op: OperatingPoint = OperatingPoint(), mat: Material = TI64,
                sc: Scatter = Scatter(), ms=None) -> MCResult:
    from .analysis import MeshSettings
    ms = ms or MeshSettings()
    rng = np.random.default_rng(seed)
    ws = np.array([geom.w_web - sc.w_web_tol, geom.w_web, geom.w_web + sc.w_web_tol])
    data = [_unit_cases(geom.with_(w_web=w), op, mat, ms) for w in ws]

    x = {
        "speed [rpm]": op.rpm * (1 + sc.rpm_cov * rng.standard_normal(n)),
        "rim load [MPa]": op.p_rim / 1e6 * (1 + sc.p_rim_cov * rng.standard_normal(n)),
        "bore temperature [degC]": op.T_bore + sc.T_sd * rng.standard_normal(n),
        "rim temperature [degC]": op.T_rim + sc.T_sd * rng.standard_normal(n),
        "web half-width [mm]": geom.w_web * 1e3 + sc.w_web_tol * 1e3 * rng.uniform(-1, 1, n),
        "ultimate strength [MPa]": mat.Su / 1e6 * (1 + sc.Su_cov * rng.standard_normal(n)),
        "material life scatter [log10]": sc.log10_life_sd * rng.standard_normal(n),
    }
    w2 = (x["speed [rpm]"] * np.pi / 30) ** 2
    # blade pull scales with speed squared; the sampled value is the rim load at nominal max speed
    p = x["rim load [MPa]"] * 1e6 * (x["speed [rpm]"] / op.rpm) ** 2
    db = x["bore temperature [degC]"] - op.T_ref
    dr = x["rim temperature [degC]"] - op.T_ref
    # piecewise-linear interpolation weights in web half-width over the three solves
    wv = x["web half-width [mm]"] / 1e3
    t = np.clip((wv - ws[0]) / (ws[1] - ws[0]), 0, 2)
    lo = np.minimum(t.astype(int), 1)
    f = t - lo

    def interp(get):
        vals = np.array([get(d) for d in data])          # (3,) or (3, 4)
        if vals.ndim > 1:
            return vals[lo] * (1 - f)[:, None] + vals[lo + 1] * f[:, None]
        return vals[lo] * (1 - f) + vals[lo + 1] * f

    def peaks(w2, p, db, dr, unit):
        st = {k: (w2[:, None] * unit("w", k) + p[:, None] * unit("p", k)
                  + db[:, None] * unit("b", k) + dr[:, None] * unit("r", k)) for k in ("hub", "bore", "hole")}
        return {"hub fillet": _s1(st["hub"]), "bore": _s1(st["bore"]),
                "web hole": kirsch_hole_peak_vec(st["hole"][:, 2], st["hole"][:, 0])}

    peak = peaks(w2, p, db, dr, lambda c, k: interp(lambda d: d[0][c][k]))

    # life table: peak elastic stress -> cycles (log interpolation)
    grid = np.linspace(200e6, 1600e6, 141)
    table = np.array([lcf_life(s, mat).cycles for s in grid])
    to_life = lambda s: np.exp(np.interp(s, grid, np.log(table)))
    L = np.vstack([to_life(v) for v in peak.values()])
    names = list(peak)
    crit = np.argmin(L, axis=0)
    life = np.minimum(L.min(axis=0) * 10.0 ** x["material life scatter [log10]"], RUNOUT)

    avg_hoop = w2 * interp(lambda d: d[1]["w"]) + p * interp(lambda d: d[1]["p"])
    # burst speed relative to the sampled maximum speed
    burst = np.sqrt(ETA_UTILISATION * x["ultimate strength [MPa]"] * 1e6 / avg_hoop)

    one = np.ones(1)
    nom = peaks(op.omega**2 * one, op.p_rim * one, (op.T_bore - op.T_ref) * one, (op.T_rim - op.T_ref) * one,
                lambda c, k: data[1][0][c][k][None, :])
    nominal_life = float(min(to_life(v)[0] for v in nom.values()))
    res = MCResult(x, life, nominal_life, {k: float(np.mean(crit == i)) for i, k in enumerate(names)}, burst)
    def rank_corr(a, b):  # undefined (reported as 0) when either array is constant
        if np.ptp(a) == 0 or np.ptp(b) == 0:
            return 0.0
        return float(spearmanr(a, b).statistic)

    for k, v in x.items():
        res.spearman[k] = (rank_corr(v, np.log(life)), rank_corr(v, burst))
    return res


def kirsch_hole_peak_vec(s_theta, s_r):
    s1, s2 = np.maximum(s_theta, s_r), np.minimum(s_theta, s_r)
    return 3 * s1 - s2
