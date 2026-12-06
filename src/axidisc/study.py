"""Mesh convergence, one-at-a-time sensitivity and Latin hypercube global sensitivity."""
from __future__ import annotations

from dataclasses import replace

import numpy as np
from scipy.stats import qmc, spearmanr

from .analysis import MeshSettings, OperatingPoint, analyse
from .geometry import DiscGeometry
from .materials import TI64

# Parameter name -> (object, attribute, low, high).  Ranges are the design space studied.
PARAMS = {
    "speed [rpm]":            ("op", "rpm", 11250.0, 13750.0),
    "rim temperature [degC]": ("op", "T_rim", 220.0, 380.0),
    "rim load [MPa]":         ("op", "p_rim", 96e6, 144e6),
    "bore radius [mm]":       ("geom", "a", 0.042, 0.058),
    "hub half-width [mm]":    ("geom", "w_hub", 0.025, 0.035),
    "web half-width [mm]":    ("geom", "w_web", 0.0065, 0.0095),
    "fillet radius [mm]":     ("geom", "R_fillet", 0.003, 0.009),
}

OUTPUTS = {
    "critical life [cycles]": lambda s: min(v for k, v in s.items() if k.endswith("_life_cycles")),
    "hub fillet sigma_1 [MPa]": lambda s: s["hub_fillet_s1_MPa"],
    "web hole peak [MPa]": lambda s: s["web_hole_s1_MPa"],
    "bore sigma_1 [MPa]": lambda s: s["bore_s1_MPa"],
    "burst speed ratio [-]": lambda s: s["burst_speed_ratio"],
}


def _build(values: dict, geom0=DiscGeometry(), op0=OperatingPoint()):
    g, o = {}, {}
    for name, v in values.items():
        obj, attr, *_ = PARAMS[name]
        (g if obj == "geom" else o)[attr] = v
    return replace(geom0, **g), replace(op0, **o)


def evaluate(values: dict, mat=TI64, ms=MeshSettings()) -> dict:
    geom, op = _build(values)
    s = analyse(geom, op, mat, ms).summary()
    return {k: f(s) for k, f in OUTPUTS.items()}


def mesh_convergence(levels=(1.6e-3, 0.8e-3, 0.4e-3, 0.2e-3, 0.1e-3), nz=(4, 6, 8, 12, 16)):
    rows = []
    for hf, n in zip(levels, nz):
        res = analyse(ms=MeshSettings(h_coarse=max(0.003, 8 * hf), h_fine=hf, nz=n))
        loc = res.locations["hub fillet"]
        rows.append({"h_fine_mm": hf * 1e3, "nz": n, "elements": len(res.mesh.elems),
                     "hub_fillet_s1_MPa": loc.sigma_1 / 1e6, "max_vm_MPa": res.max_vm / 1e6,
                     "burst_ratio": res.burst_ratio})
    ref = rows[-1]["hub_fillet_s1_MPa"]
    for r in rows:
        r["change_vs_finest_pct"] = 100 * (r["hub_fillet_s1_MPa"] / ref - 1)
    return rows


def nominal_values():
    geom, op = DiscGeometry(), OperatingPoint()
    return {n: getattr(geom if obj == "geom" else op, attr) for n, (obj, attr, *_) in PARAMS.items()}


def one_at_a_time():
    """Each parameter set to its low and high bound with all others nominal."""
    nom = nominal_values()
    base = evaluate(nom)
    rows = []
    for name, (_, _, lo, hi) in PARAMS.items():
        lo_out = evaluate({**nom, name: lo})
        hi_out = evaluate({**nom, name: hi})
        rows.append({"parameter": name, "low": lo, "high": hi, "at_low": lo_out, "at_high": hi_out})
    return base, rows


def latin_hypercube(n=160, seed=1):
    names = list(PARAMS)
    lo = np.array([PARAMS[k][2] for k in names])
    hi = np.array([PARAMS[k][3] for k in names])
    X = qmc.scale(qmc.LatinHypercube(d=len(names), seed=seed).random(n), lo, hi)
    Y = []
    for x in X:
        Y.append(evaluate(dict(zip(names, x))))
    outs = list(OUTPUTS)
    Ymat = np.array([[y[o] for o in outs] for y in Y])
    rho = np.zeros((len(names), len(outs)))
    for i in range(len(names)):
        for j in range(len(outs)):
            rho[i, j] = spearmanr(X[:, i], Ymat[:, j]).statistic
    return {"names": names, "outputs": outs, "X": X, "Y": Ymat, "spearman": rho}
