"""Run the full study: verification, design point, mesh convergence, sensitivity, material
comparison. Writes results/results.json and results/figures/*.png."""
import json
import sys
import time
from dataclasses import asdict, replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402

from axidisc import closed_form as cf, plots  # noqa: E402
from axidisc.analysis import OperatingPoint, analyse  # noqa: E402
from axidisc.fem import StructuralLoads, solve_structural, solve_thermal  # noqa: E402
from axidisc.geometry import DiscGeometry, UniformDisc, build_mesh  # noqa: E402
from axidisc.lifing import ETA_UTILISATION, cyclic_yield  # noqa: E402
from axidisc.materials import IN718, TI64  # noqa: E402
from axidisc.study import (PARAMS, latin_hypercube, mesh_convergence, nominal_values,  # noqa: E402
                           one_at_a_time)
from axidisc.verification import BENCHMARKS, run_benchmark  # noqa: E402

# --out DIR writes everything to DIR instead of results/ (keeps the tracked results untouched)
OUT = Path(sys.argv[sys.argv.index("--out") + 1]).resolve() if "--out" in sys.argv else ROOT / "results"
FIG = OUT / "figures"
FIG.mkdir(parents=True, exist_ok=True)


def _clean(o):
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, np.ndarray):
        return _clean(o.tolist())
    if isinstance(o, (np.floating, np.integer, np.bool_)):
        return o.item()
    return o


def main():
    t0 = time.time()
    out = {}

    # 1. verification --------------------------------------------------------------------
    out["verification"] = [run_benchmark(k) for k in BENCHMARKS]
    A, B, W = 0.05, 0.20, 1000.0
    m = build_mesh(UniformDisc(A, B, 0.001), 0.002, 0.002, 1)
    res = solve_structural(m, TI64, StructuralLoads(omega=W), fix_z=m.sym_nodes)
    idx = m.sym_nodes
    r = m.nodes[idx, 0]
    _, st = cf.rotating_annular_disc(r, A, B, TI64.rho, W, TI64.nu)
    plots.verification_plot(r, res.stress[idx, 2], st, "$\\sigma_\\theta$ [MPa]",
                            "B2: rotating disc, hoop stress", FIG / "verif_rotating.png")
    fixed = {**{i: 120.0 for i in m.bore_nodes}, **{i: 320.0 for i in m.rim_nodes}}
    T = solve_thermal(m, TI64.k, fixed)
    res = solve_structural(m, TI64, StructuralLoads(T=T, T_ref=20.0), fix_z=m.sym_nodes)
    _, st = cf.thermal_disc_stress(r, A, B, lambda x: cf.log_temperature(x, A, B, 120, 320) - 20,
                                   TI64.E, TI64.alpha)
    plots.verification_plot(r, res.stress[idx, 2], st, "$\\sigma_\\theta$ [MPa]",
                            "B4: thermal stress, hoop stress", FIG / "verif_thermal.png")

    # 2. design point -----------------------------------------------------------------------
    geom, op = DiscGeometry(), OperatingPoint()
    res = analyse(geom, op)
    out["design_point"] = {
        "geometry": asdict(geom), "operating_point": asdict(op),
        "material": {k: v for k, v in asdict(TI64).items() if k != "strain_life"},
        "strain_life": asdict(TI64.strain_life),
        "cyclic_yield_MPa": cyclic_yield(TI64) / 1e6,
        "eta_utilisation": ETA_UTILISATION,
        "mesh": {"nodes": len(res.mesh.nodes), "elements": len(res.mesh.elems)},
        "summary": res.summary(),
        "locations": {k: {"r_mm": v.r * 1e3, "z_mm": v.z * 1e3, "sigma_vm_MPa": v.sigma_vm / 1e6,
                          "sigma_1_MPa": v.sigma_1 / 1e6, "sigma_theta_MPa": v.sigma_theta / 1e6,
                          "lcf": {k2: (float(x) if not isinstance(x, bool) else x)
                                  for k2, x in asdict(v.lcf).items()}}
                      for k, v in res.locations.items()},
        "max_temperature": float(res.T.max()), "min_temperature": float(res.T.min()),
        "max_radial_growth_mm": float(res.total.u[:, 0].max() * 1e3),
    }
    marks = {k: (v.r, v.z) for k, v in res.locations.items()}
    plots.mesh_plot(res.mesh, FIG / "mesh.png")
    fr = geom.fillet_ranges()["hub fillet"]
    plots.mesh_plot(res.mesh, FIG / "mesh_zoom.png",
                    zoom=((fr[0] * 1e3 - 10, fr[1] * 1e3 + 10), (0, 30)))
    plots.contour(res.mesh, res.T, "Steady temperature field", "T [degC]", FIG / "temperature.png",
                  cmap="inferno")
    plots.contour(res.mesh, res.total.von_mises / 1e6, "von Mises stress, speed + rim load + thermal",
                  "$\\sigma_{vM}$ [MPa]", FIG / "von_mises.png", mark=marks)
    plots.contour(res.mesh, res.total.stress[:, 0] / 1e6, "Radial stress, speed + rim load + thermal",
                  "$\\sigma_r$ [MPa]", FIG / "radial.png")
    plots.contour(res.mesh, res.thermal_only.stress[:, 2] / 1e6, "Hoop stress from the thermal load only",
                  "$\\sigma_\\theta$ [MPa]", FIG / "hoop_thermal.png", cmap="RdBu_r",
                  vsym=True)
    hole = res.locations["web hole"]
    out["design_point"]["web_hole_membrane_MPa"] = {"sigma_theta": hole.membrane[0] / 1e6,
                                                    "sigma_r": hole.membrane[1] / 1e6}
    plots.bore_to_rim(res, FIG / "midplane.png")

    # load-case split at the critical location
    hub = res.locations["hub fillet"]
    j = int(np.argmin(np.hypot(res.mesh.nodes[:, 0] - hub.r, res.mesh.nodes[:, 1] - hub.z)))
    out["design_point"]["hub_fillet_split_MPa"] = {
        "mechanical_s1": float(res.mechanical.max_principal[j] / 1e6),
        "thermal_s1": float(res.thermal_only.max_principal[j] / 1e6),
        "total_s1": float(res.total.max_principal[j] / 1e6),
    }

    # 3. mesh convergence -------------------------------------------------------------------
    rows = mesh_convergence()
    out["mesh_convergence"] = rows
    plots.convergence_plot(rows, FIG / "convergence.png")

    # 4. speed sweep ------------------------------------------------------------------------
    sweep = []
    for rpm in np.linspace(10000, 14000, 9):
        s = analyse(geom, replace(op, rpm=float(rpm))).summary()
        life = min(v for k, v in s.items() if k.endswith("_life_cycles"))
        sweep.append({"rpm": float(rpm), "life": life, "burst_ratio": s["burst_speed_ratio"]})
    out["speed_sweep"] = sweep
    plots.speed_sweep(sweep, FIG / "speed_sweep.png")

    # 5. one-at-a-time sensitivity -----------------------------------------------------------
    base, oat = one_at_a_time()
    out["oat"] = {"nominal": nominal_values(), "base": base, "rows": oat}
    plots.tornado(base, oat, "critical life [cycles]", FIG / "tornado_life.png", log=True,
                  title="One-at-a-time sensitivity of the critical LCF life")
    plots.tornado(base, oat, "burst speed ratio [-]", FIG / "tornado_burst.png",
                  title="One-at-a-time sensitivity of the burst speed ratio")

    # 6. Latin hypercube global sensitivity --------------------------------------------------
    lhs = latin_hypercube()
    out["lhs"] = {"names": lhs["names"], "outputs": lhs["outputs"], "spearman": lhs["spearman"],
                  "n": len(lhs["X"]),
                  "Y_min": lhs["Y"].min(axis=0), "Y_max": lhs["Y"].max(axis=0),
                  "ranges": {k: [v[2], v[3]] for k, v in PARAMS.items()}}
    np.savetxt(OUT / "lhs_samples.csv", np.c_[lhs["X"], lhs["Y"]], delimiter=",",
               header=",".join(lhs["names"] + lhs["outputs"]), comments="")
    plots.spearman_plot(lhs, FIG / "spearman.png")

    # 7. material comparison ----------------------------------------------------------------
    rin = analyse(geom, op, IN718)
    out["material_comparison"] = {
        "Ti-6Al-4V": {"max_vm_MPa": res.max_vm / 1e6, "avg_hoop_MPa": res.sigma_theta_avg / 1e6,
                      "burst_ratio": res.burst_ratio, "vm_over_Sy": res.max_vm / TI64.Sy,
                      "mass_kg": None},
        "IN718": {"max_vm_MPa": rin.max_vm / 1e6, "avg_hoop_MPa": rin.sigma_theta_avg / 1e6,
                  "burst_ratio": rin.burst_ratio, "vm_over_Sy": rin.max_vm / IN718.Sy},
    }
    # 8. transient flight cycle -------------------------------------------------------------
    from axidisc.transient import Mission, run_mission
    mission = Mission()
    mres = run_mission(geom, op, TI64, mission, dt=5.0)
    mres_fine = run_mission(geom, op, TI64, mission, dt=2.5)
    locs_m = {}
    for k, h in mres.histories.items():
        d = mres.damage[k]
        locs_m[k] = {
            "peak_MPa": float(h.max() / 1e6), "peak_time_s": mres.peak_time[k],
            "steady_takeoff_MPa": mres.steady_takeoff[k] / 1e6,
            "thermal_peak_MPa": float(mres.thermal_histories[k].max() / 1e6),
            "thermal_min_MPa": float(mres.thermal_histories[k].min() / 1e6),
            "steady_thermal_MPa": mres.steady_thermal[k] / 1e6,
            "missions": d.missions, "residual_MPa": d.residual / 1e6, "major_share": d.major_share,
            "rainflow_cycles": len(d.cycles),
            "missions_dt2.5": mres_fine.damage[k].missions,
            "peak_MPa_dt2.5": float(mres_fine.histories[k].max() / 1e6),
        }
    out["mission"] = {
        "profile": {"t_s": list(mission.t), "speed": list(mission.speed),
                    "T_rim_gas": list(mission.T_rim_gas), "T_bore_air": list(mission.T_bore_air),
                    "h_rim": mission.h_rim, "h_side": mission.h_side, "h_bore": mission.h_bore},
        "dt_s": 5.0, "max_spread_K": float(mres.T_spread.max()), "t_max_spread_s": mres.t_max_spread,
        "steady_takeoff_spread_K": mres.steady_spread, "locations": locs_m,
    }
    plots.mission_overview(mres, mission, FIG / "mission.png")
    plots.thermal_transient(mres, mission, FIG / "mission_thermal.png")
    plots.contour(mres.mesh, mres.T_at_max_spread,
                  f"Temperature at the largest spread, t = {mres.t_max_spread / 60:.1f} min (take-off)",
                  "T [degC]", FIG / "mission_T_spread.png", cmap="inferno")

    # 9. damage tolerance (crack growth) ---------------------------------------------------
    from dataclasses import replace as _rep
    from axidisc.fracture import TI64_CRACK, assess
    st, sr = res.locations["web hole"].membrane
    dt_locs = {"web hole": ("hole", sr / 1e6, st / 1e6), "bore": ("edge", res.locations["bore"].sigma_theta / 1e6)}
    dt = assess(dt_locs)
    dt_bi = assess(dt_locs, biaxial=True)["web hole"]
    rows_w = []
    for w in (0.008, 0.009, 0.0095, 0.010, 0.011, 0.012):
        rw = analyse(geom.with_(w_web=w), op)
        a_t, a_r = rw.locations["web hole"].membrane
        rows_w.append((w * 1e3, assess({"h": ("hole", a_r / 1e6, a_t / 1e6)})["h"].growth.cycles))
    rows_k = []
    for kic in (40, 45, 50, 55, 60, 70):
        d_k = assess(dt_locs, data=_rep(TI64_CRACK, K_IC=kic))
        rows_k.append((kic, d_k["web hole"].growth.cycles, d_k["bore"].growth.cycles))
    out["damage_tolerance"] = {
        "a0_mm": 0.38, "hole_radius_mm": 4.0, "data": {"C": TI64_CRACK.C, "m": TI64_CRACK.m, "K_IC": TI64_CRACK.K_IC,
                                                        "dK_th": TI64_CRACK.dK_th},
        "locations": {k: {"stress_MPa": list(v[1:]), "K0": float(dt[k].growth.K[0]), "a_crit_mm": float(dt[k].growth.a_crit * 1e3),
                          "cycles": dt[k].growth.cycles, "inspection_interval": dt[k].inspection_interval}
                      for k, v in dt_locs.items()},
        "web_hole_biaxial": {"K0": float(dt_bi.growth.K[0]), "a_crit_mm": float(dt_bi.growth.a_crit * 1e3),
                             "cycles": dt_bi.growth.cycles},
        "vs_web": rows_w, "vs_KIC": rows_k,
        "initiation_life": {k: res.locations[k].lcf.cycles for k in dt_locs},
    }
    plots.crack_growth(dt, TI64_CRACK.K_IC, FIG / "crack_growth.png",
                       extra=[("web hole, approx. biaxial correction", dt_bi.growth, "--")])
    plots.dt_sensitivity(rows_w, rows_k, FIG / "dt_sensitivity.png")

    # 10. shaft -----------------------------------------------------------------------------
    from axidisc.shaft import ShaftGeometry, ShaftLoads, analyse_shaft, principal_max, full_stress, von_mises3
    sg, sl_ = ShaftGeometry(), ShaftLoads()
    sres = analyse_shaft(sg, sl_)
    kt_rows = []
    for rho in (0.0015, 0.002, 0.003, 0.004, 0.006, 0.008, 0.010):
        rr = analyse_shaft(sg.with_(rho=rho), sl_)
        kt_rows.append({"rho_mm": rho * 1e3, "Kt_axial": rr.Kt_axial, "Kt_torsion": rr.Kt_torsion,
                        "hcf_safety": rr.hcf_safety, "hcf_state": rr.hcf_state})
    conv_s = [analyse_shaft(sg, sl_, h_fine=h, nr=n).Kt_axial for h, n in ((0.0008, 6), (0.0004, 8), (0.0002, 12), (0.0001, 16))]
    out["shaft"] = {"geometry": asdict(sg), "loads": asdict(sl_), "nominal_MPa": sres.nominal,
                    "Kt_axial": sres.Kt_axial, "Kt_torsion": sres.Kt_torsion, "peak_s1_MPa": sres.peak_s1 / 1e6,
                    "peak_vm_MPa": sres.peak_vm / 1e6, "Se_MPa": sres.Se / 1e6, "hcf_safety": sres.hcf_safety, "hcf_state": sres.hcf_state,
                    "lcf_cycles": sres.lcf.cycles, "kt_vs_rho": kt_rows, "kt_convergence": conv_s,
                    "elements": len(sres.mesh.elems)}
    S = full_stress(sres.s_axial, sres.t_torsion)
    plots.shaft_contour(sres, von_mises3(S) / 1e6, "$\\sigma_{vM}$ [MPa]", FIG / "shaft_vm.png",
                        "Shaft: von Mises stress under thrust, torque and rotation (mirrored about the axis)")
    plots.shaft_kt(kt_rows, 2 * sg.r1 * 1e3, FIG / "shaft_kt.png")

    # 11. probabilistic life ----------------------------------------------------------------
    from axidisc.probabilistic import Scatter, monte_carlo
    mc = monte_carlo(n=200_000, seed=7)
    out["probabilistic"] = {
        "n": len(mc.life), "scatter": asdict(Scatter()), "deterministic": mc.life_median_det,
        "median": mc.quantile(0.5), "B1": mc.quantile(0.01), "B0.1": mc.quantile(0.001),
        "critical_share": mc.critical_share, "spearman": mc.spearman,
        "burst_median": float(np.median(mc.burst_ratio)), "burst_q0.001": float(np.quantile(mc.burst_ratio, 0.001)),
        "P_burst_below_1.2": float(np.mean(mc.burst_ratio < 1.2)),
    }
    plots.mc_plots(mc, FIG / "probabilistic.png")

    out["runtime_s"] = time.time() - t0
    (OUT / "results.json").write_text(json.dumps(_clean(out), indent=2))
    print(f"done in {out['runtime_s']:.0f} s")


if __name__ == "__main__":
    main()
