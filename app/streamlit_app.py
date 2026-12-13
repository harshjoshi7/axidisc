"""AxiDisc interactive app. Run:  streamlit run app/streamlit_app.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from axidisc.analysis import MeshSettings, OperatingPoint, analyse  # noqa: E402
from axidisc.geometry import DiscGeometry  # noqa: E402
from axidisc.lifing import cyclic_yield  # noqa: E402
from axidisc.materials import MATERIALS  # noqa: E402
from axidisc.plots import _triangulation  # noqa: E402

st.set_page_config(page_title="AxiDisc", layout="wide")

# ----- inputs ------------------------------------------------------------------------------
g0, o0 = DiscGeometry(), OperatingPoint()
with st.sidebar:
    st.header("Operating point")
    rpm = st.slider("Max speed [rpm]", 8000, 16000, int(o0.rpm), 250)
    t_bore = st.slider("Bore temperature [°C]", 20, 400, int(o0.T_bore), 10)
    t_rim = st.slider("Rim temperature [°C]", 20, 500, int(o0.T_rim), 10)
    p_rim = st.slider("Rim (blade) load at max speed [MPa]", 0, 200, int(o0.p_rim / 1e6), 5)
    st.header("Geometry [mm]")
    a = st.slider("Bore radius", 30.0, 70.0, g0.a * 1e3, 1.0)
    w_hub = st.slider("Hub half-width", 15.0, 40.0, g0.w_hub * 1e3, 0.5)
    w_web = st.slider("Web half-width", 4.0, 12.0, g0.w_web * 1e3, 0.25)
    w_rim = st.slider("Rim half-width", 12.0, 30.0, g0.w_rim * 1e3, 0.5)
    r_f = st.slider("Fillet radius", 1.0, 12.0, g0.R_fillet * 1e3, 0.5)
    r_hole = st.slider("Web hole radius", 115.0, 170.0, o0.r_hole * 1e3, 1.0)
    st.header("Material")
    mat_name = st.selectbox("Material", list(MATERIALS))


@st.cache_data(max_entries=64, show_spinner="Solving...")
def run(params):
    geom = g0.with_(a=params["a"], w_hub=params["w_hub"], w_web=params["w_web"],
                    w_rim=params["w_rim"], R_fillet=params["r_f"])
    op = OperatingPoint(rpm=params["rpm"], T_bore=params["t_bore"], T_rim=params["t_rim"],
                        p_rim=params["p_rim"], r_hole=params["r_hole"])
    res = analyse(geom, op, MATERIALS[params["mat"]], MeshSettings())
    return res


params = dict(rpm=float(rpm), t_bore=float(t_bore), t_rim=float(t_rim), p_rim=p_rim * 1e6,
              a=a / 1e3, w_hub=w_hub / 1e3, w_web=w_web / 1e3, w_rim=w_rim / 1e3, r_f=r_f / 1e3,
              r_hole=r_hole / 1e3, mat=mat_name)

st.title("AxiDisc: rotating disc stress, burst and LCF screening")
st.caption("Axisymmetric thermomechanical FE (Q8), verified against closed-form solutions. "
           "Illustrative geometry, handbook data, textbook lifing methods: for learning and early "
           "screening only, not a certification method.")

try:
    res = run(params)
except (AssertionError, ValueError) as e:
    st.error("This combination of dimensions gives an invalid shape (for example a fillet "
             "larger than its taper, or the hub thinner than the web). Adjust the geometry sliders."
             f"\n\nDetail: {e or 'geometry check failed'}")
    st.stop()

mat = MATERIALS[mat_name]
locs = res.locations
has_life = mat.strain_life is not None

# ----- headline numbers --------------------------------------------------------------------
c1, c2 = st.columns(2)
c3, c4 = st.columns(2)
if has_life:
    crit = min(locs, key=lambda k: locs[k].lcf.cycles)
    life = locs[crit].lcf.cycles
    c1.metric("Critical location", crit)
    c2.metric("Estimated life", "runout (>1e7)" if life >= 1e7 else f"{life:,.0f} cycles")
else:
    crit = max(locs, key=lambda k: locs[k].sigma_1)
    c1.metric("Highest stress location", crit)
    c2.metric("Estimated life", "n/a for this material")
c3.metric("Burst speed ratio", f"{res.burst_ratio:.2f}",
          delta="OK vs 1.2" if res.burst_ratio >= 1.2 else "below 1.2",
          delta_color="normal" if res.burst_ratio >= 1.2 else "inverse")
c4.metric("Max von Mises / yield", f"{res.max_vm / mat.Sy:.2f}",
          delta=f"{res.max_vm / 1e6:.0f} MPa", delta_color="off")

# ----- plots ----------------------------------------------------------------------------------
FIELDS = {
    "von Mises stress [MPa]": (lambda r: r.total.von_mises / 1e6, "viridis", False),
    "Max principal stress [MPa]": (lambda r: r.total.max_principal / 1e6, "viridis", False),
    "Hoop stress σθ [MPa]": (lambda r: r.total.stress[:, 2] / 1e6, "viridis", False),
    "Radial stress σr [MPa]": (lambda r: r.total.stress[:, 0] / 1e6, "viridis", False),
    "Thermal-only hoop stress [MPa]": (lambda r: r.thermal_only.stress[:, 2] / 1e6, "RdBu_r", True),
    "Temperature [°C]": (lambda r: r.T, "inferno", False),
    "Radial displacement [mm]": (lambda r: r.total.u[:, 0] * 1e3, "viridis", False),
}

tab1, tab2, tab3, tab5, tab6, tab7, tab8, tab4 = st.tabs(
    ["Contours", "Critical locations", "Bore to rim", "Flight cycle", "Crack growth", "Shaft", "Probabilistic", "About"])


@st.cache_data(max_entries=16, show_spinner="Running the flight cycle (a few seconds)...")
def run_flight(params):
    from axidisc.transient import Mission, run_mission
    geom = g0.with_(a=params["a"], w_hub=params["w_hub"], w_web=params["w_web"],
                    w_rim=params["w_rim"], R_fillet=params["r_f"])
    op = OperatingPoint(rpm=params["rpm"], p_rim=params["p_rim"], r_hole=params["r_hole"])
    mission = Mission()
    m = run_mission(geom, op, MATERIALS[params["mat"]], mission, dt=5.0)
    import io
    from axidisc import plots
    b1, b2 = io.BytesIO(), io.BytesIO()
    plots.mission_overview(m, mission, b1)
    plots.thermal_transient(m, mission, b2)
    rows = []
    for k, h in m.histories.items():
        d = m.damage.get(k)
        rows.append({"location": k, "peak σ1 [MPa]": round(h.max() / 1e6),
                     "steady take-off σ1 [MPa]": round(m.steady_takeoff[k] / 1e6),
                     "thermal part peak / steady [MPa]": f"{m.thermal_histories[k].max() / 1e6:.0f} / {m.steady_thermal[k] / 1e6:.0f}",
                     "est. flights": ("runout" if d.missions >= 1e7 else f"{d.missions:,.0f}") if d else "n/a"})
    return b1.getvalue(), b2.getvalue(), rows, float(m.T_spread.max()), m.steady_spread

with tab1:
    field = st.radio("Field", list(FIELDS), horizontal=True)
    show_mesh = st.checkbox("Show mesh", value=False)
    fn, cmap, sym = FIELDS[field]
    v = fn(res)
    tri, _ = _triangulation(res.mesh)
    vv = np.r_[v, v]
    fig, ax = plt.subplots(figsize=(10, 3.4))
    levels = np.linspace(-abs(vv).max(), abs(vv).max(), 25) if sym else 24
    cs = ax.tricontourf(tri, vv, levels=levels, cmap=cmap)
    fig.colorbar(cs, ax=ax, label=field)
    if show_mesh:
        m = res.mesh
        for e in m.elems:
            loop = [e[0], e[4], e[1], e[5], e[2], e[6], e[3], e[7], e[0]]
            ax.plot(m.nodes[loop, 0] * 1e3, m.nodes[loop, 1] * 1e3, "k-", lw=0.2)
    for name, loc in locs.items():
        ax.plot(loc.r * 1e3, loc.z * 1e3, "kx", ms=8, mew=1.6)
        ax.annotate(name, (loc.r * 1e3, loc.z * 1e3), xytext=(4, 6), textcoords="offset points", fontsize=8)
    ax.set_aspect("equal")
    ax.set_xlabel("radius r [mm]")
    ax.set_ylabel("axial z [mm]")
    st.pyplot(fig, width="stretch")
    plt.close(fig)
    st.caption(f"Mesh: {len(res.mesh.elems)} Q8 elements, {len(res.mesh.nodes)} nodes. "
               "Full section shown by mirroring the modelled half about the mid-plane.")

with tab2:
    rows = []
    for name, loc in locs.items():
        row = {"location": name, "r [mm]": round(loc.r * 1e3, 1), "z [mm]": round(loc.z * 1e3, 1),
               "σ1 elastic [MPa]": round(loc.sigma_1 / 1e6), "σvM [MPa]": round(loc.sigma_vm / 1e6)}
        if loc.lcf is not None:
            row["local σmax / σmin [MPa]"] = f"{loc.lcf.sigma_max / 1e6:.0f} / {loc.lcf.sigma_min / 1e6:.0f}"
            row["est. cycles"] = "runout" if loc.lcf.cycles >= 1e7 else f"{loc.lcf.cycles:,.0f}"
        rows.append(row)
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    if hasattr(locs["web hole"], "membrane"):
        s_t, s_r = locs["web hole"].membrane
        st.write(f"Web hole membrane stresses: σr = {s_r / 1e6:.0f} MPa, σθ = {s_t / 1e6:.0f} MPa → "
                 f"Kirsch peak 3σ1 − σ2 = {locs['web hole'].sigma_1 / 1e6:.0f} MPa.")
    st.write(f"Average hoop stress (mechanical) {res.sigma_theta_avg / 1e6:.0f} MPa → "
             f"burst speed ratio √(0.8·Su/σθ,avg) = {res.burst_ratio:.2f}.")
    if has_life:
        st.write(f"Cyclic 0.2 % yield (estimated) {cyclic_yield(mat) / 1e6:.0f} MPa. Life: Neuber + "
                 "Smith-Watson-Topper, one 0 → max → 0 cycle per flight, mean-curve crack initiation.")
    else:
        st.info("No strain-life data is used for Inconel 718, so LCF life is not estimated. "
                "Room-temperature properties only.")

with tab3:
    idx = res.mesh.sym_nodes
    r = res.mesh.nodes[idx, 0] * 1e3
    fig, ax = plt.subplots(figsize=(9, 3.4))
    ax.plot(r, res.mechanical.stress[idx, 2] / 1e6, label="σθ mechanical")
    ax.plot(r, res.thermal_only.stress[idx, 2] / 1e6, "--", label="σθ thermal")
    ax.plot(r, res.total.stress[idx, 2] / 1e6, lw=2.5, label="σθ total")
    ax.plot(r, res.total.stress[idx, 0] / 1e6, ":", lw=2, label="σr total")
    ax.set_xlabel("radius r [mm] (mid-plane)")
    ax.set_ylabel("stress [MPa]")
    ax.grid(alpha=0.3)
    ax.legend()
    st.pyplot(fig, width="stretch")
    plt.close(fig)

with tab5:
    st.write("One illustrative flight (start, take-off, climb, cruise, descent, shutdown) with transient, "
             "convective heating. Uses the speed, rim load and geometry from the sidebar; the bore and rim "
             "temperature sliders do not apply here (the flight has its own air temperatures).")
    if st.checkbox("Compute flight cycle", value=False):
        img1, img2, rows, spread, spread_ss = run_flight(params)
        st.metric("Largest metal temperature spread", f"{spread:.0f} K",
                  delta=f"{spread - spread_ss:+.0f} K vs steady take-off", delta_color="off")
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        st.image(img1, width="stretch")
        st.image(img2, width="stretch")

with tab6:
    from dataclasses import replace as _replace
    from axidisc.fracture import TI64_CRACK, assess
    st.write("Damage tolerance: an assumed initial flaw is grown with the Paris law (Ti-6Al-4V, Ritchie et al.) "
             "under one 0 → max → 0 cycle per flight until K_max = K_IC. Stresses come from the disc in the sidebar.")
    c1_, c2_, c3_ = st.columns(3)
    a0_mm = c1_.slider("Initial flaw a0 [mm]", 0.1, 1.0, 0.38, 0.02)
    kic = c2_.slider("Assumed K_IC [MPa√m]", 35, 80, 50, 1)
    rh = c3_.slider("Hole radius [mm]", 2.0, 8.0, 4.0, 0.5)
    biax = st.checkbox("Approximate biaxial correction at the hole (less conservative)", value=False)
    if mat.name.startswith("Ti"):
        st_, sr_ = locs["web hole"].membrane
        dtl_ = assess({"web hole": ("hole", sr_ / 1e6, st_ / 1e6), "bore": ("edge", locs["bore"].sigma_theta / 1e6)},
                      a0=a0_mm / 1e3, data=_replace(TI64_CRACK, K_IC=float(kic)), hole_radius=rh / 1e3, biaxial=biax)
        rows_ = []
        fig, ax = plt.subplots(figsize=(8, 3.2))
        for k, d in dtl_.items():
            g_ = d.growth
            rows_.append({"location": k, "K at a0 [MPa√m]": round(float(g_.K[0]), 1),
                          "critical size [mm]": "already critical" if g_.cycles == 0 else round(g_.a_crit * 1e3, 2),
                          "flights to failure": "no growth (below threshold)" if g_.below_threshold else f"{g_.cycles:,.0f}",
                          "inspection interval (½)": "" if g_.below_threshold else f"{d.inspection_interval:,.0f}",
                          "crack-initiation life": f"{locs[k].lcf.cycles:,.0f}"})
            if len(g_.N) > 1:
                ax.semilogy(g_.N, g_.a * 1e3, label=k)
        ax.set_xlabel("flights")
        ax.set_ylabel("crack length [mm]")
        ax.grid(alpha=0.3, which="both")
        ax.legend()
        st.dataframe(pd.DataFrame(rows_), hide_index=True, width="stretch")
        st.pyplot(fig, width="stretch")
        plt.close(fig)
        st.caption("LEFM with assumed K_IC and initial flaw; notch plasticity, crack closure and crack shape are not modelled.")
    else:
        st.info("Crack growth data are only included for Ti-6Al-4V.")

with tab7:
    from axidisc.shaft import ShaftGeometry, ShaftLoads, analyse_shaft, full_stress, von_mises3, HCF_NO_DEMAND
    st.write("Hollow stepped shaft with a shoulder fillet: axisymmetric FE for thrust, rotation and torque; "
             "rotating bending by the tension Kt (conservative). Ti-6Al-4V.")
    a_, b_, c_ = st.columns(3)
    ri = a_.slider("Bore radius [mm]", 10.0, 40.0, 30.0, 1.0)
    r1 = a_.slider("Small outer radius [mm]", 35.0, 55.0, 45.0, 1.0)
    r2 = a_.slider("Large outer radius [mm]", 50.0, 75.0, 60.0, 1.0)
    rho = b_.slider("Fillet radius [mm]", 1.0, 10.0, 4.0, 0.5)
    torque = b_.slider("Torque [kN·m]", 0.0, 30.0, 15.0, 0.5)
    thrust = b_.slider("Thrust [kN]", 0.0, 150.0, 50.0, 5.0)
    bend = c_.slider("Rotating bending moment [kN·m]", 0.0, 6.0, 2.0, 0.1)
    srpm = c_.slider("Shaft speed [rpm]", 0, 15000, 8000, 250)

    @st.cache_data(max_entries=32, show_spinner="Solving the shaft...")
    def run_shaft(p):
        g_ = ShaftGeometry(ri=p[0], r1=p[1], r2=p[2], rho=p[3])
        r_ = analyse_shaft(g_, ShaftLoads(F=p[5], T=p[4], M=p[6], rpm=p[7]))
        S_ = full_stress(r_.s_axial, r_.t_torsion)
        return r_, von_mises3(S_)

    try:
        sres, svm = run_shaft((ri / 1e3, r1 / 1e3, r2 / 1e3, rho / 1e3, torque * 1e3, thrust * 1e3, bend * 1e3, float(srpm)))
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Kt axial", f"{sres.Kt_axial:.2f}")
        m2.metric("Kt torsion", f"{sres.Kt_torsion:.2f}")
        if sres.hcf_state == HCF_NO_DEMAND:
            m3.metric("Goodman safety factor", "no demand", delta="no fatigue load", delta_color="off",
                      help="Bending, thrust and torque are all zero, so there is no high-cycle fatigue demand to assess.")
        else:
            m3.metric("Goodman safety factor", sres.hcf_text(),
                      delta="OK" if sres.hcf_safety >= 1.5 else "low", delta_color="normal" if sres.hcf_safety >= 1.5 else "inverse")
        m4.metric("Peak von Mises", f"{sres.peak_vm / 1e6:.0f} MPa")
        msh = sres.mesh
        from axidisc.plots import _SPLIT
        import matplotlib.tri as mtri
        tris = np.array([[e[i] for i in t_] for e in msh.elems for t_ in _SPLIT])
        z_, r_ = msh.nodes[:, 1] * 1e3, msh.nodes[:, 0] * 1e3
        n_ = len(z_)
        tri_ = mtri.Triangulation(np.r_[z_, z_], np.r_[r_, -r_], np.r_[tris, tris[:, ::-1] + n_])
        fig, ax = plt.subplots(figsize=(10, 3.4))
        cs = ax.tricontourf(tri_, np.r_[svm, svm] / 1e6, levels=24, cmap="viridis")
        fig.colorbar(cs, ax=ax, label="von Mises [MPa]")
        ax.set_aspect("equal")
        ax.set_xlabel("axial z [mm]")
        ax.set_ylabel("radius r [mm]")
        st.pyplot(fig, width="stretch")
        plt.close(fig)
        st.caption(f"Nominal stresses (small section): axial {sres.nominal['axial_MPa']:.0f} MPa, torsion "
                   f"{sres.nominal['torsion_MPa']:.0f} MPa, bending {sres.nominal['bending_MPa']:.0f} MPa. "
                   f"Endurance strength {sres.Se / 1e6:.0f} MPa (10⁷ cycles). Flight-cycle LCF: "
                   f"{'runout' if sres.lcf.cycles >= 1e7 else f'{sres.lcf.cycles:,.0f} cycles'}.")
    except (AssertionError, ValueError) as e:
        st.error(f"Invalid shaft dimensions (radii must increase, fillet must fit): {e}")

with tab8:
    st.write("Monte Carlo on the disc in the sidebar: scatter in speed, blade load, temperatures, web thickness, "
             "strength and material life (assumed distributions). Ti-6Al-4V only.")
    nsamp = st.select_slider("Samples", options=[20_000, 50_000, 100_000, 200_000], value=50_000)
    if mat.name.startswith("Ti") and st.checkbox("Run Monte Carlo", value=False):
        @st.cache_data(max_entries=8, show_spinner="Running Monte Carlo...")
        def run_mc(p, n):
            from axidisc.probabilistic import monte_carlo
            geom = g0.with_(a=p["a"], w_hub=p["w_hub"], w_web=p["w_web"], w_rim=p["w_rim"], R_fillet=p["r_f"])
            op_ = OperatingPoint(rpm=p["rpm"], T_bore=p["t_bore"], T_rim=p["t_rim"], p_rim=p["p_rim"], r_hole=p["r_hole"])
            mc_ = monte_carlo(n=n, geom=geom, op=op_)
            import io
            from axidisc import plots as _pl
            b = io.BytesIO()
            _pl.mc_plots(mc_, b)
            return (b.getvalue(), mc_.quantile(0.5), mc_.quantile(0.01), mc_.quantile(0.001), mc_.life_median_det,
                    float(np.quantile(mc_.burst_ratio, 0.001)), mc_.critical_share)

        try:
            img_, med, b1, b01, det, bq, share = run_mc(params, nsamp)
            q1, q2, q3, q4 = st.columns(4)
            q1.metric("Deterministic life", f"{det:,.0f}")
            q2.metric("Median life", f"{med:,.0f}")
            q3.metric("1-in-1000 life", f"{b01:,.0f}", delta=f"÷{med / b01:.1f} vs median", delta_color="off")
            q4.metric("Burst ratio, 1-in-1000", f"{bq:.2f}")
            st.image(img_, width="stretch")
            st.caption("Governing location share: " + ", ".join(f"{k} {100 * v:.0f} %" for k, v in share.items()))
        except (AssertionError, ValueError) as e:
            st.error(f"Geometry outside the valid range for the ±0.3 mm web tolerance: {e}")

with tab4:
    st.markdown("""
**What is solved:** steady heat conduction, then linear thermo-elastic stress from rotation,
the rim (blade) load and the temperature field, on the half meridional section with 8-node
axisymmetric elements. Thermal and mechanical results are superposed.

**Post-processing:** maximum principal stress at bore and fillets; Kirsch estimate at the axial
web holes; burst speed ratio by the average hoop stress method (η = 0.8 assumed); LCF crack
initiation with Neuber and Smith-Watson-Topper, strain-life constants from the Uniform Material Law.

**Verification:** 7 closed-form benchmarks in the test suite (rotating disc, rim load, thermal
stress, Lamé cylinder, conduction, equilibrium, convergence order), errors below 0.2 %.

**Limitations:** steady temperatures only (no start-up transients), temperature-independent
properties, estimated fatigue constants, mean-curve lives without scatter factors, holes by an
analytical factor rather than 3D FE. Illustrative geometry, not any specific engine.
""")
