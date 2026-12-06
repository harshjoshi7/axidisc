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

tab1, tab2, tab3, tab5, tab4 = st.tabs(["Contours", "Critical locations", "Bore to rim", "Flight cycle", "About"])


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
