"""Figures for the technical report (matplotlib, black-and-white friendly where possible)."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.tri as mtri  # noqa: E402
import numpy as np  # noqa: E402

plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.alpha": 0.3,
                     "savefig.dpi": 200, "savefig.bbox": "tight", "figure.dpi": 100})

_SPLIT = [(0, 4, 7), (1, 5, 4), (2, 6, 5), (3, 7, 6), (4, 5, 7), (5, 6, 7)]


def _triangulation(mesh, mirror=True):
    tris = np.array([[e[i] for i in t] for e in mesh.elems for t in _SPLIT])
    r, z = mesh.nodes[:, 0] * 1e3, mesh.nodes[:, 1] * 1e3
    if not mirror:
        return mtri.Triangulation(r, z, tris), None
    n = len(r)
    tri = mtri.Triangulation(np.r_[r, r], np.r_[z, -z], np.r_[tris, tris[:, ::-1] + n])
    return tri, n


def contour(mesh, values, title, label, path, cmap="viridis", mark=None, vsym=False):
    tri, n = _triangulation(mesh)
    v = np.r_[values, values]
    fig, ax = plt.subplots(figsize=(7.0, 2.6))
    if vsym:  # diverging map centred on zero, so blue really means compression
        m = np.abs(v).max()
        levels = np.linspace(-m, m, 25)
    else:
        levels = 24
    cs = ax.tricontourf(tri, v, levels=levels, cmap=cmap)
    fig.colorbar(cs, ax=ax, label=label, shrink=0.9)
    ax.set_aspect("equal")
    ax.set_xlabel("radius r [mm]")
    ax.set_ylabel("axial z [mm]")
    ax.set_title(title)
    ax.grid(False)
    if mark:
        for name, (r, z) in mark.items():
            ax.plot(r * 1e3, z * 1e3, "kx", ms=7, mew=1.5)
            ax.annotate(name, (r * 1e3, z * 1e3), xytext=(4, 6), textcoords="offset points", fontsize=8)
    fig.savefig(path)
    plt.close(fig)


def mesh_plot(mesh, path, zoom=None):
    fig, ax = plt.subplots(figsize=(7.0, 2.4) if zoom is None else (4.0, 3.0))
    for e in mesh.elems:
        loop = [e[0], e[4], e[1], e[5], e[2], e[6], e[3], e[7], e[0]]
        ax.plot(mesh.nodes[loop, 0] * 1e3, mesh.nodes[loop, 1] * 1e3, "k-", lw=0.3)
    ax.set_aspect("equal")
    ax.set_xlabel("radius r [mm]")
    ax.set_ylabel("axial z [mm]")
    ax.grid(False)
    if zoom:
        ax.set_xlim(*zoom[0]); ax.set_ylim(*zoom[1])
        ax.set_title("Mesh refinement at the hub fillet")
    else:
        ax.set_title(f"Half meridional section: {len(mesh.elems)} Q8 elements, {len(mesh.nodes)} nodes")
    fig.savefig(path)
    plt.close(fig)


def verification_plot(r, fe, ref, ylabel, title, path):
    fig, ax = plt.subplots(figsize=(3.4, 2.6))
    ax.plot(r * 1e3, ref / 1e6, "k-", label="closed form")
    ax.plot(r[::3] * 1e3, fe[::3] / 1e6, "o", mfc="none", mec="k", ms=4, label="AxiDisc FE")
    ax.set_xlabel("radius r [mm]")
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=9)
    ax.legend(fontsize=8)
    fig.savefig(path)
    plt.close(fig)


def convergence_plot(rows, path):
    fig, ax = plt.subplots(figsize=(3.6, 2.6))
    el = [r["elements"] for r in rows]
    s = [r["hub_fillet_s1_MPa"] for r in rows]
    ax.semilogx(el, s, "ko-")
    ax.set_xticks(el, [str(e) for e in el])
    ax.minorticks_off()
    for x, y, r in zip(el, s, rows):
        ax.annotate(f"{r['h_fine_mm']:.1f} mm", (x, y), xytext=(3, -10), textcoords="offset points", fontsize=7)
    ax.set_xlabel("number of elements")
    ax.set_ylabel("hub fillet $\\sigma_1$ [MPa]")
    ax.set_title("Mesh convergence at the hub fillet", fontsize=9)
    fig.savefig(path)
    plt.close(fig)


def tornado(base, rows, output, path, log=False, title=None):
    b = base[output]
    data = []
    for r in rows:
        lo, hi = r["at_low"][output], r["at_high"][output]
        if log:
            lo, hi, bb = np.log10(lo), np.log10(hi), np.log10(b)
            data.append((r["parameter"], 100 * (10 ** (lo - bb) - 1), 100 * (10 ** (hi - bb) - 1)))
        else:
            data.append((r["parameter"], 100 * (lo / b - 1), 100 * (hi / b - 1)))
    data.sort(key=lambda d: max(abs(d[1]), abs(d[2])))
    fig, ax = plt.subplots(figsize=(5.0, 2.8))
    y = np.arange(len(data))
    ax.barh(y, [d[1] for d in data], color="0.75", edgecolor="k", label="parameter at low bound")
    ax.barh(y, [d[2] for d in data], color="0.35", edgecolor="k", label="parameter at high bound")
    ax.set_yticks(y, [d[0] for d in data])
    ax.axvline(0, color="k", lw=0.8)
    ax.set_xlabel(f"change in {output} [%]")
    ax.set_title(title or f"One-at-a-time sensitivity: {output}", fontsize=9)
    ax.legend(fontsize=7, loc="lower right")
    fig.savefig(path)
    plt.close(fig)


def spearman_plot(lhs, path):
    rho = lhs["spearman"]
    names, outs = lhs["names"], lhs["outputs"]
    fig, ax = plt.subplots(figsize=(6.4, 3.0))
    im = ax.imshow(rho, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
    ax.set_xticks(range(len(outs)), outs, rotation=15, ha="right")
    ax.set_yticks(range(len(names)), names)
    for i in range(rho.shape[0]):
        for j in range(rho.shape[1]):
            ax.text(j, i, f"{rho[i, j]:+.2f}", ha="center", va="center", fontsize=8,
                    color="w" if abs(rho[i, j]) > 0.6 else "k")
    ax.grid(False)
    fig.colorbar(im, ax=ax, label="Spearman rank correlation")
    ax.set_title(f"Global sensitivity, Latin hypercube, {len(lhs['X'])} designs", fontsize=9)
    fig.savefig(path)
    plt.close(fig)


def bore_to_rim(res, path):
    """Mid-plane radial distributions of temperature and stresses."""
    m = res.mesh
    idx = m.sym_nodes
    r = m.nodes[idx, 0] * 1e3
    fig, ax = plt.subplots(figsize=(5.0, 2.8))
    ax.plot(r, res.mechanical.stress[idx, 2] / 1e6, "k-", label="$\\sigma_\\theta$ mechanical")
    ax.plot(r, res.thermal_only.stress[idx, 2] / 1e6, "k--", label="$\\sigma_\\theta$ thermal")
    ax.plot(r, res.total.stress[idx, 2] / 1e6, "k-", lw=2.2, label="$\\sigma_\\theta$ total")
    ax.plot(r, res.total.stress[idx, 0] / 1e6, "k:", label="$\\sigma_r$ total")
    ax.set_xlabel("radius r [mm] (mid-plane z = 0)")
    ax.set_ylabel("stress [MPa]")
    ax2 = ax.twinx()
    ax2.plot(r, res.T[idx], color="tab:red", lw=1)
    ax2.set_ylabel("temperature [degC]", color="tab:red")
    ax2.grid(False)
    ax.legend(fontsize=7, loc="upper right")
    ax.set_title("Mid-plane stress and temperature, bore to rim", fontsize=9)
    fig.savefig(path)
    plt.close(fig)


def speed_sweep(rows, path):
    fig, ax = plt.subplots(figsize=(3.6, 2.6))
    rpm = [r["rpm"] for r in rows]
    ax.semilogy(rpm, [r["life"] for r in rows], "ko-")
    ax.set_xlabel("max speed [rpm]")
    ax.set_ylabel("critical life [cycles]")
    ax.set_title("Estimated life vs. speed", fontsize=9)
    fig.savefig(path)
    plt.close(fig)


LOC_STYLE = {"web hole": ("k", "-"), "hub fillet": ("tab:blue", "-"), "rim fillet": ("tab:green", "-"),
             "bore": ("tab:orange", "-")}


def _phases(ax, mission, ymax=None):
    for k, (t0, t1, name) in enumerate(mission.phases):
        if k % 2 == 0:
            ax.axvspan(t0 / 60, t1 / 60, color="0.93", lw=0)


def mission_overview(m, mission, path):
    """Speed and air temperatures, metal temperature spread, and sigma_1 histories."""
    t = m.time / 60
    fig, axs = plt.subplots(3, 1, figsize=(7.0, 6.6), sharex=True)
    ax = axs[0]
    _phases(ax, mission)
    ax.plot(t, m.T_rim_gas, color="tab:red", label="rim gas")
    ax.plot(t, m.T_bore_air, color="tab:blue", label="bore air")
    ax.set_ylabel("air temperature [°C]")
    ax2 = ax.twinx()
    ax2.plot(t, 100 * m.speed, "k--", lw=1, label="speed")
    ax2.set_ylabel("speed [% of max]")
    ax2.grid(False)
    ax.legend(loc="upper right", fontsize=7)
    for t0, t1, name in mission.phases:
        if t1 - t0 > 400:
            ax.text((t0 + t1) / 120, ax.get_ylim()[1] * 0.92, name, ha="center", fontsize=7, color="0.3")
    ax.set_title("Illustrative flight cycle", fontsize=9)

    ax = axs[1]
    _phases(ax, mission)
    for k, col in (("bore", "tab:blue"), ("hub fillet", "tab:purple"), ("rim fillet", "tab:red")):
        ax.plot(t, m.T_nodes[k], color=col, label=k)
    ax.plot(t, m.T_spread, "k-", lw=1.8, label="spread (max − min)")
    ax.set_ylabel("metal temperature [°C]")
    ax.legend(fontsize=7, ncol=2, loc="upper right")

    ax = axs[2]
    _phases(ax, mission)
    for k, h in m.histories.items():
        c, ls = LOC_STYLE.get(k, ("0.5", "-"))
        ax.plot(t, h / 1e6, color=c, ls=ls, label=k)
        ax.axhline(m.steady_takeoff[k] / 1e6, color=c, ls=":", lw=1)
    ax.set_ylabel("$\\sigma_1$ [MPa]")
    ax.set_xlabel("time [min]   (dotted: take-off held to thermal steady state)")
    ax.legend(fontsize=7, ncol=4, loc="upper right")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def thermal_transient(m, mission, path):
    t = m.time / 60
    fig, ax = plt.subplots(figsize=(7.0, 2.6))
    _phases(ax, mission)
    for k, h in m.thermal_histories.items():
        c, _ = LOC_STYLE.get(k, ("0.5", "-"))
        ax.plot(t, h / 1e6, color=c, label=k)
        ax.axhline(m.steady_thermal[k] / 1e6, color=c, ls=":", lw=1)
    ax.axhline(0, color="k", lw=0.6)
    ax.set_xlabel("time [min]")
    ax.set_ylabel("thermal-only $\\sigma_1$ [MPa]")
    ax.set_title("Thermal part of the stress (dotted: steady take-off)", fontsize=9)
    ax.legend(fontsize=7, ncol=4)
    fig.savefig(path)
    plt.close(fig)


def crack_growth(dt, kic, path, extra=None):
    """Crack length against flights for each location (log scale)."""
    fig, ax = plt.subplots(figsize=(5.6, 3.0))
    cols = {"web hole": "k", "bore": "tab:orange"}
    for k, d in dt.items():
        g = d.growth
        if g.below_threshold or len(g.N) < 2:
            continue
        ax.semilogy(g.N, g.a * 1e3, color=cols.get(k, "0.4"), label=f"{k}: {g.cycles:,.0f} flights to a_c = {g.a_crit*1e3:.2f} mm")
        ax.plot(g.N[-1], g.a[-1] * 1e3, "o", color=cols.get(k, "0.4"))
    if extra:
        for lab, g, ls in extra:
            ax.semilogy(g.N, g.a * 1e3, color="k", ls=ls, lw=1, label=lab)
    ax.set_xlabel("flights (0 -> max -> 0 cycles)")
    ax.set_ylabel("crack length a [mm]")
    ax.set_title(f"Crack growth from a 0.38 mm flaw to K_max = K_IC ({kic:.0f} MPa√m)", fontsize=9)
    ax.legend(fontsize=7)
    fig.savefig(path)
    plt.close(fig)


def dt_sensitivity(rows_w, rows_k, path):
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.6))
    axs[0].semilogy([r[0] for r in rows_w], [r[1] for r in rows_w], "ko-")
    axs[0].set_xlabel("web half-width [mm]")
    axs[0].set_ylabel("web hole crack growth [flights]")
    axs[1].semilogy([r[0] for r in rows_k], [r[1] for r in rows_k], "ko-", label="web hole")
    axs[1].semilogy([r[0] for r in rows_k], [r[2] for r in rows_k], "s--", color="tab:orange", label="bore")
    axs[1].set_xlabel("assumed K_IC [MPa√m]")
    axs[1].legend(fontsize=7)
    for a in axs:
        a.grid(alpha=0.3, which="both")
    fig.suptitle("Damage tolerance sensitivity", fontsize=9)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def shaft_contour(res, values, label, path, title):
    m = res.mesh
    tris = np.array([[e[i] for i in t] for e in m.elems for t in _SPLIT])
    z, r = m.nodes[:, 1] * 1e3, m.nodes[:, 0] * 1e3
    n = len(z)
    tri = mtri.Triangulation(np.r_[z, z], np.r_[r, -r], np.r_[tris, tris[:, ::-1] + n])
    fig, ax = plt.subplots(figsize=(7.0, 2.8))
    cs = ax.tricontourf(tri, np.r_[values, values], levels=24, cmap="viridis")
    fig.colorbar(cs, ax=ax, label=label, shrink=0.9)
    j = res.fillet_node
    ax.plot(z[j], r[j], "kx", ms=8, mew=1.6)
    ax.annotate("fillet", (z[j], r[j]), xytext=(4, 6), textcoords="offset points", fontsize=8)
    ax.set_aspect("equal")
    ax.set_xlabel("axial z [mm]")
    ax.set_ylabel("radius r [mm]")
    ax.set_title(title, fontsize=9)
    ax.grid(False)
    fig.savefig(path)
    plt.close(fig)


def shaft_kt(rows, d_mm, path):
    fig, ax = plt.subplots(figsize=(4.2, 2.8))
    x = [r["rho_mm"] / d_mm for r in rows]
    ax.plot(x, [r["Kt_axial"] for r in rows], "ko-", label="axial (also used for bending)")
    ax.plot(x, [r["Kt_torsion"] for r in rows], "s--", color="tab:blue", label="torsion")
    ax.set_xlabel("fillet radius / small outer diameter, ρ/d")
    ax.set_ylabel("stress concentration factor")
    ax.set_title("Shoulder fillet Kt from FE", fontsize=9)
    ax.legend(fontsize=7)
    fig.savefig(path)
    plt.close(fig)


def mc_plots(mc, path):
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.9), gridspec_kw={"width_ratios": [1.2, 1]})
    ax = axs[0]
    lg = np.log10(mc.life)
    ax.hist(lg, bins=80, color="0.6", edgecolor="0.4", lw=0.3)
    for q, lab, ls in ((0.5, "median", "-"), (0.01, "1 in 100", "--"), (0.001, "1 in 1000", ":")):
        v = np.log10(mc.quantile(q))
        ax.axvline(v, color="k", ls=ls, lw=1.2, label=f"{lab}: {10**v:,.0f}")
    ax.axvline(np.log10(mc.life_median_det), color="tab:red", lw=1, label=f"deterministic: {mc.life_median_det:,.0f}")
    ax.set_xlabel("log10 crack-initiation life [flights]")
    ax.set_ylabel("samples")
    ax.legend(fontsize=7)
    ax = axs[1]
    names = list(mc.spearman)
    v = np.array([mc.spearman[k][0] for k in names])
    order = np.argsort(np.abs(v))
    ax.barh(np.arange(len(names)), v[order], color="0.5", edgecolor="k")
    ax.set_yticks(np.arange(len(names)), [names[i] for i in order], fontsize=7)
    ax.axvline(0, color="k", lw=0.6)
    ax.set_xlabel("Spearman correlation with log life")
    fig.suptitle(f"Monte Carlo, {len(mc.life):,} samples", fontsize=9)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
