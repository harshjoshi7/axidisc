"""Cross-check the design point against CalculiX. Needs the ccx executable:
set CCX to its path, or pass --ccx. Writes results/calculix_check.json and a figure.
The CalculiX input decks are written to results/calculix/ for inspection.

CalculiX runs in a temporary folder. Only after it has succeeded are the two input decks copied
to <out>/calculix/ and calculix_check.json and the figure written, so a failed run leaves the
previous results untouched and no other file in <out>/calculix/ is ever removed.
--out writes somewhere else (default: results/, the tracked reference)."""
import argparse
import json
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from axidisc.analysis import OperatingPoint, analyse  # noqa: E402
from axidisc.calculix import cross_check  # noqa: E402
from axidisc.materials import TI64  # noqa: E402
from axidisc.transient import _principal_max, _von_mises  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ccx", default=None)
    ap.add_argument("--out", default=str(ROOT / "results"), help="output folder (default results/)")
    args = ap.parse_args()
    out_dir = Path(args.out)
    res = analyse()
    m, a = res.mesh, res.total.stress
    with tempfile.TemporaryDirectory(prefix="axidisc_ccx_") as tmp:
        work = Path(tmp)
        T, U, S = cross_check(m, TI64, OperatingPoint(), work, args.ccx)   # raises on any solver failure
        decks = out_dir / "calculix"
        decks.mkdir(parents=True, exist_ok=True)
        for name in ("disc_thermal.inp", "disc_static.inp"):            # keep the input decks for inspection
            shutil.copy2(work / name, decks / name)

    rows = {}
    for name, loc in res.locations.items():
        if name == "web hole":  # analytical post-processing, identical by construction
            continue
        j = int(np.argmin(np.hypot(m.nodes[:, 0] - loc.r, m.nodes[:, 1] - loc.z)))
        rows[name] = {"axidisc_s1_MPa": float(_principal_max(a[j]) / 1e6),
                      "calculix_s1_MPa": float(_principal_max(S[j]) / 1e6)}
        rows[name]["diff_pct"] = 100 * (rows[name]["calculix_s1_MPa"] / rows[name]["axidisc_s1_MPa"] - 1)
    rim = m.rim_nodes
    vm_a, vm_c = _von_mises(a), _von_mises(S)
    d = np.abs(a - S).max(axis=1)
    worst = int(np.argmax(d))
    out = {
        "locations": rows,
        "max_von_mises_MPa": {"axidisc": float(vm_a.max() / 1e6), "calculix": float(vm_c.max() / 1e6)},
        "rim_radial_growth_mm": {"axidisc": float(res.total.u[rim, 0].max() * 1e3),
                                 "calculix": float(U[rim, 0].max() * 1e3)},
        "temperature_max_abs_diff_K": float(np.abs(T - res.T).max()),
        "stress_rms_diff_pct_of_peak": float(100 * np.sqrt(np.mean((a - S) ** 2)) / np.abs(a).max()),
        "worst_node": {"r_mm": float(m.nodes[worst, 0] * 1e3), "z_mm": float(m.nodes[worst, 1] * 1e3),
                       "max_component_diff_MPa": float(d[worst] / 1e6)},
        "calculix_version": "2.24 (conda-forge build)",
        "element": "CAX8",
    }
    (out_dir / "calculix_check.json").write_text(json.dumps(out, indent=2))

    # figure: upper-surface max principal stress along the radius, both codes
    top = m.top_order
    r = m.nodes[top, 0] * 1e3
    fig, ax = plt.subplots(figsize=(6.4, 2.8))
    ax.plot(r, _principal_max(a[top]) / 1e6, "k-", label="AxiDisc")
    ax.plot(r[::4], _principal_max(S[top][::4]) / 1e6, "o", mfc="none", mec="tab:red", ms=4, label="CalculiX 2.24 (CAX8)")
    ax.set_xlabel("radius r [mm] (along the upper surface)")
    ax.set_ylabel("$\\sigma_1$ [MPa]")
    ax.set_title("Independent cross-check: surface stress, design point", fontsize=9)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    (out_dir / "figures").mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / "figures" / "calculix_check.png", dpi=200, bbox_inches="tight")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
