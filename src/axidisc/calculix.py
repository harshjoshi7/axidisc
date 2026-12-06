"""Independent cross-check with CalculiX (ccx), an open-source FE solver (www.dhondt.de).

The AxiDisc mesh is exported as CalculiX CAX8 axisymmetric elements (x = r, y = z axial,
z = hoop). Two jobs are run with CalculiX's own solvers:
  1. steady heat transfer with the same prescribed bore and rim temperatures;
  2. static analysis with CENTRIF body load, rim traction (negative pressure on face 2 of
     the rim elements) and the CalculiX temperatures from job 1 (read back from the .frd).
CalculiX models one radian of the ring for CAX elements; distributed loads need no scaling.

The ccx executable is found from the CCX environment variable or on PATH.
"""
from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import numpy as np

from .analysis import OperatingPoint
from .geometry import Mesh
from .materials import Material


def _nodes_block(mesh):
    return "".join(f"{i + 1}, {r:.12e}, {z:.12e}\n" for i, (r, z) in enumerate(mesh.nodes))


def _elems_block(mesh):
    return "".join(f"{e + 1}, " + ", ".join(str(n + 1) for n in conn) + "\n"
                   for e, conn in enumerate(mesh.elems))


def _nset(name, ids):
    ids = [str(i + 1) for i in ids]
    lines = [", ".join(ids[k:k + 12]) for k in range(0, len(ids), 12)]
    return f"*NSET, NSET={name}\n" + "\n".join(lines) + "\n"


def _rim_elements(mesh):
    rim = set(mesh.rim_nodes.tolist())
    return [e for e, conn in enumerate(mesh.elems) if conn[1] in rim and conn[2] in rim]


def _material(mat, T_ref):
    return (f"*MATERIAL, NAME=M\n*ELASTIC\n{mat.E:.6e}, {mat.nu}\n*DENSITY\n{mat.rho}\n"
            f"*EXPANSION, ZERO={T_ref}\n{mat.alpha:.6e}\n*CONDUCTIVITY\n{mat.k}\n"
            f"*SPECIFIC HEAT\n{mat.cp}\n")


def write_thermal(mesh: Mesh, mat: Material, op: OperatingPoint, path: Path):
    s = ["*HEADING\nAxiDisc cross-check: steady heat transfer\n",
         "*NODE, NSET=Nall\n", _nodes_block(mesh),
         "*ELEMENT, TYPE=CAX8, ELSET=Eall\n", _elems_block(mesh),
         _nset("BORE", mesh.bore_nodes), _nset("RIM", mesh.rim_nodes),
         _material(mat, op.T_ref),
         "*SOLID SECTION, ELSET=Eall, MATERIAL=M\n",
         f"*INITIAL CONDITIONS, TYPE=TEMPERATURE\nNall, {op.T_ref}\n",
         "*STEP\n*HEAT TRANSFER, STEADY STATE\n1., 1.\n",
         f"*BOUNDARY\nBORE, 11, 11, {op.T_bore}\nRIM, 11, 11, {op.T_rim}\n",
         "*NODE FILE\nNT\n*END STEP\n"]
    path.write_text("".join(s))


def write_static(mesh: Mesh, mat: Material, op: OperatingPoint, T: np.ndarray, path: Path):
    rim_el = _rim_elements(mesh)
    temps = "".join(f"{i + 1}, {t:.8f}\n" for i, t in enumerate(T))
    s = ["*HEADING\nAxiDisc cross-check: speed + rim load + thermal\n",
         "*NODE, NSET=Nall\n", _nodes_block(mesh),
         "*ELEMENT, TYPE=CAX8, ELSET=Eall\n", _elems_block(mesh),
         _nset("SYM", mesh.sym_nodes),
         _material(mat, op.T_ref),
         "*SOLID SECTION, ELSET=Eall, MATERIAL=M\n",
         f"*INITIAL CONDITIONS, TYPE=TEMPERATURE\nNall, {op.T_ref}\n",
         "*STEP\n*STATIC\n",
         "*BOUNDARY\nSYM, 2, 2, 0.\n",
         f"*DLOAD\nEall, CENTRIF, {op.omega**2:.10e}, 0., 0., 0., 0., 1., 0.\n",
         "*DLOAD\n" + "".join(f"{e + 1}, P2, {-op.p_rim:.6e}\n" for e in rim_el),
         "*TEMPERATURE\n" + temps,
         "*NODE FILE\nU\n*EL FILE\nS\n*END STEP\n"]
    path.write_text("".join(s))


def find_ccx(ccx: str | None = None) -> str:
    exe = ccx or os.environ.get("CCX") or shutil.which("ccx")
    if not exe or not Path(exe).exists():
        raise FileNotFoundError("CalculiX ccx not found: set the CCX environment variable")
    return exe


def run(job: Path, ccx: str | None = None, threads: int = 4) -> subprocess.CompletedProcess:
    exe = find_ccx(ccx)
    env = dict(os.environ, OMP_NUM_THREADS=str(threads), CCX_NPROC_EQUATION_SOLVER=str(threads))
    lib = Path(exe).parent.parent  # conda layout: Library/bin/ccx.exe, DLLs in bin and mingw-w64/bin
    env["PATH"] = os.pathsep.join([str(lib / "bin"), str(lib / "mingw-w64" / "bin"), env.get("PATH", "")])
    out = subprocess.run([exe, "-i", job.stem], cwd=job.parent, env=env, capture_output=True, text=True,
                         timeout=600)
    if not (job.parent / f"{job.stem}.frd").exists():
        raise RuntimeError(f"CalculiX failed:\n{out.stdout[-2000:]}\n{out.stderr[-2000:]}")
    return out


def read_frd(path: Path, block: str, n_nodes: int, ncomp: int) -> np.ndarray:
    """Read the last nodal result block named `block` (e.g. NDTEMP, DISP, STRESS) from an
    ASCII .frd file. Values use the fixed format: code(3) node(10) values(12 each)."""
    out = np.full((n_nodes, ncomp), np.nan)
    lines = path.read_text().splitlines()
    starts = [i for i, l in enumerate(lines) if l.startswith(" -4") and l.split()[1] == block]
    if not starts:
        raise ValueError(f"block {block} not in {path}")
    i = starts[-1] + 1
    while not lines[i].startswith(" -1"):
        i += 1
    while lines[i].startswith(" -1"):
        l = lines[i]
        node = int(l[3:13])
        vals = [float(l[13 + 12 * k:25 + 12 * k]) for k in range(ncomp)]
        out[node - 1] = vals
        i += 1
    return out


def cross_check(mesh: Mesh, mat: Material, op: OperatingPoint, workdir: Path, ccx: str | None = None):
    """Run both CalculiX jobs; return temperatures, displacements (u_r, u_z) and stresses
    (sigma_r, sigma_z, sigma_theta, tau_rz) at the nodes."""
    workdir.mkdir(parents=True, exist_ok=True)
    n = len(mesh.nodes)
    th = workdir / "disc_thermal.inp"
    write_thermal(mesh, mat, op, th)
    run(th, ccx)
    T = read_frd(workdir / "disc_thermal.frd", "NDTEMP", n, 1)[:, 0]
    st = workdir / "disc_static.inp"
    write_static(mesh, mat, op, T, st)
    run(st, ccx)
    U = read_frd(workdir / "disc_static.frd", "DISP", n, 3)[:, :2]
    S6 = read_frd(workdir / "disc_static.frd", "STRESS", n, 6)  # SXX SYY SZZ SXY SYZ SZX
    S = np.c_[S6[:, 0], S6[:, 1], S6[:, 2], S6[:, 3]]
    return T, U, S
