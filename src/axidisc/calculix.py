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


class CalculixError(RuntimeError):
    """CalculiX did not finish this job cleanly (failed, timed out, or left no complete output)."""


def _frd_complete(path: Path) -> bool:
    """An .frd that CalculiX finished writing ends with the ' 9999' end-of-file record."""
    with open(path, "rb") as f:
        f.seek(0, os.SEEK_END)
        f.seek(max(0, f.tell() - 256))
        tail = f.read().decode("ascii", "replace").rstrip().splitlines()
    return bool(tail) and tail[-1].strip() == "9999"


def run(job: Path, ccx: str | None = None, threads: int = 4, timeout: float = 600) -> subprocess.CompletedProcess:
    """Run CalculiX on job.inp in its folder. Succeeds only if ccx exits with code 0, reports no
    *ERROR, and writes a complete .frd for this run: an .frd left by an earlier run is deleted
    first, so it can never be read as this job's result."""
    job = Path(job)
    exe = find_ccx(ccx)
    env = dict(os.environ, OMP_NUM_THREADS=str(threads), CCX_NPROC_EQUATION_SOLVER=str(threads))
    lib = Path(exe).parent.parent  # conda layout: Library/bin/ccx.exe, DLLs in bin and mingw-w64/bin
    env["PATH"] = os.pathsep.join([str(lib / "bin"), str(lib / "mingw-w64" / "bin"), env.get("PATH", "")])
    frd = job.parent / f"{job.stem}.frd"
    for old in (frd, job.parent / f"{job.stem}.dat", job.parent / f"{job.stem}.sta"):
        if old.exists():
            old.unlink()
    try:
        out = subprocess.run([exe, "-i", job.stem], cwd=job.parent, env=env, capture_output=True, text=True,
                             timeout=timeout)
    except subprocess.TimeoutExpired as e:
        raise CalculixError(f"CalculiX timed out after {timeout:g} s on {job.name}") from e
    tail = f"\n{(out.stdout or '')[-2000:]}\n{(out.stderr or '')[-2000:]}"
    if out.returncode != 0:
        raise CalculixError(f"CalculiX exited with code {out.returncode} on {job.name}:{tail}")
    if "*ERROR" in (out.stdout or "") or "*ERROR" in (out.stderr or ""):
        raise CalculixError(f"CalculiX reported an error on {job.name}:{tail}")
    if not frd.exists():
        raise CalculixError(f"CalculiX wrote no result file for {job.name}:{tail}")
    if not _frd_complete(frd):
        raise CalculixError(f"CalculiX result file {frd.name} is incomplete (no end record):{tail}")
    return out


def read_frd(path: Path, block: str, n_nodes: int, ncomp: int) -> np.ndarray:
    """Read the last nodal result block named `block` (e.g. NDTEMP, DISP, STRESS) from an
    ASCII .frd file. Values use the fixed format: code(3) node(10) values(12 each).

    The block must be complete and consistent: it must declare at least `ncomp` components,
    end with a ' -3' record, give every node 1..n_nodes exactly once, and hold finite numbers.
    Anything else (truncated, malformed, duplicate or missing nodes) raises ValueError rather
    than returning NaN-filled or partial results."""
    path = Path(path)
    out = np.full((n_nodes, ncomp), np.nan)
    lines = path.read_text().splitlines()
    starts = [i for i, l in enumerate(lines) if l.startswith(" -4") and len(l.split()) > 1 and l.split()[1] == block]
    if not starts:
        raise ValueError(f"block {block} not in {path}")
    head = lines[starts[-1]].split()
    try:
        declared = int(head[2])
    except (IndexError, ValueError):
        raise ValueError(f"{path.name}: malformed header for block {block}: {lines[starts[-1]]!r}") from None
    if declared < ncomp:
        raise ValueError(f"{path.name}: block {block} has {declared} components, {ncomp} requested")
    seen = np.zeros(n_nodes, dtype=bool)
    i = starts[-1] + 1
    ended = False
    while i < len(lines):
        l = lines[i]
        if l.startswith(" -3"):
            ended = True
            break
        if l.startswith(" -1"):
            try:
                node = int(l[3:13])
                vals = [float(l[13 + 12 * k:25 + 12 * k]) for k in range(ncomp)]
            except ValueError:
                raise ValueError(f"{path.name}: malformed {block} record at line {i + 1}: {l!r}") from None
            if not 1 <= node <= n_nodes:
                raise ValueError(f"{path.name}: {block} node {node} outside 1..{n_nodes}")
            if seen[node - 1]:
                raise ValueError(f"{path.name}: {block} node {node} appears twice")
            seen[node - 1] = True
            out[node - 1] = vals
        elif not l.startswith(" -5") and not l.startswith(" -2"):
            raise ValueError(f"{path.name}: block {block} is truncated or malformed (unexpected record at line {i + 1}: {l!r})")
        i += 1
    if not ended:
        raise ValueError(f"{path.name}: block {block} is truncated (no end record)")
    if not seen.all():
        miss = np.flatnonzero(~seen)
        raise ValueError(f"{path.name}: block {block} has no values for {len(miss)} of {n_nodes} nodes "
                         f"(first missing node {miss[0] + 1})")
    if not np.isfinite(out).all():
        raise ValueError(f"{path.name}: block {block} contains non-finite values")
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
