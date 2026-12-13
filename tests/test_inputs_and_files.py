"""Invalid geometry / operating inputs and file safety of the CalculiX check script (temporary folders only)."""
import hashlib
import json
import os
import shutil
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from axidisc.analysis import OperatingPoint, analyse  # noqa: E402
from axidisc.geometry import DiscGeometry, UniformDisc  # noqa: E402
from axidisc.shaft import ShaftGeometry, ShaftLoads, analyse_shaft  # noqa: E402
from axidisc.transient import run_mission  # noqa: E402


@pytest.mark.parametrize("kw", [dict(ri=np.nan), dict(r1=np.inf), dict(ri=0.05), dict(ri=0.0), dict(rho=0.0), dict(rho=-0.001),
                                dict(L1=-0.1), dict(L2=0.0), dict(shoulder_deg=0.0), dict(shoulder_deg=90.0), dict(rho=0.2)])
def test_invalid_shaft_geometry_is_a_value_error(kw):
    g = ShaftGeometry().with_(**kw)
    with pytest.raises(ValueError):
        g.validate()
    with pytest.raises(ValueError):
        analyse_shaft(g, ShaftLoads())


def test_default_shaft_geometry_valid():
    ShaftGeometry().validate()


@pytest.mark.parametrize("kw", [dict(a=np.nan), dict(b=np.inf), dict(a=0.5), dict(w_web=0.0), dict(R_fillet=0.0), dict(w_rim=-1.0)])
def test_invalid_disc_geometry_is_a_value_error(kw):
    g = replace(DiscGeometry(), **kw)
    with pytest.raises(ValueError):
        g.validate()


def test_uniform_disc_checks():
    UniformDisc(a=0.1, b=0.3, H=0.02).validate()
    for kw in (dict(a=0.3, b=0.1, H=0.02), dict(a=0.1, b=0.3, H=0.0), dict(a=np.nan, b=0.3, H=0.02)):
        with pytest.raises(ValueError):
            UniformDisc(**kw).validate()


def test_checks_still_active_with_python_O():
    code = ("import sys; sys.path.insert(0, 'src'); from axidisc.shaft import ShaftGeometry; "
            "from axidisc.analysis import OperatingPoint\n"
            "for f in (lambda: ShaftGeometry(rho=0.0).validate(), lambda: OperatingPoint(T_bore=float('nan')).validate()):\n"
            "    try: f(); print('accepted')\n"
            "    except ValueError: print('rejected')\n")
    r = subprocess.run([sys.executable, "-O", "-c", code], cwd=ROOT, capture_output=True, text=True, timeout=120)
    assert r.stdout.split() == ["rejected", "rejected"], r.stdout + r.stderr


@pytest.mark.parametrize("kw", [dict(T_bore=np.nan), dict(T_rim=np.inf), dict(T_ref=-300.0), dict(T_rim=-273.15), dict(rpm=-1.0),
                                dict(rpm=np.nan), dict(p_rim=-1e6), dict(r_hole=0.0), dict(r_hole=np.nan)])
def test_invalid_operating_point_rejected_before_any_solve(kw):
    op = OperatingPoint(**kw)
    with pytest.raises(ValueError):
        op.validate()
    with pytest.raises(ValueError):
        analyse(op=op)
    with pytest.raises(ValueError):
        run_mission(op=op, dt=900.0)


def test_zero_speed_and_equal_temperatures_are_valid():
    OperatingPoint(rpm=0.0, T_bore=20.0, T_rim=20.0, p_rim=0.0).validate()


# --------------------------------------------------------------- CalculiX check script: file safety
def digest(folder):
    return {str(p.relative_to(folder)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(folder.rglob("*")) if p.is_file()}


def seed_out(folder):
    """An output folder holding earlier results plus a file the user put there."""
    (folder / "calculix").mkdir(parents=True)
    (folder / "figures").mkdir()
    for name in ("disc_thermal.inp", "disc_static.inp"):
        shutil.copy2(ROOT / "results" / "calculix" / name, folder / "calculix" / name)
    shutil.copy2(ROOT / "results" / "calculix_check.json", folder / "calculix_check.json")
    (folder / "calculix" / "my_notes.txt").write_text("keep me")
    (folder / "calculix" / "my_reference.frd").write_text("an unrelated file the user keeps here")
    return digest(folder)


def test_failed_solver_leaves_previous_results_and_user_files(tmp_path):
    out = tmp_path / "out"
    before = seed_out(out)
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "run_calculix_check.py"), "--ccx", sys.executable, "--out", str(out)],
                       capture_output=True, text=True, timeout=600)
    assert r.returncode != 0 and "CalculixError" in r.stderr
    assert digest(out) == before                                  # nothing changed or removed


@pytest.mark.skipif(not os.environ.get("CCX") or not Path(os.environ["CCX"]).exists(), reason="CCX (CalculiX path) not set")
def test_real_calculix_run_keeps_user_files_and_matches_reference(tmp_path):
    out = tmp_path / "out"
    before = seed_out(out)
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "run_calculix_check.py"), "--out", str(out)],
                       capture_output=True, text=True, timeout=1200)
    assert r.returncode == 0, r.stderr[-2000:]
    after = digest(out)
    for k in (f"calculix{os.sep}my_notes.txt", f"calculix{os.sep}my_reference.frd",
              f"calculix{os.sep}disc_thermal.inp", f"calculix{os.sep}disc_static.inp"):
        assert after[k] == before[k], k                           # user files kept; decks identical to the tracked ones
    assert sorted(p.name for p in (out / "calculix").iterdir()) == ["disc_static.inp", "disc_thermal.inp", "my_notes.txt", "my_reference.frd"]
    new, ref = json.loads((out / "calculix_check.json").read_text()), json.loads((ROOT / "results" / "calculix_check.json").read_text())
    assert new == ref                                             # same CalculiX numbers as the tracked reference
