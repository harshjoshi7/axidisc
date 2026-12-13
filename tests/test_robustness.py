"""Regression tests for three robustness fixes:
shaft Kt with zero thrust/torque, transient missions whose end is not a multiple of dt, and
CalculiX result handling (failed runs, stale or incomplete output)."""
import math
import sys
from pathlib import Path

import numpy as np
import pytest

from axidisc.calculix import CalculixError, read_frd, run
from axidisc.shaft import HCF_ASSESSED, HCF_NO_DEMAND, ShaftGeometry, ShaftLoads, analyse_shaft
from axidisc.transient import mission_times, run_mission


# ----- shaft -------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def default_shaft():
    return analyse_shaft()


def test_shaft_default_values_preserved(default_shaft):
    r = default_shaft
    assert r.Kt_axial == pytest.approx(2.27323, rel=2e-6)
    assert r.Kt_torsion == pytest.approx(1.47166, rel=4e-6)
    assert r.hcf_safety == pytest.approx(1.67101, rel=3e-6)
    assert r.hcf_state == HCF_ASSESSED


@pytest.mark.parametrize("F, T", [(50e3, 0.0), (0.0, 15e3), (0.0, 0.0)])
def test_shaft_zero_thrust_or_torque_is_finite(default_shaft, F, T):
    r = analyse_shaft(loads=ShaftLoads(F=F, T=T, M=2e3, rpm=8000))
    assert r.Kt_axial == default_shaft.Kt_axial and r.Kt_torsion == default_shaft.Kt_torsion
    assert math.isfinite(r.hcf_safety) and r.hcf_safety > 0 and r.hcf_state == HCF_ASSESSED
    assert np.isfinite(r.s_axial).all() and np.isfinite(r.t_torsion).all()


def test_shaft_stresses_scale_with_actual_loads():
    a = analyse_shaft(loads=ShaftLoads(F=50e3, T=15e3, M=0, rpm=0))
    b = analyse_shaft(loads=ShaftLoads(F=100e3, T=-7.5e3, M=0, rpm=0))
    np.testing.assert_allclose(b.s_axial, 2 * a.s_axial, rtol=1e-12, atol=1e-6)
    np.testing.assert_allclose(b.t_torsion, -0.5 * a.t_torsion, rtol=1e-12, atol=1e-6)


def test_shaft_no_fatigue_demand_is_explicit():
    r = analyse_shaft(loads=ShaftLoads(F=0.0, T=0.0, M=0.0, rpm=8000))
    assert r.hcf_state == HCF_NO_DEMAND and r.hcf_safety == math.inf
    assert r.hcf_text() == "no fatigue demand"
    assert math.isfinite(r.Kt_axial) and math.isfinite(r.peak_s1)


@pytest.mark.parametrize("loads", [ShaftLoads(F=float("nan")), ShaftLoads(T=float("inf")), ShaftLoads(rpm=-1.0)])
def test_shaft_invalid_loads_rejected(loads):
    with pytest.raises(ValueError):
        analyse_shaft(loads=loads)


# ----- transient mission time grid ----------------------------------------------------------------
def test_mission_times_dt5_unchanged():
    np.testing.assert_array_equal(mission_times(9000.0, 5.0), np.arange(0.0, 9000 + 2.5, 5.0))


@pytest.mark.parametrize("dt, last_step", [(13.0, 4.0), (17.0, 7.0), (7.0, 5.0), (2.5, 2.5), (9000.0, 9000.0)])
def test_mission_times_end_exactly(dt, last_step):
    t = mission_times(9000.0, dt)
    assert t[0] == 0.0 and t[-1] == 9000.0
    steps = np.diff(t)
    assert np.all(steps > 0) and np.allclose(steps[:-1], dt)
    assert steps[-1] == pytest.approx(last_step)


@pytest.mark.parametrize("dt", [0.0, -5.0, float("nan"), float("inf"), 9001.0])
def test_mission_times_invalid_dt(dt):
    with pytest.raises(ValueError):
        mission_times(9000.0, dt)


def test_run_mission_ends_at_mission_end():
    r = run_mission(dt=13.0)
    assert r.time[-1] == 9000.0 and len(r.time) == 694
    ref = run_mission(dt=5.0)
    # the end-of-mission bore temperature now agrees with the dt = 5 s run (was 28.83 vs 28.74 degC)
    assert abs(r.T_nodes["bore"][-1] - ref.T_nodes["bore"][-1]) < 0.01


# ----- CalculiX output handling -------------------------------------------------------------------
HEAD = "    1C\n    2C                             3                                     1\n"
def _frd(records, block="NDTEMP", ncomp=1, end=True, eof=True):
    s = HEAD + f"  100CL  101 1.000000000           3                     0    1           1\n -4  {block:<8}{ncomp:>4}    1\n"
    s += "".join(f" -5  C{k}          1    1    0    0\n" for k in range(ncomp))
    s += "".join(f" -1{n:>10}" + "".join(f"{v:12.5E}" for v in vals) + "\n" for n, vals in records)
    if end:
        s += " -3\n"
    if eof:
        s += " 9999\n"
    return s


def test_read_frd_complete_block(tmp_path):
    p = tmp_path / "a.frd"
    p.write_text(_frd([(1, [25.0]), (2, [100.0]), (3, [300.0])]))
    np.testing.assert_allclose(read_frd(p, "NDTEMP", 3, 1)[:, 0], [25.0, 100.0, 300.0])


@pytest.mark.parametrize("records, end, msg", [
    ([(1, [25.0])], True, "no values for 2 of 3"),              # incomplete block: was [25, NaN, NaN]
    ([(1, [25.0]), (2, [1.0]), (3, [2.0])], False, "truncated"),
    ([(1, [25.0]), (1, [26.0]), (3, [2.0])], True, "appears twice"),
    ([(1, [25.0]), (2, [1.0]), (7, [2.0])], True, "outside 1..3"),
])
def test_read_frd_rejects_bad_blocks(tmp_path, records, end, msg):
    p = tmp_path / "b.frd"
    p.write_text(_frd(records, end=end))
    with pytest.raises(ValueError, match=msg):
        read_frd(p, "NDTEMP", 3, 1)


def test_read_frd_rejects_malformed_and_missing(tmp_path):
    p = tmp_path / "c.frd"
    p.write_text(_frd([(1, [25.0]), (2, [1.0]), (3, [2.0])]).replace(" 1.00000E+00", " 1.0000XE+00"))
    with pytest.raises(ValueError, match="malformed"):
        read_frd(p, "NDTEMP", 3, 1)
    p.write_text(_frd([(1, [25.0]), (2, [1.0]), (3, [2.0])]))
    with pytest.raises(ValueError, match="not in"):
        read_frd(p, "STRESS", 3, 6)
    p.write_text(_frd([(1, [1.0, 2.0]), (2, [1.0, 2.0]), (3, [1.0, 2.0])], block="DISP", ncomp=2))
    with pytest.raises(ValueError, match="components"):
        read_frd(p, "DISP", 3, 3)
    p.write_text(_frd([(1, [25.0]), (2, [float("nan")]), (3, [2.0])]))
    with pytest.raises(ValueError, match="non-finite"):
        read_frd(p, "NDTEMP", 3, 1)


# A stand-in solver: the Python interpreter. `python -i <stem>` runs the file named <stem>
# (without extension) in the job folder, then exits at end of input.
def _fake_job(tmp_path, body):
    job = tmp_path / "job.inp"
    job.write_text("*HEADING\n")
    (tmp_path / "job").write_text(body)
    return job


def test_run_failure_with_stale_frd_is_an_error(tmp_path):
    job = _fake_job(tmp_path, "import os\nos._exit(1)\n")   # os._exit: python -i would catch sys.exit
    (tmp_path / "job.frd").write_text(_frd([(1, [25.0]), (2, [1.0]), (3, [2.0])]))   # left by an earlier run
    with pytest.raises(CalculixError, match="exited with code 1"):
        run(job, ccx=sys.executable, timeout=60)
    assert not (tmp_path / "job.frd").exists()      # the stale result is gone, cannot be read later


def test_run_error_message_is_an_error(tmp_path):
    job = _fake_job(tmp_path, f"open('job.frd','w').write({_frd([(1, [1.0]), (2, [1.0]), (3, [1.0])])!r})\nprint(' *ERROR in calinput')\n")
    with pytest.raises(CalculixError, match="reported an error"):
        run(job, ccx=sys.executable, timeout=60)


def test_run_incomplete_frd_is_an_error(tmp_path):
    job = _fake_job(tmp_path, f"open('job.frd','w').write({_frd([(1, [1.0])], end=False, eof=False)!r})\n")
    with pytest.raises(CalculixError, match="incomplete"):
        run(job, ccx=sys.executable, timeout=60)


def test_run_no_output_is_an_error(tmp_path):
    job = _fake_job(tmp_path, "pass\n")
    with pytest.raises(CalculixError, match="no result file"):
        run(job, ccx=sys.executable, timeout=60)


def test_run_timeout_is_an_error(tmp_path):
    job = _fake_job(tmp_path, "import time\ntime.sleep(30)\n")
    with pytest.raises(CalculixError, match="timed out"):
        run(job, ccx=sys.executable, timeout=2)


def test_run_success(tmp_path):
    job = _fake_job(tmp_path, f"open('job.frd','w').write({_frd([(1, [1.0]), (2, [2.0]), (3, [3.0])])!r})\n")
    out = run(job, ccx=sys.executable, timeout=60)
    assert out.returncode == 0
    np.testing.assert_allclose(read_frd(tmp_path / "job.frd", "NDTEMP", 3, 1)[:, 0], [1, 2, 3])
