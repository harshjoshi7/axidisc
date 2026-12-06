# AxiDisc

**Verified axisymmetric thermomechanical finite element analysis of rotating aero-engine discs: steady and transient (flight-cycle) heat transfer, stresses, burst margin, stress concentrations and low-cycle-fatigue (LCF) screening with rainflow counting, plus a parametric sensitivity study and an independent cross-check against CalculiX.** Plain Python (NumPy, SciPy, Matplotlib), about 1,600 lines, no commercial solver.

> **Scope.** Illustrative geometry and flight cycle, public handbook material data, textbook lifing methods. For learning and early design screening only, not an industrial or certification lifing method. Check every result independently.

📄 **[Technical report (PDF)](report/AxiDisc_Technical_Report.pdf)**

![von Mises stress](results/figures/von_mises.png)

## What it does

| Step | Method |
|---|---|
| Geometry | Parametric disc section (bore, hub, tapered web, rim, circular fillets), 10 parameters |
| Mesh | Structured 8-node axisymmetric quadrilaterals (Q8), graded into the fillets |
| Thermal | Steady conduction FE (fixed or convective boundaries); transient heat transfer with convection, implicit Euler |
| Structural | Linear thermo-elastic axisymmetric FE: centrifugal body force, blade/rim load, thermal strain |
| Stress recovery | 2×2 Gauss-point stresses extrapolated to nodes and averaged |
| Critical locations | Max principal stress on bore and fillets; axial web holes via the Kirsch solution |
| Burst | Average hoop stress (Robinson) method, burst speed ratio |
| LCF | Neuber correction on the cyclic curve, Smith-Watson-Topper strain-life, crack initiation |
| Flight cycle | Stress history at every time step, rainflow counting (ASTM E1049), Miner's rule |
| Study | Mesh convergence, speed sweep, one-at-a-time and Latin hypercube sensitivity (Spearman ranks), Ti-6Al-4V vs Inconel 718 |
| Cross-check | Design point re-solved in CalculiX 2.24 (CAX8 elements) |

## Verification

Ten benchmarks run in the test suite:

| Benchmark | Reference | Error |
|---|---|---|
| B1 steady conduction in an annulus | logarithmic profile | 9e-9 |
| B2 rotating annular disc | Timoshenko & Goodier | 0.13 % |
| B3 annulus with rim traction | Lamé | 0.08 % |
| B4 thermal stress in a disc | Timoshenko & Goodier | 0.17 % |
| B5 thick cylinder, internal pressure | Lamé (plane strain) | 0.13 % |
| B6 equilibrium of a free disc | sum of reactions = 0 | 2e-13 |
| B7 mesh convergence rate | observed order ≥ 1.8 | 1.89 |
| B8 steady conduction with convection | closed form with Robin conditions | 5e-9 |
| B9 transient cooling of a thin disc | lumped-capacity solution | 0.2 % |
| B10 fast mission solver | reference solver | 1e-12 |

Plus tests of the Neuber and SWT solutions, the Kirsch limits, the average hoop stress identity, rainflow counting on the ASTM E1049 example, and time-step convergence of the flight cycle.

**Independent cross-check:** the design point re-solved in [CalculiX](http://www.dhondt.de/) 2.24 agrees within 0.23 % at the critical locations (max von Mises within 0.08 %, rim growth within 0.005 %, temperatures within 0.001 K). The input decks are in `results/calculix/`.

## Key findings for the example disc

- The **axial web holes** are the critical location (about 13,600 cycles with fixed temperatures, about 10,200 flights with convective heating; mean-curve estimates): in the thin web the radial stress exceeds the hoop stress.
- **Web thickness** drives life most; **rim (blade) load** drives burst margin most (burst speed ratio 1.53).
- A larger fillet radius helps only until the web hole takes over: the critical location moves.
- In the **flight cycle** the metal temperature spread peaks at 239 K during take-off (193 K steady), and thermal stresses overshoot their steady values by up to 16 %. Because speed and blade load dominate, the total peak is only about 2 % above a steady take-off assessment, and the main start-stop cycle causes essentially all the damage.

![flight cycle](results/figures/mission.png)

## Run it

PowerShell, from the project folder:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
.\.venv\Scripts\python.exe -m pytest
.\.venv\Scripts\python.exe scripts\run_study.py
.\.venv\Scripts\python.exe scripts\build_report.py
```

Interactive app (sliders for speed, temperatures, rim load, geometry and material; live contours, critical locations and a flight-cycle tab):

```powershell
.\.venv\Scripts\python.exe -m pip install -e ".[app]"
.\.venv\Scripts\python.exe -m streamlit run app\streamlit_app.py --server.address localhost
```

Optional CalculiX cross-check (needs a `ccx` executable, e.g. the conda-forge `calculix` package; point `CCX` at it):

```powershell
$env:CCX = "C:\path\to\ccx.exe"
.\.venv\Scripts\python.exe scripts\run_calculix_check.py
```

`run_study.py` takes about 2 minutes and writes `results/results.json`, `results/lhs_samples.csv` and the figures. `scripts/html_to_pdf.js` prints the HTML report to PDF with a local Chromium browser (optional).

Single analysis in Python:

```python
from axidisc.analysis import analyse, OperatingPoint
from axidisc.geometry import DiscGeometry
from axidisc.transient import run_mission

res = analyse(DiscGeometry(R_fillet=0.008), OperatingPoint(rpm=13000))
print(res.summary())

flight = run_mission()          # default illustrative flight cycle
print({k: d.missions for k, d in flight.damage.items()})
```

## Code map

```
src/axidisc/
  geometry.py      parametric profile and Q8 mesh
  fem.py           axisymmetric Q8 thermal and structural solver
  transient.py     convective transient heat transfer and flight-cycle stresses
  rainflow.py      ASTM E1049 rainflow counting
  closed_form.py   reference solutions
  verification.py  benchmarks B1-B10
  lifing.py        burst, Kirsch, Neuber + SWT, Miner damage
  analysis.py      design-point workflow
  study.py         convergence and sensitivity studies
  calculix.py      CalculiX input export, run and result reading
  plots.py         figures
```

## Limitations

Assumed flight-cycle air temperatures and heat transfer coefficients; temperature-independent properties; estimated strain-life constants (Uniform Material Law) and mean-curve lives without scatter factors; crack initiation only; non-axisymmetric features by analytical factors; no creep, shaft fit or blade attachment detail.

## Planned

- Shaft module (torque, bending, shoulder fillet).
- Crack growth from the critical location (damage tolerance).
- Temperature-dependent material data.

## Licence

MIT, see [LICENSE](LICENSE).
