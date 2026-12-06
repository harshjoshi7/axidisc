# AxiDisc

**Verified axisymmetric thermomechanical finite element analysis of rotating aero-engine discs, with burst margin, stress concentration and low-cycle-fatigue (LCF) screening, and a parametric sensitivity study.** Plain Python (NumPy, SciPy, Matplotlib), about 1,000 lines, no commercial solver.

> **Scope.** Illustrative geometry, public handbook material data, textbook lifing methods. For learning and early design screening only, not an industrial or certification lifing method. Check every result independently.

📄 **[Technical report (PDF)](report/AxiDisc_Technical_Report.pdf)**

![von Mises stress](results/figures/von_mises.png)

## What it does

| Step | Method |
|---|---|
| Geometry | Parametric disc section (bore, hub, tapered web, rim, circular fillets), 10 parameters |
| Mesh | Structured 8-node axisymmetric quadrilaterals (Q8), graded into the fillets |
| Thermal | Steady heat conduction FE, prescribed bore and rim temperatures |
| Structural | Linear thermo-elastic axisymmetric FE: centrifugal body force, blade/rim load, thermal strain |
| Stress recovery | 2×2 Gauss-point stresses extrapolated to nodes and averaged |
| Critical locations | Max principal stress on bore and fillets; axial web holes via the Kirsch solution |
| Burst | Average hoop stress (Robinson) method, burst speed ratio |
| LCF | Neuber correction on the cyclic curve, Smith-Watson-Topper strain-life, crack initiation |
| Study | Mesh convergence, speed sweep, one-at-a-time and Latin hypercube sensitivity (Spearman ranks), Ti-6Al-4V vs Inconel 718 |

## Verification

Seven benchmarks run in the test suite, against closed-form solutions:

| Benchmark | Reference | Error |
|---|---|---|
| B1 steady conduction in an annulus | logarithmic profile | 9e-9 |
| B2 rotating annular disc | Timoshenko & Goodier | 0.13 % |
| B3 annulus with rim traction | Lamé | 0.08 % |
| B4 thermal stress in a disc | Timoshenko & Goodier | 0.17 % |
| B5 thick cylinder, internal pressure | Lamé (plane strain) | 0.13 % |
| B6 equilibrium of a free disc | sum of reactions = 0 | 2e-13 |
| B7 mesh convergence rate | observed order ≥ 1.8 | 1.89 |

Plus checks on the Neuber and SWT solutions, the Kirsch limits and the average hoop stress identity for a free disc.

## Key findings for the example disc

- The **axial web holes** are the critical location (about 13,600 cycles, mean-curve estimate): in the thin web the radial stress exceeds the hoop stress.
- **Web thickness** drives life most; **rim (blade) load** drives burst margin most (burst speed ratio 1.53).
- A larger fillet radius helps only until the web hole takes over: the critical location moves.
- The steady thermal gradient adds about 10 % to the hub fillet stress.

## Run it

PowerShell, from the project folder:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
.\.venv\Scripts\python.exe -m pytest
.\.venv\Scripts\python.exe scripts\run_study.py
.\.venv\Scripts\python.exe scripts\build_report.py
```

Interactive app (sliders for speed, temperatures, rim load, geometry and material; live contours and results):

```powershell
.\.venv\Scripts\python.exe -m pip install -e ".[app]"
.\.venv\Scripts\python.exe -m streamlit run app\streamlit_app.py --server.address localhost
```

`run_study.py` takes about 2 minutes and writes `results/results.json`, `results/lhs_samples.csv` and the figures. `scripts/html_to_pdf.js` prints the HTML report to PDF with a local Chromium browser (optional).

Single analysis in Python:

```python
from axidisc.analysis import analyse, OperatingPoint
from axidisc.geometry import DiscGeometry

res = analyse(DiscGeometry(R_fillet=0.008), OperatingPoint(rpm=13000))
print(res.summary())
```

## Code map

```
src/axidisc/
  geometry.py      parametric profile and Q8 mesh
  fem.py           axisymmetric Q8 thermal and structural solver
  closed_form.py   reference solutions
  verification.py  benchmarks B1-B7
  lifing.py        burst, Kirsch, Neuber + SWT
  analysis.py      design-point workflow
  study.py         convergence and sensitivity studies
  plots.py         figures
```

## Limitations

Steady thermal field only (no start-up transients); temperature-independent properties; estimated strain-life constants (Uniform Material Law) and mean-curve lives without scatter factors; crack initiation only; non-axisymmetric features by analytical factors; no creep, shaft fit or blade attachment detail.

## Planned

- Independent cross-check of the design point with CalculiX.
- Transient start-up thermal cycle and rainflow counting.

## Licence

MIT, see [LICENSE](LICENSE).
