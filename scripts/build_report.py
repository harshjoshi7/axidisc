"""Build the technical report (HTML) from results/results.json and results/figures.
Convert to PDF with scripts/html_to_pdf.js."""
import base64
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
FIG = RES / "figures"
OUT = ROOT / "report"
OUT.mkdir(exist_ok=True)

d = json.loads((RES / "results.json").read_text())
dp = d["design_point"]
g, op, mat, sl = dp["geometry"], dp["operating_point"], dp["material"], dp["strain_life"]
loc = dp["locations"]
split = dp["hub_fillet_split_MPa"]
conv = d["mesh_convergence"]
oat = d["oat"]
lhs = d["lhs"]
mc = d["material_comparison"]
sweep = d["speed_sweep"]
ms = d["mission"]


def _cc_section():
    if not cc:
        return ""
    rows = "".join(f"<tr><td>{k}</td><td>{v['axidisc_s1_MPa']:.1f}</td><td>{v['calculix_s1_MPa']:.1f}</td>"
                   f"<td>{v['diff_pct']:+.2f}</td></tr>" for k, v in cc["locations"].items())
    vm, ur = cc["max_von_mises_MPa"], cc["rim_radial_growth_mm"]
    rows += (f"<tr><td>max von Mises</td><td>{vm['axidisc']:.1f}</td><td>{vm['calculix']:.1f}</td>"
             f"<td>{100*(vm['calculix']/vm['axidisc']-1):+.2f}</td></tr>"
             f"<tr><td>rim radial growth [mm]</td><td>{ur['axidisc']:.4f}</td><td>{ur['calculix']:.4f}</td>"
             f"<td>{100*(ur['calculix']/ur['axidisc']-1):+.3f}</td></tr>")
    w = cc["worst_node"]
    return f"""<h3>3.2 Independent cross-check with CalculiX</h3>
<p>The design point was re-solved with CalculiX {cc['calculix_version']}, an independent open-source FE code,
using its own heat-transfer and stress solvers, {cc['element']} axisymmetric elements on the same nodes, its own
centrifugal load (CENTRIF) and the rim traction as a pressure. The input decks are in <code>results/calculix/</code>.</p>
<table><tr><th>Quantity (σ<sub>1</sub> in MPa)</th><th>AxiDisc</th><th>CalculiX</th><th>Difference [%]</th></tr>{rows}</table>
{img('calculix_check.png', '76%', 'Figure: Upper-surface maximum principal stress from both codes.')}
<p>Temperatures agree within {cc['temperature_max_abs_diff_K']:.4f} K. Over all nodes the RMS stress difference is
{cc['stress_rms_diff_pct_of_peak']:.2f} % of the peak stress; the largest single-node difference
({w['max_component_diff_MPa']:.0f} MPa) is on the hub taper just before the fillet (r = {w['r_mm']:.1f} mm), a steep
surface gradient where the two codes extrapolate integration-point stresses to the nodes differently.</p>"""

msl = ms["locations"]
b7 = next(v for v in d["verification"] if v["name"].startswith("B7"))
cc_path = RES / "calculix_check.json"
cc = json.loads(cc_path.read_text()) if cc_path.exists() else None
m_crit = min(msl, key=lambda k: msl[k]["missions"])
dtt = d["damage_tolerance"]
dtl = dtt["locations"]
sh = d["shaft"]
pr = d["probabilistic"]


_fig = [0]


def img(name, width="100%", caption=""):
    """Embed a figure; captions are numbered automatically in order of appearance."""
    import re
    _fig[0] += 1
    caption = f"Figure {_fig[0]}: " + re.sub(r"^Figure\s*\d*:\s*", "", caption)
    b64 = base64.b64encode((FIG / name).read_bytes()).decode()
    return (f'<figure><img src="data:image/png;base64,{b64}" style="width:{width}">'
            f'<figcaption>{caption}</figcaption></figure>')


def f(x, n=0):
    return f"{x:,.{n}f}"


def life(x):
    return "&gt; 10<sup>7</sup> (runout)" if x >= 1e7 else f"{x:,.0f}"


crit_name = min(loc, key=lambda k: loc[k]["lcf"]["cycles"])
crit = loc[crit_name]
lo_fillet = next(r for r in oat["rows"] if r["parameter"].startswith("fillet"))
hub_row = next(r for r in oat["rows"] if r["parameter"].startswith("hub half"))
web_row = next(r for r in oat["rows"] if r["parameter"].startswith("web half"))
conv_chosen = next(r for r in conv if abs(r["h_fine_mm"] - 0.4) < 1e-9)

mission_rows = "".join(
    f"<tr><td>{k}</td><td>{v['peak_MPa']:.0f}</td><td>{v['steady_takeoff_MPa']:.0f}</td>"
    f"<td>{v['thermal_peak_MPa']:.0f} / {v['steady_thermal_MPa']:.0f}</td><td>{v['residual_MPa']:.0f}</td>"
    f"<td>{v['rainflow_cycles']}</td><td>{life(v['missions'])}</td></tr>" for k, v in msl.items())

verif_rows = "".join(
    f"<tr><td>{v['name']}</td><td>{v['reference']}</td><td>{v['quantity']}</td>"
    f"<td>{v['error']:.1e}</td><td>{v['tolerance']:.0e}</td>"
    f"<td>{'pass' if v['passed'] else 'FAIL'}</td></tr>" for v in d["verification"])

loc_rows = "".join(
    f"<tr><td>{k}</td><td>{v['r_mm']:.1f}</td><td>{v['z_mm']:.1f}</td>"
    f"<td>{v['sigma_1_MPa']:.0f}</td><td>{v['sigma_vm_MPa']:.0f}</td>"
    f"<td>{v['lcf']['sigma_max']/1e6:.0f} / {v['lcf']['sigma_min']/1e6:.0f}</td>"
    f"<td>{v['lcf']['eps_amp']*100:.3f}</td><td>{life(v['lcf']['cycles'])}</td></tr>"
    for k, v in loc.items())

conv_rows = "".join(
    f"<tr><td>{r['h_fine_mm']:.1f}</td><td>{r['nz']}</td><td>{r['elements']}</td>"
    f"<td>{r['hub_fillet_s1_MPa']:.1f}</td><td>{r['change_vs_finest_pct']:+.2f}</td></tr>" for r in conv)

range_rows = "".join(
    f"<tr><td>{n}</td><td>{(lo*1e3 if 'mm' in n else lo/1e6 if 'MPa' in n else lo):g}</td>"
    f"<td>{(oat['nominal'][n]*1e3 if 'mm' in n else oat['nominal'][n]/1e6 if 'MPa' in n else oat['nominal'][n]):g}</td>"
    f"<td>{(hi*1e3 if 'mm' in n else hi/1e6 if 'MPa' in n else hi):g}</td></tr>"
    for n, (lo, hi) in lhs["ranges"].items())

html = f"""<!doctype html><html><head><meta charset="utf-8">
<title>AxiDisc technical report</title>
<style>
@page {{ size: A4; margin: 18mm 16mm 18mm 16mm; }}
body {{ font-family: "Segoe UI", Arial, sans-serif; font-size: 10pt; line-height: 1.4; color: #111; }}
h1 {{ font-size: 18pt; margin: 0 0 4px 0; }}
h2 {{ font-size: 12.5pt; border-bottom: 1px solid #444; padding-bottom: 2px; margin-top: 18px; }}
h3 {{ font-size: 10.5pt; margin-bottom: 4px; }}
table {{ border-collapse: collapse; width: 100%; margin: 6px 0 10px 0; font-size: 8.8pt; }}
th, td {{ border: 1px solid #999; padding: 3px 5px; text-align: left; }}
th {{ background: #eee; }}
figure {{ margin: 8px 0; text-align: center; break-inside: avoid; }}
figcaption {{ font-size: 8.5pt; color: #333; margin-top: 2px; }}
.two {{ display: flex; gap: 10px; }} .two figure {{ flex: 1; }}
.meta {{ color: #444; font-size: 9pt; }}
.box {{ border: 1px solid #444; padding: 6px 10px; margin: 8px 0; background: #f6f6f6; }}
.pb {{ break-before: page; }}
code {{ font-size: 9pt; }}
</style></head><body>

<h1>Thermomechanical stress, burst margin and LCF screening of a parametric aero-engine disc</h1>
<div class="meta">AxiDisc v0.3 · technical report · Harsh Joshi · December 2026 ·
open-source Python axisymmetric FE code, MIT licence</div>

<div class="box"><b>Scope and status.</b> A generic compressor-style disc (illustrative geometry,
public handbook material data) is analysed with a self-written axisymmetric finite element code,
including a transient flight cycle, crack growth, a shaft and a probabilistic life study. The code is verified
against closed-form solutions and cross-checked against the independent CalculiX solver. Life values are mean-curve crack-initiation
estimates from textbook methods for design screening and teaching; they are not an industrial
or certification lifing method and contain no proprietary data.</div>

<h2>1. Summary</h2>
<ul>
<li>The solver reproduces {len(d['verification'])} reference cases (steady and transient conduction with fixed and
convective boundaries, rotating disc, rim load, thermal stress, Lamé cylinder, equilibrium, convergence order)
with stress errors of 0.08 to 0.17 % and observed second-order mesh convergence ({b7['fe_max']:.2f}).
{'An independent CalculiX 2.24 model of the design point agrees within ' + f"{max(abs(v['diff_pct']) for v in cc['locations'].values()):.2f}" + ' % at the critical locations.' if cc else ''}</li>
<li>At the design point ({f(op['rpm'])} rpm, {f(op['T_bore'])}/{f(op['T_rim'])} °C bore/rim, {f(op['p_rim']/1e6)} MPa rim load)
the <b>{crit_name}</b> is the critical location: estimated peak stress {crit['sigma_1_MPa']:.0f} MPa and about
{crit['lcf']['cycles']:,.0f} cycles to crack initiation. In the thin web the radial stress
({dp['web_hole_membrane_MPa']['sigma_r']:.0f} MPa) exceeds the hoop stress ({dp['web_hole_membrane_MPa']['sigma_theta']:.0f} MPa),
because the web carries the heavy rim. The <b>hub fillet</b> is second ({loc['hub fillet']['sigma_1_MPa']:.0f} MPa,
about {loc['hub fillet']['lcf']['cycles']:,.0f} cycles); there {split['thermal_s1']:.0f} MPa
({100*split['thermal_s1']/split['total_s1']:.0f} %) comes from the radial temperature gradient.</li>
<li>The burst speed ratio by the average hoop stress method is {dp['summary']['burst_speed_ratio']:.2f}
(η = {dp['eta_utilisation']:.2f} assumed), above an indicative 1.2 overspeed requirement.</li>
<li>Across the design space, <b>web thickness</b> controls life most (Spearman ρ = {lhs['spearman'][5][0]:+.2f})
and the <b>rim (blade) load</b> controls burst margin most (ρ = {lhs['spearman'][2][4]:+.2f}).
A larger <b>fillet radius</b> helps only until the web hole takes over as the critical location:
from {lo_fillet['low']*1e3:.0f} to {g['R_fillet']*1e3:.0f} mm the life roughly doubles, above that it does not change.</li>
<li>A <b>transient flight cycle</b> with convective heating shows a metal temperature spread of
{ms['max_spread_K']:.0f} K during take-off, {100*(ms['max_spread_K']/ms['steady_takeoff_spread_K']-1):.0f} % above the steady take-off value.
The thermal stress overshoots its steady value by up to {100*max(v['thermal_peak_MPa']/v['steady_thermal_MPa']-1 for v in msl.values()):.0f} %, but because speed
and blade load dominate, the total peak stress is only {100*(msl[m_crit]['peak_MPa']/msl[m_crit]['steady_takeoff_MPa']-1):.1f} % above a steady take-off
assessment at the {m_crit}. Rainflow counting confirms that the main start-stop cycle causes
{100*msl[m_crit]['major_share']:.0f} % of the damage; estimated life about {msl[m_crit]['missions']:,.0f} flights.</li>
<li><b>Damage tolerance:</b> from an assumed 0.38 mm flaw, a crack at the web hole reaches the critical size in about
{dtl['web hole']['cycles']:,.0f} flights (bore: {dtl['bore']['cycles']:,.0f}). The holes are not damage tolerant as designed, although their
crack-initiation life looked adequate; a thicker web or a boss is needed.</li>
<li><b>Shaft:</b> the shoulder fillet of a hollow shaft has K<sub>t</sub> = {sh['Kt_axial']:.2f} (axial) and {sh['Kt_torsion']:.2f} (torsion); the
Goodman safety factor under rotating bending, thrust and torque is {sh['hcf_safety']:.2f}.</li>
<li><b>Probabilistic life:</b> with assumed scatter in loads, temperatures, web thickness and material, the 1-in-1000 crack-initiation life
is {pr['B0.1']:,.0f} flights, {pr['median']/pr['B0.1']:.1f} times below the median.</li>
</ul>

<h2>2. Model</h2>
<h3>2.1 Geometry and mesh</h3>
<p>The disc is described by ten parameters (bore radius, hub/web/rim half-widths, taper lengths,
fillet radius). Only the half section z ≥ 0 is modelled; the mid-plane is a symmetry plane.
The mesh uses 8-node axisymmetric quadrilaterals (Q8, the element family of ANSYS PLANE183) with
3×3 Gauss integration, graded from {conv_chosen['h_fine_mm']:.1f} mm in the fillets to 3 mm elsewhere,
{dp['mesh']['elements']} elements and {dp['mesh']['nodes']} nodes. Mid-side nodes lie on the true fillet arc.</p>
{img('mesh.png', '92%', 'Figure 1: Half meridional section and mesh.')}
<table><tr><th>Parameter</th><th>Value</th><th>Parameter</th><th>Value</th></tr>
<tr><td>bore radius a</td><td>{g['a']*1e3:.0f} mm</td><td>outer radius b</td><td>{g['b']*1e3:.0f} mm</td></tr>
<tr><td>hub half-width</td><td>{g['w_hub']*1e3:.0f} mm</td><td>web half-width</td><td>{g['w_web']*1e3:.0f} mm</td></tr>
<tr><td>rim half-width</td><td>{g['w_rim']*1e3:.0f} mm</td><td>fillet radius</td><td>{g['R_fillet']*1e3:.0f} mm</td></tr>
<tr><td>hub flat ends at</td><td>{g['r1']*1e3:.0f} mm (taper {g['L1']*1e3:.0f} mm)</td><td>rim flat starts at</td><td>{g['r2']*1e3:.0f} mm (taper {g['L2']*1e3:.0f} mm)</td></tr>
</table>

<h3>2.2 Loads and boundary conditions</h3>
<ul>
<li><b>Thermal:</b> steady conduction, T = {f(op['T_bore'])} °C on the bore face and {f(op['T_rim'])} °C on the rim face,
other faces adiabatic. Stress-free temperature {f(op['T_ref'])} °C.</li>
<li><b>Centrifugal:</b> body force ρω²r at {f(op['rpm'])} rpm (tip speed {op['rpm']*3.14159265/30*g['b']:.0f} m/s).</li>
<li><b>Rim load:</b> the blade and attachment dead load as a uniform radial traction of
{f(op['p_rim']/1e6)} MPa on the rim face. It scales with ω² in the speed studies.</li>
<li><b>Constraint:</b> u<sub>z</sub> = 0 on the mid-plane only; the disc is free radially (no shaft fit).</li>
<li>Thermal and mechanical fields are solved separately and superposed (linear elasticity).</li>
</ul>

<h3>2.3 Material</h3>
<p>{mat['name']}: ρ = {mat['rho']:.0f} kg/m³, E = {mat['E']/1e9:.1f} GPa, ν = {mat['nu']}, α = {mat['alpha']*1e6:.1f}×10⁻⁶ /K,
k = {mat['k']} W/(m K), S<sub>y</sub> = {mat['Sy']/1e6:.0f} MPa, S<sub>u</sub> = {mat['Su']/1e6:.0f} MPa
(typical room-temperature handbook values, temperature dependence not modelled).
Cyclic and strain-life constants are estimated with the Uniform Material Law for Ti/Al alloys
(Bäumel and Seeger): σ<sub>f</sub>' = {sl['sigma_f']/1e6:.0f} MPa, b = {sl['b']}, ε<sub>f</sub>' = {sl['eps_f']}, c = {sl['c']},
K' = {sl['K_cyc']/1e6:.0f} MPa, n' = {sl['n_cyc']}; cyclic 0.2 % yield {dp['cyclic_yield_MPa']:.0f} MPa.</p>

<h2>3. Verification</h2>
<p>Every benchmark runs in the automated test suite (<code>pytest</code>). Error is the maximum nodal
deviation divided by the maximum reference value; thin discs (half-thickness 1 mm) represent the plane-stress
closed forms.</p>
<table><tr><th>Benchmark</th><th>Reference</th><th>Quantity</th><th>Error</th><th>Tolerance</th><th>Result</th></tr>
{verif_rows}</table>
<div class="two">{img('verif_rotating.png', '100%', 'Figure 2: Rotating disc, B2.')}
{img('verif_thermal.png', '100%', 'Figure 3: Thermal stress, B4.')}</div>
<h3>3.1 Mesh convergence at the hub fillet</h3><p>The hub fillet is the stress concentration resolved by the mesh (the web-hole estimate uses membrane averages, which are insensitive to mesh size), so convergence is checked there.</p>
<table><tr><th>Fillet element size [mm]</th><th>Elements through thickness</th><th>Elements</th>
<th>Hub fillet σ<sub>1</sub> [MPa]</th><th>Change vs. finest [%]</th></tr>{conv_rows}</table>
<div class="two">{img('convergence.png', '100%', 'Figure 4: Convergence of the peak fillet stress.')}
{img('mesh_zoom.png', '72%', 'Figure 5: Graded mesh at the hub fillet.')}</div>
<p>The production mesh ({conv_chosen['h_fine_mm']:.1f} mm) is within {abs(conv_chosen['change_vs_finest_pct']):.2f} % of the
finest mesh, so discretisation error is negligible compared with material and load uncertainty.</p>
{_cc_section()}

<h2>4. Design-point results</h2>
{img('temperature.png', '88%', 'Figure 6: Temperature field (full section shown by mirroring).')}
{img('von_mises.png', '88%', 'Figure 7: von Mises stress with the evaluated locations.')}
{img('radial.png', '88%', 'Figure 8: Radial stress. The thin web carries the rim and blade load inward and has the highest radial stress.')}
{img('hoop_thermal.png', '88%', 'Figure 9: Hoop stress from the thermal load alone (red tension, blue compression).')}
{img('midplane.png', '70%', 'Figure 10: Mid-plane stresses, with the hoop stress split into mechanical and thermal parts.')}
<p>The hot rim tries to expand more than the cooler bore. The thermal load alone therefore puts the rim into hoop
compression and adds hoop tension at the bore; the total hoop stress stays tensile everywhere because the
centrifugal and rim loads dominate. At the hub fillet the thermal part adds {split['thermal_s1']:.0f} MPa
to {split['mechanical_s1']:.0f} MPa from speed and rim load. Maximum radial growth is
{dp['max_radial_growth_mm']:.2f} mm, which would matter for tip clearance.</p>

<h2>5. Critical locations, burst margin and LCF estimate</h2>
<h3>5.1 Method</h3>
<ul>
<li><b>Critical locations:</b> the maximum principal stress is searched on the bore face and along each
fillet. The axial web holes (radius {op['r_hole']*1e3:.0f} mm) are not axisymmetric, so their peak stress is
estimated from the through-thickness mean (membrane) stresses at that radius with the Kirsch solution for a
small hole in a wide plate, σ<sub>peak</sub> = 3σ<sub>1</sub> − σ<sub>2</sub>, where σ<sub>1</sub> is the larger of σ<sub>r</sub> and σ<sub>θ</sub>.</li>
<li><b>Burst:</b> average hoop stress method, N<sub>burst</sub>/N = √(η S<sub>u</sub>/σ̄<sub>θ</sub>) with mechanical stresses
only, η = {dp['eta_utilisation']:.2f} (assumed material utilisation factor).</li>
<li><b>LCF:</b> one 0 → max → 0 major cycle per flight. The linear-elastic peak stress is corrected
for local plasticity with Neuber's rule on the Ramberg-Osgood cyclic curve (Masing unloading), and the
life to crack initiation follows from the Smith-Watson-Topper strain-life equation (mean-stress corrected).</li>
</ul>
<h3>5.2 Results</h3>
<table><tr><th>Location</th><th>r [mm]</th><th>z [mm]</th><th>σ<sub>1</sub> elastic [MPa]</th><th>σ<sub>vM</sub> [MPa]</th>
<th>local σ<sub>max</sub> / σ<sub>min</sub> [MPa]</th><th>ε<sub>a</sub> [%]</th><th>est. cycles</th></tr>{loc_rows}</table>
<p>Average hoop stress (mechanical) {dp['summary']['avg_hoop_mech_MPa']:.0f} MPa → burst speed ratio
<b>{dp['summary']['burst_speed_ratio']:.2f}</b>. The {crit_name} governs life
(membrane stresses σ<sub>r</sub> = {dp['web_hole_membrane_MPa']['sigma_r']:.0f} MPa, σ<sub>θ</sub> = {dp['web_hole_membrane_MPa']['sigma_theta']:.0f} MPa).
Its local stress after Neuber correction is {crit['lcf']['sigma_max']/1e6:.0f} MPa against an estimated cyclic yield of
{dp['cyclic_yield_MPa']:.0f} MPa, so the first cycle yields locally and leaves a residual stress of
{crit['lcf']['sigma_min']/1e6:.0f} MPa at zero load; the SWT parameter accounts for this mean-stress effect.</p>
{img('speed_sweep.png', '48%', 'Figure 11: Estimated critical life against maximum speed (rim load scaled with ω²).')}
<p>Life falls from {sweep[0]['life']:,.0f} cycles at {sweep[0]['rpm']:.0f} rpm to {sweep[-1]['life']:,.0f} cycles at
{sweep[-1]['rpm']:.0f} rpm: a 40 % speed increase costs about {100*(1-sweep[-1]['life']/sweep[0]['life']):.0f} % of life.</p>

<h2>6. Parametric and sensitivity study</h2>
<p>Seven inputs were varied over the ranges below. A one-at-a-time study moves each input to its bounds,
and a {lhs['n']}-design Latin hypercube study varies all of them together; influence is ranked with the
Spearman rank correlation (the same idea as a correlation-based importance ranking in optiSLang).</p>
<table><tr><th>Input</th><th>Low</th><th>Nominal</th><th>High</th></tr>{range_rows}</table>
<div class="two">{img('tornado_life.png', '100%', 'Figure 12: One-at-a-time effect on critical life.')}
{img('tornado_burst.png', '100%', 'Figure 13: One-at-a-time effect on burst speed ratio.')}</div>
{img('spearman.png', '86%', 'Figure 14: Global sensitivity (Spearman rank correlation).')}
<p>Across the design space the critical life ranges from {lhs['Y_min'][0]:,.0f} to {lhs['Y_max'][0]:,.0f} cycles
and the burst speed ratio from {lhs['Y_min'][4]:.2f} to {lhs['Y_max'][4]:.2f}.</p>
<ul>
<li><b>Web half-width</b> dominates life (ρ = {lhs['spearman'][5][0]:+.2f}): from {web_row['low']*1e3:.1f} to {web_row['high']*1e3:.1f} mm
the web-hole peak stress falls from {web_row['at_low']['web hole peak [MPa]']:.0f} to {web_row['at_high']['web hole peak [MPa]']:.0f} MPa
and the life rises from {web_row['at_low']['critical life [cycles]']:,.0f} to {web_row['at_high']['critical life [cycles]']:,.0f} cycles.</li>
<li><b>Fillet radius</b> controls the hub fillet stress (ρ = {lhs['spearman'][6][1]:+.2f}) but hardly the critical life
(ρ = {lhs['spearman'][6][0]:+.2f}): at {lo_fillet['low']*1e3:.0f} mm the hub fillet governs
({lo_fillet['at_low']['critical life [cycles]']:,.0f} cycles), at {lo_fillet['high']*1e3:.0f} mm the web hole governs
({lo_fillet['at_high']['critical life [cycles]']:,.0f} cycles). The critical location moves, so improving one feature in
isolation has a ceiling.</li>
<li><b>Rim load</b> is the strongest driver of burst margin and the second of life, so blade mass growth
must be tracked against the disc.</li>
<li><b>Hub half-width</b> works in opposite directions: from {hub_row['low']*1e3:.0f} to {hub_row['high']*1e3:.0f} mm the bore
σ<sub>1</sub> falls from {hub_row['at_low']['bore sigma_1 [MPa]']:.0f} to {hub_row['at_high']['bore sigma_1 [MPa]']:.0f} MPa while the
hub fillet σ<sub>1</sub> rises from {hub_row['at_low']['hub fillet sigma_1 [MPa]']:.0f} to {hub_row['at_high']['hub fillet sigma_1 [MPa]']:.0f} MPa
(a steeper step into the web).</li>
<li><b>Rim temperature</b> affects stresses but not the burst ratio, because the burst method uses mechanical stresses only.</li>
</ul>
<h3>6.1 Material comparison at the same geometry and speed</h3>
<table><tr><th>Material</th><th>max σ<sub>vM</sub> [MPa]</th><th>σ<sub>vM</sub>/S<sub>y</sub></th><th>avg hoop [MPa]</th><th>burst ratio</th></tr>
<tr><td>Ti-6Al-4V</td><td>{mc['Ti-6Al-4V']['max_vm_MPa']:.0f}</td><td>{mc['Ti-6Al-4V']['vm_over_Sy']:.2f}</td><td>{mc['Ti-6Al-4V']['avg_hoop_MPa']:.0f}</td><td>{mc['Ti-6Al-4V']['burst_ratio']:.2f}</td></tr>
<tr><td>Inconel 718</td><td>{mc['IN718']['max_vm_MPa']:.0f}</td><td>{mc['IN718']['vm_over_Sy']:.2f}</td><td>{mc['IN718']['avg_hoop_MPa']:.0f}</td><td>{mc['IN718']['burst_ratio']:.2f}</td></tr></table>
<p>Inconel 718 is almost twice as dense, so the same geometry carries higher centrifugal stress and its
larger thermal expansion raises the thermal stress; the peak von Mises stress exceeds its yield strength.
The nickel alloy is chosen for hot stages for its temperature capability, which this room-temperature
comparison does not capture. No strain-life estimate is made for Inconel 718.</p>

<h2>7. Transient flight cycle</h2>
<h3>7.1 Model</h3>
<p>The steady analysis above uses fixed bore and rim temperatures. Real discs heat up through convection, and during
start-up the thin rim and web heat faster than the massive hub. This section follows one illustrative flight
(start, taxi, take-off, climb, cruise, descent, taxi, shutdown; {ms['profile']['t_s'][-1]/60:.0f} min) in time.</p>
<ul>
<li><b>Heat transfer:</b> C dT/dt + (K + H) T = F(t), solved with implicit (backward) Euler at Δt = {ms['dt_s']:.0f} s.
Convection h(T<sub>air</sub> − T) on the rim face (h = {ms['profile']['h_rim']:.0f} W/m²K, rim gas temperature), the side faces
(h = {ms['profile']['h_side']:.0f} W/m²K, air temperature varying linearly from bore to rim) and the bore
(h = {ms['profile']['h_bore']:.0f} W/m²K, bore air). Air temperatures, speeds and heat transfer coefficients are assumed values.</li>
<li><b>Stress at each step:</b> σ(t) = (N/N<sub>max</sub>)² σ<sub>mech</sub> + σ<sub>thermal</sub>(T(t)); the stiffness matrix is factorised
once, so a full flight takes a few seconds.</li>
<li><b>Life:</b> the elastic σ<sub>1</sub> history at each critical location is rainflow-counted (ASTM E1049). The first major
cycle is corrected with Neuber; later cycles assume elastic shakedown about the resulting residual stress.
Each cycle's damage follows from SWT and is summed with Miner's rule; cycles beyond 10<sup>7</sup> are non-damaging.</li>
<li><b>Checks:</b> benchmarks B8 to B10 (convective conduction, transient cooling against the lumped solution, fast
solver against the reference solver) and halving the time step (peaks change &lt; 0.05 %, lives &lt; 0.5 %).</li>
</ul>
{img('mission.png', '92%', 'Flight cycle: air temperatures and speed (top), metal temperatures and spread (middle), maximum principal stress at the critical locations (bottom). Dotted lines: take-off held until thermal steady state.')}
{img('mission_thermal.png', '92%', 'Thermal part of the stress at each location against its steady take-off value (dotted).')}
{img('mission_T_spread.png', '88%', 'Temperature field at the largest metal temperature spread, during take-off: the rim and web are hot, the hub lags behind.')}
<h3>7.2 Results</h3>
<table><tr><th>Location</th><th>Peak σ<sub>1</sub> [MPa]</th><th>Steady take-off [MPa]</th><th>Thermal part peak / steady [MPa]</th>
<th>Residual after first cycle [MPa]</th><th>Rainflow cycles</th><th>Est. flights to crack initiation</th></tr>
{mission_rows}</table>
<ul>
<li>The metal temperature spread peaks at {ms['max_spread_K']:.0f} K, {ms['t_max_spread_s']/60:.1f} min into the flight (during
take-off), against {ms['steady_takeoff_spread_K']:.0f} K if take-off were held to steady state. The hub lags the rim.</li>
<li>The thermal stresses overshoot their steady values during take-off (up to
{100*max(v['thermal_peak_MPa']/v['steady_thermal_MPa']-1 for v in msl.values()):.0f} %), but they are only {100*min(v['thermal_peak_MPa']/v['peak_MPa'] for v in msl.values()):.0f} to {100*max(v['thermal_peak_MPa']/v['peak_MPa'] for v in msl.values()):.0f} % of the total, so the
peak total stress is within {100*max(abs(v['peak_MPa']/v['steady_takeoff_MPa']-1) for v in msl.values()):.1f} % of the steady take-off value at every location.
For this titanium compressor-type disc the steady take-off assessment is therefore close; a disc with a larger thermal
share (e.g. a hot turbine disc) would not be.</li>
<li>The main start-stop cycle causes {100*msl[m_crit]['major_share']:.0f} % of the damage at the {m_crit}; the throttle changes during
climb and descent are too small to matter. The {m_crit} remains critical with about {msl[m_crit]['missions']:,.0f} flights,
below the {loc[m_crit]['lcf']['cycles']:,.0f} cycles of Section 5. The difference comes from the thermal model: with
convective heating the steady take-off peak at the {m_crit} is {msl[m_crit]['steady_takeoff_MPa']:.0f} MPa against
{loc[m_crit]['sigma_1_MPa']:.0f} MPa with the fixed bore and rim temperatures of Section 4, so the boundary-condition assumption
matters more here than the transient itself.</li>
</ul>

<h2>8. Damage tolerance: crack growth from an assumed flaw</h2>
<p>Sections 5 and 7 estimate when a crack <i>initiates</i>. Critical rotating parts are also assessed for how long an
undetected flaw takes to grow to failure. Here an initial through crack of a<sub>0</sub> = {dtt['a0_mm']:.2f} mm (assumed) is grown
with the Paris law under one 0 → max → 0 cycle per flight until K<sub>max</sub> reaches K<sub>IC</sub>.</p>
<ul>
<li><b>Crack growth data:</b> Ti-6Al-4V, da/dN = 5.2×10⁻¹² ΔK<sup>2.5</sup> K<sub>max</sub><sup>0.67</sup> (m/cycle, MPa√m; Ritchie et al., bimodal
forged plate), which for R = 0 is C = {dtt['data']['C']:.1e}, m = {dtt['data']['m']:.2f}. K<sub>IC</sub> = {dtt['data']['K_IC']:.0f} MPa√m is <b>assumed</b>:
published values for annealed Ti-6Al-4V span roughly 40 to 60 MPa√m, so it is varied below.</li>
<li><b>Web hole:</b> through crack from one side of the hole (radius {dtt['hole_radius_mm']:.0f} mm, assumed), perpendicular to the
larger membrane stress σ<sub>r</sub> = {dtl['web hole']['stress_MPa'][0]:.0f} MPa; geometry factor from Tada, Paris and Irwin. The crack-parallel
σ<sub>θ</sub> = {dtl['web hole']['stress_MPa'][1]:.0f} MPa is ignored (conservative); an approximate biaxial correction is shown for comparison.</li>
<li><b>Bore:</b> edge crack under the bore hoop stress {dtl['bore']['stress_MPa'][0]:.0f} MPa, through the axial length (conservative
compared with a real surface or corner crack).</li>
<li><b>Verification:</b> benchmark B11 checks the numerical integration against the closed-form Paris-law result.</li>
</ul>
{img('crack_growth.png', '74%', 'Crack growth from the assumed flaw to the critical size.')}
<table><tr><th>Location</th><th>K at a<sub>0</sub> [MPa√m]</th><th>Critical size [mm]</th><th>Crack growth [flights]</th>
<th>Inspection interval (½ of growth)</th><th>Crack-initiation life (Section 5)</th></tr>
<tr><td>web hole</td><td>{dtl['web hole']['K0']:.1f}</td><td>{dtl['web hole']['a_crit_mm']:.2f}</td><td>{dtl['web hole']['cycles']:,.0f}</td>
<td>{dtl['web hole']['inspection_interval']:,.0f}</td><td>{dtt['initiation_life']['web hole']:,.0f}</td></tr>
<tr><td>web hole, approx. biaxial</td><td>{dtt['web_hole_biaxial']['K0']:.1f}</td><td>{dtt['web_hole_biaxial']['a_crit_mm']:.2f}</td>
<td>{dtt['web_hole_biaxial']['cycles']:,.0f}</td><td>{dtt['web_hole_biaxial']['cycles']/2:,.0f}</td><td></td></tr>
<tr><td>bore</td><td>{dtl['bore']['K0']:.1f}</td><td>{dtl['bore']['a_crit_mm']:.2f}</td><td>{dtl['bore']['cycles']:,.0f}</td>
<td>{dtl['bore']['inspection_interval']:,.0f}</td><td>{dtt['initiation_life']['bore']:,.0f}</td></tr></table>
{img('dt_sensitivity.png', '88%', 'Web-hole crack growth life against web thickness (left) and both locations against the assumed K_IC (right).')}
<p><b>Finding.</b> The bore is damage tolerant (about {dtl['bore']['cycles']:,.0f} flights from the assumed flaw). The web hole is not: the
flaw starts at K = {dtl['web hole']['K0']:.0f} MPa√m, close to K<sub>IC</sub>, and reaches the critical size after only about
{dtl['web hole']['cycles']:,.0f} flights ({dtt['web_hole_biaxial']['cycles']:,.0f} with the approximate biaxial correction). The result is very
sensitive to K<sub>IC</sub> and to the initial flaw size, because the critical crack is small. Thickening the web is effective:
{dtt['vs_web'][-1][0]:.0f} mm gives about {dtt['vs_web'][-1][1]:,.0f} flights. The holes therefore need a lower local stress (boss, thicker web,
different radius) or a smaller detectable flaw before this design is acceptable, even though their crack-initiation life looked adequate.</p>
<p>Not modelled: notch-root plasticity (the elastic stress at the hole edge exceeds yield, so LEFM is approximate there), crack closure
and residual stresses, ligaments between neighbouring holes, and crack shape (a corner crack would grow more slowly at first).</p>

<h2>9. Shaft: shoulder fillet stress concentration and fatigue</h2>
<p>The advert names discs <i>and shafts</i>. A hollow stepped shaft (bore {sh['geometry']['ri']*1e3:.0f} mm, outer radii
{sh['geometry']['r1']*1e3:.0f} / {sh['geometry']['r2']*1e3:.0f} mm, 45° shoulder with a {sh['geometry']['rho']*1e3:.0f} mm fillet; illustrative) is modelled with
the same Q8 axisymmetric elements ({sh['elements']} elements).</p>
<ul>
<li><b>Axial thrust and rotation</b> use the axisymmetric solver of Section 2. <b>Torque</b> uses a separate axisymmetric torsion
solution for the circumferential displacement u<sub>θ</sub>(r, z), which decouples from the r-z problem. Benchmarks B12 and B13 check
σ<sub>z</sub> = F/A and τ = T r/J in the tube.</li>
<li><b>Bending</b> is not axisymmetric and is not solved by FE; its stress concentration is taken equal to the tension value
(conservative, since shoulder fillets concentrate bending stress less than tension).</li>
<li><b>Loads (illustrative):</b> thrust {sh['loads']['F']/1e3:.0f} kN, torque {sh['loads']['T']/1e3:.0f} kN·m, rotating bending
{sh['loads']['M']/1e3:.0f} kN·m, {sh['loads']['rpm']:.0f} rpm. Nominal stresses in the small section: axial {sh['nominal_MPa']['axial_MPa']:.0f} MPa,
torsion {sh['nominal_MPa']['torsion_MPa']:.0f} MPa, bending {sh['nominal_MPa']['bending_MPa']:.0f} MPa.</li>
<li><b>Fatigue:</b> the rotating bending stress is fully reversed once per revolution (high-cycle fatigue), the thrust and torque are steady
within a flight. Goodman criterion with von Mises combination of the notch stresses (K<sub>f</sub> = K<sub>t</sub>), endurance strength
S<sub>e</sub> = {sh['Se_MPa']:.0f} MPa at 10⁷ cycles from the same strain-life constants; the flight cycle is also checked for LCF.</li>
</ul>
{img('shaft_vm.png', '88%', 'Shaft von Mises stress; the peak is at the shoulder fillet.')}
{img('shaft_kt.png', '58%', 'Stress concentration factors against fillet radius.')}
<table><tr><th>Result</th><th>Value</th></tr>
<tr><td>K<sub>t</sub> axial (and bending, assumed)</td><td>{sh['Kt_axial']:.2f}</td></tr>
<tr><td>K<sub>ts</sub> torsion</td><td>{sh['Kt_torsion']:.2f}</td></tr>
<tr><td>peak von Mises at the fillet</td><td>{sh['peak_vm_MPa']:.0f} MPa</td></tr>
<tr><td>Goodman safety factor (rotating bending + steady thrust/torque)</td><td>{sh['hcf_safety']:.2f}</td></tr>
<tr><td>LCF, flight cycle</td><td>{life(sh['lcf_cycles'])}</td></tr>
<tr><td>K<sub>t</sub> mesh check (0.8 / 0.4 / 0.2 / 0.1 mm)</td><td>{' / '.join(f'{k:.3f}' for k in sh['kt_convergence'])}</td></tr></table>
<p>The torque dominates the fillet stress. The Goodman safety factor is {sh['hcf_safety']:.2f}; it falls to
{sh['kt_vs_rho'][0]['hcf_safety']:.2f} with a {sh['kt_vs_rho'][0]['rho_mm']:.1f} mm fillet and rises to {sh['kt_vs_rho'][-1]['hcf_safety']:.2f} with
{sh['kt_vs_rho'][-1]['rho_mm']:.0f} mm, so the fillet radius is the main design lever. K<sub>t</sub> changes by
{100*abs(sh['kt_convergence'][-1]/sh['kt_convergence'][-2]-1):.1f} % between the two finest meshes, so it is converged to within about half a percent.
The flight-cycle LCF is not limiting. Notch sensitivity, size and surface-finish factors are not applied.</p>

<h2>10. Probabilistic life</h2>
<p>A single deterministic life hides scatter. Life-limited parts are declared from a statistically reduced life, not the
average. Here the crack-initiation life of the disc (Section 5) is propagated through Monte Carlo simulation
({pr['n']:,} samples). Linearity lets the stress at each location be rebuilt from four unit load cases (speed², rim load, bore and rim
temperature) solved at three web thicknesses, so each sample costs almost nothing; with zero scatter the method reproduces the
deterministic life ({pr['deterministic']:,.0f} flights; tested).</p>
<table><tr><th>Input (assumed distribution)</th><th>Scatter</th></tr>
<tr><td>maximum speed</td><td>normal, {100*pr['scatter']['rpm_cov']:.0f} % standard deviation (blade load scales with speed²)</td></tr>
<tr><td>rim (blade) load</td><td>normal, {100*pr['scatter']['p_rim_cov']:.0f} %</td></tr>
<tr><td>bore and rim temperature</td><td>normal, {pr['scatter']['T_sd']:.0f} K each</td></tr>
<tr><td>web half-width</td><td>uniform ±{pr['scatter']['w_web_tol']*1e3:.1f} mm</td></tr>
<tr><td>ultimate strength (burst)</td><td>normal, {100*pr['scatter']['Su_cov']:.0f} %</td></tr>
<tr><td>material life scatter</td><td>log<sub>10</sub>(N) normal, standard deviation {pr['scatter']['log10_life_sd']}</td></tr></table>
{img('probabilistic.png', '92%', 'Distribution of crack-initiation life and the inputs that drive it.')}
<ul>
<li>Median life {pr['median']:,.0f} flights; 1-in-100 life {pr['B1']:,.0f}; <b>1-in-1000 life {pr['B0.1']:,.0f}</b>, a factor of
{pr['median']/pr['B0.1']:.1f} below the median. The web hole governs in {100*pr['critical_share']['web hole']:.0f} % of samples.</li>
<li>Material scatter dominates; among the engineering inputs, web thickness, blade load and speed matter most, temperatures less.</li>
<li>Burst speed ratio: median {pr['burst_median']:.2f}, 1-in-1000 value {pr['burst_q0.001']:.2f}; no sample fell below 1.2.</li>
</ul>
<p>The input distributions are assumptions chosen to show the method; the numbers are not engine data.</p>

<h2>11. Conclusions and recommendations</h2>
<ol>
<li>The axial web holes limit life, because the thin web carries a high radial stress from the rim.
A thicker web or a local boss around the holes, or moving the holes to a lower-stress radius, is the most
effective change. The hub fillet radius should stay at {g['R_fillet']*1e3:.0f} mm or more so that the fillet does not
become critical again.</li>
<li>Burst margin is adequate ({dp['summary']['burst_speed_ratio']:.2f} against an indicative 1.2) and is most sensitive to rim load.</li>
<li>Hub width should be chosen together with the fillet radius, not to minimise bore stress alone.</li>
<li>The thermal gradient adds about {100*split['thermal_s1']/split['total_s1']:.0f} % to the hub fillet stress at steady state.
The transient take-off gradient is larger, but for this disc it raises the peak stress by less than
{100*max(abs(v['peak_MPa']/v['steady_takeoff_MPa']-1) for v in msl.values())+0.05:.1f} %, so a steady take-off assessment is adequate here.
The same check should be repeated for any disc with a larger thermal share.</li>
<li>Damage tolerance, not crack initiation, decides the web-hole design: an assumed 0.38 mm flaw grows to failure in about
{dtl['web hole']['cycles']:,.0f} flights. Reduce the hole stress (thicker web or local boss) or justify a smaller initial flaw by inspection.</li>
<li>Declared lives should use a statistically reduced value: the 1-in-1000 initiation life is {pr['B0.1']:,.0f} flights, against a median of
{pr['median']:,.0f}.</li>
<li>For the shaft, the fillet radius is the main lever: from {sh['kt_vs_rho'][0]['rho_mm']:.1f} to {sh['kt_vs_rho'][-1]['rho_mm']:.0f} mm the
Goodman safety factor rises from {sh['kt_vs_rho'][0]['hcf_safety']:.2f} to {sh['kt_vs_rho'][-1]['hcf_safety']:.2f}.</li>
<li>Next steps: a 3D solid model of the web hole with a corner crack, temperature-dependent material data, and bending of the
shaft by a non-axisymmetric (Fourier) element.</li>
</ol>

<h2>12. Limitations</h2>
<ul>
<li>Transient heat transfer uses assumed air temperatures and heat transfer coefficients, not measured or CFD values.</li>
<li>Temperature-independent material properties; room-temperature data at up to {f(op['T_rim'])} °C overstates strength.</li>
<li>Estimated (not tested) strain-life constants; mean-curve life without the statistical scatter
factors used for safe-life declaration; crack growth uses an assumed K<sub>IC</sub> and initial flaw and linear elastic fracture mechanics.</li>
<li>Monte Carlo input distributions are assumptions; shaft bending uses the tension K<sub>t</sub> rather than an FE solution.</li>
<li>Non-axisymmetric features (holes, slots) are handled with an analytical concentration factor, not 3D FE.</li>
<li>Linear elastic FE with a local Neuber correction; no creep, no shaft interference fit, no blade attachment detail.</li>
<li>Illustrative geometry and loads; not representative of any specific engine.</li>
</ul>

<h2>References</h2>
<ol style="font-size:8.8pt">
<li>Timoshenko, S.P., Goodier, J.N. (1970). Theory of Elasticity, 3rd ed. McGraw-Hill.</li>
<li>Robinson, E.L. (1944). Bursting tests of steam-turbine disk wheels. Trans. ASME 66.</li>
<li>Pilkey, W.D., Pilkey, D.F. (2008). Peterson's Stress Concentration Factors, 3rd ed. Wiley.</li>
<li>Neuber, H. (1961). Theory of stress concentration for shear-strained prismatical bodies with arbitrary nonlinear stress-strain law. J. Appl. Mech. 28.</li>
<li>Smith, K.N., Watson, P., Topper, T.H. (1970). A stress-strain function for the fatigue of metals. J. Materials 5.</li>
<li>Bäumel, A., Seeger, T. (1990). Materials Data for Cyclic Loading, Supplement 1. Elsevier.</li>
<li>ASM Aerospace Specification Metals. Titanium Ti-6Al-4V (Grade 5), Annealed, data sheet.</li>
<li>Special Metals Corporation. INCONEL alloy 718, publication SMC-045.</li>
<li>ASTM E1049-85 (reapproved 2017). Standard Practices for Cycle Counting in Fatigue Analysis. ASTM International.</li>
<li>Dhondt, G. CalculiX CrunchiX User's Manual, version 2.24. www.dhondt.de.</li>
<li>Tada, H., Paris, P.C., Irwin, G.R. (2000). The Stress Analysis of Cracks Handbook, 3rd ed. ASME Press.</li>
<li>Ritchie, R.O., Boyce, B.L., Campbell, J.P., Roder, O. (1998). High-cycle fatigue of turbine engine alloys. Fatigue Symposium, Society of Materials Science, Japan (summary: www2.lbl.gov/ritchie).</li>
<li>Paris, P., Erdogan, F. (1963). A critical analysis of crack propagation laws. J. Basic Eng. 85.</li>
</ol>
</body></html>"""

(OUT / "AxiDisc_Technical_Report.html").write_text(html, encoding="utf-8")
print("wrote", OUT / "AxiDisc_Technical_Report.html")
