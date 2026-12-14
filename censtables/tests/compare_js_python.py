"""Cross-check of the browser engine (js/censtables.js, embedded in the СППР widget)
against this Python package. Requires node. Theory must agree to ~1e-8; Monte-Carlo
(different RNG) must agree within noise.

    python tests/compare_js_python.py
"""
import json, os, subprocess, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
import censtables as C
C.load_plugin(os.path.join(ROOT, "examples", "loglogistic.py"))

JS = r"""
const {CRT}=require(process.argv[1]);const out=[];
for(const f of ['exponential','weibull','gompertz','loglogistic']){const D=CRT.makeDist({kind:f});
 for(const k of ['type1','type2','hybrid','random'])for(const b of [0.5,0.75,1.0])for(const ia of ['alt','null']){
  const r=CRT.theorPowerAlt(D,D.rates,D.shapes,100,{kind:k,beta:b},0.05,0,0.35*D.rates[0],ia);out.push([f,k,b,ia,r.power,r.I]);}}
const mc=[];for(const f of ['exponential','weibull']){const D=CRT.makeDist({kind:f});
 for(const k of ['type1','type2']){const s=CRT.mcSummary(D,D.rates,D.shapes,100,{kind:k,beta:0.5},0.05,0,0.35,4000,0);
  mc.push([f,k,s.size,s.size_lr,s.size_score,s.power,s.power_lr,s.power_score]);}}
console.log(JSON.stringify({theory:out,mc}));
"""
res = json.loads(subprocess.check_output(["node", "-e", JS, os.path.join(ROOT, "js", "censtables.js")]))
dmax = 0.0
for f, k, b, ia, p, I in res["theory"]:
    d = C.get_distribution(f); R = list(d.default_rates); S = list(d.default_shapes)
    pp, _, II = C.theoretical_power_fixed_alt(d, R, S, 100, C.Scheme(k, b), 0.05, 0, 0.35 * R[0], info_at=ia)
    dmax = max(dmax, abs(p - pp), abs(I / II - 1))
print(f"theory: {len(res['theory'])} cells, max |diff| = {dmax:.2e}")
zs = []
for f, k, *js in res["mc"]:
    s = C.mc_summary(f, None or list(C.get_distribution(f).default_rates), list(C.get_distribution(f).default_shapes),
                     100, C.Scheme(k, 0.5), 0.05, 0, 0.35, 4000, 0)
    py = [s[x] for x in ("size", "size_lr", "size_score", "power", "power_lr", "power_score")]
    for x, y in zip(js, py):
        p = (x + y) / 2; zs.append((x - y) / np.sqrt(max(p * (1 - p), 1e-4) * 2 / 4000))
print(f"monte-carlo: {len(zs)} cells, max |z| = {max(map(abs, zs)):.2f} (noise if < ~3)")
ok = dmax < 1e-6 and max(map(abs, zs)) < 3.5
print("OK" if ok else "MISMATCH"); sys.exit(0 if ok else 1)
