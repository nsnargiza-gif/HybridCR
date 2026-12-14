"""Independent validation of the theory layer (answers "validated only against itself").

Run from the package root:   python tests/independent_validation.py
(optional: `pip install mpmath` for check B, `node` for check E)

A. Re-derivation of EVERY cell of example_output/censtables_reference.json (I, lambda*, power,
   n*) with scipy only: own hazard formulas, own quantiles / random-censoring rate, adaptive
   quadrature on geometric panels (epsrel 1e-12). Does not import censtables.
B. mpmath (25 significant digits, tanh-sinh quadrature) for every distinct (family, cause,
   scheme, beta, convention) information value of the reference with a deterministic design
   (Type-I / II / hybrid, and random censoring at beta = 1, i.e. integrals to infinity,
   including the heavy log-logistic tail): independent integrator and arithmetic. Random
   censoring with beta < 1 (nested root of an integral) is covered by A.
C. Weibull with EQUAL shapes, closed form I_jj = beta / (a_j a_sum) (Type-I / Type-II at the
   self-consistent design), against censtables.
D. Numerical path of censtables (distributions given ONLY by their hazard: numerical Lambda,
   d/da log lambda, quantiles) against the closed forms, on the reference grid.
E. Same as D for the browser engine (js/censtables.js, custom hazard-only distributions).
F. Exact finite-n information for Type-II / hybrid (operational_information_n) against the
   Monte-Carlo mean observed information (exponential, Weibull, heavy-tailed log-logistic k=0.7).
G. Exact finite-n information, Python AND browser engine, against an independent mpmath
   tanh-sinh integral on a dense geometric grid (ratio 1.25 from 1e-8 to S = e^-80, no
   beta-quantile hints) with closed-form hazards; plus the closed form for proportional
   models under Type-II, I_n = (r/n) / (a_j a_sum), r = ceil(beta n).
H. Numerical cumulative hazard (distributions given only by the hazard) against closed forms,
   Python and browser engine, log-logistic k in {0.7, 1, 1.5, 2, 3} and Weibull, t in [1e-3, 1e9].
I. (v2.7) Exact finite-n information against analytics on a full grid, Python AND browser:
   exponential Type-II, beta in {0.1, 0.2, 0.5, 0.9, 0.99, 1.0} x n in {50, 200, 2000}, both
   causes, two rate sets: I_n = (r/n)/(a_j a_sum), r = ceil(beta n) (exact, any n); at beta = 1
   Type-II and hybrid I_n equal the asymptotic I (no censoring); hybrid I_n <= min(Type-II I_n,
   Type-I I). Then every exponential Type-II n*_exact and I_n of the reference (the primary n*
   since 2.7) against a brute-force closed-form search: smallest n with
   delta^2 ceil(beta n) / (a_j' a_sum') >= lambda_req (scipy ncx2).
J. (v2.8) Primary n* as a STABLE threshold. g(n) = n delta^2 I_n(n) is not monotone for
   non-proportional models (plateaus of r = ceil(beta n)); n* must be the smallest n with
   g(m) >= lambda_req for all m >= n. Brute force in the browser engine (Weibull 1.5/1 and
   0.7/1.5, log-logistic 0.7/1.5; Type-II and hybrid; beta 0.1..0.9; both causes and
   conventions): n*-1 fails and no m in [n*, 2 n*] fails (1.25 n* when n* > 5000); Python required_n_exact
   equals the engine on a subset. Also r = ceil(beta n) is exact in floating point
   (beta = 0.07, n = 100 gives r = 7, not 8).
K. (v2.9) Heavy tails on EVERY cause (log-logistic k = 0.5/0.5 and 0.3/0.4: S = 1e-13 lies beyond
   t = 1e13), where v2.8 lost mass (Type-II I_n at beta = 1 was 11% low, the browser engine did not
   return): exact I_n (Type-II, beta 0.5 / 1, n 20 / 100) and the asymptotic I (Type-I, beta = 1)
   against the independent mpmath integral; Python and browser engine.
"""
import json, math, os, subprocess, sys
import numpy as np
from scipy import integrate, optimize, stats

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REF = os.path.join(ROOT, "example_output", "censtables_reference.json")
ref = json.load(open(REF))
OK = True

def report(name, ok, msg):
    global OK
    OK &= ok
    print(f"[{'OK' if ok else 'FAIL'}] {name}: {msg}")

# ------------------------------------------------------------------ A. scipy, no censtables
def fam(name, s):
    if name == 'exponential':
        return (lambda t, a: a + 0 * t, lambda t, a: a * t, lambda t, a: 1 / a + 0 * t)
    if name == 'weibull':
        return (lambda t, a: a * s * t ** (s - 1), lambda t, a: a * t ** s, lambda t, a: 1 / a + 0 * t)
    if name == 'gompertz':
        return (lambda t, a: a * np.exp(s * t), lambda t, a: a * np.expm1(s * t) / s, lambda t, a: 1 / a + 0 * t)
    if name == 'loglogistic':
        return (lambda t, a: a * s * (a * t) ** (s - 1) / (1 + (a * t) ** s), lambda t, a: np.log1p((a * t) ** s),
                lambda t, a: (s / a) / (1 + (a * t) ** s))
    raise KeyError(name)

def model(c, rates):
    F = [fam(c['family'], s) for s in c['shapes']]
    S = lambda t: math.exp(-sum(f[1](t, a) for f, a in zip(F, rates)))
    lam0 = lambda t: sum(f[0](t, a) for f, a in zip(F, rates))
    return F, S, lam0

def quantile(S, p):
    if p >= 1: return math.inf
    hi = 1.0
    while S(hi) > 1 - p: hi *= 2
    return optimize.brentq(lambda t: S(t) - (1 - p), 0, hi, xtol=1e-14, rtol=1e-14)

def tup(c, rates):
    F, _, _ = model(c, rates); L = lambda t: sum(f[1](t, a) for f, a in zip(F, rates)) - 80
    hi = 1.0
    while L(hi) < 0: hi *= 2
    return optimize.brentq(L, 0, hi, xtol=1e-12)

def quad(f, a, b):
    pts = [a]; x = max(a, 1e-3)
    while x < b: pts.append(x); x *= 4
    pts.append(b); pts = sorted(set(pts))
    return sum(integrate.quad(f, u, v, limit=500, epsabs=0, epsrel=1e-12)[0] for u, v in zip(pts[:-1], pts[1:]))

def design_null(c):
    _, S, lam0 = model(c, c['rates']); b = c['beta']; sk = c['scheme']
    if sk in ('type1', 'hybrid'): return quantile(S, b)
    if sk == 'random':
        if b >= 1: return 0.0
        U = tup(c, c['rates'])
        fr = lambda rho: quad(lambda t: lam0(t) * S(t) * math.exp(-rho * t), 0, U) - b
        hi = 1.0
        while fr(hi) > 0: hi *= 2
        return optimize.brentq(fr, 0, hi, xtol=1e-15)
    return None

def info(c, rates, design):
    F, S, _ = model(c, rates); j = c['j']; a = rates[j]; f = F[j]; b = c['beta']; sk = c['scheme']
    g = lambda t: f[2](t, a) ** 2 * f[0](t, a) * S(t)
    U = tup(c, rates)
    if sk == 'random':
        return quad(lambda t: g(t) * math.exp(-design * t), 0, U)
    q = quantile(S, b)
    tau = q if sk == 'type2' else (design if sk == 'type1' else min(q, design))
    return quad(g, 0, min(tau, U))

mx = dict(I=0, lam=0, power=0); nst = 0; cache = {}
for c in ref['cases']:
    d = design_null(c); pt = list(c['rates'])
    if c['info_at'] == 'alt': pt[c['j']] += c['delta']
    I = info(c, pt, d); lam = c['n'] * c['delta'] ** 2 * I
    crit = stats.chi2.ppf(1 - c['alpha'], 1); pw = stats.ncx2.sf(crit, 1, lam)
    k = (c['family'], c['j'], c['scheme'], c['beta'], c['info_at'])
    if k not in cache:
        lr = optimize.brentq(lambda l: stats.ncx2.sf(crit, 1, l) - c.get('target', .8), 1e-9, 200, xtol=1e-13)
        cache[k] = math.ceil(lr / (c['delta'] ** 2 * I))
    nst += cache[k] == c['nstar']
    mx['I'] = max(mx['I'], abs(I / c['I'] - 1)); mx['lam'] = max(mx['lam'], abs(lam / c['lam'] - 1))
    mx['power'] = max(mx['power'], abs(pw - c['power']))
N = len(ref['cases'])
report("A scipy re-derivation", mx['I'] < 1e-6 and mx['power'] < 1e-6 and nst == N,
       f"{N} cells, max rel dI {mx['I']:.1e}, max rel dlambda {mx['lam']:.1e}, "
       f"max |dpower| {mx['power']:.1e}, n* equal {nst}/{N}")

# ------------------------------------------------------------------ B. mpmath 25 digits
try:
    import mpmath as mp
    mp.mp.dps = 25
    def mfam(name, s):
        s = mp.mpf(s) if s is not None else None
        if name == 'exponential': return (lambda t, a: a, lambda t, a: a * t, lambda t, a: 1 / a)
        if name == 'weibull': return (lambda t, a: a * s * t ** (s - 1), lambda t, a: a * t ** s, lambda t, a: 1 / a)
        if name == 'gompertz': return (lambda t, a: a * mp.e ** (s * t), lambda t, a: a * mp.expm1(s * t) / s, lambda t, a: 1 / a)
        return (lambda t, a: a * s * (a * t) ** (s - 1) / (1 + (a * t) ** s), lambda t, a: mp.log1p((a * t) ** s),
                lambda t, a: (s / a) / (1 + (a * t) ** s))
    def mI(c):
        r0 = [mp.mpf(x) for x in c['rates']]; F = [mfam(c['family'], s) for s in c['shapes']]
        S0 = lambda t, R: mp.e ** (-sum(f[1](t, a) for f, a in zip(F, R)))
        l0 = lambda t, R: sum(f[0](t, a) for f, a in zip(F, R))
        b = mp.mpf(c['beta']); j = c['j']; sk = c['scheme']
        q = lambda R: mp.findroot(lambda t: S0(t, R) - (1 - b), mp.mpf(quantile(model(c, [float(x) for x in R])[1], float(b))))
        pt = list(r0)
        if c['info_at'] == 'alt': pt[j] += mp.mpf(c['delta'])
        g = lambda t: F[j][2](t, pt[j]) ** 2 * F[j][0](t, pt[j]) * S0(t, pt)
        brk = lambda U: [mp.mpf(0)] + [mp.mpf(4) ** k / 1000 for k in range(0, 40) if mp.mpf(4) ** k / 1000 < U] + [U]
        def upper(R):   # S(U) = e^-120: the remaining tail is below 1e-50 of the integral
            H = lambda t: sum(f[1](t, a) for f, a in zip(F, R))
            lo, hi = mp.mpf(0), mp.mpf(1)
            while H(hi) < 120: hi *= 2
            for _ in range(200):
                mid = (lo + hi) / 2
                lo, hi = (mid, hi) if H(mid) < 120 else (lo, mid)
            return hi
        if sk == 'random' or b >= 1:   # random: beta = 1 only (see docstring)
            return mp.quad(g, brk(upper(pt)))
        T0 = q(r0); tq = q(pt)
        tau = tq if sk == 'type2' else (T0 if sk == 'type1' else min(tq, T0))
        return mp.quad(g, brk(tau))
    seen = {}; worst = 0.0
    for c in ref['cases']:
        k = (c['family'], c['j'], c['scheme'], c['beta'], c['info_at'])
        if k in seen or (c['scheme'] == 'random' and c['beta'] < 1): continue
        v = mI(c); seen[k] = v; worst = max(worst, float(abs(mp.mpf(c['I']) / v - 1)))
    report("B mpmath (25 digits)", worst < 1e-8, f"{len(seen)} distinct information values, max rel diff {worst:.1e}")
except ImportError:
    print("[skip] B mpmath not installed (pip install mpmath)")

# ------------------------------------------------------------------ C/D/F: need censtables
sys.path.insert(0, ROOT)
from censtables import core as C, Distribution, register
from censtables.distributions import get

worst = 0.0; ncell = 0
for gam in (0.7, 1.0, 1.5, 3.0):
    for rates in ((1.0, 0.5), (0.3, 2.0, 0.7)):
        asum = sum(rates)
        for sk in ("type1", "type2"):
            for b in (0.3, 0.5, 0.75, 1.0):
                for j in range(len(rates)):
                    I = C.operational_information("weibull", list(rates), [gam] * len(rates), C.Scheme(sk, b), j=j)
                    worst = max(worst, abs(I / (b / (rates[j] * asum)) - 1)); ncell += 1
report("C Weibull equal shapes, closed form beta/(a_j a_sum)", worst < 1e-8, f"{ncell} cells, max rel diff {worst:.1e}")

class WeiNum(Distribution):
    name = "weibull_num"; default_rates = (1.0, 0.5); default_shapes = (1.5, 0.7)
    def hazard(self, t, a, s): return a * s * np.power(t, s - 1)
class GomNum(Distribution):
    name = "gompertz_num"; default_rates = (0.01, 0.005); default_shapes = (0.05, 0.03)
    def hazard(self, t, a, s): return a * np.exp(s * t)
class LLNum(Distribution):
    name = "loglogistic_num"; default_rates = (1.0, 0.5); default_shapes = (2.0, 1.5)
    def hazard(self, t, a, k): return a * k * np.power(a * t, k - 1) / (1.0 + np.power(a * t, k))
for cls in (WeiNum, GomNum, LLNum): register(cls)
NUM = {"weibull": "weibull_num", "gompertz": "gompertz_num", "loglogistic": "loglogistic_num"}
worstI = worstP = 0.0; ncell = 0
for c in ref['cases']:
    if c['family'] not in NUM or c['n'] != ref['cases'][0]['n']: continue
    p, _, I = C.theoretical_power_fixed_alt(get(NUM[c['family']]), c['rates'], c['shapes'], c['n'],
                                            C.Scheme(c['scheme'], c['beta']), c['alpha'], j=c['j'],
                                            delta=c['delta'], info_at=c['info_at'])
    worstI = max(worstI, abs(I / c['I'] - 1)); worstP = max(worstP, abs(p - c['power'])); ncell += 1
report("D Python hazard-only path vs closed forms", worstI < 1e-5 and worstP < 1e-5,
       f"{ncell} cells (Weibull, Gompertz, log-logistic), max rel dI {worstI:.1e}, max |dpower| {worstP:.1e}")

JS = r"""
const {CRT}=require(process.argv[1]); const ref=require(process.argv[2]);
const E={weibull:'a*s*pow(t,s-1)', gompertz:'a*exp(s*t)', loglogistic:'a*s*pow(a*t,s-1)/(1+pow(a*t,s))'};
let wI=0,wP=0,m=0; const n0=ref.cases[0].n;
for(const c of ref.cases){ if(!E[c.family]||c.n!==n0) continue;
  const D=CRT.makeDist({kind:'custom',expr:E[c.family]});
  const r=CRT.theorPowerAlt(D,c.rates,c.shapes,c.n,{kind:c.scheme,beta:c.beta},c.alpha,c.j,c.delta,c.info_at);
  wI=Math.max(wI,Math.abs(r.I/c.I-1)); wP=Math.max(wP,Math.abs(r.power-c.power)); m++; }
console.log(JSON.stringify({m,wI,wP}));
"""
try:
    out = json.loads(subprocess.check_output(["node", "-e", JS, os.path.join(ROOT, "js", "censtables.js"), REF]))
    report("E browser hazard-only path vs closed forms", out['wI'] < 1e-5 and out['wP'] < 1e-5,
           f"{out['m']} cells, max rel dI {out['wI']:.1e}, max |dpower| {out['wP']:.1e}")
except (OSError, subprocess.CalledProcessError) as e:
    print(f"[skip] E node not available ({e})")

from censtables.distributions import load_plugin
load_plugin(os.path.join(ROOT, "examples", "loglogistic.py"))
worst = 0.0; rows = []
for famn, sh, rates in (("exponential", [None, None], [1.0, 0.5]), ("weibull", [1.5, 0.7], [1.0, 0.5]),
                        ("loglogistic", [0.7, 1.5], [1.0, 0.5])):
    for sk in ("type2", "hybrid"):
        for b in ((0.3, 0.5) if famn == "loglogistic" else (0.5, 0.75)):
            for n in (50, 200):
                sc = C.Scheme(sk, b)
                In = C.operational_information_n(famn, rates, sh, sc, n)
                I = C.operational_information(famn, rates, sh, sc)
                s = C.mc_summary(famn, rates, sh, n, sc, 0.05, 0, 0.0, R=4000, seed=1)
                z = s["emp_I"] / In - 1; worst = max(worst, abs(z))
                rows.append(f"{famn[:3]} {sk} b={b} n={n}: emp/I_inf={s['emp_I']/I:.3f} emp/I_n={s['emp_I']/In:.3f}")
report("F exact finite-n information (Type-II, hybrid) vs MC, R=4000", worst < 0.01,
       f"{len(rows)} cells, max |emp/I_n - 1| {worst:.4f}")
for r in rows: print("    " + r)

# ------------------------------------------------------------------ G. I_n vs mpmath / closed form
GCASES = [(f, R, Sh, k, b, n) for f, R, Sh in (("exponential", [1.35, 0.5], [None, None]),
                                                ("weibull", [1.0, 0.5], [1.5, 1.0]),
                                                ("loglogistic", [1.0, 0.5], [0.7, 1.5]))
          for k in ("type2", "hybrid") for b in (0.3, 0.5, 0.75) for n in (30, 50, 200)]
def _mp_In(c):
    import mpmath as mp
    mp.mp.dps = 15
    f, R, Sh, kind, b, n = c
    def h(t, a, s):
        if f == 'exponential': return a
        if f == 'weibull': return a * s * t ** (s - 1)
        return a * s * (a * t) ** (s - 1) / (1 + (a * t) ** s)
    def Hc(t, a, s):
        if f == 'exponential': return a * t
        if f == 'weibull': return a * t ** s
        return mp.log1p((a * t) ** s)
    dl = (lambda t, a, s: (s / a) / (1 + (a * t) ** s)) if f == 'loglogistic' else (lambda t, a, s: 1 / a)
    R = [mp.mpf(x) for x in R]; H = lambda t: sum(Hc(t, a, s) for a, s in zip(R, Sh))
    def inv(y):
        lo, hi = mp.mpf(0), mp.mpf(1)
        while H(hi) < y: hi *= 2
        for _ in range(100):
            mid = (lo + hi) / 2; lo, hi = (mid, hi) if H(mid) < y else (lo, mid)
        return hi
    U = inv(80)
    if kind == 'hybrid': U = min(U, inv(-mp.log(1 - mp.mpf(b))))
    r = min(max(math.ceil(b * n - 1e-9), 1), n)
    g = lambda u: dl(u, R[0], Sh[0]) ** 2 * h(u, R[0], Sh[0]) * mp.e ** (-H(u)) * stats.binom.cdf(r - 1, n - 1, float(-mp.expm1(-H(u))))
    pts = [mp.mpf(0)]; t = mp.mpf('1e-8')
    while t < U: pts.append(t); t *= mp.mpf('1.25')
    return float(mp.quad(g, pts + [U]))
try:
    import mpmath  # noqa: F401
    import multiprocessing as mpc
    with mpc.get_context("fork").Pool(min(4, os.cpu_count() or 1)) as pool: mpv = pool.map(_mp_In, GCASES)
    py = [C.operational_information_n(f, R, Sh, C.Scheme(k, b), n) for f, R, Sh, k, b, n in GCASES]
    JSG = r'''
const {CRT}=require(process.argv[1]); const cs=JSON.parse(process.argv[2]);
console.log(JSON.stringify(cs.map(([f,R,Sh,k,b,n])=>{ const D=CRT.BUILTIN[f](); return CRT.opInfoN(D,R,Sh,{kind:k,beta:b},0,n); })));'''
    try:
        js = json.loads(subprocess.check_output(["node", "-e", JSG, os.path.join(ROOT, "js", "censtables.js"), json.dumps(GCASES)]))
    except (OSError, subprocess.CalledProcessError):
        js = None
    wp = max(abs(a / m - 1) for a, m in zip(py, mpv))
    wj = max(abs(a / m - 1) for a, m in zip(js, mpv)) if js else float('nan')
    wc = 0.0; ncf = 0
    for (f, R, Sh, k, b, n), m in zip(GCASES, mpv):
        if f == 'exponential' and k == 'type2':
            wc = max(wc, abs(m / ((math.ceil(b * n - 1e-9) / n) / (R[0] * sum(R))) - 1)); ncf += 1
    report("G exact I_n vs independent mpmath (dense grid)", wp < 1e-8 and (js is None or wj < 1e-8) and wc < 1e-8,
           f"{len(GCASES)} cells, max rel Python {wp:.1e}, browser {wj:.1e}; closed form (r/n)/(a_j a_sum) {ncf} cells {wc:.1e}")
except ImportError:
    print("[skip] G mpmath not installed")

# ------------------------------------------------------------------ H. numerical Lambda
tg = np.logspace(-3, 9, 121); wH = 0.0
for k in (0.7, 1.0, 1.5, 2.0, 3.0):
    for a in (0.3, 1.0, 2.0):
        num = np.array([LLNum().cum_hazard(np.array([t]), a, k)[0] for t in tg])
        wH = max(wH, float(np.max(np.abs(num / np.log1p((a * tg) ** k) - 1))))
for s_ in (0.5, 1.5, 3.0):
    num = np.array([WeiNum().cum_hazard(np.array([t]), 1.0, s_)[0] for t in tg[tg < 1e3]])
    wH = max(wH, float(np.max(np.abs(num / tg[tg < 1e3] ** s_ - 1))))
JSH = r'''
const {CRT}=require(process.argv[1]); let w=0;
const D=CRT.makeDist({kind:'custom',expr:'a*s*pow(a*t,s-1)/(1+pow(a*t,s))'});
const W=CRT.makeDist({kind:'custom',expr:'a*s*pow(t,s-1)'});
for(const k of [0.7,1,1.5,2,3]) for(const a of [0.3,1,2]) for(let e=-3;e<=9;e+=0.1){ const t=Math.pow(10,e);
  w=Math.max(w,Math.abs(D.cum(t,a,k)/Math.log1p(Math.pow(a*t,k))-1)); }
for(const s of [0.5,1.5,3]) for(let e=-3;e<3;e+=0.1){ const t=Math.pow(10,e); w=Math.max(w,Math.abs(W.cum(t,1,s)/Math.pow(t,s)-1)); }
console.log(w);'''
try:
    wJ = float(subprocess.check_output(["node", "-e", JSH, os.path.join(ROOT, "js", "censtables.js")]))
except (OSError, subprocess.CalledProcessError):
    wJ = float('nan')
report("H numerical cumulative hazard vs closed forms", wH < 1e-10 and not (wJ >= 1e-10),
       f"t in [1e-3, 1e9], log-logistic k 0.7..3 and Weibull: max rel Python {wH:.1e}, browser {wJ:.1e}")
# ------------------------------------------------------------------ I. I_n vs analytics, n*_exact
IB = (0.1, 0.2, 0.5, 0.9, 0.99, 1.0); IN = (50, 200, 2000); ICASES = []
for R_ in ([1.0, 0.5], [0.3, 2.0]):
    for j_ in (0, 1):
        for b in IB:
            for n in IN:
                ICASES.append((R_, j_, b, n))
cf = [(math.ceil(b * n - 1e-12) / n) / (R_[j_] * sum(R_)) for R_, j_, b, n in ICASES]
pyI = [C.operational_information_n("exponential", R_, [None] * 2, C.Scheme("type2", b), n, j=j_) for R_, j_, b, n in ICASES]
JSI = r"""
const {CRT}=require(process.argv[1]); const cs=JSON.parse(process.argv[2]); const D=CRT.BUILTIN.exponential();
const out=cs.map(([R,j,b,n])=>[CRT.opInfoN(D,R,[null,null],{kind:'type2',beta:b},j,n),
  CRT.opInfoN(D,R,[null,null],{kind:'hybrid',beta:b},j,n), CRT.opInfo(D,R,[null,null],{kind:'type1',beta:b},j)]);
console.log(JSON.stringify(out));"""
try:
    jsI = json.loads(subprocess.check_output(["node", "-e", JSI, os.path.join(ROOT, "js", "censtables.js"), json.dumps(ICASES)]))
except (OSError, subprocess.CalledProcessError) as e:
    print(f"    (browser part skipped: {e})"); jsI = None
wpI = max(abs(a / c - 1) for a, c in zip(pyI, cf))
wjI = max(abs(x[0] / c - 1) for x, c in zip(jsI, cf)) if jsI else float('nan')
w1 = 0.0; ordv = 0
for (R_, j_, b, n), c in zip(ICASES, cf):
    hyb = C.operational_information_n("exponential", R_, [None] * 2, C.Scheme("hybrid", b), n, j=j_)
    t1 = C.operational_information("exponential", R_, [None] * 2, C.Scheme("type1", b), j=j_)
    if b == 1.0:
        w1 = max(w1, abs(hyb / c - 1), abs(1 / (R_[j_] * sum(R_)) / c - 1))
    if hyb > min(c, t1) * (1 + 1e-9): ordv += 1
    if jsI:
        x = jsI[ICASES.index((R_, j_, b, n))]
        if b == 1.0: w1 = max(w1, abs(x[1] / c - 1))
        if x[1] > min(x[0], x[2]) * (1 + 1e-9): ordv += 1
# reference: primary n* (exact I_n) for every exponential Type-II cell, brute force from the closed form
wIn = 0.0; nbad = 0; nref = 0
for c in ref["cases"]:
    if c["family"] != "exponential" or c["scheme"] != "type2" or "nstar_exact" not in c: continue
    R_ = list(c["rates"]); j_ = c["j"]; b = c["beta"]
    P = R_[:]; P[j_] += c["delta"] if c["info_at"] == "alt" else 0.0
    den = P[j_] * sum(P)
    wIn = max(wIn, abs(c["In"] / ((math.ceil(b * c["n"] - 1e-12) / c["n"]) / den) - 1))
    crit = stats.chi2.ppf(1 - c["alpha"], 1)
    lam = optimize.brentq(lambda l: stats.ncx2.sf(crit, 1, l) - c["target"], 1e-9, 200, xtol=1e-14)
    n = 1
    while c["delta"] ** 2 * math.ceil(b * n - 1e-12) / den < lam: n += 1
    nref += 1; nbad += (n != c["nstar_exact"])
report("I exact I_n vs analytics; primary n* (I_n) in the reference",
       wpI < 1e-8 and not (wjI >= 1e-8) and w1 < 1e-8 and ordv == 0 and nref > 0 and nbad == 0 and wIn < 1e-8,
       f"exp. Type-II beta {IB} x n {IN} x 2 causes x 2 rate sets ({len(ICASES)} cells): max rel Python "
       f"{wpI:.1e}, browser {wjI:.1e}; beta=1 Type-II/hybrid = asymptotic I: {w1:.1e}; hybrid <= min(Type-II, "
       f"Type-I) violations {ordv}; reference: {nref} n*_exact cells, mismatches {nbad}, I_n max rel {wIn:.1e}")
# ------------------------------------------------------------------ J. stable n*, exact r
JSJ = r"""
const {CRT}=require(process.argv[1]); const lr=+process.argv[2]; const out={cells:0,bad:[],sub:[]};
const cases=[['weibull',[1,0.5],[1.5,1.0]],['weibull',[1,0.5],[0.7,1.5]],['loglogistic',[1,0.5],[0.7,1.5]]];
for(const [f,R,Sh] of cases){const D=CRT.BUILTIN[f]();
 for(const kind of ['type2','hybrid']) for(const b of [0.1,0.3,0.5,0.75,0.9]) for(const ia of ['alt','null']) for(const j of [0,1]){
  const delta=0.35*R[j]; const ns=CRT.requiredNExact(D,R,Sh,kind,b,0.8,0.05,delta,j,ia); out.cells++;
  const g=n=>n*delta*delta*CRT.theorInfoN(D,R,Sh,n,{kind,beta:b},j,delta,ia);
  let fail=g(ns-1)>=lr?1:0; const top=ns>5000?Math.ceil(ns*1.25):2*ns; for(let n=ns;n<=top;n++) if(g(n)<lr) fail++;
  if(fail) out.bad.push([f,Sh,kind,b,ia,j,ns]);
  if(b===0.5&&ia==='null'&&ns<1500) out.sub.push([f,R,Sh,kind,b,ia,j,ns]); }}
const D=CRT.BUILTIN.exponential(); out.r7=CRT.opInfoN(D,[1,0.5],[null,null],{kind:'type2',beta:0.07},0,100)*1.5*100;
console.log(JSON.stringify(out));"""
crit = stats.chi2.ppf(0.95, 1)
lamJ = optimize.brentq(lambda l: stats.ncx2.sf(crit, 1, l) - 0.8, 1e-9, 200, xtol=1e-14)
try:
    oj = json.loads(subprocess.check_output(["node", "-e", JSJ, os.path.join(ROOT, "js", "censtables.js"), repr(lamJ)]))
    from censtables import tables as TT
    pyJ = [TT.required_n_exact(f, R_, Sh_, k, b, 0.8, 0.05, 0.35 * R_[j_], j_, ia)
           for f, R_, Sh_, k, b, ia, j_, ns in oj["sub"]]
    subbad = sum(p != c[-1] for p, c in zip(pyJ, oj["sub"]))
    r7py = C.operational_information_n("exponential", [1, 0.5], [None] * 2, C.Scheme("type2", 0.07), 100) * 150
    okJ = not oj["bad"] and subbad == 0 and abs(oj["r7"] - 7) < 1e-9 and abs(r7py - 7) < 1e-9
    report("J stable n* (non-monotone n I_n) and exact r", okJ,
           f"{oj['cells']} cells, unstable n* {len(oj['bad'])}; Python = engine {len(pyJ) - subbad}/{len(pyJ)}; "
           f"r(beta=0.07, n=100): engine {oj['r7']:.6f}, Python {r7py:.6f} (must be 7)")
except (OSError, subprocess.CalledProcessError) as e:
    print(f"[skip] J node not available ({e})")
# ------------------------------------------------------------------ K. heavy tails on every cause
def _mp_In_heavy(c):
    """log-logistic, all in mpmath (30 digits): decade breakpoints 1e-12..1e60 and infinity, binomial
       weight as a regularized incomplete beta, no truncation of the range."""
    import mpmath as mp
    mp.mp.dps = 30
    f, R, Sh, kind, b, n = c
    a = [mp.mpf(x) for x in R]; k = [mp.mpf(x) for x in Sh]
    H = lambda t: sum(mp.log1p((ai * t) ** ki) for ai, ki in zip(a, k))
    r = min(max(math.ceil(b * n - 1e-9), 1), n)
    def w(t):
        if r >= n: return mp.mpf(1)
        F = -mp.expm1(-H(t))
        return mp.betainc(n - r, r, 0, 1 - F, regularized=True)   # P(Bin(n-1, F) <= r-1)
    g = lambda t: ((k[0] / a[0]) / (1 + (a[0] * t) ** k[0])) ** 2 * a[0] * k[0] * (a[0] * t) ** (k[0] - 1) / (1 + (a[0] * t) ** k[0]) * mp.e ** (-H(t)) * w(t)
    return float(mp.quad(g, [0] + [mp.mpf(10) ** e for e in range(-12, 61)] + [mp.inf]))
try:
    import mpmath  # noqa: F401
    import multiprocessing as mpc
    KC = [("loglogistic", [1.0, 0.5], Sh_, "type2", b, n) for Sh_ in ([0.5, 0.5], [0.3, 0.4])
          for b in (0.5, 1.0) for n in (20, 100)]
    with mpc.get_context("fork").Pool(min(4, os.cpu_count() or 1)) as pool: mk = pool.map(_mp_In_heavy, KC)
    pk = [C.operational_information_n(f, R_, Sh_, C.Scheme(k, b), n) for f, R_, Sh_, k, b, n in KC]
    p1 = [C.operational_information(f, R_, Sh_, C.Scheme("type1", 1.0)) for f, R_, Sh_, k, b, n in KC]
    JSK = r"""const {CRT}=require(process.argv[1]); const cs=JSON.parse(process.argv[2]);
console.log(JSON.stringify(cs.map(([f,R,Sh,k,b,n])=>{ const D=CRT.BUILTIN[f](); return [CRT.opInfoN(D,R,Sh,{kind:k,beta:b},0,n), CRT.opInfo(D,R,Sh,{kind:'type1',beta:1},0)]; })));"""
    try:
        jk = json.loads(subprocess.check_output(["node", "-e", JSK, os.path.join(ROOT, "js", "censtables.js"), json.dumps(KC)], timeout=600))
    except (OSError, subprocess.CalledProcessError, subprocess.TimeoutExpired) as e:
        print(f"    (browser part failed: {e})"); jk = None
    wk = max(abs(a / m - 1) for a, m in zip(pk, mk))
    wkj = max(abs(x[0] / m - 1) for x, m in zip(jk, mk)) if jk else float('inf')
    w1k = max(abs(a / m - 1) for a, m, c in zip(p1, mk, KC) if c[4] == 1.0)
    w1j = max(abs(x[1] / m - 1) for x, m, c in zip(jk, mk, KC) if c[4] == 1.0) if jk else float('inf')
    report("K heavy tails on every cause vs mpmath", max(wk, wkj, w1k, w1j) < 1e-8,
           f"log-logistic 0.5/0.5 and 0.3/0.4, {len(KC)} cells: I_n max rel Python {wk:.1e}, browser {wkj:.1e}; "
           f"asymptotic I (beta=1) Python {w1k:.1e}, browser {w1j:.1e}")
except ImportError:
    print("[skip] K mpmath not installed")
print("ALL OK" if OK else "SOME CHECKS FAILED")
sys.exit(0 if OK else 1)
