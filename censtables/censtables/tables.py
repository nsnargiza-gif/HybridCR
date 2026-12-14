"""Table builders and LaTeX (booktabs) / CSV exporters.

Each builder returns a `Table`; `to_latex` renders booktabs, `to_csv` a flat CSV.
Monte-Carlo cells carry their standard error (MCSE); a cell is flagged (bold in
LaTeX, '*' in CSV) when the empirical value departs from theory by more than
2*MCSE, i.e. where the asymptotic approximation is actually violated.

Every builder takes a distribution NAME or a `Distribution` object; rates/shapes
default to the distribution's own defaults. Captions are generated from the
computed numbers (no family-specific hard-coded text), so any registered
distribution yields the full set of tables.
"""
from __future__ import annotations
import csv, io
from decimal import Decimal, ROUND_HALF_UP
import warnings
import numpy as np
from dataclasses import dataclass, field
from scipy import optimize, stats
from . import core as C

SCHEME_LABEL = {"type1": "Type-I", "type2": "Type-II", "hybrid": "Hybrid", "random": "Random"}

@dataclass
class Table:
    title: str
    label: str
    colspec: str
    header: list
    body: list
    footnote: str = ""
    facts: dict = field(default_factory=dict)   # computed numbers used in captions/recommendations

    def to_latex(self):
        def cell(c):
            if isinstance(c, tuple):
                txt, span = c
                return f"\\multicolumn{{{span}}}{{c}}{{{txt}}}" if span > 1 else txt
            return str(c)
        out = io.StringIO()
        out.write("\\begin{table}[htbp]\n\\centering\n")
        out.write(f"\\caption{{{self.title}}}\n\\label{{{self.label}}}\n\\small\n")
        out.write("\\begin{tabular}{" + self.colspec + "}\n\\toprule\n")
        for hr in self.header:
            out.write(" & ".join(cell(c) for c in hr) + " \\\\\n")
        out.write("\\midrule\n")
        for row in self.body:
            out.write(" & ".join(str(c) for c in row) + " \\\\\n")
        out.write("\\bottomrule\n\\end{tabular}\n")
        if self.footnote:
            out.write(f"\\\\[4pt]\n{{\\small {self.footnote}}}\n")
        out.write("\\end{table}\n")
        return out.getvalue()

    def to_csv(self):
        out = io.StringIO(); w = csv.writer(out)
        w.writerow([self.title])
        for hr in self.header:
            w.writerow([c[0] if isinstance(c, tuple) else c for c in hr])
        for row in self.body:
            w.writerow([_unbold(str(c)).replace("$", "") for c in row])
        if self.footnote:
            w.writerow([]); w.writerow([self.footnote])
        return out.getvalue()

def _f(x, d=3):
    """fixed-point text identical to JS Number.prototype.toFixed (half away from zero on the
       exact binary value) so Python tables and the widget print the same digits."""
    if not np.isfinite(x):
        return "--"
    q = Decimal(float(x)).quantize(Decimal(1).scaleb(-d), rounding=ROUND_HALF_UP)
    if q == 0:
        q = abs(q)                       # never print "-0" / "-0.000"
    return f"{q:.{d}f}"

def _sg(x, d=3):
    """signed fixed-point text without "-0"/"+-0" artefacts (same as JS sg)."""
    t = _f(x, d)
    return t if t.startswith("-") or t == "--" else "+" + t

def _unbold(t):
    """remove \\textbf{...} wrappers, keeping every other brace pair intact."""
    out = []; i = 0; key = "\\textbf{"
    while i < len(t):
        if t.startswith(key, i):
            depth = 1; k = i + len(key)
            while k < len(t) and depth:
                depth += (t[k] == "{") - (t[k] == "}"); k += 1
            out.append(_unbold(t[i + len(key):k - 1])); i = k
        else:
            out.append(t[i]); i += 1
    return "".join(out)

def _Ijj(j):
    return f"\\mathcal{{I}}_{{{j+1}{j+1}}}"

def _conv(info_at):
    """wording of the lambda* convention. Only the local-alternative version is a limit theorem
       (Delta = h/sqrt(n): lambda = h^2 I(theta_0)); with a FIXED Delta the Wald test is consistent
       (power -> 1) and n Delta^2 I(theta_1) is a plug-in approximation, not a limit."""
    return ("at the alternative $\\theta_1$ (plug-in approximation for a fixed alternative, not a limit theorem)"
            if info_at == "alt" else
            "at the null $\\theta_0$ (local-alternative limit, rigorous for $\\Delta=h/\\sqrt n$)")

def _bold(txt, flag):
    return f"\\textbf{{{txt}}}" if flag else txt


# ----------------------------------------------------------------------------
# distribution / spec helpers (every builder accepts a name OR a Distribution)
# ----------------------------------------------------------------------------
def _resolve(family, rates=None, shapes=None):
    """-> (dist, rates, shapes); missing rates/shapes come from the distribution."""
    dist = C.get_distribution(family)
    rates = list(dist.default_rates if rates is None else rates)
    if shapes is None or all(s is None for s in shapes):
        ds = list(dist.default_shapes)
        shapes = ds if len(ds) == len(rates) else [ds[0] if ds else None] * len(rates)
    return dist, rates, list(shapes)

def _spec(sp):
    """normalise a spec: a family name / Distribution, or a dict with keys
    family, [rates, shapes, name, labels]."""
    if not isinstance(sp, dict):
        sp = {"family": sp}
    dist, rates, shapes = _resolve(sp["family"], sp.get("rates"), sp.get("shapes"))
    labels = sp.get("labels") or [f"${dist.param_symbol}_{{{k+1}}}$" for k in range(len(rates))]
    return dist, rates, shapes, sp.get("name", dist.label()), labels

def _fmt_shapes(shapes):
    return ",".join(map(str, shapes))

def _pbind(s):
    """'P(T0 binds) under H0 / H1' for the hybrid scheme, '--' otherwise."""
    return "--" if not np.isfinite(s.get("p_bind", float("nan"))) else f"{s['p_bind']:.2f} / {s['p_bind_h1']:.2f}"

def _mcse(p, R):
    return np.sqrt(p * (1 - p) / R)

def required_n(family, rates=None, shapes=None, scheme_kind="type2", beta=0.5, target=0.80,
               alpha=0.05, delta=0.35, j=0, info_at=C.INFO_AT_DEFAULT):
    """first-order n* = ceil(lambda_req / (delta^2 I_jj(alt))) for the Wald test."""
    dist, rates, shapes = _resolve(family, rates, shapes)
    c = C.crit_chi2(1, alpha)
    lam_req = optimize.brentq(lambda lm: stats.ncx2.sf(c, df=1, nc=lm) - target, 0.0, 200.0)
    _, _, I_alt = C.theoretical_power_fixed_alt(dist, rates, shapes, 100, C.Scheme(scheme_kind, beta),
                                                alpha, j=j, delta=delta, info_at=info_at)
    return int(np.ceil(lam_req / (delta ** 2 * I_alt)))


def required_n_exact(family, rates=None, shapes=None, scheme_kind="type2", beta=0.5, target=0.80,
                     alpha=0.05, delta=0.35, j=0, info_at=C.INFO_AT_DEFAULT):
    """n* with the EXACT finite-n information I_n (Type-II / hybrid), I_n evaluated like the
       plug-in (at theta_1 for "alt", design fixed at the null). g(n) = n delta^2 I_n(n) is NOT
       monotone: r = ceil(beta n) is constant on plateaus of length ~1/beta, and inside a plateau
       g can fall slightly when the causes have different time profiles (unequal shapes). n* is
       therefore a stable threshold: n* = 1 + the last n with g(n) < lambda_req in a scanned range
       [n*-1, n*+W] (bisection, then an adaptive scan; W stops growing once g exceeds lambda_req by more
       than twice the largest dip inside a plateau). Verified for every m in that range; beyond it the
       rule is empirical (no failure up to 2 n* in check J), not a proof. Equals required_n for Type-I and
       random censoring, and the plain first crossing for proportional models (g monotone)."""
    dist, rates, shapes = _resolve(family, rates, shapes)
    if scheme_kind not in ("type2", "hybrid"):
        return required_n(dist, rates, shapes, scheme_kind, beta, target, alpha, delta, j, info_at)
    c = C.crit_chi2(1, alpha); sc = C.Scheme(scheme_kind, beta)
    lam_req = optimize.brentq(lambda lm: stats.ncx2.sf(c, df=1, nc=lm) - target, 0.0, 200.0)
    ok = lambda n: n * delta ** 2 * C.information_n_fixed_alt(dist, rates, shapes, n, sc, j, delta, info_at) >= lam_req
    hi = required_n(dist, rates, shapes, scheme_kind, beta, target, alpha, delta, j, info_at)
    while not ok(hi):
        hi = int(np.ceil(hi * 1.05)) + 1
    lo = max(1, int(hi * 0.8))
    while lo > 1 and ok(lo):
        lo = max(1, int(lo * 0.8))
    while hi - lo > 1:                     # ok(lo) false, ok(hi) true
        m = (lo + hi) // 2
        if ok(m): hi = m
        else: lo = m
    # stable threshold: hi-1 fails, so n* = 1 + the last failing n of the scanned range [hi-1, hi+W].
    # W adaptive (same rule as the browser engine): chunks of w = 4 ceil(1/beta) + 4 until the last
    # chunk has no failure and its minimum exceeds lambda_req by more than twice the largest dip
    # (g below its running maximum) seen so far. Empirical rule, not a proof (check J: brute force to 2 n*).
    w = 4 * int(np.ceil(1.0 / max(beta, 1e-9))) + 4
    g = lambda n: n * delta ** 2 * C.information_n_fixed_alt(dist, rates, shapes, n, sc, j, delta, info_at)
    last = end = hi - 1; run_max = -np.inf; dip = 0.0
    for _ in range(200):
        cmin = np.inf; cfail = False
        for n in range(end + 1, end + w + 1):
            v = g(n)
            if v < lam_req: last = n; cfail = True
            run_max = max(run_max, v); dip = max(dip, run_max - v); cmin = min(cmin, v)
        end += w
        if not cfail and cmin - lam_req > 2 * dip:
            break
    else:   # 200 chunks scanned without meeting the stopping rule: report it, never loop forever
        warnings.warn(f"required_n_exact: stability rule not met within W = {200 * w} above the first "
                      f"crossing (beta={beta}, scheme={scheme_kind}); returning 1 + last failing n = {last + 1}. "
                      f"Check g(m) = m*delta^2*I_n(m) beyond this range before using n*.", RuntimeWarning)
    return last + 1

# ----------------------------------------------------------------------------
# 1. MERGED power table across schemes: n, beta, scheme, E[events], size, power
# ----------------------------------------------------------------------------
def power_schemes_table(family, rates=None, shapes=None, schemes=("type1", "type2", "hybrid", "random"),
                        betas=(0.5, 1.0), ns=(50, 100, 200), alpha=0.05, delta=0.35,
                        R=5000, seed=0, j=0, info_at=C.INFO_AT_DEFAULT):
    fam, rates, shapes = _resolve(family, rates, shapes); a0 = rates[j]
    header = [["$n$", "$\\beta$", "Scheme", "$E[D]$", "Size (MCSE)",
               "Power Emp. (MCSE)", "Power Theor.", "$\\Delta$",
               "$\\hat\\beta_{H_1}$", "$P(T_0)$ $H_0/H_1$", f"${_Ijj(j)}$ emp."]]
    body = []; rows = []; in_gaps = []
    for n in ns:
        for b in betas:
            for sk in schemes:
                sc = C.Scheme(sk, b)
                s = C.mc_summary(fam, rates, shapes, n, sc, alpha, j=j, delta=delta,
                                 R=R, seed=seed + n)
                pth, lam, Ith = C.theoretical_power_fixed_alt(fam, rates, shapes, n, sc,
                                                              alpha, j=j, delta=delta, info_at=info_at)
                if sk in ("type2", "hybrid"):
                    in_gaps.append(C.information_n_fixed_alt(fam, rates, shapes, n, sc, j, delta, info_at) / Ith - 1)
                d = s["power"] - pth; flag = abs(d) > 2 * s["power_se"]
                body.append([str(n), _f(b, 2), SCHEME_LABEL[sk], _f(s["E_events"], 1),
                             f"{_f(s['size'])} ({_f(s['size_se'])})",
                             _bold(f"{_f(s['power'])} ({_f(s['power_se'])})", flag),
                             _f(pth), _bold(f"{_sg(d, 3)}", flag),
                             _f(s["beta_ach_h1"], 2), _pbind(s), _f(s["emp_I"], 4)])
                rows.append(dict(n=n, beta=b, scheme=sk, power=s["power"], se=s["power_se"],
                                 theor=pth, d=d, E=s["E_events"], Dj_h1=s["mean_Dj_h1"],
                                 valid=min(s["valid"], s["valid_h1"]),
                                 gap=max(abs(s["power"] - s["power_cond"]), abs(s["size"] - s["size_cond"]))))
    sh = "" if fam.shape_name == "-" else f", shapes {fam.shape_name}=({_fmt_shapes(shapes)})"
    title = (f"Power of the Wald test, {fam.name} model{sh}. $H_0: a_{{{j+1}}}={a0}$ vs.\\ "
             f"$H_1: a_{{{j+1}}}={a0+delta}$ ($\\Delta={delta}$, "
             f"{100*delta/a0:.0f}\\% relative), $\\alpha={alpha}$, $R={R}$.")
    # --- data-driven remarks -------------------------------------------------
    cell = {(r["n"], r["beta"], r["scheme"]): r for r in rows}
    over = [r for r in rows if r["d"] > 2 * r["se"]]
    eg = ""
    if over:
        r = max(over, key=lambda r: r["d"] / r["se"])
        eg = (f" (e.g.\\ $\\beta={r['beta']:g}$, $n={r['n']}$: Emp.\\ exceeds Theor.\\ by "
              f"$\\sim{r['d']/r['se']:.0f}$ MCSE; the gap is statistic-dependent and not a design flaw)")
    cens = [b for b in betas if b < 1.0]
    sched = ""
    if cens and "type1" in schemes and "type2" in schemes:
        n0, b0 = min(ns), min(cens)
        r1, r2 = cell[(n0, b0, "type1")], cell[(n0, b0, "type2")]
        more = "higher" if r1["power"] > r2["power"] else "no higher"
        sched = (" The null design is fixed, so at matched $\\beta$ the schemes share the null "
                 "$\\tau^*$; under the alternative the fixed-time schemes (Type-I, Random) let the "
                 f"event count of cause {j+1} respond to the alternative, the fixed-count schemes "
                 f"(Type-II, Hybrid) do not ($E[D_{{{j+1}}}]\\approx{r1['Dj_h1']:.1f}$ for Type-I vs.\\ "
                 f"${r2['Dj_h1']:.1f}$ for Type-II at $n={n0}$, $\\beta={b0:g}$), giving {more} "
                 "small-$n$ power.")
    coincide = None
    if 1.0 in betas:
        coincide = all(len({round(cell[(n, 1.0, sk)]["power"], 6) for sk in schemes}) == 1 for n in ns)
        sched += (" At $\\beta=1$ there is no censoring and all schemes coincide." if coincide else
                  " At $\\beta=1$ there is no censoring, yet the schemes differ --- check the design.")
    foot = ("$E[D]=$ mean observed events. Size $=$ empirical rejection rate under $H_0$ "
            "(target $\\alpha$). Power Theor.\\ $=1-F_{\\chi^2_1(\\lambda^*)}(\\chi^2_{1,1-\\alpha})$, "
            f"$\\lambda^*=n\\Delta^2{_Ijj(j)}$ " + _conv(info_at) + "; the design is fixed at the null: $T_0=F_0^{-1}(\\beta)$ for Type-I, "
            "$r=\\lceil\\beta n\\rceil$ for Type-II, both for hybrid, so under $H_1$ Type-I observes a fraction "
            "$F_1(T_0)\\ne\\beta$ while Type-II stops at $F_1^{-1}(\\beta)$ and $\\mathcal{I}(\\theta_1)$ differs between "
            "the schemes (a property of the schemes, not of the convention). "
            + (f"Power Theor.\\ uses $\\mathcal{{I}}$ ($n\\to\\infty$); the exact finite-$n$ information "
               f"$\\mathcal{{I}}^{{(n)}}$ (Table~\\ref{{tab:opinfo_{fam.name}}}) of the Type-II / hybrid cells differs from it "
               + (f"by ${_sg(100*min(in_gaps), 1)}\\%$ to ${_sg(100*max(in_gaps), 1)}\\%$ here "
                  "($\\mathcal{I}^{(n)}/\\mathcal{I}-1$; negative: the asymptotic $\\mathcal{I}$ overstates power). "
                  if max(abs(x) for x in in_gaps) >= 5e-4 else "by less than $0.1\\%$ here. ")
               if in_gaps else "") +
            f"Size and power are \\emph{{unconditional}} (share of all $R$ replications; a replication "
            f"without an event of the tested cause counts as not rejected; "
            + ("here every replication had one, so they equal the conditional values" if min(r["valid"] for r in rows) >= 1.0 else
               f"smallest share of replications with $D_j\\ge1$: ${min(r['valid'] for r in rows):.4f}$; the conditional "
               f"size and power differ by at most ${max(r['gap'] for r in rows):.4f}$")
            + f"). MCSE $=\\sqrt{{p(1-p)/R}}$ ($\\approx{_mcse(.5, R):.3f}$ "
            f"at $p=0.5$, ${_mcse(.95, R):.3f}$ at $p=0.95$, $R={R}$). $\\Delta=$ Emp.$-$Theor.; "
            "\\textbf{bold} marks $|\\Delta|>2\\,$MCSE. Two finite-sample effects move Emp.\\ away "
            "from the first-order value in opposite directions: at few events ($E[D]\\lesssim30$) the "
            "right-skew of the Wald statistic gives a power \\emph{deficit}; at many events a "
            f"${100*delta/a0:.0f}\\%$ effect is non-local and the first-order $\\lambda^*$ \\emph{{under}}-states "
            "the true power" + eg + "." + sched +
            " $\\hat\\beta_{H_1}=$ achieved fraction of observed events under $H_1$; "
            "$P(T_0)=$ share of replications in which the hybrid horizon $T_0$ stopped the test "
            "before the $r$-th failure, under $H_0$ / $H_1$ (over all replications). " + f"${_Ijj(j)}$ emp.\\ $=$ mean observed information "
            f"at $a_{{{j+1}0}}$ per unit under $H_0$.")
    gains = []
    for n in ns:
        for b in cens:
            if all((n, b, k) in cell for k in ("type1", "type2", "random")):
                p2 = cell[(n, b, "type2")]["power"]
                gains.append((n, b, cell[(n, b, "type1")]["power"] - p2,
                              cell[(n, b, "random")]["power"] - p2))
    facts = dict(family=fam.name, label=fam.label(), gains=gains, beta1_coincide=coincide,
                 valid_min=min(r["valid"] for r in rows), cond_gap=max(r["gap"] for r in rows),
                 in_gap=max(abs(x) for x in in_gaps) if in_gaps else None,
                 in_gap_range=[min(in_gaps), max(in_gaps)] if in_gaps else None,
                 ns=list(ns), rows=rows)
    return Table(title, f"tab:power_{fam.name}", "rllrrrrrrrr", header, body, foot, facts)

# ----------------------------------------------------------------------------
# 1b. Three asymptotically equivalent tests: Wald, LR, score (same replications)
# ----------------------------------------------------------------------------
def three_tests_table(family, rates=None, shapes=None, schemes=("type1", "type2", "hybrid", "random"),
                      betas=(0.5, 1.0), ns=(50, 100, 200), alpha=0.05, delta=0.35,
                      R=5000, seed=0, j=0):
    """size and power of Wald / LR / score on the SAME Monte-Carlo replications, with the
    common noncentral-chi2 limit under both lambda conventions (I at the alternative,
    the default, and I at the null = local alternative)."""
    fam, rates, shapes = _resolve(family, rates, shapes); a0 = rates[j]
    header1 = ["", "", "", "", ("Size (MCSE $\\approx$" + f"{_mcse(alpha, R):.3f})", 3),
               ("Power Emp.", 3), ("Power Theor.", 2)]
    header2 = ["$n$", "$\\beta$", "Scheme", "$E[D]$", "Wald", "LR", "Score", "Wald", "LR", "Score",
               "$\\mathcal{I}(\\theta_1)$", "$\\mathcal{I}(\\theta_0)$"]
    body = []; rows = []
    for n in ns:
        for b in betas:
            for sk in schemes:
                sc = C.Scheme(sk, b)
                s = C.mc_summary(fam, rates, shapes, n, sc, alpha, j=j, delta=delta, R=R, seed=seed + n)
                pa = C.theoretical_power_fixed_alt(fam, rates, shapes, n, sc, alpha, j=j, delta=delta, info_at="alt")[0]
                pn = C.theoretical_power_fixed_alt(fam, rates, shapes, n, sc, alpha, j=j, delta=delta, info_at="null")[0]
                cells = [str(n), _f(b, 2), SCHEME_LABEL[sk], _f(s["E_events"], 1)]
                for key in ("size", "size_lr", "size_score"):
                    cells.append(_bold(_f(s[key]), abs(s[key] - alpha) > 2 * _mcse(alpha, R)))
                for key in ("power", "power_lr", "power_score"):
                    cells.append(_bold(_f(s[key]), abs(s[key] - pa) > 2 * s["power_se"]))
                cells += [_f(pa), _f(pn)]
                body.append(cells)
                rows.append(dict(n=n, beta=b, scheme=sk, theor_alt=pa, theor_null=pn,
                                 **{k: s[k] for k in ("size", "size_lr", "size_score",
                                                      "power", "power_lr", "power_score", "power_se")}))
    sh = "" if fam.shape_name == "-" else f", shapes {fam.shape_name}=({_fmt_shapes(shapes)})"
    title = (f"Wald, likelihood-ratio and score tests on the same replications, {fam.name} model{sh}. "
             f"$H_0: a_{{{j+1}}}={a0}$ vs.\\ $H_1: a_{{{j+1}}}={a0+delta}$, $\\alpha={alpha}$, $R={R}$.")
    # which convention tracks the Monte-Carlo better (mean |emp - theor| over all tests/cells)
    ea = np.mean([abs(r[k] - r["theor_alt"]) for r in rows for k in ("power", "power_lr", "power_score")])
    en = np.mean([abs(r[k] - r["theor_null"]) for r in rows for k in ("power", "power_lr", "power_score")])
    spread = max(max(r["power"], r["power_lr"], r["power_score"]) - min(r["power"], r["power_lr"], r["power_score"]) for r in rows)
    big = max(rows, key=lambda r: max(r["power"], r["power_lr"], r["power_score"]) - min(r["power"], r["power_lr"], r["power_score"]))
    foot = ("Wald $=(\\hat a-a_0)^2J(\\hat a)$, LR $=2[\\ell(\\hat a)-\\ell(a_0)]$, "
            "score $=U(a_0)^2/(n\\mathcal{I}_{jj}(\\theta_0))$; all three are referred to "
            "$\\chi^2_{1,1-\\alpha}$ and share the noncentral-$\\chi^2_1(\\lambda^*)$ limit. "
            "Theor.: $\\lambda^*=n\\Delta^2\\mathcal{I}_{jj}$ with $\\mathcal{I}$ at the alternative "
            "$\\theta_1$ (plug-in approximation for a fixed alternative) or at the null $\\theta_0$ "
            "(local-alternative limit). Size and power are unconditional (all $R$ replications), so the "
            "MCSE in the header is exact. Power is \\emph{not} size-adjusted: a test whose size exceeds "
            "$\\alpha$ gains power for that reason alone, so read each power column together with its size "
            "column. "
            f"Mean $|$Emp.$-$Theor.$|$ over all cells and tests: ${ea:.3f}$ ($\\mathcal{{I}}(\\theta_1)$) vs.\\ "
            f"${en:.3f}$ ($\\mathcal{{I}}(\\theta_0)$). Largest spread between the three tests: "
            f"${spread:.3f}$ at $n={big['n']}$, $\\beta={big['beta']:g}$, {SCHEME_LABEL[big['scheme']]}. "
            "\\textbf{Bold}: size departs from $\\alpha$, or power from the $\\mathcal{I}(\\theta_1)$ "
            "plug-in value, by $>2$ MCSE.")
    return Table(title, f"tab:tests_{fam.name}", "rllr" + "r" * 8, [header1, header2], body, foot,
                 dict(family=fam.name, label=fam.label(), err_alt=ea, err_null=en, spread=spread, rows=rows,
                      alpha=alpha))

# ----------------------------------------------------------------------------
# 2. Bias / SD / coverage table across families
# ----------------------------------------------------------------------------
def bias_sd_table(specs, scheme_kind="type2", beta=0.75, n=100, alpha=0.05, R=5000, seed=0):
    header = [["Model", "Param.", "True", "Bias", "Rel.\\ bias", "SD (MC)",
               "SD (theor.)", "95\\% cov.\\ (dev.)"]]
    body = []; flagged = []; all_prop = True; vmin = 1.0
    for sp in specs:
        fam, rates, shapes, mname, labels = _spec(sp)
        all_prop &= bool(fam.proportional)
        sc = C.Scheme(scheme_kind, beta)
        for jj in range(len(rates)):
            s = C.mc_summary(fam, rates, shapes, n, sc, alpha, j=jj, delta=0.0, R=R, seed=seed)
            vmin = min(vmin, s["valid"])
            I = C.operational_information(fam, rates, shapes, sc, j=jj)
            sd_th = 1.0 / np.sqrt(n * I)
            pname = labels[jj]
            dev = (s["coverage"] - 0.95) / s["coverage_se"] if s["coverage_se"] > 0 else 0.0
            cov_flag = abs(dev) > 2
            if cov_flag:
                flagged.append(dict(model=mname, param=pname, value=rates[jj], dev=dev,
                                    cov=s["coverage"], cov_log=s["coverage_log"]))
            body.append([mname if jj == 0 else "",
                         pname, _f(rates[jj], 4), _f(s["bias"], 4),
                         f"{100*s['bias']/rates[jj]:.1f}\\%", _f(s["sd"], 4), _f(sd_th, 4),
                         _bold(f"{_f(s['coverage'],3)} ({_sg(dev, 1)}$\\sigma$)", cov_flag)])
    what = "rate MLE" if all_prop else "MLE of the tested parameter"
    valid_txt = ("here every replication had $D_j\\ge1$" if vmin >= 1.0 else
                 f"smallest share of such replications: ${vmin:.4f}$")
    title = (f"Bias, SD and 95\\%-CI coverage of the {what} ({SCHEME_LABEL[scheme_kind]} "
             f"censoring, $n={n}$, $\\beta={beta}$, $\\alpha={alpha}$, $R={R}$).")
    if flagged:
        lst = "; ".join(f"{f['model']} {f['param']}$\\,={f['value']:g}$ "
                        f"(Wald {f['cov']:.3f}, ${_sg(f['dev'], 1)}\\sigma$; log-scale {f['cov_log']:.3f})"
                        for f in flagged)
        flag_txt = (" Coverage departing from nominal: " + lst + ". The symmetric Wald interval "
                    "is least accurate where the events are fewest; the log-scale interval "
                    "$\\exp(\\log\\hat a\\pm z_{0.975}\\,\\widehat{\\mathrm{se}}/\\hat a)$ is shown for comparison.")
    else:
        flag_txt = " No coverage departs from $0.95$ by more than $2$ MCSE."
    foot = ("The tested parameter of each cause is estimated with the others' shape known "
            "(not estimated). For proportional-hazard families $\\lambda_j=a_j h_{0j}(t)$ the MLE "
            "is closed-form, $\\hat a_j=D_j/\\sum_i H_{0j}(Z_i)$ (Weibull $H_0=t^{\\gamma_j}$, "
            "Gompertz $H_0=(e^{b_j t}-1)/b_j$); other families use a numerical 1-D maximisation. "
            "Theoretical SD $=1/\\sqrt{n\\,\\mathcal{I}_{jj}}$. Coverage is of the Wald interval "
            "$\\hat a_j\\pm z_{0.975}/\\sqrt{J(\\hat a_j)}$ ($=\\hat a_j\\pm z_{0.975}\\hat a_j/\\sqrt{D_j}$ "
            "for proportional families); `dev.'\\ is (cov.$-0.95$)/MCSE "
            f"(MCSE$\\approx\\sqrt{{0.95\\cdot0.05/R}}\\approx{_mcse(.95, R):.3f}$), \\textbf{{bold}} if $>2$ in "
            "absolute value. Bias, SD and coverage need an estimate and are therefore \\emph{conditional} "
            "on $D_j\\ge1$ (" + valid_txt + "). For the symmetric Wald interval coverage $=1-$conditional size "
            "on the same replications; this identity does not hold for the log-scale interval or for "
            "coverage under $H_1$." + flag_txt)
    return Table(title, f"tab:biassd_{scheme_kind}", "llrrrrrr", header, body, foot,
                 dict(flagged=flagged, n=n, valid_min=vmin))

# ----------------------------------------------------------------------------
# 3. Operational information: theory vs empirical, with E[events]
# ----------------------------------------------------------------------------
def operational_info_table(family, rates=None, shapes=None, schemes=("type1", "type2", "hybrid", "random"),
                           betas=(0.5, 0.75, 1.0), n=200, R=4000, seed=0, j=0):
    fam, rates, shapes = _resolve(family, rates, shapes)
    b_lo = betas[0]; Ij = _Ijj(j)
    header1 = [""] + [(f"$\\beta={b:.2f}$", 4) for b in betas] + [""]
    header2 = ["Scheme"] + sum(([f"${Ij}$ ($n\\to\\infty$)", f"${Ij}^{{(n)}}$ exact",
                                 "emp.", "emp/exact"] for _ in betas), []) + ["Interpretation (all $\\beta$)"]
    # Type-I reference at EACH beta (the random-vs-Type-I comparison is made at matched beta)
    I_t1 = {b: C.operational_information(fam, rates, shapes, C.Scheme("type1", b), j=j) for b in betas}
    body = []; hybrid_ratios = []; hybrid_ratios_n = []; hybrid_betas = []; rand_rel = None; worst = 0.0; vmin = 1.0
    bt = lambda d, thr: ", ".join(f"${_sg(100*v, 0)}\\%$ ($\\beta={b:g}$)" for b, v in d.items() if abs(v) >= thr)
    for sk in schemes:
        row = [SCHEME_LABEL[sk]]; rr_all = {}; dev_inf = {}; dev_n = {}
        for b in betas:
            sc = C.Scheme(sk, b)
            Ith = C.operational_information(fam, rates, shapes, sc, j=j)
            In = C.operational_information_n(fam, rates, shapes, sc, n, j=j)
            s = C.mc_summary(fam, rates, shapes, n, sc, alpha=0.05, j=j, delta=0.0, R=R, seed=seed)
            r_inf, r_n = s["emp_I"] / Ith, s["emp_I"] / In
            rr_all[b] = Ith / I_t1[b] - 1; dev_inf[b] = r_inf - 1; dev_n[b] = r_n - 1
            worst = max(worst, abs(r_n - 1))
            if sk == "hybrid" and b < 1.0:
                hybrid_ratios.append(r_inf); hybrid_ratios_n.append(r_n); hybrid_betas.append(float(b))
            vmin = min(vmin, s["valid"])
            row += [_f(Ith, 4), _f(In, 4), _f(s["emp_I"], 4) + ("$^\\dagger$" if s["valid"] < 0.9 else ""),
                    _bold(_f(r_n, 3), abs(r_n - 1) > 0.02)]
        # interpretation over ALL betas (computed, not assumed)
        off_n = bt(dev_n, 0.02)
        if sk == "random":
            rand_rel = rr_all[b_lo]
            interp = ("memoryless: matches Type-I/II at every $\\beta$" if all(abs(v) < 0.01 for v in rr_all.values()) else
                      bt(rr_all, 0.01) + " vs.\\ Type-I: not memoryless")
        elif sk in ("hybrid", "type2") and any(abs(v) > 0.015 for v in dev_inf.values()):
            interp = (bt(dev_inf, 0.015) + " vs.\\ $n\\to\\infty$: random stopping time $\\tau_n$; "
                      + ("the exact finite-$n$ information explains it" if not off_n else "exact: " + off_n))
        elif off_n:
            interp = "emp/exact " + off_n + ": finite-$n$ deviation"
        else:
            interp = "theory accurate at every $\\beta$"
        if off_n and sk == "random":
            interp += "; emp/exact " + off_n
        row.append(interp)
        body.append(row)
    sh = "" if fam.shape_name == "-" else f", {fam.shape_name}=({_fmt_shapes(shapes)})"
    title = (f"Per-unit operational information ${Ij}$: theory vs.\\ "
             f"Monte-Carlo, {fam.name} model{sh} ($n={n}$, $R={R}$).")
    foot = ("Theory ($n\\to\\infty$): $\\mathcal{I}_{jj}=\\int_0^{\\tau^*}(\\partial_a\\log\\lambda_j)^2"
            "\\lambda_j S\\,[G]\\,du$ --- the expected Fisher information per unit of the censored "
            "competing-risks experiment (exponential closed form $\\beta/(a_j\\lambda_0)$; any proportional "
            "family $p_j/a_j^2$ with $p_j=\\int_0^{\\tau^*}\\lambda_j S\\,du$). "
            "Exact ($n$): for Type-II and hybrid the stopping time $\\tau_n=\\min(X_{(r)},T_0)$ is random; "
            "a unit is at risk at $u\\le\\tau_n$ iff $X_i\\ge u$, $u\\le T_0$ and at most $r-1$ of the other "
            "$n-1$ units failed before $u$, hence "
            "$\\mathcal{I}^{(n)}_{jj}=\\int_0^{T_0}(\\partial_a\\log\\lambda_j)^2\\lambda_j S\\,"
            "P\\{\\mathrm{Bin}(n-1,F(u))\\le r-1\\}\\,du$ ($T_0=\\infty$ for Type-II); for Type-I and random "
            "censoring $\\mathcal{I}^{(n)}=\\mathcal{I}$. "
            "Empirical: mean observed information at $a_{j0}$ divided by $n$ "
            "($=\\overline{D_j}/(n a_j^2)$ for proportional families), conditional on $D_j\\ge1$ ("
            + ("here all replications" if vmin >= 1.0 else f"smallest share ${vmin:.3f}$")
            + "; $^\\dagger$: share below $0.9$, the selection on $D_j\\ge1$ biases the empirical value). "
            "Random censoring: $C\\sim\\mathrm{Exp}(\\rho)$ with $\\rho$ set so $P(X\\le C)=\\beta$. "
            f"\\textbf{{Bold}}: $|$emp/exact$-1|>2\\%$; largest over the table ${100*worst:.1f}\\%$. "
            "At matched $\\beta$ and at $\\theta_0$, Type-I/II/hybrid share $\\tau^*$; random coincides with them only for the "
            "memoryless (exponential) model.")
    return Table(title, f"tab:opinfo_{fam.name}", "l" + "rrrr" * len(betas) + "p{3.2cm}",
                 [header1, header2], body, foot,
                 dict(family=fam.name, label=fam.label(), beta_lo=b_lo, random_rel=rand_rel,
                      hybrid_ratios=hybrid_ratios, hybrid_ratios_n=hybrid_ratios_n, hybrid_betas=hybrid_betas,
                      worst_exact=worst))

# ----------------------------------------------------------------------------
# 4a. Critical points: z and central chi2 (depend on alpha, p)
# ----------------------------------------------------------------------------
def critical_points_table(ps=(1, 2, 3), alphas=(0.10, 0.05, 0.01)):
    header = [["$p$", "$\\alpha$", "$z_{1-\\alpha}$", "$z_{1-\\alpha/2}$", "$\\chi^2_{p,1-\\alpha}$"]]
    body = []
    for p in ps:
        for al in alphas:
            body.append([str(p), _f(al, 2), _f(C.crit_normal(al), 3),
                         _f(C.crit_normal(al, two_sided=True), 3), _f(C.crit_chi2(p, al), 3)])
    title = ("Critical points of the test criteria: one- and two-sided normal quantiles "
             "$z$ and the central $\\chi^2_{p,1-\\alpha}$ (reject $H_0$ when the Wald/LR/score "
             "statistic exceeds $\\chi^2_{p,1-\\alpha}$).")
    foot = ("For a scalar hypothesis ($p=1$), the two-sided Wald test at $\\alpha=0.05$ uses "
            "$\\chi^2_{1,0.95}=3.841$, equivalent to $|z|>1.960$ (since $1.960^2=3.841$).")
    return Table(title, "tab:critical_points", "llrrr", header, body, foot)

# ----------------------------------------------------------------------------
# 4b. Noncentral chi2 0.95-quantiles (depend on p and lambda, not alpha)
# ----------------------------------------------------------------------------
def noncentral_table(ps=(1, 2, 3), lambdas=(1, 2, 5, 10), q=0.95):
    header = [["$\\lambda^*$"] + [f"$p={p}$" for p in ps]]
    body = []
    for lm in lambdas:
        body.append([_f(lm, 1)] + [_f(stats.ncx2.ppf(q, df=p, nc=lm), 3) for p in ps])
    title = (f"${q}$-quantiles $q$ of the noncentral $\\chi^2_p(\\lambda^*)$ distribution, "
             f"i.e.\\ $P(\\chi^2_p(\\lambda^*)\\le q)={q}$.")
    foot = ("These are quantiles of the \\emph{alternative} distribution, not test thresholds. "
            "The rejection threshold is the central critical value $\\chi^2_{p,1-\\alpha}$ "
            "(Table~\\ref{tab:critical_points}); power $=1-F_{\\chi^2_p(\\lambda^*)}"
            "(\\chi^2_{p,1-\\alpha})$. The table serves to read off how far the alternative "
            "distribution sits above the threshold for a given $\\lambda^*$ and $p$.")
    return Table(title, "tab:noncentral", "l" + "r" * len(ps), header, body, foot)


# ----------------------------------------------------------------------------
# 5. Convergence of the asymptotic approximation (N3)
# ----------------------------------------------------------------------------
def convergence_table(family, rates=None, shapes=None, scheme_kind="type1", beta=0.5,
                      ns=(50, 100, 200, 500), alpha=0.05, delta=0.35, R=5000, seed=0, j=0,
                      info_at=C.INFO_AT_DEFAULT):
    fam, rates, shapes = _resolve(family, rates, shapes); sc = C.Scheme(scheme_kind, beta)
    header = [["$n$", "$E[D]$", "Emp. power (MCSE)", "Theor. power", "$\\Delta$", "Rel. err.",
               "$\\hat\\beta_{H_1}$", "$P(T_0)$ $H_0/H_1$"]]
    body = []; rows = []
    for n in ns:
        s = C.mc_summary(fam, rates, shapes, n, sc, alpha, j=j, delta=delta, R=R, seed=seed + n)
        pth, _, _ = C.theoretical_power_fixed_alt(fam, rates, shapes, n, sc, alpha, j=j, delta=delta,
                                                  info_at=info_at)
        d = s["power"] - pth; flag = abs(d) > 2 * s["power_se"]
        rel = d / pth if pth > 0 else 0.0
        rows.append(dict(n=n, E=s["E_events"], rel=rel))
        body.append([str(n), _f(s["E_events"], 0), f"{_f(s['power'])} ({_f(s['power_se'])})",
                     _f(pth), _bold(f"{_sg(d, 3)}", flag), f"{_sg(100*rel, 0)}\\%",
                     _f(s["beta_ach_h1"], 2), _pbind(s)])
    # reliability thresholds: smallest n from which |rel. err.| stays within tol
    thr = {}
    for tol in (0.05, 0.03):
        hit = None
        for k in range(len(rows)):
            if all(abs(r["rel"]) <= tol + 5e-4 for r in rows[k:]):
                hit = rows[k]; break
        thr[tol] = hit
    def _thr_txt(tol):
        h = thr[tol]
        if h is None:
            return f"not within ${100*tol:.0f}\\%$ up to $n={ns[-1]}$"
        return (f"within ${100*tol:.0f}\\%$ for $E[D]\\gtrsim{h['E']:.0f}$ "
                f"($n\\ge{h['n']}$ at $\\beta={beta:g}$)")
    title = (f"Convergence of the noncentral-$\\chi^2$ power approximation with $n$ "
             f"({fam.name}, {SCHEME_LABEL[scheme_kind]}, $\\beta={beta}$, $\\Delta={delta}$, $R={R}$). "
             "Shows from which sample size the asymptotic formula is reliable.")
    foot = ("\\textbf{Bold} $\\Delta$: empirical and theoretical power differ by $>2\\,$MCSE. "
            + (f"Theor.\\ is the plug-in $\\lambda^*=n\\Delta^2{_Ijj(j)}(\\theta_1)$ for a fixed "
               "alternative (an approximation, not a limit: with fixed $\\Delta$ both powers tend to 1); "
               "the gap is not a null-vs-alternative information artefact and reflects the finite-sample "
               if info_at == "alt" else
               f"${_Ijj(j)}$ is evaluated at the null (local-alternative convention), which itself "
               "biases the theory for a fixed alternative; the gap also reflects the finite-sample ") +
            "distribution of the Wald statistic, which is right-skewed at small $E[D]$ "
            "(empirical power below the noncentral-$\\chi^2$ limit) and approaches it from "
            "above at moderate $n$; the residual at the largest $n$ is a second-order "
            "$O(n^{-1})$ term. Reliability thresholds are in \\emph{events}, not $n$: "
            f"{_thr_txt(0.05)}, {_thr_txt(0.03)}; the $n$-threshold scales as $E[D]/\\beta$.")
    return Table(title, f"tab:convergence_{fam.name}", "rrrrrrrr", header, body, foot,
                 dict(family=fam.name, label=fam.label(), thresholds=thr, beta=beta))

# ----------------------------------------------------------------------------
# 6. Sample size required for a target power (first-order planning)
# ----------------------------------------------------------------------------
def sample_size_table(family, rates=None, shapes=None, betas=(0.5, 0.75, 1.0),
                      target=0.80, alpha=0.05, delta=0.35, j=0, R=8000, seed=0,
                      finite_sample=True, scheme_kind="type2", info_at=C.INFO_AT_DEFAULT):
    fam, rates, shapes = _resolve(family, rates, shapes)
    header = [["$\\beta$", "$n^*_\\infty$", "$n^*$ ($\\mathcal{I}^{(n)}$)", "$n$ (finite-sample)", "ratio $n/n^*$",
               "$E[D]^*$", "$\\hat\\beta_{H_1}(n^*)$", "$P(T_0)(n^*)$", "$E[D]^*$ real $=n^*\\hat\\beta$"]]
    body = []; ratios = []; EDs = []; nstars = {}; edges = []; nex = []; nasym = []
    for b in betas:
        sc = C.Scheme(scheme_kind, b)
        nstar0 = required_n(fam, rates, shapes, scheme_kind, b, target, alpha, delta, j, info_at)
        # primary n*: exact finite-n information (equal to the first-order n* for Type-I / random)
        nstar = required_n_exact(fam, rates, shapes, scheme_kind, b, target, alpha, delta, j, info_at)
        nstars[b] = nstar; nex.append(nstar); nasym.append(nstar0)
        nfs = "--"; ratio = "--"
        if finite_sample:
            step = max(4, nstar // 40)
            grid = list(range(int(nstar * 0.72), int(nstar * 1.12) + 1, step))
            mp = lambda n: C.montecarlo_power(fam, rates, shapes, n, sc, alpha, j=j, delta=delta, R=R, seed=seed + n)
            pw = [mp(n) for n in grid]
            # the grid must bracket the target: extend it (0.36 n* .. 2 n*) before interpolating
            while max(pw) < target and grid[-1] < 2 * nstar:
                grid.append(grid[-1] + step); pw.append(mp(grid[-1]))
            while pw[0] >= target and grid[0] - step >= max(5, int(0.36 * nstar)):
                grid.insert(0, grid[0] - step); pw.insert(0, mp(grid[0]))
            pw = np.maximum.accumulate(pw)
            edge = ">" if pw[-1] < target else ("$\\le$" if pw[0] >= target else "")
            if edge: edges.append(b)
            nn = int(round(np.interp(target, pw, grid)))
            nfs = edge + str(nn); ratio = edge + _f(nn / nstar, 2); ratios.append(nn / nstar)
        dg = C.mc_design(fam, rates, shapes, nstar, sc, j=j, delta=delta, R=min(R, 4000), seed=seed + nstar)
        pb = "--" if not np.isfinite(dg["p_bind"]) else _f(dg["p_bind"], 2)
        EDs.append(nstar * dg["beta_ach"])     # events actually collected at n* (achieved beta)
        body.append([_f(b, 2), str(nstar0), str(nstar), nfs, ratio, _f(nstar * b, 0), _f(dg["beta_ach"], 2), pb,
                     _f(nstar * dg["beta_ach"], 0)])
    title = (f"Required sample size for {target*100:.0f}\\% power, {fam.name} model "
             f"($\\Delta={delta}$, $\\alpha={alpha}$, two-sided Wald, $R={R}$).")
    spread = (max(EDs) - min(EDs)) / np.mean(EDs)
    invariant = spread <= 0.02
    if invariant:
        ed_txt = ("\\textbf{$E[D]^*=n^*\\beta$ is $\\beta$-invariant}: the required number of "
                  "\\emph{events} does not depend on the censoring fraction --- censoring only "
                  "inflates the number of \\emph{observations} by $1/\\beta$. \\emph{Budget by events, "
                  "then divide by the expected fraction.} ")
    else:
        ed_txt = (f"$E[D]^*=n^*\\beta$ \\textbf{{varies with $\\beta$}} here (from ${min(EDs):.0f}$ to "
                  f"${max(EDs):.0f}$): the information carried by one event depends on the censoring "
                  f"fraction for this model (Table~\\ref{{tab:opinfo_{fam.name}}}); budget events per $\\beta$. ")
    rmean = float(np.mean(ratios)) if ratios else None
    if rmean is not None and rmean < 1:
        r_txt = ("The first-order $n^*$ is slightly \\emph{conservative} (ratio $<1$): the local "
                 f"$\\lambda^*$ under-states power at a ${100*delta/rates[j]:.0f}\\%$ effect, so "
                 f"$\\approx{rmean:.2f}\\,n^*$ already reaches the target.")
    elif rmean is not None:
        r_txt = (f"The first-order $n^*$ is \\emph{{optimistic}} here (ratio $\\approx{rmean:.2f}>1$): "
                 "plan with the finite-sample $n$.")
    else:
        r_txt = ""
    foot = (f"$n^*_\\infty=\\lceil\\lambda_{{\\mathrm{{req}}}}/(\\Delta^2{_Ijj(j)})\\rceil$ "
            f"(first-order, ${_Ijj(j)}$ {_conv(info_at)}, {SCHEME_LABEL[scheme_kind]}). The primary $n^*$ is the "
            "smallest $n$ from which $g(m)=m\\Delta^2\\mathcal{I}^{(m)}(m)\\ge\\lambda_{\\mathrm{req}}$ for every $m$ in a "
            "scanned range $[n, n+W]$ ($g$ is not monotone: $r=\\lceil\\beta m\\rceil$ moves in steps; $W$ grows until $g$ "
            "exceeds $\\lambda_{\\mathrm{req}}$ by more than twice the largest dip inside a step; beyond $W$ this is an "
            "empirical rule, checked by brute force up to $2n^*$), $\\mathcal{I}^{(n)}$ the exact finite-$n$ "
            "information (random stopping time of Type-II / hybrid; equal to $n^*_\\infty$ for Type-I and random censoring); "
            "the other columns are computed at it. "
            "$n$ (finite-sample) is the Monte-Carlo size giving the realised "
            + f"{target*100:.0f}" + "\\% power. $E[D]^*$ real $=n^*\\hat\\beta$ uses the achieved event "
            "fraction under $H_1$ at $n^*$ over all replications (budget by this column; it differs from $n^*\\beta$ for the hybrid "
            "scheme and through $r=\\lceil\\beta n\\rceil$). " + ed_txt + r_txt
            + (" Grid edges (only the Monte-Carlo columns $n$ and ratio; both $n^*$ are computed without a grid): "
               "$>$: target not reached even at $2n^*$ (the true $n$ is larger); $\\le$: reached already at "
               "$0.36n^*$ (the true $n$ is not larger); $\\beta=" + ", ".join(f"{x:g}" for x in edges) + "$." if edges else ""))
    return Table(title, f"tab:samplesize_{fam.name}", "lrrrrrrrr", header, body, foot,
                 dict(family=fam.name, label=fam.label(), ratio=rmean, invariant=invariant,
                      nstar=nstars, scheme=scheme_kind, target=target, edges=edges, n_exact=nex, n_asym=nasym,
                      info_at=info_at, delta=delta, alpha=alpha, j=j, betas=[float(b) for b in betas]))

# ----------------------------------------------------------------------------
# 7. Coverage under the alternative (H1)
# ----------------------------------------------------------------------------
def coverage_h1_table(specs, scheme_kind="type2", beta=0.75, n=100, alpha=0.05,
                      delta=0.35, R=5000, seed=0):
    header = [["Model", "Param.", "Cov.\\ $H_0$", "Cov.\\ $H_1$", "CI width / theor."]]
    body = []
    for sp in specs:
        fam, rates, shapes, mname, labels = _spec(sp)
        sc = C.Scheme(scheme_kind, beta)
        j = 0
        s = C.mc_summary(fam, rates, shapes, n, sc, alpha, j=j, delta=delta, R=R, seed=seed)
        c1flag = abs(s["coverage_h1"] - 0.95) > 2 * s["coverage_h1_se"]
        body.append([mname, labels[0],
                     _f(s["coverage"], 3), _bold(_f(s["coverage_h1"], 3), c1flag),
                     f"$\\times{_f(s['width_ratio'],2)}$"])
    title = (f"Coverage of the $95\\%$ Wald interval for cause 1 under $H_0$ and under the "
             f"alternative $H_1$ ($a_1\\!+\\!\\Delta$, $\\Delta={delta}$; "
             f"{SCHEME_LABEL[scheme_kind]}, $n={n}$, $\\beta={beta}$, $R={R}$).")
    foot = ("Coverage under $H_1$ asks whether the interval, centred at $\\hat a_1$, contains "
            "the \\emph{true} alternative value. ``CI width / theor.'' is the mean realised "
            "width over the first-order width $2z_{0.975}/\\sqrt{n\\mathcal{I}_{11}}$; "
            "$>1$ indicates the Wald SE runs wide. \\textbf{Bold}: $H_1$ coverage departs from "
            "$0.95$ by $>2$ MCSE.")
    return Table(title, f"tab:coverage_h1", "llrrr", header, body, foot)

# ----------------------------------------------------------------------------
# 8. Power degradation at an under-funded sample size
# ----------------------------------------------------------------------------
def power_degradation_table(family, rates=None, shapes=None, n_plan=None, scheme_kind="type2",
                            beta=0.5, fracs=(1.0, 0.75, 0.5, 0.33), alpha=0.05, delta=0.35,
                            R=6000, seed=0, target=0.80, j=0, info_at=C.INFO_AT_DEFAULT):
    """n_plan=None -> the first-order n* for `target` power (as in the sample-size table)."""
    fam, rates, shapes = _resolve(family, rates, shapes); sc = C.Scheme(scheme_kind, beta)
    if n_plan is None:
        n_plan = required_n_exact(fam, rates, shapes, scheme_kind, beta, target, alpha, delta, j, info_at)
    pw_plan = None; half = None
    header = [["$n$ actual", "frac.\\ of plan", "$E[D]$", "Power Emp. (MCSE)", "Power Theor.", "$\\Delta$ vs power at $n_{\\mathrm{plan}}$"]]
    body = []
    for fr in fracs:
        n = max(int(round(n_plan * fr)), 5)
        s = C.mc_summary(fam, rates, shapes, n, sc, alpha, j=j, delta=delta, R=R, seed=seed + n)
        if pw_plan is None:
            pw_plan = s["power"]; plan_se = s["power_se"]
        if abs(fr - 0.5) < 1e-9:
            half = s["power"]
        dd = s["power"] - pw_plan
        if scheme_kind in ("type2", "hybrid"):   # same information as n_plan: exact finite-n I_n
            In_ = C.information_n_fixed_alt(fam, rates, shapes, n, sc, j, delta, info_at)
            pth = float(stats.ncx2.sf(C.crit_chi2(1, alpha), df=1, nc=n * delta ** 2 * In_))
        else:
            pth = C.theoretical_power_fixed_alt(fam, rates, shapes, n, sc, alpha, j=j, delta=delta, info_at=info_at)[0]
        body.append([str(n), f"{fr*100:.0f}\\%", _f(s["E_events"], 0),
                     _bold(f"{_f(s['power'])} ({_f(s['power_se'])})", s["power"] < target - 2 * s["power_se"]),
                     _f(pth, 3), "--" if fr == 1.0 else f"{_sg(100*dd, 0)} pp"])
    title = (f"Power degradation when the realised sample falls below the plan "
             f"($n_{{\\mathrm{{plan}}}}={n_plan}$, {fam.name}, {SCHEME_LABEL[scheme_kind]}, "
             f"$\\beta={beta}$, $\\Delta={delta}$, $R={R}$).")
    foot = "Direct answer to ``is it worth starting with a reduced budget?''"
    margin = None
    if half is not None and pw_plan > alpha and half >= alpha:
        margin = m = (half - alpha) / (pw_plan - alpha)
        foot += (f". At half the plan $(P_{{1/2}}-\\alpha)/(P_{{\\mathrm{{plan}}}}-\\alpha)={m:.2f}$: the power margin "
                 f"above $\\alpha$ is ${100*m:.0f}\\%$ of the margin at $n_{{\\mathrm{{plan}}}}$.")
    else:
        foot += "."
        if half is not None and half < alpha:
            foot += (f" At half the plan the power ${half:.3f}$ does not exceed $\\alpha={alpha}$: starting with "
                     "such a budget is pointless.")
    foot += " $n_{\\mathrm{plan}}$ is the $n^*$ with the exact finite-$n$ information (as in the sample-size table)."
    plan_low = pw_plan < target - 2 * plan_se
    if plan_low:
        foot += (f" Note: already at $n_{{\\mathrm{{plan}}}}$ the empirical power ${pw_plan:.3f}$ is below the target "
                 f"${target}$ by more than 2 MCSE (the first-order $n^*$ is too small; see the sample-size table).")
    foot += " The last column is the difference to the empirical power at $n_{\\mathrm{plan}}$, not to the target."
    foot += (f" Power Theor.: noncentral-$\\chi^2$ approximation (${_Ijj(j)}$ {_conv(info_at)}" +
             ("; for Type-II / hybrid with the exact finite-$n$ information $\\mathcal{I}^{(n)}$ at each $n$, "
              "the same information as $n_{\\mathrm{plan}}$" if scheme_kind in ("type2", "hybrid") else
              "; $\\mathcal{I}^{(n)}=\\mathcal{I}$ for this scheme") + "). "
             "\\textbf{Bold}: empirical power below the target by more than 2 MCSE. Power is unconditional "
             "(all $R$ replications; no event of the tested cause counts as not rejected).")
    return Table(title, f"tab:degradation_{fam.name}", "rlrrrr", header, body, foot,
                 dict(family=fam.name, label=fam.label(), n_plan=n_plan, power_plan=pw_plan, power_half=half,
                      margin=margin, scheme=scheme_kind, beta=beta, plan_low=plan_low,
                      info_at=info_at, delta=delta, target=target, alpha=alpha, j=j))

# ----------------------------------------------------------------------------
# 9. Practical recommendations summary (with source tables)
# ----------------------------------------------------------------------------
_STATIC_RECOMMENDATIONS = [
    ("Scheme when the target cause has increasing hazard?",
     "Type-I / Random ($+3$--$4$ pp power at small $n$)", "Tab.~\\ref{tab:power_weibull}"),
    ("When is the noncentral-$\\chi^2$ formula reliable?",
     "$E[D]\\ge50$ (within $5\\%$); $E[D]\\ge100$ (within $3\\%$)", "Tab.~\\ref{tab:convergence_exponential}"),
    ("Does Random match Type-I/II for Weibull?",
     "No --- $\\mathcal{I}_{11}$ differs by $\\sim9\\%$ at $\\beta=0.5$", "Tab.~\\ref{tab:opinfo_weibull}"),
    ("When does Hybrid deviate from theory?",
     "emp/th $\\mathcal{I}_{11}\\approx0.96$--$0.98$ at $\\beta<1$ (horizon binds)", "Tab.~\\ref{tab:opinfo_exponential}"),
    ("Is the $95\\%$ Wald interval calibrated?",
     "Yes at $n=100$, except Gompertz $a_2$ ($-3.1\\sigma$)", "Tab.~\\ref{tab:biassd_type2}"),
    ("How many subjects for $80\\%$ power?",
     "$\\approx0.87\\,n^*$; budget by events ($E[D]^*$ is $\\beta$-invariant)", "Tab.~\\ref{tab:samplesize_exponential}"),
    ("Do all schemes coincide at $\\beta=1$?",
     "Yes --- no censoring (consistency check)", "Tab.~\\ref{tab:power_exponential}"),
]

def _recommendation_rows(tables):
    """derive the rows from the `facts` of already built tables (list of Table)."""
    by = lambda prefix: [t for t in tables if t.label.startswith(prefix)]
    ref = lambda t: f"Tab.~\\ref{{{t.label}}}"
    rows = []
    for t in by("tab:power_"):
        g = t.facts["gains"]
        if not g:
            continue
        nmin = min(x[0] for x in g)
        small = [x for x in g if x[0] == nmin]
        def _rng(vals):
            lo, hi = min(vals) * 100, max(vals) * 100
            return f"${_sg(lo, 0)}$" if round(lo) == round(hi) else f"${_sg(lo, 0)}$--${_sg(hi, 0)}$"
        parts = []
        for name, k in (("Type-I", 2), ("Random", 3)):
            vals = [x[k] for x in small]
            parts.append((name, np.mean(vals), _rng(vals)))
        better = [p for p in parts if p[1] > 0.01]
        if better:
            ans = ("; ".join(f"{nm} ({r} pp)" for nm, _, r in better) +
                   f" vs.\\ Type-II at $n={nmin}$, $\\beta<1$")
            worse = [p for p in parts if p[1] < -0.01]
            if worse:
                ans += "; " + ", ".join(f"{nm} worse ({r} pp)" for nm, _, r in worse)
        elif any(p[1] < -0.01 for p in parts):
            ans = ("Type-II / Hybrid; " + ", ".join(f"{nm} {r} pp" for nm, _, r in parts) +
                   f" at $n={nmin}$")
        else:
            ans = f"No material difference at $n={nmin}$ (within $1$ pp)"
        rows.append((f"Which scheme gives most power at small $n$ ({t.facts['label']})?", ans, ref(t)))
    for t in by("tab:convergence_"):
        th = t.facts["thresholds"]
        parts = []
        for tol in (0.05, 0.03):
            h = th[tol]
            parts.append(f"$E[D]\\ge{h['E']:.0f}$ (within ${100*tol:.0f}\\%$)" if h else
                         f"not within ${100*tol:.0f}\\%$ in range")
        rows.append((f"When is the noncentral-$\\chi^2$ formula reliable ({t.facts['label']})?",
                     "; ".join(parts), ref(t)))
    for t in by("tab:opinfo_"):
        rr = t.facts["random_rel"]
        if rr is None:
            continue
        ans = ("Yes --- memoryless, $\\mathcal{I}_{11}$ equal" if abs(rr) < 0.01 else
               f"No --- $\\mathcal{{I}}_{{11}}$ differs by $\\sim{100*abs(rr):.0f}\\%$ at "
               f"$\\beta={t.facts['beta_lo']:g}$")
        rows.append((f"Does Random match Type-I/II for {t.facts['label']}?", ans, ref(t)))
    hyb = [(t, r) for t in by("tab:opinfo_") for r in t.facts["hybrid_ratios"]]
    if hyb:
        lo = min(r for _, r in hyb); hi = max(r for _, r in hyb)
        hn = [r for t in by("tab:opinfo_") for r in t.facts.get("hybrid_ratios_n", [])]
        txt = (f"emp/th($n\\to\\infty$) $\\mathcal{{I}}_{{11}}\\approx{lo:.2f}$--${hi:.2f}$ at $\\beta<1$: the "
               "stopping time $\\tau_n$ is random")
        if hn:
            txt += f"; the exact finite-$n$ information gives emp/exact ${min(hn):.3f}$--${max(hn):.3f}$"
        rows.append(("When does Hybrid deviate from the $n\\to\\infty$ theory?", txt, ref(hyb[0][0])))
    for t in by("tab:biassd_"):
        fl = t.facts["flagged"]
        ans = f"Yes at $n={t.facts['n']}$" + (
            ", except " + ", ".join(f"{f['model']} {f['param']} (${_sg(f['dev'], 1)}\\sigma$)" for f in fl)
            if fl else "")
        rows.append(("Is the $95\\%$ Wald interval calibrated?", ans, ref(t)))
    for t in by("tab:samplesize_"):
        r = t.facts["ratio"]
        ans = ("$n^*$ from the exact finite-$n$ information $\\mathcal{I}^{(n)}$; " +
               (f"finite-sample $n\\approx{r:.2f}\\,n^*$; " if r is not None else "") + (
            "budget by events ($E[D]^*$ is $\\beta$-invariant)" if t.facts["invariant"]
            else "$E[D]^*$ depends on $\\beta$ for this model"))
        if t.facts.get("edges"):
            ans += ("; at $\\beta=" + ", ".join(f"{x:g}" for x in t.facts["edges"]) +
                    "$ the search hit its lower edge (true $n$ is not larger)")
        rows.append((f"How many subjects for ${100*t.facts.get('target', 0.8):.0f}\\%$ power ({t.facts['label']})?",
                     ans, ref(t)))
    for t in by("tab:tests_"):
        R_ = t.facts["rows"]; al = t.facts.get("alpha", 0.05); nm = ("Wald", "LR", "score")
        sd = [float(np.mean([abs(r[k] - al) for r in R_])) for k in ("size", "size_lr", "size_score")]
        pd = [float(np.mean([abs(r[k] - r["theor_alt"]) for r in R_])) for k in ("power", "power_lr", "power_score")]
        rows.append((f"Wald, LR or score ({t.facts['label']})?",
                     f"size closest to $\\alpha$: {nm[int(np.argmin(sd))]} (mean $|$size$-\\alpha|$: " +
                     ", ".join(f"{a} ${v:.3f}$" for a, v in zip(nm, sd)) + "); power closest to the "
                     f"$\\mathcal{{I}}(\\theta_1)$ plug-in value: {nm[int(np.argmin(pd))]} (" +
                     ", ".join(f"{a} ${v:.3f}$" for a, v in zip(nm, pd)) + "); common limit", ref(t)))
    for t in by("tab:degradation"):
        F = t.facts
        ans = f"plan $n^*={F['n_plan']}$ gives power ${F['power_plan']:.3f}$"
        if F["power_half"] is not None:
            ans += f"; half the plan gives ${F['power_half']:.3f}$"
        if F["margin"] is not None:
            ans += f" (margin above $\\alpha$: ${100*F['margin']:.0f}\\%$ of the planned one)"
        rows.append((f"What if the sample falls short ({F['label']})?", ans, ref(t)))
    co = [t for t in by("tab:power_") if t.facts["beta1_coincide"] is not None]
    if co:
        ok = all(t.facts["beta1_coincide"] for t in co)
        rows.append(("Do all schemes coincide at $\\beta=1$?",
                     "Yes --- no censoring (consistency check)" if ok else
                     "No --- check the design (should coincide without censoring)", ref(co[0])))
    return rows

def widget_facts(tables):
    """facts of the built tables in the schema of the widget's recommendations table (module 09)."""
    out = []
    for t in tables:
        f = t.facts or {}; lab = t.label
        if lab.startswith("tab:power_"):
            out.append(dict(type="power", facts=dict(label=f["label"], coincide=f["beta1_coincide"],
                            gains=[[float(x) for x in g] for g in f["gains"]])))
        elif lab.startswith("tab:tests_"):
            rows = f["rows"]; al = f.get("alpha", 0.05)
            out.append(dict(type="tests", facts=dict(label=f["label"], alpha=al,
                sizeDev=[float(np.mean([abs(r[k] - al) for r in rows])) for k in ("size", "size_lr", "size_score")],
                powDev=[float(np.mean([abs(r[k] - r["theor_alt"]) for r in rows]))
                        for k in ("power", "power_lr", "power_score")])))
        elif lab.startswith("tab:opinfo_"):
            hb = f["hybrid_betas"]          # the betas the ratios were computed at (any --betas)
            out.append(dict(type="opinfo", facts=dict(label=f["label"],
                random_rel=None if f["random_rel"] is None else [[f["beta_lo"], float(f["random_rel"])]],
                hybrid=[[b, float(r)] for b, r in zip(hb, f["hybrid_ratios"])],
                hybrid_n=[[b, float(r)] for b, r in zip(hb, f.get("hybrid_ratios_n", []))])))
        elif lab.startswith("tab:biassd_"):
            out.append(dict(type="biassd", facts=dict(label="", n=f["n"],
                flagged=[dict(param=f"{x['model']} {x['param']}".replace('$', '').replace('_', ''), dev=float(x["dev"])) for x in f["flagged"]])))
        elif lab.startswith("tab:convergence_"):
            th = {str(k): (None if v is None else dict(n=int(v["n"]), E=float(v["E"])))
                  for k, v in f["thresholds"].items()}
            out.append(dict(type="convergence", facts=dict(label=f["label"], beta=f["beta"], thresholds=th)))
        elif lab.startswith("tab:samplesize_"):
            out.append(dict(type="samplesize", facts=dict(label=f["label"], ratio=f["ratio"],
                            invariant=bool(f["invariant"]), scheme=f["scheme"], target=f["target"],
                            edges=[float(x) for x in f.get("edges", [])], nExact=[int(x) for x in f.get("n_exact", [])],
                            nAsym=[int(x) for x in f.get("n_asym", [])], family=f["family"], infoAt=f["info_at"],
                            delta=float(f["delta"]), alpha=float(f["alpha"]), j=int(f["j"]), betas=f["betas"])))
        elif lab.startswith("tab:degradation"):
            out.append(dict(type="degradation", facts=dict(label=f["label"], nPlan=int(f["n_plan"]),
                            pPlan=f["power_plan"], half=f["power_half"], margin=f["margin"],
                            scheme=f["scheme"], beta=f["beta"], planLow=bool(f.get("plan_low", False)),
                            family=f["family"], infoAt=f["info_at"], delta=float(f["delta"]), target=float(f["target"]),
                            alpha=float(f["alpha"]), j=int(f["j"]))))
    return out

def recommendations_table(tables=None):
    """tables=None -> the original hand-written summary; otherwise rows are derived
    from the facts of the given (already built) tables, for any distribution."""
    rows = _STATIC_RECOMMENDATIONS if tables is None else _recommendation_rows(tables)
    header = [["Question", "Answer", "Source"]]
    body = [[q, a, s] for q, a, s in rows]
    return Table("Practical recommendations distilled from the validation tables.",
                 "tab:recommendations", "p{4.6cm}p{7.4cm}l", header, body)

# ----------------------------------------------------------------------------
# bundle export
# ----------------------------------------------------------------------------
def write_table(tbl, stem):
    with open(stem + ".tex", "w") as f:
        f.write(tbl.to_latex())
    with open(stem + ".csv", "w") as f:
        f.write(tbl.to_csv())
    return stem + ".tex", stem + ".csv"
