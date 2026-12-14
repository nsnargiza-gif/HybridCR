#!/usr/bin/env python3
"""Command-line generator of hypothesis-testing tables for parametric
competing-risks models under several censoring schemes.

Subcommands: power | tests | biassd | opinfo | critical | noncentral | convergence |
             samplesize | coverage | degradation | all | list

Any registered distribution works with every table. Built-in: exponential,
weibull, gompertz. Add your own in a .py file and pass it with --plugin
(see examples/loglogistic.py and README).

Examples
--------
  python gen_tables.py power --family exponential --rates 1.0,0.5 \
      --schemes type1,type2,hybrid,random --betas 0.5,1.0 --ns 50,100,200 \
      --delta 0.35 --alpha 0.05 --R 5000 --out out
  python gen_tables.py opinfo --family weibull --rates 1.0,0.5 --shapes 1.5,0.7 --out out
  python gen_tables.py biassd --families exponential,weibull,gompertz --out out
  python gen_tables.py all --out out                       # the original 12 tables
  python gen_tables.py all --families loglogistic --plugin examples/loglogistic.py --out out
"""
import argparse, os
from censtables import tables as T
from censtables import core as C
from censtables import distributions as D

def _floats(s): return [float(x) for x in s.split(",")]
def _ints(s):   return [int(x) for x in s.split(",")]
def _strs(s):   return [x for x in s.split(",")]

def _shape(x):
    """'1.5' -> 1.5 ; '1.5:2' -> (1.5, 2.0) (multi-parameter shape) ; '-' / 'none' -> None"""
    if x.lower() in ("-", "none", ""):
        return None
    return tuple(float(v) for v in x.split(":")) if ":" in x else float(x)

def _rs(a):
    """rates/shapes from CLI or None (-> distribution defaults)."""
    rates = None if a.rates is None else _floats(a.rates)
    shapes = None if a.shapes is None else [_shape(x) for x in a.shapes.split(",")]
    return rates, shapes

def _emit(tbl, out, stem):
    os.makedirs(out, exist_ok=True)
    tex, csv = T.write_table(tbl, os.path.join(out, stem))
    print(f"  wrote {tex} / {os.path.basename(csv)}")
    return tex

# default cross-family specs (as in the dissertation)
def _default_specs():
    return [
        {"family": "exponential", "rates": [1.0, 0.5], "shapes": [None, None],
         "name": "Exponential", "labels": ["$\\theta_1$", "$\\theta_2$"]},
        {"family": "weibull", "rates": [1.0, 0.5], "shapes": [1.5, 0.7],
         "name": "Weibull", "labels": ["$a_1$", "$a_2$"]},
        {"family": "gompertz", "rates": [0.01, 0.005], "shapes": [0.05, 0.03],
         "name": "Gompertz", "labels": ["$a_1$", "$a_2$"]},
    ]

def _specs(a):
    return _default_specs() if not a.families else _strs(a.families)

def cmd_power(a):
    rates, shapes = _rs(a)
    tbl = T.power_schemes_table(a.family, rates, shapes, schemes=_strs(a.schemes),
                                betas=_floats(a.betas), ns=_ints(a.ns), alpha=a.alpha,
                                delta=a.delta, R=a.R, seed=a.seed, j=a.cause, info_at=a.info_at)
    return _emit(tbl, a.out, f"power_{a.family}")

def cmd_tests(a):
    rates, shapes = _rs(a)
    tbl = T.three_tests_table(a.family, rates, shapes, schemes=_strs(a.schemes),
                              betas=_floats(a.betas), ns=_ints(a.ns), alpha=a.alpha,
                              delta=a.delta, R=a.R, seed=a.seed, j=a.cause)
    return _emit(tbl, a.out, f"tests_{a.family}")

def cmd_biassd(a):
    tbl = T.bias_sd_table(_specs(a), a.scheme, beta=a.beta, n=a.n, alpha=a.alpha,
                          R=a.R, seed=a.seed)
    return _emit(tbl, a.out, f"biassd_{a.scheme}")

def cmd_coverage(a):
    tbl = T.coverage_h1_table(_specs(a), a.scheme, beta=a.beta, n=a.n, alpha=a.alpha,
                              delta=a.delta, R=a.R, seed=a.seed)
    return _emit(tbl, a.out, "coverage_h1")

def cmd_opinfo(a):
    rates, shapes = _rs(a)
    tbl = T.operational_info_table(a.family, rates, shapes, betas=_floats(a.betas),
                                   n=a.n, R=a.R, seed=a.seed, j=a.cause)
    return _emit(tbl, a.out, f"opinfo_{a.family}")

def cmd_critical(a):
    return _emit(T.critical_points_table(ps=_ints(a.ps), alphas=_floats(a.alphas)),
                 a.out, "critical_points")

def cmd_noncentral(a):
    return _emit(T.noncentral_table(ps=_ints(a.ps), lambdas=_floats(a.lambdas)),
                 a.out, "noncentral")

def cmd_convergence(a):
    rates, shapes = _rs(a)
    tbl = T.convergence_table(a.family, rates, shapes, scheme_kind=a.scheme, beta=a.beta,
                              ns=_ints(a.ns), alpha=a.alpha, delta=a.delta, R=a.R, seed=a.seed,
                              info_at=a.info_at)
    return _emit(tbl, a.out, f"convergence_{a.family}")

def cmd_samplesize(a):
    rates, shapes = _rs(a)
    tbl = T.sample_size_table(a.family, rates, shapes, betas=_floats(a.betas), target=a.target,
                              alpha=a.alpha, delta=a.delta, R=a.R, seed=a.seed, info_at=a.info_at,
                              scheme_kind=a.scheme, j=a.cause)
    return _emit(tbl, a.out, f"samplesize_{a.family}")

def cmd_degradation(a):
    rates, shapes = _rs(a)
    tbl = T.power_degradation_table(a.family, rates, shapes, n_plan=a.n_plan, beta=a.beta,
                                    alpha=a.alpha, delta=a.delta, R=a.R, seed=a.seed,
                                    scheme_kind=a.scheme, target=a.target, j=a.cause, info_at=a.info_at)
    return _emit(tbl, a.out, f"degradation_{a.family}")

def cmd_export_json(a):
    """reference (golden) theory values for the browser engine: the widget's
    'Сверить с Python' button and tests/compare_js_python.py check every cell."""
    import json
    fams = _strs(a.families) if a.families else sorted(D.REGISTRY)
    cases = []
    for f in fams:
        d = D.get(f); rates = list(d.default_rates); shapes = list(d.default_shapes)
        for j in range(len(rates)):
            delta = a.rel * rates[j]
            for sk in ("type1", "type2", "hybrid", "random"):
                for b in _floats(a.betas):
                    for ia in ("alt", "null"):
                        sc = C.Scheme(sk, b)
                        # n* does not depend on n: one value per (scheme, beta, convention), every scheme
                        nstar = T.required_n(d, rates, shapes, sk, b, a.target, a.alpha, delta, j, ia)
                        # primary n* (v2.7): exact finite-n information I_n (= nstar for type1/random)
                        nstar_ex = T.required_n_exact(d, rates, shapes, sk, b, a.target, a.alpha, delta, j, ia)
                        for n in (int(x) for x in str(a.n).split(",")):
                            pw, lam, I = C.theoretical_power_fixed_alt(d, rates, shapes, n, sc, a.alpha,
                                                                       j=j, delta=delta, info_at=ia)
                            In = C.information_n_fixed_alt(d, rates, shapes, n, sc, j=j, delta=delta, info_at=ia)
                            cases.append(dict(family=f, rates=rates, shapes=shapes, j=j, scheme=sk, beta=b,
                                              n=n, alpha=a.alpha, delta=delta, info_at=ia, I=I, In=float(In),
                                              lam=lam, power=pw, target=a.target, nstar=nstar,
                                              nstar_exact=int(nstar_ex)))
    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, "censtables_reference.json")
    with open(path, "w") as fh:
        json.dump(dict(generator="censtables", version="2.9", convention="info_at alt (default) / null",
                       mc_convention="unconditional (size/power = rejections / R; replications "
                                     "with no event of cause j count as non-rejections)",
                       nstar_primary="nstar_exact", cases=cases), fh, indent=1)
    print(f"  wrote {path} ({len(cases)} cases)")

def cmd_list(a):
    for name, d in sorted(D.REGISTRY.items()):
        kind = "proportional (closed-form MLE)" if d.proportional else "general (numerical MLE)"
        print(f"  {name:14s} shape={d.shape_name:6s} rates={list(d.default_rates)} "
              f"shapes={list(d.default_shapes)}  {kind}")

# The original bundle: which families each per-family table is built for.
DISSERTATION_PRESET = dict(power=["exponential", "weibull"], opinfo=["exponential", "weibull"],
                           convergence=["exponential"], samplesize=["exponential"],
                           degradation=["exponential"])

def cmd_all(a):
    if a.families:
        fams = _strs(a.families)
        plan = {k: fams for k in DISSERTATION_PRESET}
        specs = fams
    else:
        plan = DISSERTATION_PRESET
        specs = _default_specs()
    texs = []; built = []
    def emit(tbl, stem):
        built.append(tbl); texs.append(_emit(tbl, a.out, stem))
    print("Merged power tables (all schemes):")
    for f in plan["power"]:
        emit(T.power_schemes_table(f, betas=(0.5, 1.0), ns=(50, 100, 200), R=a.R, seed=a.seed),
             f"power_{f}")
    print("Wald / LR / score on the same replications:")
    for f in plan["power"]:
        emit(T.three_tests_table(f, betas=(0.5, 1.0), ns=(50, 100, 200), R=a.R, seed=a.seed),
             f"tests_{f}")
    print("Operational information (theory vs MC):")
    for f in plan["opinfo"]:
        emit(T.operational_info_table(f, R=a.R, seed=a.seed), f"opinfo_{f}")
    print("Bias/SD/coverage, convergence, critical & noncentral points:")
    emit(T.bias_sd_table(specs, "type2", beta=0.75, n=100, R=a.R, seed=a.seed), "biassd_type2")
    for f in plan["convergence"]:
        emit(T.convergence_table(f, None, None, "type1", beta=0.5, R=a.R, seed=a.seed),
             f"convergence_{f}")
    emit(T.critical_points_table(), "critical_points")
    emit(T.noncentral_table(), "noncentral")
    print("Sample-size planning, coverage under H1, power degradation, recommendations:")
    for f in plan["samplesize"]:
        emit(T.sample_size_table(f, R=max(a.R, 8000), seed=a.seed), f"samplesize_{f}")
    emit(T.coverage_h1_table(specs, "type2", beta=0.75, n=100, R=a.R, seed=a.seed), "coverage_h1")
    single = len(plan["degradation"]) == 1
    for f in plan["degradation"]:
        emit(T.power_degradation_table(f, beta=0.5, R=a.R, seed=a.seed),
             "degradation" if single else f"degradation_{f}")
    emit(T.recommendations_table(None if a.static_recommendations else built), "recommendations")
    import json
    with open(os.path.join(a.out, "recommendation_facts.json"), "w") as fh:   # read by the widget (module 09)
        json.dump(dict(generator="censtables", version="2.9", R=a.R, mc_convention="unconditional", facts=T.widget_facts(built)), fh, indent=1)
    prev = os.path.join(a.out, "preview.tex")
    howto = ("\\section*{How to use these tables}\n"
             "Start with the \\emph{recommendations} table for the choice of scheme. Given a "
             "target effect $\\Delta$ and power, the \\emph{required-$n$} table returns $n^*$, "
             "the finite-sample $n$, and $E[D]^*$ (plan by events). Check the \\emph{convergence} "
             "table to see whether the noncentral-$\\chi^2$ formula is accurate at your event count "
             "(thresholds are in events, not $n$). The \\emph{power} tables give full curves for the "
             "four schemes; the \\emph{operational-information} tables explain the differences behind "
             "them. The \\emph{coverage} tables give interval calibration under $H_0$ and $H_1$; the "
             "\\emph{degradation} table shows what an under-funded sample costs. Critical-value "
             "tables are for manual calculation. All tables use the same $R$ replications and "
             "are internally consistent (size $+$ coverage $=1$ under $H_0$).\n\n")
    with open(prev, "w") as f:
        f.write("\\documentclass[11pt]{article}\n\\usepackage{booktabs,amssymb,amsmath,geometry}\n"
                "\\geometry{margin=0.8in}\n\\begin{document}\n")
        f.write(howto)
        for t in texs:
            f.write("\\input{" + os.path.basename(t)[:-4] + "}\n\n")
        f.write("\\end{document}\n")
    print(f"\nPreview: {prev}")
    return prev

def main():
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--plugin", action="append", default=[])
    known, _ = pre.parse_known_args()
    for p in known.plugin:                     # register user distributions first
        D.load_plugin(p)
    fams = sorted(D.REGISTRY)

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    def common(p):
        p.add_argument("--out", default="out"); p.add_argument("--alpha", type=float, default=0.05)
        p.add_argument("--R", type=int, default=5000); p.add_argument("--seed", type=int, default=0)
        p.add_argument("--plugin", action="append", default=[],
                       help="python file defining extra distributions (repeatable)")
    def model(p, cause=False):
        p.add_argument("--family", default="exponential", choices=fams)
        p.add_argument("--rates", default=None, help="a_j per cause (default: the distribution's)")
        p.add_argument("--shapes", default=None, help="s_j per cause; '1.5:2' for a tuple, '-' for none")
        if cause:
            p.add_argument("--cause", type=int, default=0)

    def info(p):
        p.add_argument("--info-at", dest="info_at", default=C.INFO_AT_DEFAULT, choices=["alt", "null"],
                       help="lambda* convention: I at the alternative (default) or at the null (local)")
    p = sub.add_parser("power"); common(p); model(p, cause=True); info(p)
    p.add_argument("--schemes", default="type1,type2,hybrid,random")
    p.add_argument("--betas", default="0.5,1.0"); p.add_argument("--ns", default="50,100,200")
    p.add_argument("--delta", type=float, default=0.35)
    p.set_defaults(func=cmd_power)

    p = sub.add_parser("tests"); common(p); model(p, cause=True)
    p.add_argument("--schemes", default="type1,type2,hybrid,random")
    p.add_argument("--betas", default="0.5,1.0"); p.add_argument("--ns", default="50,100,200")
    p.add_argument("--delta", type=float, default=0.35)
    p.set_defaults(func=cmd_tests)

    for name, fn in (("biassd", cmd_biassd), ("coverage", cmd_coverage)):
        p = sub.add_parser(name); common(p)
        p.add_argument("--families", default=None, help="comma list (default: exp/weibull/gompertz specs)")
        p.add_argument("--scheme", default="type2"); p.add_argument("--beta", type=float, default=0.75)
        p.add_argument("--n", type=int, default=100)
        if name == "coverage":       # biassd is computed under H0: it has no effect size
            p.add_argument("--delta", type=float, default=0.35)
        p.set_defaults(func=fn)

    p = sub.add_parser("opinfo"); common(p); model(p, cause=True)
    p.add_argument("--betas", default="0.5,0.75,1.0"); p.add_argument("--n", type=int, default=200)
    p.set_defaults(func=cmd_opinfo)

    p = sub.add_parser("critical"); common(p)
    p.add_argument("--ps", default="1,2,3"); p.add_argument("--alphas", default="0.10,0.05,0.01")
    p.set_defaults(func=cmd_critical)

    p = sub.add_parser("noncentral"); common(p)
    p.add_argument("--ps", default="1,2,3"); p.add_argument("--lambdas", default="1,2,5,10")
    p.set_defaults(func=cmd_noncentral)

    p = sub.add_parser("samplesize"); common(p); model(p, cause=True); info(p)
    p.add_argument("--betas", default="0.5,0.75,1.0"); p.add_argument("--target", type=float, default=0.80)
    p.add_argument("--scheme", default="type2")
    p.add_argument("--delta", type=float, default=0.35)
    p.set_defaults(func=cmd_samplesize)

    p = sub.add_parser("degradation"); common(p); model(p, cause=True); info(p)
    p.add_argument("--beta", type=float, default=0.5); p.add_argument("--delta", type=float, default=0.35)
    p.add_argument("--scheme", default="type2"); p.add_argument("--target", type=float, default=0.80)
    p.add_argument("--n-plan", dest="n_plan", type=int, default=None,
                   help="default: first-order n* for 80%% power")
    p.set_defaults(func=cmd_degradation)

    p = sub.add_parser("convergence"); common(p); model(p); info(p)
    p.add_argument("--scheme", default="type1"); p.add_argument("--beta", type=float, default=0.5)
    p.add_argument("--ns", default="50,100,200,500"); p.add_argument("--delta", type=float, default=0.35)
    p.set_defaults(func=cmd_convergence)

    p = sub.add_parser("all"); common(p)
    p.add_argument("--families", default=None,
                   help="build every per-family table for these families (default: dissertation set)")
    p.add_argument("--static-recommendations", action="store_true",
                   help="use the original hand-written recommendations instead of computed ones")
    p.set_defaults(func=cmd_all)

    p = sub.add_parser("export-json"); common(p)
    p.add_argument("--families", default=None, help="default: all registered")
    p.add_argument("--betas", default="0.5,0.75,1.0"); p.add_argument("--n", default="100,200", help="comma list of n")
    p.add_argument("--target", type=float, default=0.80, help="target power for n*")
    p.add_argument("--rel", type=float, default=0.35, help="effect delta as a fraction of a_j")
    p.set_defaults(func=cmd_export_json)

    p = sub.add_parser("list"); common(p); p.set_defaults(func=cmd_list)
    a = ap.parse_args(); a.func(a)

if __name__ == "__main__":
    main()
