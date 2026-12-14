# censtables 2.9.2

Power, Fisher information and sample-size tables for parametric **competing-risks** models
under **Type-I, Type-II, hybrid and random censoring**, for any cause-specific hazard.

Companion software of the MethodsX article *"Exact finite-sample Fisher information and
stable sample-size planning for parametric competing risks under Type-I, Type-II and hybrid censoring"*
(N.S. Nurmukhamedova). A Russian version of this README with full change history is in `README_ru.md`.

## What it computes

For cause-specific hazards λ_j(t; a_j, s_j) (a_j tested, shapes s_j known) and a censoring scheme
matched by the expected failure fraction β:

| Quantity | Formula / method | Function |
|---|---|---|
| Asymptotic information per unit | I_jj = ∫₀^τ* (∂_a log λ_j)² λ_j S G du | `operational_information` |
| Exact finite-n information (Type-II, hybrid) | I_jj⁽ⁿ⁾ = ∫₀^T₀ (∂_a log λ_j)² λ_j S · P{Bin(n−1, F(u)) ≤ r−1} du | `operational_information_n` |
| Theoretical power | noncentral χ²₁ with λ* = n Δ² I_jj (information at θ₀ or θ₁) | `theoretical_power_fixed_alt` |
| Monte-Carlo size and power | Wald, likelihood-ratio and score on common replications, unconditional | `mc_summary` |
| Sample size | stable threshold n* for the exact information | `tables.required_n_exact` |

"Operational information" (the name used in the code) is the standard expected Fisher information
of the censored competing-risks experiment.

Schemes: `type1` (fixed time T₀ = F₀⁻¹(β)), `type2` (stop at r = ⌈βn⌉-th failure),
`hybrid` (τ = min(X₍ᵣ₎, T₀)), `random` (independent Exp(ρ) censoring, ρ solved from β).
The design is fixed under the null hypothesis.

Built-in families: exponential, Weibull, Gompertz. Any other family is added by a class with
a single method `hazard(t, a, s)` (see `examples/loglogistic.py`).

## Installation

Unzip the archive and work **inside the folder `censtables-v2.9.2`**: the package is used in place
(there is no `pip install censtables`), and every command below, including `from censtables import ...`,
is run from this folder. Python ≥ 3.10:

```
pip install -r requirements.txt            # numpy >= 1.24, scipy >= 1.10
pip install -r requirements-optional.txt   # mpmath (validation), matplotlib (figures)
```

Node.js ≥ 18 is needed only for the browser-engine checks. Tested with Python 3.10.22 / NumPy 1.24.4 /
SciPy 1.10.1 (the minimum versions) and Python 3.13.18 / NumPy 2.5.5 / SciPy 1.18.1; both give the
validation log in `example_output/validation_log.txt` to the printed digits.

## Quick start (command line)

```
python gen_tables.py power      --family weibull --rates 1.0,0.5 --shapes 1.5,0.7 \
                                --schemes type1,type2,hybrid,random --betas 0.5,1.0 \
                                --ns 50,100,200 --delta 0.35 --alpha 0.05 --R 5000 --out out
python gen_tables.py opinfo     --family weibull --rates 1.0,0.5 --shapes 1.5,0.7 --out out
python gen_tables.py samplesize --family weibull --target 0.8 --info-at null --out out
python gen_tables.py degradation --family weibull --out out
python gen_tables.py tests      --family weibull --out out          # Wald / LR / score
python gen_tables.py all --out out                                   # full set + preview.tex
python gen_tables.py all --plugin examples/loglogistic.py --families loglogistic --out out_ll
python gen_tables.py export-json --plugin examples/loglogistic.py --out ref   # reference for the browser engine
python gen_tables.py list                                            # registered families
```

Every command writes a LaTeX (booktabs) table and a CSV file. Monte-Carlo cells use fixed seeds. `--info-at alt` (default) evaluates
the information at the alternative with the design fixed at the null (plug-in approximation for a
fixed alternative); `--info-at null` gives the local-alternative limit theorem.

## Quick start (Python)

```python
from censtables import core as C, tables as T
sc = C.Scheme("hybrid", beta=0.5)
I  = C.operational_information("weibull", [1.0, 0.5], [1.5, 0.7], sc)          # asymptotic
In = C.operational_information_n("weibull", [1.0, 0.5], [1.5, 0.7], sc, n=200)  # exact, n = 200
ns = T.required_n_exact("weibull", [1.0, 0.5], [1.5, 0.7], "hybrid", beta=0.5,
                        target=0.8, delta=0.35, info_at="null")                # n* = 260
```

## Adding a distribution

```python
import numpy as np
from censtables import Distribution, register

class LogLogistic(Distribution):
    name = "loglogistic"; display = "Log-logistic"; shape_name = "k"
    default_rates = (1.0, 0.5); default_shapes = (2.0, 1.5)
    def hazard(self, t, a, k):                       # required, vectorised in t
        return a * k * (a * t) ** (k - 1) / (1 + (a * t) ** k)
    def cum_hazard(self, t, a, k):                   # optional closed form
        return np.log1p((a * t) ** k)

register(LogLogistic)
```

Cumulative hazard, ∂_a log λ, quantiles, simulation, MLE and observed information are computed
numerically when not supplied. Proportional families λ = a·h₀(t; s) can inherit from
`ProportionalHazard` and get closed-form MLE and information.

## Browser engine

`js/censtables.js` implements the same algorithms in dependency-free JavaScript (used in a
browser decision-support tool). `python tests/compare_js_python.py` checks it against the Python
package (requires Node.js).

## Reproducing the deposited example outputs

The files in `example_output/` and `example_output_loglogistic/` were generated with R = 4000
replications (the command-line default is 5000, which gives slightly different Monte-Carlo cells):

```
python gen_tables.py all --R 4000 --out example_output
python gen_tables.py all --R 4000 --plugin examples/loglogistic.py --families loglogistic --out example_output_loglogistic
python gen_tables.py export-json --plugin examples/loglogistic.py --out example_output   # censtables_reference.json, 384 cases
```

All of these files are reproduced byte for byte. The tables write the per-unit information as
$\mathcal{I}$; the MethodsX article writes the same quantity as $I$.

## Validation

Pass thresholds are coded in the scripts (relative error < 1e-6 to 1e-10 depending on the check; Monte-Carlo |z| < 3.5).


```
python tests/independent_validation.py    # checks A-K (needs mpmath, node)
python tests/compare_js_python.py         # Python vs JavaScript
```

The full output of both scripts, with software versions, is in `example_output/validation_log.txt`
(all checks pass; theory agrees to 3.8e-13 between Python and JavaScript). Summary:

| Check | Comparison | Largest discrepancy |
|---|---|---|
| A | SciPy-only re-derivation, 384 cells | 2.4e-11 rel.; n* 384/384 |
| B | mpmath (25 digits), 160 values | 8.2e-12 |
| C | Weibull equal shapes vs closed form | 2.1e-10 |
| D, E | hazard-only numerical path (Python, JS) vs closed forms | 1.7e-12 |
| F | exact information vs Monte-Carlo observed information (R = 4000) | 0.25 % |
| G | exact information vs mpmath tanh-sinh | 2.6e-11 |
| H | numerical cumulative hazard, t in [1e-3, 1e9] | 2.9e-12 |
| I | exact information vs analytics, 72 cells | 1.1e-12 |
| J | stable n*, brute force to 2n*, 120 cells | 0 failures |
| K | heavy tails on every cause vs mpmath (30 digits) | 3.0e-12 |

## Changes in 2.9.2

Documentation and packaging only; no numerical result changes and all validation checks were re-run.
README: how to reproduce the deposited outputs (`--R 4000`, `--plugin` for `export-json`), work from the
unpacked folder, tested versions; `requirements-optional.txt`; `CITATION.cff` (full author list of the
related article, repository path); `paper/reproduce_figures.py` writes TIFF files in RGB (no alpha
channel) and labels the model in the graphical abstract.

## Changes in 2.9.1

`required_n_exact` (Python) and `requiredNExact` (JavaScript) now issue a warning if the stability rule for n*
is not met within the bounded scan (200 chunks of w = 4*ceil(1/beta) + 4). No numerical result changes; the
reference JSON (`version 2.9`) is unchanged and all validation checks were re-run on 2.9.1.

## Reproducing the article figures

```
python paper/reproduce_figures.py          # writes PDF, 600-dpi RGB TIFF and PNG to paper/figures/ (needs matplotlib; about 1 min)
```

## Contents

```
censtables/            package (core.py, distributions.py, tables.py)
gen_tables.py          command-line interface
js/censtables.js       browser engine
examples/              plug-in example (log-logistic)
tests/                 independent validation and Python-JavaScript comparison
requirements.txt       numpy, scipy;  requirements-optional.txt: mpmath, matplotlib
example_output/        tables for the exponential and Weibull models, reference JSON, validation log
example_output_loglogistic/   tables for the log-logistic plug-in
paper/                 script reproducing the figures of the MethodsX article
```

## Citation

Please cite the MethodsX article and this archived release (see `CITATION.cff`).
Source repository: https://github.com/nsnargiza-gif/HybridCR/tree/main/censtables

## License

Source code: MIT, see `LICENSE`. Documentation and example outputs: CC BY 4.0.
