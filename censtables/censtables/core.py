"""Core engine: parametric competing-risks families, censoring schemes,
operational information, test criteria, MLE and Monte-Carlo.

Model. K competing causes with cause-specific hazard lambda_j(t; a_j, shape_j).
Latent times X^(j); observed X = min_j X^(j), cause = argmin. A censoring scheme
stops observation at tau (data-dependent). The per-unit operational information for
the tested parameter a_j of cause j is

    I_jj = int_0^{tau*} (d/da_j log lambda_j(u))^2 lambda_j(u) S(u) [G(u)] du,

with overall survival S(u) = exp(-sum_k Lambda_k(u)); G is the censoring survival
for random censoring (G = 1 otherwise), and tau* is the limiting stopping time.
The integral is evaluated numerically for ANY distribution object (see
distributions.py); d/da log lambda_j comes from the distribution (numerical by
default). For proportional families d/da_j log lambda_j = 1/a_j, so I_jj = p_j/a_j^2
with p_j = P(cause j observed); for the exponential model I_jj = beta/(a_j*lambda_0).
The Wald statistic uses the distribution's MLE and observed information
(closed form for proportional families: a_hat = D_j/sum H0(Z_i), J = D_j/a^2).
"""
from __future__ import annotations
import numpy as np
from dataclasses import dataclass
from scipy import integrate, optimize, stats

from . import distributions as D
from .distributions import Distribution, ProportionalHazard, register, get as get_distribution

# backward compatible alias: name -> Distribution instance
FAMILIES = D.REGISTRY
Family = Distribution

# ----------------------------------------------------------------------------
# Scheme and basic distribution helpers
# ----------------------------------------------------------------------------
@dataclass
class Scheme:
    """Censoring scheme.
      kind: 'type1' (fixed horizon T0), 'type2' (stop at r-th failure),
            'hybrid' (min of the two), 'random' (independent censoring times).
      beta: target overall failure fraction used to set the scheme so that
            schemes are comparable at the same observability.
    """
    kind: str
    beta: float

def lambda0_of(fam, rates, shapes, t):
    """total hazard sum_j lambda_j(t)."""
    t = np.asarray(t, float)
    return sum(fam.hazard(t, a, s) for a, s in zip(rates, shapes))

def _S(fam, rates, shapes, t):
    """overall survival exp(-sum_j Lambda_j(t))."""
    t = np.asarray(t, float)
    H = sum(fam.cum_hazard(t, a, s) for a, s in zip(rates, shapes))
    return np.exp(-H)

def quantile_X(fam, rates, shapes, p):
    """p-quantile of X=min latent time: solve S(t)=1-p."""
    fam = get_distribution(fam)
    if p >= 1.0:
        return np.inf
    f = lambda t: _S(fam, rates, shapes, t) - (1.0 - p)
    hi = 1.0
    while f(hi) > 0:
        hi *= 2.0
        if hi > 1e300:   # was 1e12: heavy tails on EVERY cause (log-logistic k<=0.5) put S=1e-13 beyond it
            return np.inf
    # termination is |b-a| < xtol + rtol|x|: rtol (~1e-15 relative) governs at large t, xtol near 0
    return optimize.brentq(f, 0.0, hi, xtol=1e-10, rtol=4 * np.finfo(float).eps)

# Quantile panels shared by every information / fraction integral (v2.9): with heavy tails on every
# cause the effective range is [0, ~1e13] or more while the mass sits at t ~ 1, and a single adaptive
# rule over [0, t_upper] can miss it. Breaking at X-quantiles puts every panel on a scale where the
# integrand is resolved (same set in the browser engine).
_PANEL_P = (1e-6, 1e-3, 0.01, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99, 0.999,
            1 - 1e-6, 1 - 1e-9)

def _panels(fam, rates, shapes, upper, extra=()):
    ts = {quantile_X(fam, rates, shapes, p) for p in _PANEL_P} | set(extra)
    return sorted({0.0, float(upper)} | {t for t in ts if 0 < t < upper})

def _quad_panels(f, pts):
    import warnings
    with warnings.catch_warnings():   # epsrel 1e-11 can trip scipy's roundoff flag; accuracy ~1e-13 (tests G, I)
        warnings.simplefilter("ignore", integrate.IntegrationWarning)
        return float(sum(integrate.quad(f, lo, hi, limit=400, epsabs=0, epsrel=1e-11)[0]
                         for lo, hi in zip(pts[:-1], pts[1:]) if hi > lo))

def _t_upper(fam, rates, shapes):
    """finite effective infinity: a very high quantile of X (where S is negligible)."""
    return quantile_X(fam, rates, shapes, 1.0 - 1e-13)   # S(t_upper) = 1e-13: truncation below 1e-12

def _rho_random(fam, rates, shapes, beta):
    """exponential censoring rate rho so that P(X<=C)=beta, C~Exp(rho)."""
    if beta >= 1.0:
        return 0.0
    tu = _t_upper(fam, rates, shapes)
    # observed fraction = E[exp(-rho X)] = int f_X(t) e^{-rho t} dt
    pts = _panels(fam, rates, shapes, tu)
    def obs_frac(rho):
        g = lambda t: lambda0_of(fam, rates, shapes, t) * _S(fam, rates, shapes, t) * np.exp(-rho * t)
        return _quad_panels(g, pts)
    f = lambda rho: obs_frac(rho) - beta
    lo, hi = 0.0, 1.0
    while f(hi) > 0:          # larger rho -> fewer observed -> obs_frac decreases
        hi *= 2.0
        if hi > 1e9:
            break
    return optimize.brentq(f, lo, hi, xtol=1e-9)

def resolve_design(fam, rates, shapes, scheme):
    """the design quantity held fixed when the parameter changes:
       T0 (type1/hybrid), rho (random), or None (type2, which fixes r)."""
    fam = get_distribution(fam)
    if scheme.kind in ("type1", "hybrid"):
        return quantile_X(fam, rates, shapes, scheme.beta)      # horizon giving fraction beta
    if scheme.kind == "random":
        return _rho_random(fam, rates, shapes, scheme.beta)     # exponential censoring rate
    return None

def tau_star(fam, rates, shapes, scheme, design=None):
    """limiting stopping time tau* for the scheme (np.inf for random).
       `design` fixes T0 (type1/hybrid); if None it is resolved from `rates`."""
    fam = get_distribution(fam)
    b = scheme.beta
    if scheme.kind == "type2":
        return quantile_X(fam, rates, shapes, b)                # stop at beta-quantile of current X
    if scheme.kind == "random":
        return np.inf
    T0 = design if design is not None else resolve_design(fam, rates, shapes, scheme)
    if scheme.kind == "type1":
        return T0
    if scheme.kind == "hybrid":
        return min(quantile_X(fam, rates, shapes, b), T0)
    raise ValueError(f"unknown scheme {scheme.kind}")

# ----------------------------------------------------------------------------
# Operational information
# ----------------------------------------------------------------------------
def operational_information(fam, rates, shapes, scheme, j=0, design=None):
    """per-unit operational Fisher information for rate a_j under the scheme.
       `design` (T0 for type1/hybrid, rho for random) is held fixed; if None it is
       resolved from `rates` (self-consistent, used at the null and for validation)."""
    fam = get_distribution(fam)
    a_j, s_j = rates[j], shapes[j]
    if scheme.kind == "random":
        rho = design if design is not None else resolve_design(fam, rates, shapes, scheme)
        G = lambda t: np.exp(-rho * t)
        upper = _t_upper(fam, rates, shapes)
    else:
        G = lambda t: 1.0
        upper = tau_star(fam, rates, shapes, scheme, design=design)
    integ = lambda u: (fam.dlog_hazard_da(u, a_j, s_j) ** 2 * fam.hazard(u, a_j, s_j)
                       * _S(fam, rates, shapes, u) * G(u))
    if not np.isfinite(upper):
        upper = _t_upper(fam, rates, shapes)
    return _quad_panels(integ, _panels(fam, rates, shapes, upper))

def operational_information_n(fam, rates, shapes, scheme, n, j=0, design=None):
    """EXACT expected Fisher information per unit at sample size n (finite-n theory).
       For Type-II and hybrid the stopping time tau_n = min(X_(r), T0) is random. Unit i
       is at risk at u and u <= tau_n iff X_i >= u, u <= T0 and fewer than r of the other
       n-1 units failed before u; X_i is independent of the others, so by the compensator
       (optional-stopping) argument
           I_n = int_0^{T0} (d_a log lambda_j)^2 lambda_j S(u) P(Bin(n-1, F(u)) <= r-1) du,
       F = 1 - S (T0 = inf for Type-II). Type-I and random censoring have a deterministic /
       unit-wise independent tau, so there I_n equals the asymptotic I_jj. I_n -> I_jj as
       n -> inf (X_(r) -> F^{-1}(beta))."""
    fam = get_distribution(fam)
    if scheme.kind not in ("type2", "hybrid"):
        return operational_information(fam, rates, shapes, scheme, j=j, design=design)
    a_j, s_j = rates[j], shapes[j]
    r = min(max(int(np.ceil(scheme.beta * n - 1e-9)), 1), n)
    if scheme.kind == "hybrid":
        T0 = design if design is not None else resolve_design(fam, rates, shapes, scheme)
        upper = min(T0, _t_upper(fam, rates, shapes))
    else:
        upper = _t_upper(fam, rates, shapes)
    def integ(u):
        Su = _S(fam, rates, shapes, u)
        return (fam.dlog_hazard_da(u, a_j, s_j) ** 2 * fam.hazard(u, a_j, s_j) * Su
                * stats.binom.cdf(r - 1, n - 1, 1.0 - Su))
    # The binomial weight falls from ~1 to ~0 over a window of width sd = sqrt(b(1-b)/n) in
    # probability around the beta-quantile. Break the range at F^{-1}(b + k sd), k = -8..8, and
    # at far-tail quantiles: one adaptive rule over [q, upper] (upper ~ 1e18 for a heavy
    # log-logistic tail) can sample only points where the weight is already ~0 and return 0.
    b = min(scheme.beta, 1 - 1e-9); sd = np.sqrt(b * (1 - b) / n)
    probs = {b + k * sd for k in range(-8, 9)} | {p for p in (0.999, 1 - 1e-6, 1 - 1e-9) if p > b}
    cuts = [quantile_X(fam, rates, shapes, p) for p in sorted(probs) if 1e-6 < p < 1 - 1e-12]
    return _quad_panels(integ, _panels(fam, rates, shapes, upper, cuts))

def information_n_fixed_alt(fam, rates, shapes, n, scheme, j=0, delta=0.0, info_at="alt"):
    """exact finite-n information at the point used by the lambda* convention (theta_1 for
       "alt", theta_0 for "null"), with the design fixed at the null: the finite-n
       counterpart of the I returned by theoretical_power_fixed_alt."""
    fam = get_distribution(fam)
    design = resolve_design(fam, rates, shapes, scheme)
    pt = list(rates)
    if info_at == "alt":
        pt[j] = rates[j] + delta
    return operational_information_n(fam, pt, shapes, scheme, n, j=j, design=design)

def observed_fraction(fam, rates, shapes, scheme, design=None):
    """plim overall failure fraction actually observed under the scheme."""
    fam = get_distribution(fam)
    if scheme.kind == "random":
        rho = design if design is not None else resolve_design(fam, rates, shapes, scheme)
        g = lambda t: lambda0_of(fam, rates, shapes, t) * _S(fam, rates, shapes, t) * np.exp(-rho * t)
        return _quad_panels(g, _panels(fam, rates, shapes, _t_upper(fam, rates, shapes)))
    ts = tau_star(fam, rates, shapes, scheme, design=design)
    return float(1.0 - _S(fam, rates, shapes, ts))

# ----------------------------------------------------------------------------
# Test criteria: noncentrality, critical points, theoretical power
# ----------------------------------------------------------------------------
def crit_chi2(p, alpha):
    return stats.chi2.ppf(1 - alpha, df=p)

def crit_normal(alpha, two_sided=False):
    return stats.norm.ppf(1 - (alpha / 2 if two_sided else alpha))

def noncentrality(info_jj, n, delta):
    """lambda* for a scalar hypothesis H0: a_j=a_j0 vs a_j=a_j0+delta (fixed).
       lambda* = n * delta^2 * I_jj  (= xi^2 I_jj for local delta=xi/sqrt n)."""
    return n * delta ** 2 * info_jj

def theoretical_power_chi2(lam, p, alpha):
    """power of the Wald/LR/score test: 1 - F_{chi2_p(lam)}(chi2_{p,1-alpha})."""
    c = crit_chi2(p, alpha)
    return float(stats.ncx2.sf(c, df=p, nc=lam))

def theoretical_power_lanm(lam, alpha, two_sided=False):
    """LANM (one- or two-sided) normal-approx power for p=1: Phi(-z + sqrt(lam))."""
    z = crit_normal(alpha, two_sided=two_sided)
    if two_sided:
        s = np.sqrt(lam)
        return float(stats.norm.sf(z - s) + stats.norm.cdf(-z - s))
    return float(stats.norm.cdf(-z + np.sqrt(lam)))

# ----------------------------------------------------------------------------
# MLE and Monte Carlo
# ----------------------------------------------------------------------------
def _gen_censored(fam, rates, shapes, n, scheme, rng, design=None):
    """generate one data set; return Z, delta (n x K indicators).
       `design` (T0 for type1/hybrid, rho for random) is held fixed across the
       null and the alternative so schemes stay comparable."""
    K = len(rates)
    lat = np.column_stack([fam.sample(a, s, n, rng) for a, s in zip(rates, shapes)])
    X = lat.min(axis=1); cause = lat.argmin(axis=1)
    b = scheme.beta
    if scheme.kind == "random":
        rho = design if design is not None else resolve_design(fam, rates, shapes, scheme)
        C = rng.exponential(1.0 / rho, n) if rho > 0 else np.full(n, np.inf)
        tau = C                                  # per-unit censoring times
    elif scheme.kind == "type1":
        t0 = design if design is not None else quantile_X(fam, rates, shapes, b)
        tau = np.full(n, t0)
    elif scheme.kind == "type2":
        r = min(max(int(np.ceil(b * n - 1e-9)), 1), n)
        tau = np.full(n, np.partition(X, r - 1)[r - 1])
    elif scheme.kind == "hybrid":
        r = min(max(int(np.ceil(b * n - 1e-9)), 1), n)
        Xr = np.partition(X, r - 1)[r - 1]
        t0 = design if design is not None else quantile_X(fam, rates, shapes, b)
        tau = np.full(n, min(Xr, t0))
    else:
        raise ValueError(scheme.kind)
    Z = np.minimum(X, tau); ev = X <= tau
    delta = np.zeros((n, K), dtype=float)
    for jj in range(K):
        delta[(ev) & (cause == jj), jj] = 1.0
    return Z, delta

def mle_fit(fam, Z, delta, shapes, rates_init=None):
    """MLEs a_hat_j for all causes (closed form for proportional families,
       numerical otherwise; `rates_init` starts the numerical search)."""
    fam = get_distribution(fam)
    K = delta.shape[1]
    init = rates_init if rates_init is not None else [1.0] * K
    return np.array([fam.mle(Z, delta[:, j], shapes[j], init[j]) for j in range(K)])

def _three_tests(fam, Z, dj, s, a0, n_info0):
    """Wald, likelihood-ratio and Rao score statistics for H0: a = a0 (one cause).
       Wald  = (a_hat - a0)^2 J(a_hat)            (observed information at the MLE)
       LR    = 2 [l(a_hat) - l(a0)]
       Score = U(a0)^2 / (n I_jj(a0))            (expected operational information at H0)
    Returns (a_hat, se, W, LR, S) or None."""
    w = _wald(fam, Z, dj, s, a0)
    if w is None:
        return None
    ah, J, W, se = w
    LR = 2.0 * (fam.loglik(Z, dj, s, ah) - fam.loglik(Z, dj, s, a0))
    U = fam.score(Z, dj, s, a0)
    return ah, se, W, max(LR, 0.0), U * U / n_info0

def _wald(fam, Z, dj, s, a0):
    """MLE, observed information at the MLE, Wald statistic and SE for H0: a=a0."""
    ah = fam.mle(Z, dj, s, a0)
    J = fam.observed_info(Z, dj, s, ah)
    if not (np.isfinite(ah) and np.isfinite(J) and J > 0):
        return None
    return ah, J, (ah - a0) ** 2 * J, 1.0 / np.sqrt(J)

def montecarlo_power(fam, rates, shapes, n, scheme, alpha, j=0, delta=0.0,
                     R=5000, seed=0, design=None):
    """empirical rejection rate of the two-sided Wald test of H0: a_j = rates[j].
       delta shifts the TRUE value of a_j by `delta` (0 -> size, !=0 -> power).
       The design (horizon / censoring rate) is fixed from the NULL values so that
       null and alternative share the same scheme."""
    fam = get_distribution(fam)
    rng = np.random.default_rng(seed)
    if design is None:
        design = resolve_design(fam, rates, shapes, scheme)   # from the null
    true_rates = list(rates); true_rates[j] = rates[j] + delta
    a0 = rates[j]
    c = crit_chi2(1, alpha)
    rej = 0; nfit = 0
    for _ in range(R):
        Z, dl = _gen_censored(fam, true_rates, shapes, n, scheme, rng, design=design)
        nfit += 1                       # UNCONDITIONAL: no events / failed fit => not rejected
        if dl[:, j].sum() < 1:
            continue
        w = _wald(fam, Z, dl[:, j], shapes[j], a0)
        if w is None:
            continue
        rej += (w[2] > c)
    return rej / max(nfit, 1)

def mc_design(fam, rates, shapes, n, scheme, j=0, delta=0.0, R=2000, seed=0):
    """design diagnostics under the alternative a_j + delta, without fitting:
       achieved beta (mean fraction of observed events) and, for the hybrid scheme,
       P(horizon T0 binds) = P(events < r), over ALL replications (unconditional)."""
    fam = get_distribution(fam)
    rng = np.random.default_rng(seed)
    design = resolve_design(fam, rates, shapes, scheme)
    alt = list(rates); alt[j] = rates[j] + delta
    r_plan = min(max(int(np.ceil(scheme.beta * n - 1e-9)), 1), n)
    b = []; bind = 0
    for _ in range(R):
        Z, dl = _gen_censored(fam, alt, shapes, n, scheme, rng, design=design)
        tot = dl.sum(); b.append(tot / n); bind += (tot < r_plan)     # ALL replications
    return dict(beta_ach=float(np.mean(b)) if b else float("nan"),
                p_bind=bind / max(len(b), 1) if scheme.kind == "hybrid" else float("nan"))

def mc_summary(fam, rates, shapes, n, scheme, alpha, j=0, delta=0.35, R=5000, seed=0):
    """one-pass Monte-Carlo summary for cause j under the scheme. Returns a dict with
    empirical size, power, 95%-CI coverage (Wald and log-scale Wald), bias, SD,
    operational information, mean events per cause under H0/H1 and achieved beta,
    each with its Monte-Carlo standard error (..._se)."""
    fam = get_distribution(fam)
    rng = np.random.default_rng(seed)
    design = resolve_design(fam, rates, shapes, scheme)
    a0 = rates[j]
    c = crit_chi2(1, alpha); zc = crit_normal(alpha, two_sided=True)
    nI0 = n * operational_information(fam, rates, shapes, scheme, j=j, design=design)
    # --- H0 pass: size, coverage, bias, SD, emp info, achieved beta ---
    ah0 = []; D0 = []; J0 = []; btot = []; bval = []; rej0 = 0; cov = 0; covlog = 0; m0 = 0
    rlr0 = 0; rsc0 = 0; bind0 = 0
    r_plan = min(max(int(np.ceil(scheme.beta * n - 1e-9)), 1), n)   # hybrid: horizon binds <=> events < r
    for _ in range(R):
        Z, dl = _gen_censored(fam, rates, shapes, n, scheme, rng, design=design)
        Dj = dl[:, j].sum(); tot = dl.sum(); btot.append(tot / n); bind0 += (tot < r_plan)
        if Dj < 1:
            continue
        w = _three_tests(fam, Z, dl[:, j], shapes[j], a0, nI0)
        if w is None:
            continue
        bval.append(tot / n)
        ah, se, W, LR, Sc = w
        rej0 += (W > c); rlr0 += (LR > c); rsc0 += (Sc > c); cov += (abs(a0 - ah) <= zc * se)
        covlog += (abs(np.log(a0 / ah)) <= zc * se / ah)
        ah0.append(ah); D0.append(Dj)
        J0.append(fam.observed_info(Z, dl[:, j], shapes[j], a0)); m0 += 1
    ah0 = np.array(ah0); D0 = np.array(D0); J0 = np.array(J0)
    # --- H1 pass: power, and coverage/CI-width of the true alternative ---
    alt = list(rates); alt[j] = a0 + delta; a1 = a0 + delta
    rej1 = 0; m1 = 0; cov1 = 0; widths = []; D1 = []; rlr1 = 0; rsc1 = 0; b1 = []; bind1 = 0
    for _ in range(R):
        Z, dl = _gen_censored(fam, alt, shapes, n, scheme, rng, design=design)
        Dj = dl[:, j].sum(); tot = dl.sum(); b1.append(tot / n); bind1 += (tot < r_plan)
        if Dj < 1:
            continue
        w = _three_tests(fam, Z, dl[:, j], shapes[j], a0, nI0)
        if w is None:
            continue
        ah, se, W, LR, Sc = w
        rej1 += (W > c); rlr1 += (LR > c); rsc1 += (Sc > c)
        cov1 += (abs(a1 - ah) <= zc * se); widths.append(2 * zc * se); D1.append(Dj); m1 += 1
    # size / power are UNCONDITIONAL (share of ALL R replications; no event of cause j or a
    # failed fit counts as "not rejected"); the *_cond variants condition on D_j >= 1.
    # Bias, SD, coverage and the empirical information need an estimate, so they are
    # conditional on D_j >= 1 by necessity (`valid` reports the share of such replications).
    size = rej0 / R; power = rej1 / R; coverage = cov / max(m0, 1)
    coverage_log = covlog / max(m0, 1)
    coverage_h1 = cov1 / max(m1, 1)
    width_ratio = (np.mean(widths) / (2 * zc / np.sqrt(n * operational_information(
        fam, alt, shapes, scheme, j=j, design=design)))) if widths else float("nan")
    bias = ah0.mean() - a0; sd = ah0.std(ddof=1)
    emp_I = J0.mean() / n          # empirical operational info (= mean D_j/(n a_j^2) if proportional)
    # achieved beta over the SAME (valid) replications as size/bias/SD; all-replication value kept
    beta_ach_valid = float(np.mean(bval)) if bval else float("nan")
    beta_ach_all = float(np.mean(btot)); beta_ach = beta_ach_all       # unconditional
    hyb = scheme.kind == "hybrid"
    sef = lambda p, m: np.sqrt(max(p * (1 - p), 1e-9) / max(m, 1))
    return dict(size=size, size_se=sef(size, R), power=power, power_se=sef(power, R),
                size_cond=rej0 / max(m0, 1), power_cond=rej1 / max(m1, 1), valid_h1=m1 / R,
                beta_ach_valid=beta_ach_valid,
                coverage=coverage, coverage_se=sef(coverage, m0),
                coverage_log=coverage_log, coverage_log_se=sef(coverage_log, m0),
                coverage_h1=coverage_h1, coverage_h1_se=sef(coverage_h1, m1),
                width_ratio=width_ratio,
                bias=bias, bias_se=sd / np.sqrt(m0), sd=sd, sd_se=sd / np.sqrt(2 * m0),
                emp_I=emp_I, beta_ach=beta_ach, beta_ach_all=beta_ach_all, E_events=n * beta_ach,
                valid=m0 / R, mean_Dj=D0.mean(),
                beta_ach_h1=float(np.mean(b1)) if b1 else float("nan"),
                p_bind=bind0 / R if hyb else float("nan"),
                p_bind_h1=bind1 / R if hyb else float("nan"),
                mean_Dj_h1=float(np.mean(D1)) if D1 else float("nan"),
                size_lr=rlr0 / R, size_score=rsc0 / R,
                power_lr=rlr1 / R, power_score=rsc1 / R,
                size_lr_se=sef(rlr0 / R, R), size_score_se=sef(rsc0 / R, R),
                power_lr_se=sef(rlr1 / R, R), power_score_se=sef(rsc1 / R, R))

INFO_AT_DEFAULT = "alt"     # single convention shared with the HTML widget (module 06 / 09)

def theoretical_power_fixed_alt(fam, rates, shapes, n, scheme, alpha, j=0, delta=0.0,
                                p=1, two_sided=True, info_at=INFO_AT_DEFAULT):
    """theoretical power of the Wald/LR/score test against a FIXED alternative a_j+delta,
       lambda* = n * delta^2 * I_jj, with the design (horizon / censoring rate) fixed from
       the null.

       info_at = "alt"  (default, the dissertation convention): I_jj evaluated AT THE
                        ALTERNATIVE  -> lambda* = n delta^2 I_jj(theta_alt);
       info_at = "null" (local-alternative convention, LAN theorem with h = sqrt(n) delta):
                        lambda* = n delta^2 I_jj(theta_0).
       Both conventions coincide to first order as delta -> 0. Returns (power, lambda*, I)."""
    fam = get_distribution(fam)
    design = resolve_design(fam, rates, shapes, scheme)        # fix horizon/rho at null
    if info_at == "alt":
        pt = list(rates); pt[j] = rates[j] + delta
    elif info_at == "null":
        pt = list(rates)
    else:
        raise ValueError("info_at must be 'alt' or 'null'")
    I = operational_information(fam, pt, shapes, scheme, j=j, design=design)
    lam = n * delta ** 2 * I
    power = theoretical_power_chi2(lam, p, alpha)
    return power, lam, I
