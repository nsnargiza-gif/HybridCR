"""censtables: hypothesis-testing tables (power, critical/quantile points,
operational information, MLE SD) for parametric competing-risks models under
several censoring schemes -- for ANY cause-specific distribution.

Grounded in the LAN / operational-information framework:
  I_jj(theta) = int_0^{tau*} [d/da log lambda_j(u)]^2 lambda_j(u) S(u) du
with the at-risk weight and tau* set by the censoring scheme. Noncentrality of
the Wald/LR/score tests is lambda* = xi^T [R I^{-1} R^T]^{-1} xi.

A distribution is an object with one required method, hazard(t, a, s); see
censtables.distributions.

Since 2.7: exact finite-n information for Type-II / hybrid (operational_information_n,
information_n_fixed_alt) and the sample size with it (tables.required_n_exact).
"""
from .distributions import (
    Distribution, ProportionalHazard, Exponential, Weibull, Gompertz,
    REGISTRY, register, load_plugin,
)
from .core import (
    FAMILIES, Family, Scheme, get_distribution,
    operational_information, operational_information_n, information_n_fixed_alt,
    quantile_X, tau_star, lambda0_of,
    noncentrality, theoretical_power_chi2, theoretical_power_lanm,
    theoretical_power_fixed_alt, observed_fraction, resolve_design,
    crit_chi2, crit_normal, mle_fit, montecarlo_power, mc_summary,
)
from .tables import required_n, required_n_exact
__all__ = [
    "Distribution", "ProportionalHazard", "Exponential", "Weibull", "Gompertz",
    "REGISTRY", "register", "load_plugin", "get_distribution",
    "FAMILIES", "Family", "Scheme",
    "operational_information", "operational_information_n", "information_n_fixed_alt",
    "quantile_X", "tau_star", "lambda0_of",
    "required_n", "required_n_exact",
    "noncentrality", "theoretical_power_chi2", "theoretical_power_lanm",
    "theoretical_power_fixed_alt", "observed_fraction", "resolve_design",
    "crit_chi2", "crit_normal", "mle_fit", "montecarlo_power", "mc_summary",
]
__version__ = "2.9.2"
