"""Example: adding a NEW distribution to censtables.

Log-logistic cause-specific hazard with rate a (tested) and known shape k:
    lambda(t; a, k) = a k (a t)^(k-1) / (1 + (a t)^k),   Lambda(t) = log(1 + (a t)^k).
Here `a` is NOT a multiplicative rate (the model is not proportional), so the
MLE, observed information and d/da log lambda are obtained numerically by the
base class. Only `hazard` is required; `cum_hazard` is an optional closed form
(it makes simulation and fitting faster/more exact).

Use:
    python gen_tables.py all --plugin examples/loglogistic.py --families loglogistic --out out_ll
or in Python:
    from censtables import load_plugin, tables as T
    load_plugin("examples/loglogistic.py")
    T.power_schemes_table("loglogistic")
"""
import numpy as np
from censtables import Distribution, register


class LogLogistic(Distribution):
    name = "loglogistic"          # key for --family / --families
    display = "Log-logistic"      # row label in cross-family tables
    shape_name = "k"              # label of the known shape in captions
    default_rates = (1.0, 0.5)    # a_j per cause
    default_shapes = (2.0, 1.5)   # k_j per cause

    def hazard(self, t, a, k):                       # REQUIRED
        u = np.power(a * t, k)
        return a * k * np.power(a * t, k - 1) / (1.0 + u)

    def cum_hazard(self, t, a, k):                   # optional closed form
        return np.log1p(np.power(a * np.asarray(t, float), k))


register(LogLogistic)
