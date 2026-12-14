"""Validation helper: Weibull defined ONLY by its hazard (all numerics generic).
Must reproduce the closed-form Weibull within Monte-Carlo noise."""
import numpy as np
from censtables import Distribution, register

class WeibullGeneric(Distribution):
    name, display, shape_name = "weibull_generic", "Weibull (generic)", "gamma"
    default_rates, default_shapes = (1.0, 0.5), (1.5, 0.7)
    def hazard(self, t, a, g):
        return a * g * np.power(t, g - 1)

class GompertzGeneric(Distribution):
    name, display, shape_name = "gompertz_generic", "Gompertz (generic)", "b"
    default_rates, default_shapes = (0.01, 0.005), (0.05, 0.03)
    def hazard(self, t, a, b):
        return a * np.exp(np.minimum(b * np.asarray(t, float), 700.0))

register(WeibullGeneric); register(GompertzGeneric)
