"""Cause-specific distributions: one object per family, one common interface.

Every table in the package talks to a distribution only through the methods of
`Distribution` below. To add a family you subclass it and implement
`hazard(t, a, s)` -- everything else (cumulative hazard, d/da log hazard,
sampling, MLE, observed information) has a numerical default. Closed forms are
optional overrides that only make things faster/more exact.

Conventions
-----------
* `a`  -- the TESTED scalar parameter of a cause (H0: a_j = a_j0). Must be > 0.
* `s`  -- the cause's KNOWN nuisance/shape parameter(s): None, a float or a tuple.
          It is passed through untouched, so a family may use any structure.
* `t`  -- numpy array of times (>= 0). Every method must be vectorised in `t`.

Two ready-made bases:

* `Distribution`          -- general case, only `hazard` is required.
* `ProportionalHazard`    -- lambda(t; a, s) = a * h0(t; s): `a` is a multiplicative
                             rate. Give `h0` (and optionally `H0`, `H0_inv`) and you
                             get closed-form MLE  a_hat = D_j / sum_i H0(Z_i),
                             observed information D_j / a^2 and d/da log lambda = 1/a.
                             Exponential, Weibull and Gompertz are of this type.
"""
from __future__ import annotations

import numpy as np
from scipy import optimize

# Gauss-Legendre nodes on [0, 1] used for the numerical cumulative hazard.
_GL_X, _GL_W = np.polynomial.legendre.leggauss(16)
_GL_X = 0.5 * (_GL_X + 1.0)
_GL_W = 0.5 * _GL_W
# geometric panels [t/4, t], [t/16, t/4], ... (30 panels) + a head [0, t/4^30] with u = t v^2:
# relative error <= 2e-12 for log-logistic k in {0.7,...,3} over t in [1e-3, 1e9] (a single
# 64-node panel was off by up to 7e-3 at large t, where the hazard varies over decades)
_PAN_RATIO, _PAN_N = 4.0, 30
_PAN_LO = _PAN_RATIO ** -np.arange(1, _PAN_N + 1)               # panel lower ends (fractions of t)
_PAN_HI = np.concatenate(([1.0], _PAN_LO[:-1]))
_PAN_U = (_PAN_LO[:, None] + (_PAN_HI - _PAN_LO)[:, None] * _GL_X[None, :]).ravel()   # nodes / t
_PAN_W = ((_PAN_HI - _PAN_LO)[:, None] * _GL_W[None, :]).ravel()                        # weights / t
_HEAD = _PAN_LO[-1]


def _key(s):
    """hashable version of a shape argument (for caches)."""
    if s is None or np.isscalar(s):
        return s
    return tuple(np.asarray(s, float).ravel().tolist())


class Distribution:
    """Base class. Required: `hazard`. Everything else is optional."""

    name = "base"                 # registry key, used in CLI and file names
    display = None                # pretty name for table rows ("Weibull")
    shape_name = "-"              # label of the known shape ("gamma"), "-" if none
    param_symbol = "a"            # LaTeX symbol of the tested parameter
    default_rates = (1.0, 0.5)    # default a_j per cause (used by CLI / `all`)
    default_shapes = (None, None) # default s_j per cause
    proportional = False          # True -> closed-form rate MLE (see ProportionalHazard)

    # ------------------------------------------------------------- required
    def hazard(self, t, a, s):
        """cause-specific hazard lambda(t; a, s). Vectorised in t."""
        raise NotImplementedError

    # ------------------------------------------------------------- optional
    def cum_hazard(self, t, a, s):
        """Lambda(t) = int_0^t lambda. Default: 30 geometric Gauss-Legendre panels
        (ratio 4, 16 nodes) plus a head [0, t 4^-30] integrated after u = h v^2 (tames
        integrable singularities at 0, e.g. Weibull shape < 1). Accurate to ~1e-12 even for
        heavy tails. Override with a closed form when available."""
        t = np.asarray(t, float)
        pos = t > 0
        tt = np.where(pos, t, 1.0)[..., None]          # Lambda(0) = 0, avoid 0*inf
        body = np.sum(self.hazard(tt * _PAN_U, a, s) * _PAN_W, axis=-1) * tt[..., 0]
        hh = tt * _HEAD; v = _GL_X
        head = np.sum(self.hazard(hh * v ** 2, a, s) * 2.0 * hh * v * _GL_W, axis=-1)
        return np.where(pos, body + head, 0.0)

    def dlog_hazard_da(self, t, a, s):
        """d/da log lambda(t; a, s). Default: 4-point central difference (Richardson) with
        step 1e-3 a: truncation O(h^4) ~ 1e-12, rounding ~ 1e-13 (a 2-point difference with
        h = 1e-6 a was only accurate to ~1e-8). Same rule as the browser engine."""
        h = 1e-3 * max(abs(a), 1e-12)
        L = lambda x: np.log(self.hazard(t, x, s))
        return (8.0 * (L(a + h) - L(a - h)) - (L(a + 2 * h) - L(a - 2 * h))) / (12.0 * h)

    def sample(self, a, s, size, rng):
        """latent failure times of this cause. Default: X = Lambda^{-1}(E), E~Exp(1)."""
        return self.inv_cum_hazard(rng.exponential(1.0, size), a, s)

    def inv_cum_hazard(self, y, a, s):
        """Lambda^{-1}(y). Default: monotone interpolation on a log-log grid that is
        tabulated once per (a, s) and cached."""
        lt, lH = self._inv_table(a, s)
        y = np.asarray(y, float)
        ly = np.log(np.maximum(y, 1e-300))
        out = np.interp(ly, lH, lt)
        # below the grid: power-law extrapolation from the first two nodes
        lo = ly < lH[0]
        if np.any(lo):
            k = (lt[1] - lt[0]) / (lH[1] - lH[0])
            out[lo] = lt[0] + k * (ly[lo] - lH[0])
        return np.exp(out)

    def loglik(self, Z, dj, s, a):
        """log-likelihood of `a` for one cause: sum dj log lambda(Z) - Lambda(Z)."""
        ev = dj > 0
        return float(np.sum(np.log(self.hazard(Z[ev], a, s))) - np.sum(self.cum_hazard(Z, a, s)))

    def score(self, Z, dj, s, a):
        """score U(a) = d/da loglik. Default: central finite difference."""
        h = 1e-5 * abs(a)
        return (self.loglik(Z, dj, s, a + h) - self.loglik(Z, dj, s, a - h)) / (2 * h)

    def mle(self, Z, dj, s, a_init):
        """MLE of `a` for one cause given (Z, cause indicator dj). Default: Brent on
        log a, started at a_init (the null value)."""
        f = lambda la: -self.loglik(Z, dj, s, np.exp(la))
        l0 = np.log(a_init)
        # Newton on log a with central differences (few likelihood evaluations)
        th, h = l0, 1e-4
        for _ in range(30):
            fm, f0, fp = f(th - h), f(th), f(th + h)
            g = (fp - fm) / (2 * h); H = (fp - 2 * f0 + fm) / h ** 2
            if not (np.isfinite(g) and np.isfinite(H) and H > 0):
                break
            step = np.clip(g / H, -1.0, 1.0)
            th -= step
            if abs(step) < 1e-9:
                return float(np.exp(th))
        try:
            r = optimize.minimize_scalar(f, bracket=(l0 - 0.3, l0 + 0.3),
                                         method="brent", options={"xtol": 1e-10})
            return float(np.exp(r.x))
        except Exception:      # bracket failed: fall back to a wide bounded search
            r = optimize.minimize_scalar(f, bounds=(l0 - 12, l0 + 12), method="bounded",
                                         options={"xatol": 1e-10})
            return float(np.exp(r.x))

    def observed_info(self, Z, dj, s, a):
        """observed information -d^2/da^2 loglik at `a`. Default: finite difference."""
        h = 1e-3 * abs(a)
        l0 = self.loglik(Z, dj, s, a)
        return -(self.loglik(Z, dj, s, a + h) - 2 * l0 + self.loglik(Z, dj, s, a - h)) / h ** 2

    # ------------------------------------------------------------- helpers
    def _inv_table(self, a, s):
        cache = self.__dict__.setdefault("_inv_cache", {})
        key = (float(a), _key(s))
        if key not in cache:
            if len(cache) > 256:
                cache.clear()
            H = lambda t: float(self.cum_hazard(np.array([t]), a, s)[0])
            hi = 1.0
            while H(hi) < 50.0:            # S = e^-50: beyond any realistic draw
                hi *= 2.0
            lo = 1.0
            while H(lo) > 1e-14:
                lo /= 4.0
            t = np.geomspace(lo, hi, 6000)
            Hv = self.cum_hazard(t, a, s)
            m = np.concatenate([[True], np.diff(Hv) > 0]) & (Hv > 0)
            cache[key] = (np.log(t[m]), np.log(Hv[m]))
        return cache[key]

    def label(self):
        return self.display or self.name.capitalize()

    def __repr__(self):
        return f"<Distribution {self.name}>"


class ProportionalHazard(Distribution):
    """lambda(t; a, s) = a * h0(t; s). Implement `h0`; `H0` (= int h0) and
    `H0_inv` are optional closed forms (numerical otherwise)."""

    proportional = True

    def h0(self, t, s):
        raise NotImplementedError

    def H0(self, t, s):
        return Distribution.cum_hazard(self, t, 1.0, s)

    def H0_inv(self, y, s):
        return Distribution.inv_cum_hazard(self, y, 1.0, s)

    # closed forms implied by proportionality
    def hazard(self, t, a, s):
        return a * self.h0(np.asarray(t, float), s)

    def cum_hazard(self, t, a, s):
        return a * self.H0(np.asarray(t, float), s)

    def inv_cum_hazard(self, y, a, s):
        return self.H0_inv(np.asarray(y, float) / a, s)

    def dlog_hazard_da(self, t, a, s):
        return np.full_like(np.asarray(t, float), 1.0 / a)

    def loglik(self, Z, dj, s, a):
        # D log a - a sum H0(Z)  (+ a-free constant sum log h0, dropped: cancels in LR)
        return float(dj.sum() * np.log(a) - a * np.sum(self.H0(Z, s)))

    def score(self, Z, dj, s, a):
        return float(dj.sum() / a - np.sum(self.H0(Z, s)))

    def mle(self, Z, dj, s, a_init=None):
        return dj.sum() / np.sum(self.H0(Z, s))

    def observed_info(self, Z, dj, s, a):
        return dj.sum() / a ** 2


# ----------------------------------------------------------------------------
# Built-in families (parametrisation of chapter 3 of the dissertation)
# ----------------------------------------------------------------------------
class Exponential(ProportionalHazard):
    name, display, shape_name, param_symbol = "exponential", "Exponential", "-", "\\theta"
    default_rates, default_shapes = (1.0, 0.5), (None, None)

    def h0(self, t, s):    return np.ones_like(t)
    def H0(self, t, s):    return t
    def H0_inv(self, y, s): return y


class Weibull(ProportionalHazard):
    """lambda = a * gamma * t^(gamma-1), gamma = s known."""
    name, display, shape_name = "weibull", "Weibull", "gamma"
    default_rates, default_shapes = (1.0, 0.5), (1.5, 0.7)

    def h0(self, t, s):    return s * np.power(t, s - 1)
    def H0(self, t, s):    return np.power(t, s)
    def H0_inv(self, y, s): return np.power(y, 1.0 / s)


class Gompertz(ProportionalHazard):
    """lambda = a * exp(b t), b = s known."""
    name, display, shape_name = "gompertz", "Gompertz", "b"
    default_rates, default_shapes = (0.01, 0.005), (0.05, 0.03)

    @staticmethod
    def _e(x):
        return np.exp(np.minimum(x, 700.0))          # overflow guard

    def h0(self, t, s):    return self._e(s * t)
    def H0(self, t, s):    return (self._e(s * t) - 1.0) / s
    def H0_inv(self, y, s): return np.log1p(s * y) / s


# ----------------------------------------------------------------------------
# Registry
# ----------------------------------------------------------------------------
REGISTRY: dict[str, Distribution] = {}


def register(dist):
    """add a Distribution instance (or class) to the registry; returns it."""
    if isinstance(dist, type):
        dist = dist()
    REGISTRY[dist.name] = dist
    return dist


def get(dist):
    """look up by name, or pass a Distribution instance through."""
    if isinstance(dist, Distribution):
        return dist
    try:
        return REGISTRY[dist]
    except KeyError:
        raise KeyError(f"unknown distribution '{dist}'; registered: {sorted(REGISTRY)}")


def load_plugin(path):
    """execute a user .py file that defines/registers distributions."""
    import importlib.util, os
    name = "censtables_plugin_" + os.path.splitext(os.path.basename(path))[0]
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    # auto-register Distribution subclasses defined in the file
    for obj in vars(mod).values():
        if (isinstance(obj, type) and issubclass(obj, Distribution)
                and obj.__module__ == name and obj.name not in REGISTRY
                and obj.name not in ("base",)):
            _check_plugin(obj, path)
            try:
                register(obj)
            except TypeError:
                pass
    return mod


def _check_plugin(cls, path):
    """fail at LOAD time (not at the first table) if a plugin distribution is unusable."""
    where = f"{path}: distribution '{getattr(cls, 'name', cls.__name__)}'"
    if cls.hazard is Distribution.hazard:
        raise TypeError(f"{where} must implement hazard(t, a, s)")
    for attr in ("name", "default_rates", "default_shapes"):
        if not hasattr(cls, attr):
            raise TypeError(f"{where} must define `{attr}`")
    inst = cls()
    for a, sh in zip(inst.default_rates, inst.default_shapes):
        h = np.asarray(inst.hazard(np.array([0.1, 1.0, 10.0]), a, sh), float)
        if h.shape != (3,) or not np.all(np.isfinite(h)) or np.any(h < 0):
            raise ValueError(f"{where}: hazard(t, {a}, {sh}) must be finite, >= 0 and vectorised "
                             f"in t (got {h!r})")


for _cls in (Exponential, Weibull, Gompertz):
    register(_cls)
