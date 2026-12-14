/* censtables-js: browser port of censtables v2 (universal competing-risks tables).
   Same mathematics as the Python package: a distribution needs only hazard(t,a,s);
   cumulative hazard, d/da log hazard, sampling, MLE and observed information are
   numerical unless a closed form is given (proportional families a*h0(t)). */
var CRT = (function () {
  'use strict';
  // ---------------------------------------------------------------- numerics
  function gaussLegendre01(n) {           // nodes/weights on [0,1]
    const x = [], w = [];
    for (let i = 1; i <= n; i++) {
      let z = Math.cos(Math.PI * (i - 0.25) / (n + 0.5)), pp = 0;
      for (let it = 0; it < 100; it++) {
        let p1 = 1, p2 = 0;
        for (let j = 1; j <= n; j++) { const p3 = p2; p2 = p1; p1 = ((2 * j - 1) * z * p2 - (j - 1) * p3) / j; }
        pp = n * (z * p1 - p2) / (z * z - 1);
        const z1 = z; z = z1 - p1 / pp;
        if (Math.abs(z - z1) < 1e-15) break;
      }
      x.push(0.5 * (z + 1)); w.push(1 / ((1 - z * z) * pp * pp));
    }
    return { x, w };
  }
  const GL = gaussLegendre01(64), GL16 = gaussLegendre01(16);
  const GKX = [0.991455371120812639, 0.949107912342758525, 0.864864423359769073, 0.741531185599394440,
    0.586087235467691130, 0.405845151377397167, 0.207784955007898468, 0];
  const GKW = [0.022935322010529225, 0.063092092629978553, 0.104790010322250184, 0.140653259715525919,
    0.169004726639267903, 0.190350578064785410, 0.204432940075298892, 0.209482141084727828];
  const GW = [0.129484966168869693, 0.279705391489276668, 0.381830050505118945, 0.417959183673469388];
  function gk15(f, a, b) {
    const c = 0.5 * (a + b), h = 0.5 * (b - a);
    const fc = f(c); let k = GKW[7] * fc, g = GW[3] * fc;
    for (let i = 0; i < 7; i++) {
      const dx = h * GKX[i], s = f(c - dx) + f(c + dx);
      k += GKW[i] * s; if (i % 2 === 1) g += GW[(i - 1) / 2] * s;
    }
    return [k * h, Math.abs((k - g) * h)];
  }
  function integrate(f, a, b, tol) {      // adaptive Gauss-Kronrod
    tol = tol || 1e-11;
    // error budget relative to the WHOLE integral, shared by width: a slightly noisy integrand
    // (e.g. a numerical d/da log lambda) can no longer force bisection down to depth 40
    const scale = Math.abs(gk15(f, a, b)[0]), W = b - a;
    const stack = [[a, b, 0]]; let tot = 0;
    while (stack.length) {
      const [l, r, d] = stack.pop(); const [v, e] = gk15(f, l, r);
      // never accept the first panel: one 15-point rule over the whole range could miss a
      // narrow peak and report v = e = 0 (minimum depth 1, i.e. at least two panels)
      if (d >= 1 && (e <= Math.max(tol * Math.abs(v), tol * scale * (r - l) / W, 1e-15) || d > 40)) tot += v;
      else { const m = 0.5 * (l + r); stack.push([l, m, d + 1], [m, r, d + 1]); }
    }
    return tot;
  }
  // int_0^U f(u) du with u = U v^2 (tames integrable singularities at 0)
  function integrate0(f, U) {
    if (!(U > 0)) return 0;
    return integrate(v => v > 0 ? f(U * v * v) * 2 * U * v : 0, 0, 1);
  }
  function brent(f, a, b, tol) {
    tol = tol || 1e-12;
    let fa = f(a), fb = f(b);
    if (fa * fb > 0) throw new Error('root not bracketed');
    let c = a, fc = fa, d = b - a, e = d;
    for (let it = 0; it < 300; it++) {
      if (fb * fc > 0) { c = a; fc = fa; d = e = b - a; }
      if (Math.abs(fc) < Math.abs(fb)) { a = b; b = c; c = a; fa = fb; fb = fc; fc = fa; }
      const tol1 = 2 * 2.2e-16 * Math.abs(b) + 0.5 * tol, xm = 0.5 * (c - b);
      if (Math.abs(xm) <= tol1 || fb === 0) return b;
      if (Math.abs(e) >= tol1 && Math.abs(fa) > Math.abs(fb)) {
        let s = fb / fa, p, q;
        if (a === c) { p = 2 * xm * s; q = 1 - s; }
        else { q = fa / fc; const r = fb / fc; p = s * (2 * xm * q * (q - r) - (b - a) * (r - 1)); q = (q - 1) * (r - 1) * (s - 1); }
        if (p > 0) q = -q; p = Math.abs(p);
        if (2 * p < Math.min(3 * xm * q - Math.abs(tol1 * q), Math.abs(e * q))) { e = d; d = p / q; }
        else { d = xm; e = d; }
      } else { d = xm; e = d; }
      a = b; fa = fb;
      b += Math.abs(d) > tol1 ? d : (xm > 0 ? tol1 : -tol1);
      fb = f(b);
    }
    return b;
  }
  // ---------------------------------------------------------------- distributions
  function gammaln(x) {
    const c = [76.18009172947146, -86.50532032941677, 24.01409824083091, -1.231739572450155, 0.1208650973866179e-2, -0.5395239384953e-5];
    let y = x, tmp = x + 5.5; tmp -= (x + 0.5) * Math.log(tmp); let ser = 1.000000000190015;
    for (let j = 0; j < 6; j++) ser += c[j] / ++y;
    return -tmp + Math.log(2.5066282746310005 * ser / x);
  }
  function gammaP(a, x) {               // regularized lower incomplete gamma
    if (x <= 0) return 0;
    if (x < a + 1) {
      let ap = a, sum = 1 / a, del = sum;
      for (let n = 0; n < 1000; n++) { ap++; del *= x / ap; sum += del; if (Math.abs(del) < Math.abs(sum) * 1e-16) break; }
      return sum * Math.exp(-x + a * Math.log(x) - gammaln(a));
    }
    let b = x + 1 - a, c = 1e300, d = 1 / b, h = d;
    for (let i = 1; i < 1000; i++) {
      const an = -i * (i - a); b += 2; d = an * d + b; if (Math.abs(d) < 1e-300) d = 1e-300;
      c = b + an / c; if (Math.abs(c) < 1e-300) c = 1e-300; d = 1 / d; const del = d * c; h *= del;
      if (Math.abs(del - 1) < 1e-16) break;
    }
    return 1 - Math.exp(-x + a * Math.log(x) - gammaln(a)) * h;
  }
  const chi2cdf = (x, k) => gammaP(k / 2, x / 2);
  function ncx2sf(x, k, lam) {          // 1 - F_{chi2_k(lam)}(x), Poisson mixture
    if (lam <= 0) return 1 - chi2cdf(x, k);
    const m = Math.floor(lam / 2); let s = 0;
    const lp = j => -lam / 2 + j * Math.log(lam / 2) - gammaln(j + 1);
    for (let j = m; j < m + 2000; j++) { const t = Math.exp(lp(j)) * (1 - chi2cdf(x, k + 2 * j)); s += t; if (t < 1e-17 && j > m + 5) break; }
    for (let j = m - 1; j >= 0; j--) { const t = Math.exp(lp(j)) * (1 - chi2cdf(x, k + 2 * j)); s += t; if (t < 1e-17) break; }
    return s;
  }
  function normppf(p) {                 // Acklam + one Newton step
    const a = [-3.969683028665376e1, 2.209460984245205e2, -2.759285104469687e2, 1.383577518672690e2, -3.066479806614716e1, 2.506628277459239];
    const b = [-5.447609879822406e1, 1.615858368580409e2, -1.556989798598866e2, 6.680131188771972e1, -1.328068155288572e1];
    const c = [-7.784894002430293e-3, -3.223964580411365e-1, -2.400758277161838, -2.549732539343734, 4.374664141464968, 2.938163982698783];
    const d = [7.784695709041462e-3, 3.224671290700398e-1, 2.445134137142996, 3.754408661907416];
    let q, r, x;
    if (p < 0.02425) { q = Math.sqrt(-2 * Math.log(p)); x = (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1); }
    else if (p > 1 - 0.02425) { q = Math.sqrt(-2 * Math.log(1 - p)); x = -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1); }
    else { q = p - 0.5; r = q * q; x = (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q / (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1); }
    const e = normcdf(x) - p;
    const u = e * Math.sqrt(2 * Math.PI) * Math.exp(x * x / 2);
    return x - u / (1 + x * u / 2);
  }
  function erfc(x) {                    // Numerical Recipes erfcc refined, rel err < 1.2e-7 -> refine via series
    const z = Math.abs(x), t = 1 / (1 + 0.5 * z);
    const r = t * Math.exp(-z * z - 1.26551223 + t * (1.00002368 + t * (0.37409196 + t * (0.09678418 + t * (-0.18628806 + t * (0.27886807 + t * (-1.13520398 + t * (1.48851587 + t * (-0.82215223 + t * 0.17087277)))))))));
    return x >= 0 ? r : 2 - r;
  }
  const normcdf = x => x < 0 ? 0.5 * (1 - gammaP(0.5, x * x / 2)) : 0.5 * (1 + gammaP(0.5, x * x / 2));
  function chi2ppf(p, k) { let hi = 1; while (chi2cdf(hi, k) < p) hi *= 2; return brent(x => chi2cdf(x, k) - p, 0, hi, 1e-13); }
  function ncx2ppf(p, k, lam) { let hi = 1; while (1 - ncx2sf(hi, k, lam) < p) hi *= 2; return brent(x => 1 - ncx2sf(x, k, lam) - p, 0, hi, 1e-12); }
  function zcrit(alpha, two) { return normppf(1 - (two ? alpha / 2 : alpha)); }
  function critChi2(p, alpha) { return p === 1 ? Math.pow(zcrit(alpha, true), 2) : chi2ppf(1 - alpha, p); }

  // ---------------------------------------------------------------- distributions
  function base(def) {
    const D = Object.assign({ shapeName: '-', sym: 'a', prop: false }, def);
    if (D.prop) {                                     // lambda = a h0(t)
      const h0 = D.h0;
      const H0 = D.H0 || ((t, s) => numCum((u, s2) => h0(u, s2), t, s));
      D.hazard = (t, a, s) => a * h0(t, s);
      D.cum = (t, a, s) => a * H0(t, s);
      D.H0 = H0;
      D.dlog = (t, a) => 1 / a;
      D.invCum = D.H0inv ? (y, a, s) => D.H0inv(y / a, s) : (y, a, s) => invTable(D, 1, s)(y / a);
      D.mle = (Z, d, s) => { let D1 = 0, S = 0; for (let i = 0; i < Z.length; i++) { D1 += d[i]; S += H0(Z[i], s); } return D1 / S; };
      const DS = (Z, d, s) => { let D1 = 0, S = 0; for (let i = 0; i < Z.length; i++) { D1 += d[i]; S += H0(Z[i], s); } return [D1, S]; };
      D.loglik = (Z, d, s, a) => { const [D1, S] = DS(Z, d, s); return D1 * Math.log(a) - a * S; };   // + const
      D.score = (Z, d, s, a) => { const [D1, S] = DS(Z, d, s); return D1 / a - S; };
      D.obsInfo = (Z, d, s, a) => { let D1 = 0; for (let i = 0; i < d.length; i++) D1 += d[i]; return D1 / (a * a); };
    } else {
      const hz = D.hazard;
      if (!D.cum) D.cum = (t, a, s) => numCum((u, s2) => hz(u, a, s2), t, s);
      // 4-point central difference (Richardson), step 1e-3 a: truncation O(h^4) ~ 1e-12, rounding ~ 1e-13
      D.dlog = D.dlog || ((t, a, s) => { const h = 1e-3 * Math.max(Math.abs(a), 1e-12), L = x => Math.log(hz(t, x, s));
        return (8 * (L(a + h) - L(a - h)) - (L(a + 2 * h) - L(a - 2 * h))) / (12 * h); });
      D.invCum = D.invCum || ((y, a, s) => invTable(D, a, s)(y));
      D.loglik = (Z, d, s, a) => { let l = 0; for (let i = 0; i < Z.length; i++) { if (d[i]) l += Math.log(hz(Z[i], a, s)); l -= D.cum(Z[i], a, s); } return l; };
      D.score = D.score || ((Z, d, s, a) => { const h = 1e-5 * Math.abs(a); return (D.loglik(Z, d, s, a + h) - D.loglik(Z, d, s, a - h)) / (2 * h); });
      D.mle = D.mle || ((Z, d, s, a0) => {
        const f = la => -D.loglik(Z, d, s, Math.exp(la)); let th = Math.log(a0); const h = 1e-4;
        for (let it = 0; it < 40; it++) {
          const fm = f(th - h), f0 = f(th), fp = f(th + h), g = (fp - fm) / (2 * h), H = (fp - 2 * f0 + fm) / (h * h);
          if (!(isFinite(g) && isFinite(H) && H > 0)) break;
          const st = Math.max(-1, Math.min(1, g / H)); th -= st; if (Math.abs(st) < 1e-9) return Math.exp(th);
        }
        // golden-section fallback on [th-12, th+12]
        let lo = Math.log(a0) - 12, hi = Math.log(a0) + 12; const gr = (Math.sqrt(5) - 1) / 2;
        let x1 = hi - gr * (hi - lo), x2 = lo + gr * (hi - lo), f1 = f(x1), f2 = f(x2);
        for (let it = 0; it < 200 && hi - lo > 1e-10; it++) { if (f1 < f2) { hi = x2; x2 = x1; f2 = f1; x1 = hi - gr * (hi - lo); f1 = f(x1); } else { lo = x1; x1 = x2; f1 = f2; x2 = lo + gr * (hi - lo); f2 = f(x2); } }
        return Math.exp(0.5 * (lo + hi));
      });
      D.obsInfo = D.obsInfo || ((Z, d, s, a) => { const h = 1e-3 * Math.abs(a), l0 = D.loglik(Z, d, s, a); return -(D.loglik(Z, d, s, a + h) - 2 * l0 + D.loglik(Z, d, s, a - h)) / (h * h); });
    }
    D._inv = new Map();
    return D;
  }
  function numCum(hz, t, s) {
    // geometric panels [t/4, t], [t/16, t/4], ... (30 panels, 16 nodes each) + a head [0, t/4^30]
    // with u = t v^2 (removes t^(s-1) singularities); same rule as Python: relative error
    // <= 2e-12 for heavy tails (log-logistic) over t in [1e-3, 1e9].
    if (!(t > 0)) return 0; let sum = 0, hp = t;
    for (let p = 0; p < 30; p++) { const lp = hp / 4, w = hp - lp; for (let k = 0; k < 16; k++) sum += GL16.w[k] * w * hz(lp + w * GL16.x[k], s); hp = lp; }
    for (let k = 0; k < 16; k++) { const v = GL16.x[k]; sum += GL16.w[k] * hz(hp * v * v, s) * 2 * hp * v; }
    return sum;
  }
  function invTable(D, a, s) {
    const key = a + '|' + JSON.stringify(s);
    let tb = D._inv.get(key);
    if (!tb) {
      if (D._inv.size > 256) D._inv.clear();
      const H = t => D.prop ? D.H0(t, s) : D.cum(t, a, s);
      let hi = 1; while (H(hi) < 50) hi *= 2;
      let lo = 1; while (H(lo) > 1e-14) lo /= 4;
      // 20000 nodes equally spaced in log H (not in log t): every decade of H gets the same
      // resolution. A coarse log-t scan (4000 points) brackets each target, then 10 bisection
      // steps place the node, so heavy upper tails are inverted as finely as the bulk.
      const M = 4000, gx = new Float64Array(M), gy = new Float64Array(M), llo = Math.log(lo), lhi = Math.log(hi);
      for (let i = 0; i < M; i++) { gx[i] = llo + (lhi - llo) * i / (M - 1); gy[i] = Math.log(H(Math.exp(gx[i]))); }
      let i0 = 0; while (i0 < M - 1 && !isFinite(gy[i0])) i0++;
      const N = 20000, lt = [], lH = []; let q = i0;
      for (let i = 0; i < N; i++) {
        const target = gy[i0] + (gy[M - 1] - gy[i0]) * i / (N - 1);
        while (q < M - 2 && gy[q + 1] < target) q++;
        let a = gx[q], b = gx[q + 1];
        for (let it = 0; it < 10; it++) { const m = 0.5 * (a + b); if (Math.log(H(Math.exp(m))) < target) a = m; else b = m; }
        const x = 0.5 * (a + b), h = Math.log(H(Math.exp(x)));
        if (isFinite(h) && (!lH.length || h > lH[lH.length - 1])) { lt.push(x); lH.push(h); }
      }
      tb = y => {
        const ly = Math.log(Math.max(y, 1e-300)); const n = lH.length;
        if (ly <= lH[0]) return Math.exp(lt[0] + (lt[1] - lt[0]) / (lH[1] - lH[0]) * (ly - lH[0]));
        if (ly >= lH[n - 1]) return Math.exp(lt[n - 1]);
        let l = 0, r = n - 1; while (r - l > 1) { const m = (l + r) >> 1; if (lH[m] <= ly) l = m; else r = m; }
        return Math.exp(lt[l] + (lt[r] - lt[l]) * (ly - lH[l]) / (lH[r] - lH[l]));
      };
      D._inv.set(key, tb);
    }
    return tb;
  }
  const BUILTIN = {
    exponential: () => base({ name: 'exponential', label: 'Exponential', sym: '\\theta', prop: true, rates: [1, 0.5], shapes: [null, null],
      h0: () => 1, H0: t => t, H0inv: y => y }),
    weibull: () => base({ name: 'weibull', label: 'Weibull', shapeName: 'gamma', prop: true, rates: [1, 0.5], shapes: [1.5, 0.7],
      h0: (t, s) => s * Math.pow(t, s - 1), H0: (t, s) => Math.pow(t, s), H0inv: (y, s) => Math.pow(y, 1 / s) }),
    gompertz: () => base({ name: 'gompertz', label: 'Gompertz', shapeName: 'b', prop: true, rates: [0.01, 0.005], shapes: [0.05, 0.03],
      h0: (t, s) => Math.exp(Math.min(s * t, 700)), H0: (t, s) => (Math.exp(Math.min(s * t, 700)) - 1) / s, H0inv: (y, s) => Math.log1p(s * y) / s }),
    loglogistic: () => base({ name: 'loglogistic', label: 'Log-logistic', shapeName: 'k', rates: [1, 0.5], shapes: [2, 1.5],
      hazard: (t, a, k) => a * k * Math.pow(a * t, k - 1) / (1 + Math.pow(a * t, k)),
      cum: (t, a, k) => Math.log1p(Math.pow(a * t, k)) }),
  };
  // spec: {kind:'weibull'} or {kind:'custom', expr:'a*s*pow(t,s-1)', cumExpr:'', prop:true, name, shapeName}
  function makeDist(spec) {
    if (spec.kind !== 'custom') return BUILTIN[spec.kind]();
    const MF = Object.getOwnPropertyNames(Math);
    const mk = body => new Function('M', 'const ' + MF.map(k => k + '=M.' + k).join(',') +
      ';return function(t,a,s){return (' + body + ');};')(Math);
    const name = spec.name || 'custom';
    if (spec.prop) {
      const h = mk(spec.expr), H = spec.cumExpr ? mk(spec.cumExpr) : null;
      return base({ name, label: spec.label || 'Custom', shapeName: spec.shapeName || 's', prop: true,
        h0: (t, s) => h(t, 1, s), H0: H ? (t, s) => H(t, 1, s) : null });
    }
    const h = mk(spec.expr), H = spec.cumExpr ? mk(spec.cumExpr) : null;
    return base({ name, label: spec.label || 'Custom', shapeName: spec.shapeName || 's', hazard: h, cum: H || undefined });
  }
  // ---------------------------------------------------------------- model / schemes
  const S = (D, R, Sh, t) => { let h = 0; for (let k = 0; k < R.length; k++) h += D.cum(t, R[k], Sh[k]); return Math.exp(-h); };
  const lam0 = (D, R, Sh, t) => { let h = 0; for (let k = 0; k < R.length; k++) h += D.hazard(t, R[k], Sh[k]); return h; };
  function quantileX(D, R, Sh, p) {
    if (p >= 1) return Infinity;
    const f = t => S(D, R, Sh, t) - (1 - p); let hi = 1;
    while (f(hi) > 0) { hi *= 2; if (hi > 1e300) return Infinity; }
    return brent(f, 0, hi, 1e-10);
  }
  const tUpper = (D, R, Sh) => quantileX(D, R, Sh, 1 - 1e-13);   // S = 1e-13: truncation below 1e-12
  // quantile panels shared by every information / fraction integral (same set as Python _panels):
  // with heavy tails on every cause the range is [0, ~1e13+] while the mass sits at t ~ 1
  const PANEL_P = [1e-6, 1e-3, 0.01, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99, 0.999, 1 - 1e-6, 1 - 1e-9];
  function panels(D, R, Sh, U, extra) {
    const ts = PANEL_P.map(p => quantileX(D, R, Sh, p)).concat(extra || []);
    return [...new Set([0, ...ts.filter(t => t > 0 && t < U), U])].sort((x, y) => x - y);
  }
  function integPanels(g, brk) { let tot = integrate0(g, brk[1]); for (let i = 1; i + 1 < brk.length; i++) tot += integrate(g, brk[i], brk[i + 1]); return tot; }
  function rhoRandom(D, R, Sh, beta) {
    if (beta >= 1) return 0;
    const tu = tUpper(D, R, Sh);
    const brk = panels(D, R, Sh, tu), of = rho => integPanels(t => lam0(D, R, Sh, t) * S(D, R, Sh, t) * Math.exp(-rho * t), brk);
    const f = rho => of(rho) - beta; let hi = 1;
    while (f(hi) > 0) { hi *= 2; if (hi > 1e9) break; }
    return brent(f, 0, hi, 1e-9);
  }
  function resolveDesign(D, R, Sh, sc) {
    if (sc.kind === 'type1' || sc.kind === 'hybrid') return quantileX(D, R, Sh, sc.beta);
    if (sc.kind === 'random') return rhoRandom(D, R, Sh, sc.beta);
    return null;
  }
  function tauStar(D, R, Sh, sc, design) {
    if (sc.kind === 'type2') return quantileX(D, R, Sh, sc.beta);
    if (sc.kind === 'random') return Infinity;
    const T0 = design != null ? design : resolveDesign(D, R, Sh, sc);
    if (sc.kind === 'type1') return T0;
    return Math.min(quantileX(D, R, Sh, sc.beta), T0);
  }
  function opInfo(D, R, Sh, sc, j, design) {
    const a = R[j], s = Sh[j]; let G = () => 1, U;
    if (sc.kind === 'random') { const rho = design != null ? design : resolveDesign(D, R, Sh, sc); G = t => Math.exp(-rho * t); U = tUpper(D, R, Sh); }
    else U = tauStar(D, R, Sh, sc, design);
    if (!isFinite(U)) U = tUpper(D, R, Sh);
    return integPanels(u => { const dl = D.dlog(u, a, s); return dl * dl * D.hazard(u, a, s) * S(D, R, Sh, u) * G(u); }, panels(D, R, Sh, U));
  }
  // regularized incomplete beta I_x(a,b) (continued fraction) -> binomial CDF
  function betacf(a, b, x) {
    let qab = a + b, qap = a + 1, qam = a - 1, c = 1, d = 1 - qab * x / qap; if (Math.abs(d) < 1e-300) d = 1e-300; d = 1 / d; let h = d;
    for (let m = 1; m <= 400; m++) {
      const m2 = 2 * m; let aa = m * (b - m) * x / ((qam + m2) * (a + m2));
      d = 1 + aa * d; if (Math.abs(d) < 1e-300) d = 1e-300; c = 1 + aa / c; if (Math.abs(c) < 1e-300) c = 1e-300; d = 1 / d; h *= d * c;
      aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2));
      d = 1 + aa * d; if (Math.abs(d) < 1e-300) d = 1e-300; c = 1 + aa / c; if (Math.abs(c) < 1e-300) c = 1e-300; d = 1 / d; const del = d * c; h *= del;
      if (Math.abs(del - 1) < 3e-16) break;
    }
    return h;
  }
  function betai(a, b, x) {
    if (x <= 0) return 0; if (x >= 1) return 1;
    const bt = Math.exp(gammaln(a + b) - gammaln(a) - gammaln(b) + a * Math.log(x) + b * Math.log(1 - x));
    return x < (a + 1) / (a + b + 2) ? bt * betacf(a, b, x) / a : 1 - bt * betacf(b, a, 1 - x) / b;
  }
  const binomCdf = (k, m, p) => k < 0 ? 0 : k >= m ? 1 : betai(m - k, k + 1, 1 - p);
  // EXACT finite-n information (same formula as Python operational_information_n): for Type-II
  // and hybrid tau_n = min(X_(r), T0) is random; I_n = int_0^T0 (d log l)^2 l S P(Bin(n-1,F) <= r-1) du.
  function opInfoN(D, R, Sh, sc, j, n, design) {
    if (sc.kind !== 'type2' && sc.kind !== 'hybrid') return opInfo(D, R, Sh, sc, j, design);
    const a = R[j], s = Sh[j], r = rOf(sc, n), tu = tUpper(D, R, Sh);
    let U = tu; if (sc.kind === 'hybrid') { const T0 = design != null ? design : resolveDesign(D, R, Sh, sc); U = Math.min(T0, tu); }
    const g = u => { const Su = S(D, R, Sh, u), dl = D.dlog(u, a, s); return dl * dl * D.hazard(u, a, s) * Su * binomCdf(r - 1, n - 1, 1 - Su); };
    // the binomial weight falls from ~1 to ~0 over a window of width ~ sd = sqrt(b(1-b)/n) in
    // probability around the beta-quantile: break the range at F^{-1}(b + k sd), k = -8..8,
    // and at far-tail quantiles, so that every panel sees the transition at full resolution
    const b = Math.min(sc.beta, 1 - 1e-9), sd = Math.sqrt(b * (1 - b) / n), P = new Set();
    for (let k = -8; k <= 8; k++) { const pr = b + k * sd; if (pr > 1e-6 && pr < 1 - 1e-12) P.add(pr); }
    for (const pr of [0.999, 1 - 1e-6, 1 - 1e-9]) if (pr > b) P.add(pr);
    const pts = [...P].sort((x, y) => x - y).map(pr => quantileX(D, R, Sh, pr));
    return integPanels(g, panels(D, R, Sh, U, pts));
  }
  // lambda* convention shared with Python: infoAt 'alt' (default, I at the alternative,
  // design fixed at the null) or 'null' (local alternative, I at theta_0).
  function theorPowerAlt(D, R, Sh, n, sc, alpha, j, delta, infoAt) {
    const design = resolveDesign(D, R, Sh, sc); const pt = R.slice(); if ((infoAt || 'alt') === 'alt') pt[j] = R[j] + delta;
    const I = opInfo(D, pt, Sh, sc, j, design), lam = n * delta * delta * I;
    return { power: ncx2sf(critChi2(1, alpha), 1, lam), lam, I };
  }
  function requiredN(D, R, Sh, kind, beta, target, alpha, delta, j, infoAt) {
    const c = critChi2(1, alpha); const lr = brent(lm => ncx2sf(c, 1, lm) - target, 1e-9, 200, 1e-12);
    const { I } = theorPowerAlt(D, R, Sh, 100, { kind, beta }, alpha, j, delta, infoAt);
    return Math.ceil(lr / (delta * delta * I));
  }
  // n* with the EXACT finite-n information: smallest n with n*Delta^2*I_n(n) >= lambda_req, where
  // I_n is evaluated like theorPowerAlt (at theta_1 for 'alt', design fixed at the null).
  // Equal to requiredN for Type-I and random censoring (I_n = I there).
  // exact finite-n information at the point used by the lambda* convention (theta_1 for 'alt'),
  // with the design fixed at the null: the finite-n counterpart of theorPowerAlt's I
  function theorInfoN(D, R, Sh, n, sc, j, delta, infoAt) {
    const design = resolveDesign(D, R, Sh, sc), pt = R.slice(); if ((infoAt || 'alt') === 'alt') pt[j] = R[j] + delta;
    return opInfoN(D, pt, Sh, sc, j, n, design);
  }
  function requiredNExact(D, R, Sh, kind, beta, target, alpha, delta, j, infoAt) {
    const sc = { kind, beta }; if (kind !== 'type2' && kind !== 'hybrid') return requiredN(D, R, Sh, kind, beta, target, alpha, delta, j, infoAt);
    const c = critChi2(1, alpha), lr = brent(lm => ncx2sf(c, 1, lm) - target, 1e-9, 200, 1e-12);
    const ok = n => n * delta * delta * theorInfoN(D, R, Sh, n, sc, j, delta, infoAt) >= lr;
    let hi = requiredN(D, R, Sh, kind, beta, target, alpha, delta, j, infoAt), lo;
    while (!ok(hi)) hi = Math.ceil(hi * 1.05) + 1;
    lo = Math.max(1, Math.floor(hi * 0.8)); while (lo > 1 && ok(lo)) lo = Math.max(1, Math.floor(lo * 0.8));
    while (hi - lo > 1) { const m = (lo + hi) >> 1; if (ok(m)) hi = m; else lo = m; }   // ok(lo) false, ok(hi) true
    // n·ℐ⁽ⁿ⁾ is not monotone (plateaus of r = ⌈βn⌉; inside a plateau g = n·Δ²·ℐ⁽ⁿ⁾ can dip when the
    // causes have different time profiles). n* = 1 + the last failing n of a scanned range [hi-1, hi+W]
    // (hi-1 fails, so nothing below can be stable). W is adaptive: chunks of w = 4⌈1/β⌉+4 are added
    // until the last chunk has no failure AND its minimum exceeds λ_req by more than twice the
    // largest dip seen (g(m) below its running maximum). Beyond W a failure would need a dip more
    // than twice any observed one while the trend keeps growing: an empirical rule, not a proof
    // (brute force to 2n* in tests/independent_validation.py, check J).
    const w = 4 * Math.ceil(1 / Math.max(beta, 1e-9)) + 4; let last = hi - 1, end = hi - 1, runMax = -Infinity, dip = 0;
    const gOf = n => n * delta * delta * theorInfoN(D, R, Sh, n, sc, j, delta, infoAt);
    let stable = false;
    for (let k = 0; k < 200; k++) {
      let cmin = Infinity, cfail = false;
      for (let n = end + 1; n <= end + w; n++) { const v = gOf(n); if (v < lr) { last = n; cfail = true; }
        runMax = Math.max(runMax, v); dip = Math.max(dip, runMax - v); cmin = Math.min(cmin, v); }
      end += w;
      if (!cfail && cmin - lr > 2 * dip) { stable = true; break; }
    }
    if (!stable && typeof console !== 'undefined') console.warn('requiredNExact: stability rule not met within W = ' + (200 * w) + '; check g(m) beyond this range before using n*.');
    return last + 1;
  }
  // ---------------------------------------------------------------- simulation
  function rng32(seed) { let a = seed >>> 0; return () => { a |= 0; a = a + 0x6D2B79F5 | 0; let t = Math.imul(a ^ a >>> 15, 1 | a); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; }; }
  function genCensored(D, R, Sh, n, sc, rnd, design) {
    const K = R.length, X = new Float64Array(n), cause = new Int8Array(n);
    for (let i = 0; i < n; i++) { let m = Infinity, c = 0; for (let k = 0; k < K; k++) { const x = D.invCum(-Math.log(1 - rnd()), R[k], Sh[k]); if (x < m) { m = x; c = k; } } X[i] = m; cause[i] = c; }
    let tau;
    if (sc.kind === 'random') { tau = new Float64Array(n); for (let i = 0; i < n; i++) tau[i] = design > 0 ? -Math.log(1 - rnd()) / design : Infinity; }
    else {
      let t0;
      if (sc.kind === 'type1') t0 = design;
      else { const r = Math.min(Math.max(Math.ceil(sc.beta * n - 1e-9), 1), n); const srt = Float64Array.from(X).sort(); t0 = srt[r - 1]; if (sc.kind === 'hybrid') t0 = Math.min(t0, design); }
      tau = new Float64Array(n).fill(t0);
    }
    const Z = new Float64Array(n), dl = []; for (let k = 0; k < K; k++) dl.push(new Uint8Array(n));
    for (let i = 0; i < n; i++) { const ev = X[i] <= tau[i]; Z[i] = ev ? X[i] : tau[i]; if (ev) dl[cause[i]][i] = 1; }
    return { Z, dl };
  }
  const rOf = (sc, n) => Math.min(Math.max(Math.ceil(sc.beta * n - 1e-9), 1), n);
  function wald(D, Z, d, s, a0) {
    const ah = D.mle(Z, d, s, a0), J = D.obsInfo(Z, d, s, ah);
    if (!(isFinite(ah) && isFinite(J) && J > 0)) return null;
    return { ah, W: (ah - a0) * (ah - a0) * J, se: 1 / Math.sqrt(J) };
  }
  // Wald (observed info at MLE), LR = 2[l(ah)-l(a0)], score = U(a0)^2 / (n I(theta0))
  function tests3(D, Z, d, s, a0, nI0) {
    const w = wald(D, Z, d, s, a0); if (!w) return null;
    w.LR = Math.max(0, 2 * (D.loglik(Z, d, s, w.ah) - D.loglik(Z, d, s, a0)));
    const U = D.score(Z, d, s, a0); w.S = U * U / nI0; return w;
  }
  const sum = a => { let s = 0; for (let i = 0; i < a.length; i++) s += a[i]; return s; };
  function mcSummary(D, R, Sh, n, sc, alpha, j, delta, Rrep, seed, h1, keep) {
    const rnd = rng32(seed * 7919 + n * 104729 + 17);
    const design = resolveDesign(D, R, Sh, sc), a0 = R[j], c = critChi2(1, alpha), zc = zcrit(alpha, true);
    const nI0 = n * opInfo(D, R, Sh, sc, j, design);
    let rej0 = 0, cov = 0, covlog = 0, m0 = 0, sA = 0, sA2 = 0, sJ = 0, sB = 0, sBall = 0, bind0 = 0, rl0 = 0, rs0 = 0;
    const r_ = rOf(sc, n);
    for (let r = 0; r < Rrep; r++) {
      const { Z, dl } = genCensored(D, R, Sh, n, sc, rnd, design);
      let tot = 0; for (let k = 0; k < dl.length; k++) tot += sum(dl[k]); sBall += tot / n; bind0 += tot < r_;
      if (sum(dl[j]) < 1) continue; const w = tests3(D, Z, dl[j], Sh[j], a0, nI0); if (!w) continue;
      sB += tot / n;
      rej0 += w.W > c; rl0 += w.LR > c; rs0 += w.S > c; cov += Math.abs(a0 - w.ah) <= zc * w.se; covlog += Math.abs(Math.log(a0 / w.ah)) <= zc * w.se / w.ah;
      sA += w.ah; sA2 += w.ah * w.ah; sJ += D.obsInfo(Z, dl[j], Sh[j], a0); m0++;
    }
    const out = {}; const se = (p, m) => Math.sqrt(Math.max(p * (1 - p), 1e-9) / Math.max(m, 1));
    // size / power UNCONDITIONAL (share of all replications; no event of cause j => not rejected),
    // as in Python; bias / SD / coverage / emp. information are conditional on D_j >= 1.
    out.size = rej0 / Rrep; out.size_se = se(out.size, Rrep); out.size_cond = rej0 / Math.max(m0, 1);
    out.size_lr = rl0 / Rrep; out.size_score = rs0 / Rrep;
    out.coverage = cov / Math.max(m0, 1); out.coverage_se = se(out.coverage, m0); out.coverage_log = covlog / Math.max(m0, 1);
    const mean = sA / m0; out.bias = mean - a0; out.sd = Math.sqrt(Math.max(sA2 - m0 * mean * mean, 0) / (m0 - 1));
    out.emp_I = sJ / m0 / n; out.beta_ach_valid = sB / Math.max(m0, 1); out.beta_ach_all = sBall / Rrep; out.beta_ach = out.beta_ach_all; out.E_events = n * out.beta_ach;
    out.valid = m0 / Rrep; out.p_bind = sc.kind === 'hybrid' ? bind0 / Rrep : NaN;
    if (h1 !== false) {
      const alt = R.slice(); alt[j] = a0 + delta; const a1 = a0 + delta;
      let rej1 = 0, m1 = 0, cov1 = 0, wsum = 0, Dsum = 0, rl1 = 0, rs1 = 0, sB1 = 0, bind1 = 0; const ks = keep ? { W: [], LR: [], S: [] } : null;
      for (let r = 0; r < Rrep; r++) {
        const { Z, dl } = genCensored(D, alt, Sh, n, sc, rnd, design); const Dj = sum(dl[j]);
        let tot = 0; for (let k = 0; k < dl.length; k++) tot += sum(dl[k]); sB1 += tot / n; bind1 += tot < r_;
        if (Dj < 1) continue; const w = tests3(D, Z, dl[j], Sh[j], a0, nI0); if (!w) continue;
        rej1 += w.W > c; rl1 += w.LR > c; rs1 += w.S > c; if (ks) { ks.W.push(w.W); ks.LR.push(w.LR); ks.S.push(w.S); } cov1 += Math.abs(a1 - w.ah) <= zc * w.se; wsum += 2 * zc * w.se; Dsum += Dj; m1++;
      }
      out.power = rej1 / Rrep; out.power_se = se(out.power, Rrep); out.power_cond = rej1 / Math.max(m1, 1); out.valid_h1 = m1 / Rrep;
      out.coverage_h1 = cov1 / Math.max(m1, 1); out.coverage_h1_se = se(out.coverage_h1, m1);
      out.width_ratio = (wsum / m1) / (2 * zc / Math.sqrt(n * opInfo(D, alt, Sh, sc, j, design)));
      out.mean_Dj_h1 = Dsum / m1;
      if (ks) out.stats = ks;
      out.beta_ach_h1 = sB1 / Rrep; out.p_bind_h1 = sc.kind === 'hybrid' ? bind1 / Rrep : NaN;
      out.power_lr = rl1 / Rrep; out.power_score = rs1 / Rrep;
    }
    return out;
  }
  function mcPower(D, R, Sh, n, sc, alpha, j, delta, Rrep, seed) {
    const rnd = rng32(seed * 7919 + n * 104729 + 29);
    const design = resolveDesign(D, R, Sh, sc), alt = R.slice(); alt[j] = R[j] + delta; const c = critChi2(1, alpha);
    let rej = 0, m = 0;
    for (let r = 0; r < Rrep; r++) { const { Z, dl } = genCensored(D, alt, Sh, n, sc, rnd, design); m++; if (sum(dl[j]) < 1) continue; const w = wald(D, Z, dl[j], Sh[j], R[j]); if (!w) continue; rej += w.W > c; }
    return rej / Math.max(m, 1);      // unconditional
  }
  function mcDesign(D, R, Sh, n, sc, j, delta, Rrep, seed) {
    const rnd = rng32(seed * 7919 + n * 104729 + 41);
    const design = resolveDesign(D, R, Sh, sc), alt = R.slice(); alt[j] = R[j] + delta; const r_ = rOf(sc, n);
    let sB = 0, bind = 0, m = 0;
    for (let r = 0; r < Rrep; r++) { const { dl } = genCensored(D, alt, Sh, n, sc, rnd, design);
      let tot = 0; for (let k = 0; k < dl.length; k++) tot += sum(dl[k]); sB += tot / n; bind += tot < r_; m++; }
    return { beta_ach: sB / Math.max(m, 1), p_bind: sc.kind === 'hybrid' ? bind / Math.max(m, 1) : NaN };
  }
  return { makeDist, BUILTIN, mcDesign, opInfo, opInfoN, binomCdf, theorPowerAlt, requiredN, requiredNExact, theorInfoN, mcSummary, mcPower, quantileX, resolveDesign,
    critChi2, chi2ppf, ncx2sf, ncx2ppf, zcrit, normcdf, integrate0 };
})();

/* ---------------------------------------------------------------- table builders
   Each returns {title, titleTex, label, header:[{h,t}], rows:[[str]], bold:[[bool]],
   foot, footTex}. `prog(done,total)` reports progress. Same tables as censtables v2. */
var CRTT = (function (C) {
  'use strict';
  const SL = { type1: 'Type-I', type2: 'Type-II', hybrid: 'Hybrid', random: 'Random' };
  // never print "-0" / "-0.000" (same rule as Python _f)
  const f = (x, d = 3) => { if (!isFinite(x)) return '--'; const t = x.toFixed(d); return /^-0(\.0*)?$/.test(t) ? t.slice(1) : t; };
  const sg = (x, d = 3) => { const t = f(x, d); return t[0] === '-' ? t : '+' + t; };
  const shTxt = (D, Sh) => D.shapeName === '-' ? '' : `, ${D.shapeName}=(${Sh.join(',')})`;
  const shTex = (D, Sh) => D.shapeName === '-' ? '' : `, shapes ${D.shapeName}=(${Sh.join(',')})`;
  const H = (h, t) => ({ h, t: t || h });
  // information label of the tested cause j (0-based): ℐ₁₁, ℐ₂₂, ...
  const SUBD = '₀₁₂₃₄₅₆₇₈₉';
  const CONV = infoAt => infoAt === 'null' ? 'в нуле θ₀ (локальный предел, строго для Δ = h/√n)' : 'в точке альтернативы θ₁ (plug-in приближение для фиксированной альтернативы, не предельная теорема)';
  const CONVT = infoAt => infoAt === 'null' ? 'at the null $\\theta_0$ (local-alternative limit, rigorous for $\\Delta=h/\\sqrt n$)' : 'at the alternative $\\theta_1$ (plug-in approximation for a fixed alternative, not a limit theorem)';
  const DES = 'План зафиксирован в нуле: у Type-I — горизонт T₀ = F₀⁻¹(β), у Type-II — число отказов r = ⌈βn⌉, у Hybrid — оба. Поэтому при альтернативе Type-I наблюдает долю F₁(T₀) ≠ β отказов, а Type-II останавливается на r-м отказе (τ* = F₁⁻¹(β)); ℐ(θ₁) у этих схем различается даже у экспоненты — это свойство схем, а не соглашения.';
  const DEST = 'The design is fixed at the null: $T_0=F_0^{-1}(\\beta)$ for Type-I, $r=\\lceil\\beta n\\rceil$ for Type-II, both for hybrid; under $H_1$ Type-I therefore observes a fraction $F_1(T_0)\\ne\\beta$, while Type-II stops at $\\tau^*=F_1^{-1}(\\beta)$, so $\\mathcal{I}(\\theta_1)$ differs between the schemes (a property of the schemes, not of the convention).';
  const IJ = j => 'ℐ' + SUBD[j + 1] + SUBD[j + 1], IJT = j => `\\mathcal{I}_{${j + 1}${j + 1}}`;
  // hybrid diagnostics: 'P(T0 binds) under H0 / H1', '--' for the other schemes
  const pb = s => isFinite(s.p_bind) ? `${f(s.p_bind, 2)} / ${f(s.p_bind_h1, 2)}` : '--';
  const DIAG_H = [H('β̂ при H₁', '$\\hat\\beta_{H_1}$'), H('P(T₀) H₀/H₁', '$P(T_0)$ $H_0/H_1$')];
  const DIAG_FOOT = ' β̂ при H₁ — достигнутая доля наблюдённых отказов при альтернативе; P(T₀) — доля повторений, где горизонт гибридной схемы T₀ остановил испытание раньше r-го отказа (при H₀ / H₁). Размер, мощность, β̂ и P(T₀) — по всем R повторениям (безусловные); эмпирическая ℐ — по повторениям с Dⱼ ≥ 1.';
  const DIAG_TEX = ' $\\hat\\beta_{H_1}=$ achieved fraction of observed events under $H_1$; $P(T_0)=$ share of replications in which the hybrid horizon stopped the test before the $r$-th failure ($H_0$ / $H_1$); size, power, $\\hat\\beta$ and $P(T_0)$ over all $R$ replications (unconditional).';

  // progress is reported in units of work (sum of n over cells), so the bar and the ETA are honest
  const sumN = (ns, mult) => ns.reduce((a, n) => a + n, 0) * mult;
  function power(D, R, Sh, p, prog) {
    const rows = [], bold = [], fr = []; let w = 0; const W = sumN(p.ns, p.betas.length * p.schemes.length);
    const j = p.j, a0 = R[j], d = p.delta; let vmin = 1, gap = 0, inGap = 0, inN = 0, inLo = Infinity, inHi = -Infinity;
    for (const n of p.ns) for (const b of p.betas) for (const sk of p.schemes) {
      const sc = { kind: sk, beta: b };
      const s = C.mcSummary(D, R, Sh, n, sc, p.alpha, j, d, p.R, p.seed);
      const TH = C.theorPowerAlt(D, R, Sh, n, sc, p.alpha, j, d, p.infoAt), th = TH.power;
      if (sk === 'type2' || sk === 'hybrid') { const gi = C.theorInfoN(D, R, Sh, n, sc, j, d, p.infoAt) / TH.I - 1; inGap = Math.max(inGap, Math.abs(gi)); inLo = Math.min(inLo, gi); inHi = Math.max(inHi, gi); inN++; }
      const dd = s.power - th, fl = Math.abs(dd) > 2 * s.power_se;
      vmin = Math.min(vmin, s.valid, s.valid_h1); gap = Math.max(gap, Math.abs(s.power - s.power_cond), Math.abs(s.size - s.size_cond));
      rows.push([String(n), f(b, 2), SL[sk], f(s.E_events, 1), `${f(s.size)} (${f(s.size_se)})`,
        `${f(s.power)} (${f(s.power_se)})`, f(th), sg(dd), f(s.beta_ach_h1, 2), pb(s), f(s.emp_I, 4)]);
      bold.push([0, 0, 0, 0, 0, fl, 0, fl, 0, isFinite(s.p_bind_h1) && s.p_bind_h1 > 0.5, 0]);
      fr.push({ n, beta: b, scheme: sk, power: s.power, se: s.power_se, theor: th, d: dd, E: s.E_events, Dj_h1: s.mean_Dj_h1 });
      prog(w += n, W);
    }
    const cell = new Map(fr.map(r => [r.n + '|' + r.beta + '|' + r.scheme, r])), gains = [];
    for (const n of p.ns) for (const b of p.betas) if (b < 1) {
      const g = k => cell.get(n + '|' + b + '|' + k);
      if (g('type1') && g('type2') && g('random')) gains.push([n, b, g('type1').power - g('type2').power, g('random').power - g('type2').power]);
    }
    let coincide = null;
    if (p.betas.includes(1)) coincide = p.ns.every(n => new Set(p.schemes.map(k => cell.get(n + '|1|' + k).power.toFixed(6))).size === 1);
    const rel = Math.round(100 * d / a0);
    return {
      facts: { label: D.label, gains, coincide, rows: fr, valid_min: vmin, cond_gap: gap, in_gap: inN ? inGap : null, in_gap_range: inN ? [inLo, inHi] : null },
      label: `tab:power_${D.name}`, colspec: 'rllrrrrrrrr',
      header: [H('n', '$n$'), H('β', '$\\beta$'), H('Схема', 'Scheme'), H('E[D]', '$E[D]$'), H('Размер (MCSE)', 'Size (MCSE)'),
        H('Мощность эмп. (MCSE)', 'Power Emp. (MCSE)'), H('Мощность теор.', 'Power Theor.'), H('Δ', '$\\Delta$'), ...DIAG_H, H(IJ(j) + ' эмпир.', '$' + IJT(j) + '$ emp.')],
      rows, bold,
      title: `Мощность критерия Вальда, ${D.label}${shTxt(D, Sh)}. H₀: a${j + 1}=${a0} против H₁: a${j + 1}=${+(a0 + d).toPrecision(6)} (Δ=${rel}%), α=${p.alpha}, R=${p.R}.`,
      titleTex: `Power of the Wald test, ${D.name} model${shTex(D, Sh)}. $H_0: a_{${j + 1}}=${a0}$ vs.\\ $H_1: a_{${j + 1}}=${+(a0 + d).toPrecision(6)}$ ($\\Delta=${+d.toPrecision(6)}$, ${rel}\\% relative), $\\alpha=${p.alpha}$, $R=${p.R}$.`,
      foot: 'Размер — эмпирическая доля отклонений при H₀; теор. мощность 1−F_{χ²₁(λ*)}(χ²₁,₁₋α), λ* = nΔ²' + IJ(j) + ' ' + CONV(p.infoAt) + '; план зафиксирован в нуле. Размер и мощность безусловные: доля от всех R повторений, повторение без отказов проверяемой причины считается «не отвергнуто». ' + (vmin >= 1 ? 'Здесь в каждом повторении был хотя бы один отказ проверяемой причины, поэтому условные размер и мощность (только по повторениям с Dⱼ ≥ 1) совпадают с безусловными. ' : `Наименьшая доля повторений с Dⱼ ≥ 1: ${f(vmin, 4)}; условные размер и мощность отличаются от безусловных не более чем на ${f(gap, 4)}. `) + DES + (inN ? ` Мощность теор. — с асимптотической ℐ (n→∞); точная конечновыборочная ℐ⁽ⁿ⁾ (таблица «Операционная информация») у Type-II и Hybrid в этой таблице отличается от неё ${inGap >= 5e-4 ? 'на ' + sg(100 * inLo, 1) + '…' + sg(100 * inHi, 1) + '% (ℐ⁽ⁿ⁾/ℐ − 1; минус — асимптотическая ℐ завышает мощность)' : 'меньше чем на 0.1%'}.` : '') + ' Выделено: |Δ| > 2·MCSE; P(T₀) при H₁ > 0.5.' + DIAG_FOOT + ' ' + IJ(j) + ' эмпир. — средняя наблюдаемая информация в a₀ на одно наблюдение (при H₀): у гибридной схемы она ниже, когда горизонт срабатывает.',
      footTex: '$E[D]=$ mean observed events. Size $=$ empirical rejection rate under $H_0$. Power Theor.\\ $=1-F_{\\chi^2_1(\\lambda^*)}(\\chi^2_{1,1-\\alpha})$, $\\lambda^*=n\\Delta^2' + IJT(j) + '$ ' + CONVT(p.infoAt) + ', with the design fixed at the null. Size and power are unconditional (all $R$ replications)' + (vmin >= 1 ? '; every replication had $D_j\\ge1$, so they equal the conditional ones. ' : `; smallest share with $D_j\\ge1$: $${f(vmin, 4)}$, conditional values differ by at most $${f(gap, 4)}$. `) + DEST + ' $\\Delta=$ Emp.$-$Theor.; \\textbf{bold} marks $|\\Delta|>2\\,$MCSE.' + DIAG_TEX
    };
  }

  function tests(D, R, Sh, p, prog) {
    const rows = [], bold = []; let w = 0; const W = sumN(p.ns, p.betas.length * p.schemes.length);
    const j = p.j, a0 = R[j], d = p.delta, ma = Math.sqrt(p.alpha * (1 - p.alpha) / p.R); let ea = 0, en = 0, m = 0;
    const szS = [0, 0, 0], peS = [0, 0, 0]; let mc = 0;
    for (const n of p.ns) for (const b of p.betas) for (const sk of p.schemes) {
      const sc = { kind: sk, beta: b }, s = C.mcSummary(D, R, Sh, n, sc, p.alpha, j, d, p.R, p.seed);
      const pa = C.theorPowerAlt(D, R, Sh, n, sc, p.alpha, j, d, 'alt').power, pn = C.theorPowerAlt(D, R, Sh, n, sc, p.alpha, j, d, 'null').power;
      const sz = [s.size, s.size_lr, s.size_score], pw = [s.power, s.power_lr, s.power_score];
      pw.forEach(x => { ea += Math.abs(x - pa); en += Math.abs(x - pn); m++; });
      sz.forEach((x, i) => { szS[i] += Math.abs(x - p.alpha); peS[i] += Math.abs(pw[i] - pa); }); mc++;
      rows.push([String(n), f(b, 2), SL[sk], f(s.E_events, 1), ...sz.map(x => f(x)), ...pw.map(x => f(x)), f(pa), f(pn)]);
      bold.push([0, 0, 0, 0, ...sz.map(x => Math.abs(x - p.alpha) > 2 * ma), ...pw.map(x => Math.abs(x - pa) > 2 * s.power_se), 0, 0]);
      prog(w += n, W);
    }
    ea /= m; en /= m;
    return {
      facts: { label: D.label, sizeDev: szS.map(x => x / mc), powDev: peS.map(x => x / mc), alpha: p.alpha },
      label: `tab:tests_${D.name}`, colspec: 'rllr' + 'r'.repeat(8),
      header: [H('n', '$n$'), H('β', '$\\beta$'), H('Схема', 'Scheme'), H('E[D]', '$E[D]$'), H('Размер W', 'Size W'), H('Размер LR', 'Size LR'), H('Размер S', 'Size S'),
        H('Мощн. W', 'Power W'), H('Мощн. LR', 'Power LR'), H('Мощн. S', 'Power S'), H('Теор. ℐ(θ₁)', 'Theor. $\\mathcal{I}(\\theta_1)$'), H('Теор. ℐ(θ₀)', 'Theor. $\\mathcal{I}(\\theta_0)$')],
      rows, bold,
      title: `Три критерия (Вальд, отношение правдоподобия, Рао) на одних и тех же повторениях, ${D.label}${shTxt(D, Sh)}. H₀: a${j + 1}=${a0} против a${j + 1}=${+(a0 + d).toPrecision(6)}, α=${p.alpha}, R=${p.R}.`,
      titleTex: `Wald, likelihood-ratio and score tests on the same replications, ${D.name} model${shTex(D, Sh)}. $H_0: a_{${j + 1}}=${a0}$ vs.\\ $H_1: a_{${j + 1}}=${+(a0 + d).toPrecision(6)}$, $\\alpha=${p.alpha}$, $R=${p.R}$.`,
      foot: `W = (â−a₀)²J(â), LR = 2[ℓ(â)−ℓ(a₀)], S = U(a₀)²/(nℐ(θ₀)); у всех трёх общий предел χ²₁(λ*). Средняя |эмп − теор| по всем ячейкам: ${f(ea)} при ℐ(θ₁) против ${f(en)} при ℐ(θ₀). Размер и мощность безусловные (все R повторений). Мощность не скорректирована на размер: критерий с завышенным размером получает часть мощности только за счёт этого, поэтому мощность читайте вместе с размером. Теория при ℐ(θ₁) — plug-in приближение для фиксированной альтернативы, при ℐ(θ₀) — локальный предел. Выделено: размер отличается от α или мощность от plug-in значения ℐ(θ₁) больше чем на 2 MCSE.`,
      footTex: `Wald $=(\\hat a-a_0)^2J(\\hat a)$, LR $=2[\\ell(\\hat a)-\\ell(a_0)]$, score $=U(a_0)^2/(n\\mathcal{I}_{jj}(\\theta_0))$; common limit $\\chi^2_1(\\lambda^*)$. Mean $|$Emp.$-$Theor.$|$: $${f(ea)}$ ($\\mathcal{I}(\\theta_1)$) vs.\\ $${f(en)}$ ($\\mathcal{I}(\\theta_0)$). Size and power are unconditional; power is not size-adjusted. $\\mathcal{I}(\\theta_1)$: plug-in approximation for a fixed alternative; $\\mathcal{I}(\\theta_0)$: local-alternative limit. \\textbf{Bold}: $>2$ MCSE from $\\alpha$ (size) or from the $\\mathcal{I}(\\theta_1)$ plug-in value (power).`
    };
  }

  function opinfo(D, R, Sh, p, prog) {
    const n = p.ns[0], j = p.j, rows = [], bold = []; let k = 0, worst = 0, vmin = 1; const tot = p.schemes.length * p.betas.length;
    // Type-I reference at EACH beta: the random-vs-Type-I comparison is made at matched beta
    const It1 = new Map(p.betas.map(b => [b, C.opInfo(D, R, Sh, { kind: 'type1', beta: b }, j)]));
    const ofacts = { label: D.label, random_rel: null, hybrid: [], hybrid_n: [] };
    const pct = (m, thr) => [...m].filter(([, v]) => Math.abs(v) >= thr).map(([b, v]) => `${sg(100 * v, 0)}% (β=${f(b, 2)})`).join(', ');
    for (const sk of p.schemes) {
      const row = [SL[sk]], bl = [0], dev = new Map(), devN = new Map(), rrel = new Map();
      for (const b of p.betas) {
        const sc = { kind: sk, beta: b }, I = C.opInfo(D, R, Sh, sc, j), In = C.opInfoN(D, R, Sh, sc, j, n);
        const s = C.mcSummary(D, R, Sh, n, sc, 0.05, j, 0, p.R, p.seed, false), r = s.emp_I / I, rn = s.emp_I / In;
        vmin = Math.min(vmin, s.valid); dev.set(b, r - 1); devN.set(b, rn - 1); rrel.set(b, I / It1.get(b) - 1); worst = Math.max(worst, Math.abs(rn - 1));
        row.push(f(I, 4), f(In, 4), f(s.emp_I, 4) + (s.valid < 0.9 ? '†' : ''), f(rn, 3)); bl.push(0, 0, 0, Math.abs(rn - 1) > 0.02); prog(++k, tot);
      }
      const hy = new Map([...dev].filter(([b]) => b < 1)), hyN = new Map([...devN].filter(([b]) => b < 1)), offN = pct(devN, 0.02);
      let it;
      if (sk === 'random') it = ([...rrel.values()].every(v => Math.abs(v) < 0.01) ? 'совпадает с Type-I/II при каждой β (без памяти)' : `${pct(rrel, 0.01)} к Type-I при той же β: не без памяти`) + (offN ? `; эмп/точн. ${offN}` : '');
      else if ((sk === 'hybrid' || sk === 'type2') && [...dev.values()].some(v => Math.abs(v) > 0.015)) it = `${pct(dev, 0.015)} к n→∞: время остановки τₙ случайно; ` + (offN ? `точная ℐ⁽ⁿ⁾: ${offN}` : 'точная ℐ⁽ⁿ⁾ объясняет расхождение');
      else it = offN ? `эмп/точн.: ${offN}` : 'теория точна при каждой β';
      row.push(it); bl.push(0); rows.push(row); bold.push(bl);
      if (sk === 'random') ofacts.random_rel = [...rrel];
      if (sk === 'hybrid') { ofacts.hybrid = [...hy].map(([b, v]) => [b, 1 + v]); ofacts.hybrid_n = [...hyN].map(([b, v]) => [b, 1 + v]); }
    }
    const header = [H('Схема', 'Scheme')];
    for (const b of p.betas) header.push(H(`${IJ(j)} n→∞, β=${f(b, 2)}`, `$${IJT(j)}$ ($n\\to\\infty$, $\\beta=${f(b, 2)}$)`), H(`${IJ(j)}⁽ⁿ⁾ точн.`, `$${IJT(j)}^{(n)}$ exact`), H('эмпир.', 'emp.'), H('эмпир./точн.', 'emp/exact'));
    header.push(H('Интерпретация (по всем β)', 'Interpretation (all $\\beta$)'));
    return {
      facts: ofacts,
      label: `tab:opinfo_${D.name}`, colspec: 'l' + 'rrrr'.repeat(p.betas.length) + 'p{3.2cm}', header, rows, bold,
      title: `Операционная информация ℐ${j + 1}${j + 1}: теория и Монте-Карло, ${D.label}${shTxt(D, Sh)} (n=${n}, R=${p.R}).`,
      titleTex: `Per-unit operational information $\\mathcal{I}_{${j + 1}${j + 1}}$: theory vs.\\ Monte-Carlo, ${D.name} model${shTxt(D, Sh)} ($n=${n}$, $R=${p.R}$).`,
      foot: 'Теория (n→∞): ℐ = ∫₀^τ* (∂ₐ log λⱼ)² λⱼ S [G] du — ожидаемая информация Фишера на одно наблюдение для цензурированной модели конкурирующих рисков, численно для любого λ, <b>в истинном параметре θ₀</b> (данные моделируются при H₀). ' +
        '<b>Точная ℐ⁽ⁿ⁾</b>: у Type-II и Hybrid время остановки τₙ = min(X₍ᵣ₎, T₀) случайно; наблюдение под риском в момент u ≤ τₙ, если Xᵢ ≥ u, u ≤ T₀ и среди остальных n−1 до u отказали не более r−1, поэтому ℐ⁽ⁿ⁾ = ∫₀^T₀ (∂ₐ log λⱼ)² λⱼ S · P{Bin(n−1, F(u)) ≤ r−1} du (T₀ = ∞ у Type-II); у Type-I и Random ℐ⁽ⁿ⁾ = ℐ. ' +
        `Эмпирика: средняя наблюдаемая информация в a₀, делённая на n (по повторениям с Dⱼ ≥ 1; ` + (vmin >= 1 ? 'здесь это все повторения' : `наименьшая доля таких повторений ${f(vmin, 3)}`) + `; † — доля меньше 0.9: отбор по Dⱼ ≥ 1 смещает эмпирику, и сравнение с ℐ⁽ⁿ⁾ ненадёжно). Выделено: |эмпир./точн. − 1| > 2%; наибольшее в таблице ${f(100 * worst, 1)}%. Переключатель «ℐ в нецентральности λ» на эту таблицу не влияет.`,
      footTex: 'Theory ($n\\to\\infty$): $\\mathcal{I}_{jj}=\\int_0^{\\tau^*}(\\partial_a\\log\\lambda_j)^2\\lambda_j S\\,[G]\\,du$, the expected Fisher information per unit. Exact ($n$): $\\mathcal{I}^{(n)}_{jj}=\\int_0^{T_0}(\\partial_a\\log\\lambda_j)^2\\lambda_j S\\,P\\{\\mathrm{Bin}(n-1,F(u))\\le r-1\\}\\,du$ for Type-II ($T_0=\\infty$) and hybrid, whose stopping time $\\tau_n=\\min(X_{(r)},T_0)$ is random; $\\mathcal{I}^{(n)}=\\mathcal{I}$ for Type-I and random censoring. Empirical: mean observed information at $a_{j0}$ divided by $n$ ($D_j\\ge1$). Random censoring: $C\\sim\\mathrm{Exp}(\\rho)$, $P(X\\le C)=\\beta$.'
    };
  }

  function biassd(D, R, Sh, p, prog) {
    const sk = p.schemes[0], b = p.betas[0], n = p.ns[0], sc = { kind: sk, beta: b }, rows = [], bold = [], flagged = [];
    for (let j = 0; j < R.length; j++) {
      const s = C.mcSummary(D, R, Sh, n, sc, p.alpha, j, p.rel * R[j], p.R, p.seed);
      const sdth = 1 / Math.sqrt(n * C.opInfo(D, R, Sh, sc, j));
      const dev = (s.coverage - 0.95) / s.coverage_se, c1 = Math.abs(s.coverage_h1 - 0.95) > 2 * s.coverage_h1_se;
      rows.push([`${D.sym === '\\theta' ? 'θ' : 'a'}${j + 1}`, f(R[j], 4), f(s.bias, 4), f(100 * s.bias / R[j], 1) + '%', f(s.sd, 4), f(sdth, 4),
        `${f(s.coverage)} (${sg(dev, 1)}σ)`, f(s.coverage_log), f(s.coverage_h1), '×' + f(s.width_ratio, 2)]);
      bold.push([0, 0, 0, 0, 0, 0, Math.abs(dev) > 2, 0, c1, 0]); prog(j + 1, R.length);
      if (Math.abs(dev) > 2) flagged.push({ param: `a${j + 1}`, dev });
    }
    return {
      facts: { label: D.label, n, flagged },
      label: `tab:biassd_${D.name}_${sk}`, colspec: 'lrrrrrrrrr',
      header: [H('Парам.', 'Param.'), H('Истина', 'True'), H('Смещ.', 'Bias'), H('Отн. смещ.', 'Rel.\\ bias'), H('СКО (MC)', 'SD (MC)'), H('СКО (теор.)', 'SD (theor.)'),
        H('Покр. 95% (откл.)', '95\\% cov.\\ (dev.)'), H('Покр. log', 'Cov.\\ log'), H('Покр. H₁', 'Cov.\\ $H_1$'), H('Ширина/теор.', 'Width/theor.')],
      rows, bold,
      title: `Смещение, СКО и покрытие 95%-ДИ, ${D.label}${shTxt(D, Sh)} (${SL[sk]}, n=${n}, β=${b}, Δ=${Math.round(100 * p.rel)}%, R=${p.R}).`,
      titleTex: `Bias, SD and 95\\%-CI coverage of the MLE, ${D.name}${shTxt(D, Sh)} (${SL[sk]}, $n=${n}$, $\\beta=${b}$, $R=${p.R}$).`,
      foot: 'Теор. СКО = 1/√(nℐⱼⱼ). Покрытие — интервал Вальда â ± z/√J(â); «log» — интервал в лог-шкале; H₁ — покрытие истинного значения при альтернативе. Смещение, СКО и покрытие требуют оценки и поэтому <b>условны</b> (по повторениям с Dⱼ ≥ 1). Тождество «покрытие = 1 − размер» верно только для симметричного интервала Вальда при H₀, не для «log» и не для H₁. Выделено: отклонение от 0.95 больше 2 MCSE.',
      footTex: 'Theoretical SD $=1/\\sqrt{n\\,\\mathcal{I}_{jj}}$. Wald interval $\\hat a_j\\pm z_{0.975}/\\sqrt{J(\\hat a_j)}$; log: log-scale interval; $H_1$: coverage of the true alternative. \\textbf{Bold}: departs from $0.95$ by $>2$ MCSE.'
    };
  }

  function samplesize(D, R, Sh, p, prog) {
    const sk = p.schemes[0], j = p.j, d = p.delta, rows = []; let w = 0;
    // primary n*: exact finite-n information (Type-II / hybrid; equal to the first-order n* otherwise)
    const ns0 = p.betas.map(b => C.requiredN(D, R, Sh, sk, b, p.target, p.alpha, d, j, p.infoAt));
    const ns = p.betas.map(b => C.requiredNExact(D, R, Sh, sk, b, p.target, p.alpha, d, j, p.infoAt));
    const W = ns.reduce((a, n) => a + n, 0), ratios = [], EDs = [], edges = [], nex = ns;
    p.betas.forEach((b, i) => {
      const ns_ = ns[i], sc = { kind: sk, beta: b };
      const step = Math.max(4, Math.floor(ns_ / 40)), grid = []; for (let n = Math.floor(ns_ * 0.72); n <= Math.floor(ns_ * 1.12); n += step) grid.push(n);
      const mp = n => C.mcPower(D, R, Sh, n, sc, p.alpha, j, d, p.R, p.seed);
      let pw = grid.map(mp);
      // the grid must bracket the target: extend it (up to 0.36 n* .. 2 n*) before interpolating
      while (Math.max(...pw) < p.target && grid[grid.length - 1] < 2 * ns_) { const n = grid[grid.length - 1] + step; grid.push(n); pw.push(mp(n)); }
      while (pw[0] >= p.target && grid[0] - step >= Math.max(5, Math.floor(0.36 * ns_))) { const n = grid[0] - step; grid.unshift(n); pw.unshift(mp(n)); }
      for (let q = 1; q < pw.length; q++) pw[q] = Math.max(pw[q], pw[q - 1]);
      let nn = grid[grid.length - 1], edge = pw[pw.length - 1] < p.target ? '>' : '';
      for (let q = 1; q < pw.length; q++) if (pw[q] >= p.target) { const t = pw[q] === pw[q - 1] ? 0 : (p.target - pw[q - 1]) / (pw[q] - pw[q - 1]); nn = Math.round(grid[q - 1] + t * (grid[q] - grid[q - 1])); break; }
      if (pw[0] >= p.target) { nn = grid[0]; edge = '≤'; }
      if (edge) edges.push(b);
      const dg = C.mcDesign(D, R, Sh, ns_, sc, j, d, Math.min(p.R, 4000), p.seed);
      ratios.push(nn / ns_); EDs.push(ns_ * dg.beta_ach);
      rows.push([f(b, 2), String(ns0[i]), String(ns_), edge + nn, edge + f(nn / ns_, 2), f(ns_ * b, 0), f(dg.beta_ach, 2), isFinite(dg.p_bind) ? f(dg.p_bind, 2) : '--', f(ns_ * dg.beta_ach, 0)]);
      prog(w += ns_, W);
    });
    const mean = a => a.reduce((x, y) => x + y, 0) / a.length;
    const invariant = (Math.max(...EDs) - Math.min(...EDs)) / mean(EDs) <= 0.02;
    return {
      facts: { label: D.label, ratio: mean(ratios), invariant, scheme: sk, target: p.target, ED: EDs, edges, nExact: nex, nAsym: ns0, family: D.name, infoAt: p.infoAt, delta: d, alpha: p.alpha, j, betas: p.betas.slice() },
      label: `tab:samplesize_${D.name}`, colspec: 'lrrrrrrrr',
      header: [H('β', '$\\beta$'), H('n* (ℐ n→∞)', '$n^*_\\infty$'), H('n* (ℐ⁽ⁿ⁾)', '$n^*$ ($\\mathcal{I}^{(n)}$)'), H('n (конечн. выборка)', '$n$ (finite-sample)'), H('отношение n/n*', 'ratio $n/n^*$'),
        H('E[D]* план = n*β', '$E[D]^*$'), H('β̂ при n*', '$\\hat\\beta_{H_1}(n^*)$'), H('P(T₀) при n*', '$P(T_0)(n^*)$'),
        H('E[D]* факт = n*β̂', '$E[D]^*$ real $=n^*\\hat\\beta$')],
      rows, bold: rows.map(() => [0, 0, 0, 0, 0, 0, 0, 0, 0]),
      title: `Требуемый объём для мощности ${Math.round(100 * p.target)}%, ${D.label}${shTxt(D, Sh)} (Δ=${Math.round(100 * p.rel)}%, α=${p.alpha}, ${SL[sk]}, R=${p.R}).`,
      titleTex: `Required sample size for ${Math.round(100 * p.target)}\\% power, ${D.name} model ($\\Delta=${+d.toPrecision(6)}$, $\\alpha=${p.alpha}$, two-sided Wald, $R=${p.R}$).`,
      foot: 'n* (ℐ n→∞) = ⌈λ_req/(Δ²' + IJ(j) + ')⌉ (ℐ ' + CONV(p.infoAt) + '). Основной n* (ℐ⁽ⁿ⁾) — наименьшее n, начиная с которого g(m) = m·Δ²·ℐ⁽ᵐ⁾(m) ≥ λ_req при всех m на проверенном отрезке [n, n+W] (g не монотонна: r = ⌈βm⌉ растёт ступеньками; W увеличивается, пока g не превысит λ_req больше чем на удвоенный наибольший провал внутри ступеньки; за пределами W это эмпирическое правило, перебором проверено до 2n*), где ℐ⁽ⁿ⁾ — точная конечновыборочная информация (у Type-II и Hybrid время остановки случайно; у Type-I и Random оба n* совпадают); от него считаются остальные столбцы. n — объём, при котором Монте-Карло даёт целевую мощность. ' +
        '<b>Планируйте по столбцу E[D]* факт</b> = n*·β̂: столько отказов реально наберётся при n* (β̂ — достигнутая доля отказов при альтернативе); у гибридной схемы и при «рваном» r = ⌈βn⌉ он отличается от плана n*β. ' +
        (invariant ? 'Здесь E[D]* факт почти не зависит от β: бюджетируйте по числу событий, затем делите на ожидаемую долю.' : 'Здесь E[D]* факт меняется с β: информация одного события зависит от доли цензурирования, планируйте события для своей β.') +
        ' P(T₀) — доля повторений, где горизонт гибридной схемы срабатывает раньше r-го отказа.' +
        (edges.length ? ` Края сетки (только столбцы Монте-Карло n и n/n*; оба n* считаются без сетки): «>» — цель не достигнута и при 2·n* (истинное n больше), «≤» — достигнута уже при 0.36·n* (истинное n не больше); β=${edges.map(x => f(x, 2)).join(', ')}.` : ' Сетка Монте-Карло во всех строках накрывает целевую мощность.'),
      footTex: '$n^*=\\lceil\\lambda_{\\mathrm{req}}/(\\Delta^2' + IJT(j) + ')\\rceil$ (first-order, $' + IJT(j) + '$ ' + CONVT(p.infoAt) + '); $n$ (finite-sample) is the Monte-Carlo size giving the target power; $E[D]^*$ real $=n^*\\hat\\beta$ with $\\hat\\beta$ the achieved event fraction under $H_1$ at $n^*$ --- budget by this column; $P(T_0)$: share of replications in which the hybrid horizon binds.' + (edges.length ? ' Grid edges (Monte-Carlo columns only): $>$: target not reached even at $2n^*$; $\\le$: reached already at $0.36n^*$.' : '') + ' $n^*_\\infty$ uses $\\mathcal{I}$ ($n\\to\\infty$); the primary $n^*$ is the smallest $n$ with $n\\Delta^2\\mathcal{I}^{(n)}(n)\\ge\\lambda_{\\mathrm{req}}$ (exact finite-$n$ information; equal for Type-I and random censoring).'
    };
  }

  // power lost when the realised sample falls below the plan n* (same layout as Python's degradation table, plus theory)
  function degradation(D, R, Sh, p, prog) {
    const sk = p.schemes[0], b = p.betas[0], sc = { kind: sk, beta: b }, j = p.j, d = p.delta, rows = [], bold = [];
    const nPlan = C.requiredNExact(D, R, Sh, sk, b, p.target, p.alpha, d, j, p.infoAt), fracs = [1.0, 0.75, 0.5, 0.33];
    // round half to even, as Python's round(): the same n as the Python table (321*0.5 -> 160)
    const rnd = x => { const r = Math.round(x); return Math.abs(x - Math.trunc(x)) === 0.5 ? 2 * Math.round(x / 2) : r; };
    const W = fracs.reduce((a, x) => a + Math.max(rnd(nPlan * x), 5), 0); let w = 0, pPlan = null, half = null, planSe = 0;
    for (const fr of fracs) {
      const n = Math.max(rnd(nPlan * fr), 5), s = C.mcSummary(D, R, Sh, n, sc, p.alpha, j, d, p.R, p.seed);
      const exN = sk === 'type2' || sk === 'hybrid';   // same information as n_plan: exact ℐ⁽ⁿ⁾
      const th = exN ? C.ncx2sf(C.critChi2(1, p.alpha), 1, n * d * d * C.theorInfoN(D, R, Sh, n, sc, j, d, p.infoAt)) : C.theorPowerAlt(D, R, Sh, n, sc, p.alpha, j, d, p.infoAt).power;
      if (pPlan === null) { pPlan = s.power; planSe = s.power_se; } if (Math.abs(fr - 0.5) < 1e-9) half = s.power;
      const dd = s.power - pPlan;
      rows.push([String(n), Math.round(100 * fr) + '%', f(s.E_events, 0), `${f(s.power)} (${f(s.power_se)})`, f(th), fr === 1 ? '--' : sg(100 * dd, 0) + ' пп']);
      bold.push([0, 0, 0, s.power < p.target - 2 * s.power_se, 0, 0]); prog(w += n, W);
    }
    const m = half !== null && pPlan > p.alpha && half >= p.alpha ? (half - p.alpha) / (pPlan - p.alpha) : null;
    const planLow = pPlan < p.target - 2 * planSe;
    return {
      facts: { label: D.label, nPlan, pPlan, half, margin: m, scheme: sk, beta: b, planLow, family: D.name, infoAt: p.infoAt, delta: d, target: p.target, alpha: p.alpha, j },
      label: `tab:degradation_${D.name}`, colspec: 'rlrrrr',
      header: [H('n факт.', '$n$ actual'), H('доля плана', 'frac.\\ of plan'), H('E[D]', '$E[D]$'), H('Мощность эмп. (MCSE)', 'Power (MCSE)'), H('Мощность теор.', 'Power Theor.'), H('Δ к мощности при n_plan', '$\\Delta$ vs power at $n_{\\mathrm{plan}}$')],
      rows, bold,
      title: `Потеря мощности при недоборе выборки: план n*=${nPlan} для ${Math.round(100 * p.target)}% (${D.label}${shTxt(D, Sh)}, ${SL[sk]}, β=${b}, Δ=${Math.round(100 * p.rel)}%, R=${p.R}).`,
      titleTex: `Power degradation when the realised sample falls below the plan ($n_{\\mathrm{plan}}=${nPlan}$, ${D.name}, ${SL[sk]}, $\\beta=${b}$, $\\Delta=${+d.toPrecision(6)}$, $R=${p.R}$).`,
      foot: 'Прямой ответ на вопрос «стоит ли начинать с урезанным бюджетом». ' + (m !== null ? `При половине плана (P½ − α)/(P_plan − α) = ${f(m, 2)}: запас мощности над α составляет ${Math.round(100 * m)}% от запаса при n_plan. ` : (half !== null && half < p.alpha ? `При половине плана мощность ${f(half)} не выше α = ${p.alpha}: начинать с таким бюджетом бессмысленно. ` : '')) + 'План n_plan — n* по точной ℐ⁽ⁿ⁾ (как в таблице «Требуемый объём n*»). ' +
        (planLow ? `Внимание: уже при n_plan эмпирическая мощность ${f(pPlan)} ниже цели ${p.target} больше чем на 2 MCSE (асимптотический n* занижен; см. «Требуемый объём n*»). ` : '') +
        'Последний столбец — разность с эмпирической мощностью при n_plan, а не с целью. Мощность эмп. безусловная (все R повторений). Мощность теор. — нецентральное χ², ℐ ' + CONV(p.infoAt) + ((sk === 'type2' || sk === 'hybrid') ? '; у Type-II и Hybrid — с точной ℐ⁽ⁿ⁾ при каждом n, той же, что даёт n_plan' : '; у этой схемы ℐ⁽ⁿ⁾ = ℐ') + '. Выделено: эмпирическая мощность ниже цели ' + p.target + ' больше чем на 2 MCSE.',
      footTex: 'Direct answer to ``is it worth starting with a reduced budget?\'\'.' + (m !== null ? ` At half the planned sample the power margin above $\\alpha$ is $${Math.round(100 * m)}\\%$ of the planned one.` : '')
    };
  }

  // Practical recommendations (navigation guide). Answers are DERIVED from facts of built tables:
  // first the tables built in this session (p.session), otherwise the reference set exported by
  // `gen_tables.py all` (p.refFacts: dissertation settings, R=4000) - the same rules as Python.
  const TN = { power: 'Мощность по схемам', tests: 'Три критерия', opinfo: 'Операционная информация', biassd: 'Смещение / СКО / покрытие',
    samplesize: 'Требуемый объём n*', convergence: 'Сходимость χ²', degradation: 'Деградация мощности' };
  function recommendations(D, R, Sh, p, prog) {
    const ses = p.session || [], ref = p.refFacts || [];
    // own facts that cannot answer the question (e.g. power without Random) fall back to the reference
    const usable = { power: x => x.facts.gains && x.facts.gains.length, opinfo: x => x.facts.random_rel };
    // sample size and degradation answers are numbers for ONE setting (family, scheme, convention, Δ, target, α,
    // cause, β): a reference fact is used only if it was computed for the current settings, otherwise the row
    // asks to build the table (an n* for another scheme/convention would be a wrong answer, not a fallback)
    const near = (a, b) => a != null && b != null && Math.abs(a - b) <= 1e-9 * Math.max(1, Math.abs(b));
    const sameSet = x => { const F = x.facts; if (F.family == null) return false;
      const ok = F.family === D.name && F.scheme === p.schemes[0] && F.infoAt === p.infoAt && near(F.delta, p.delta) &&
        near(F.target, p.target) && near(F.alpha, p.alpha) && F.j === p.j;
      return ok && (x.type === 'degradation' ? near(F.beta, p.betas[0]) : (F.betas || []).some(b => p.betas.some(c => near(b, c)))); };   // n* is per β: shown for the common β only
    const strict = { samplesize: true, degradation: true }, refMiss = {};
    const pick = t => { const s = ses.filter(x => x.type === t && (!usable[t] || usable[t](x))); if (s.length) return s.map(x => Object.assign({ own: true }, x));
      let r = ref.filter(x => x.type === t); if (strict[t]) { const m = r.filter(sameSet); if (r.length && !m.length) refMiss[t] = r[0]; r = m; }
      return r.map(x => Object.assign({ own: false }, x)); };
    const missRow = (t, q) => { const F = refMiss[t] && refMiss[t].facts; if (!F) return;
      add(q, (F.family == null ? 'В эталоне не записано, для каких настроек он посчитан' : `Эталон посчитан для других настроек (${F.family}, ${SL[F.scheme] || F.scheme}, ℐ ${F.infoAt === 'null' ? 'в θ₀' : 'в θ₁'}, Δ=${F.delta}, цель ${F.target}, ${t === 'degradation' ? 'β=' + F.beta : 'β=' + (F.betas || []).join('/')})`) + `, поэтому его числа здесь не показаны: постройте таблицу «${TN[t]}» с вашими настройками.`, `«${TN[t]}» — нужен ваш расчёт`, null); };
    const src = (x, extra) => `«${TN[x.type]}»${extra ? ', ' + extra : ''} — ${x.own ? 'ваш расчёт' + (x.params ? ' (' + x.params + ')' : '') : 'эталон диссертации (Python, R=' + (p.refR || 4000) + ')'}`;
    const pp = v => (v >= 0 ? '+' : '') + Math.round(100 * v);
    const rows = [], own = [];
    const add = (q, a, s, x) => { rows.push([q, a, s]); own.push(!!(x && x.own)); };
    for (const x of pick('power')) {
      const g = x.facts.gains; if (!g || !g.length) continue;
      const nmin = Math.min(...g.map(r => r[0])), sm = g.filter(r => r[0] === nmin);
      const rng = k => { const v = sm.map(r => r[k]); const lo = Math.min(...v), hi = Math.max(...v); return Math.round(100 * lo) === Math.round(100 * hi) ? pp(lo) : `${pp(lo)}…${pp(hi)}`; };
      const parts = [['Type-I', 2], ['Random', 3]].map(([nm, k]) => [nm, sm.reduce((a, r) => a + r[k], 0) / sm.length, rng(k)]);
      const better = parts.filter(q => q[1] > 0.01), worse = parts.filter(q => q[1] < -0.01);
      let a;
      if (better.length) a = better.map(q => `${q[0]} (${q[2]} пп)`).join('; ') + ` против Type-II при n=${nmin}, β<1` + (worse.length ? '; хуже: ' + worse.map(q => `${q[0]} (${q[2]} пп)`).join(', ') : '');
      else if (worse.length) a = `Type-II / Hybrid; ` + parts.map(q => `${q[0]} ${q[2]} пп`).join(', ') + ` при n=${nmin}`;
      else a = `Существенной разницы нет при n=${nmin} (в пределах 1 пп)`;
      add(`Какая схема даёт больше мощности при малом n (${x.facts.label})?`, a, src(x, `n=${nmin}`), x);
    }
    for (const x of pick('convergence')) {
      const th = x.facts.thresholds, t = k => th[k] || th[String(k)];
      const part = tol => { const h = t(tol); return h ? `E[D] ≥ ${Math.round(h.E)} (в пределах ${Math.round(100 * tol)}%)` : `не достигает ${Math.round(100 * tol)}% в диапазоне`; };
      add(`С какого числа событий формула мощности надёжна (${x.facts.label})?`, `${part(0.05)}; ${part(0.03)}. Порог — в событиях, а не в n.`, src(x), x);
    }
    for (const x of pick('opinfo')) {
      const rr = x.facts.random_rel; if (!rr) continue;
      const big = rr.filter(([, v]) => Math.abs(v) >= 0.01);
      add(`Совпадает ли Random с Type-I/II (${x.facts.label})?`, big.length ? 'Нет: ℐ₁₁ отличается на ' + big.map(([b, v]) => `${pp(v)}% (β=${b})`).join(', ') + ' — модель не без памяти' :
        'Да: модель без памяти, ℐ₁₁ совпадает', src(x), x);
    }
    const hy = pick('opinfo').flatMap(x => (x.facts.hybrid || []).map(([, r]) => [x, r]));
    if (hy.length) {
      const lo = Math.min(...hy.map(h => h[1])), hi = Math.max(...hy.map(h => h[1]));
      const hn = pick('opinfo').flatMap(x => (x.facts.hybrid_n || []).map(([, r]) => r));
      add('Когда Hybrid отклоняется от теории n→∞?', `При β<1 и малом n: эмпир./теор.(n→∞) ℐ₁₁ ≈ ${lo.toFixed(2)}–${hi.toFixed(2)}: время остановки τₙ случайно (см. P(T₀) в таблице мощности)` +
        (hn.length ? `; точная конечновыборочная ℐ⁽ⁿ⁾ даёт эмпир./точн. ${Math.min(...hn).toFixed(3)}–${Math.max(...hn).toFixed(3)}` : ''), src(hy[0][0]), hy[0][0]);
    }
    const bs = pick('biassd');
    if (bs.length) {
      const fl = bs.flatMap(x => x.facts.flagged.map(q => `${x.facts.label ? x.facts.label + ' ' : ''}${q.param} (${(q.dev >= 0 ? '+' : '') + q.dev.toFixed(1)}σ)`));
      add('Откалиброван ли 95% ДИ Вальда?', `Да при n=${bs[0].facts.n}` + (fl.length ? ', кроме: ' + fl.join(', ') : ''), src(bs[0]), bs[0]);
    }
    for (const x of pick('tests')) {
      const nm = ['Вальд', 'ОП', 'Рао'], sd = x.facts.sizeDev, pd = x.facts.powDev;
      const bi = sd.indexOf(Math.min(...sd)), bp = pd.indexOf(Math.min(...pd));
      add(`Какой критерий выбрать: Вальд, ОП или Рао (${x.facts.label})?`, `Размер ближе всего к α у ${nm[bi]} (среднее |размер−α|: ${sd.map((v, i) => nm[i] + ' ' + v.toFixed(3)).join(', ')}); ` +
        `мощность ближе всего к теории ℐ(θ₁) у ${nm[bp]} (${pd.map((v, i) => nm[i] + ' ' + v.toFixed(3)).join(', ')}). Предел у всех общий.`, src(x), x);
    }
    for (const x of pick('samplesize')) {
      const r = x.facts.ratio;
      add(`Сколько наблюдений нужно для ${Math.round(100 * (x.facts.target || 0.8))}% мощности (${x.facts.label})?`,
        (x.facts.nExact ? (x.facts.betas && x.facts.betas.length === x.facts.nExact.length ? 'n* = ' + x.facts.betas.map((b, i) => [b, x.facts.nExact[i]]).filter(([b]) => x.own || p.betas.some(c => near(b, c))).map(([b, v]) => `${v} (β=${b})`).join(', ') + ', точная ℐ⁽ⁿ⁾; ' : `n* = ${x.facts.nExact.join(' / ')} (по β, точная ℐ⁽ⁿ⁾); `) : '') + (r != null ? `≈ ${r.toFixed(2)}·n* (конечная выборка${x.facts.edges && x.facts.edges.length ? ', для части β — граница сетки' : ''}); ` : '') + (x.facts.invariant ? 'планируйте по событиям: E[D]* не зависит от β, затем делите на ожидаемую долю отказов' : 'E[D]* зависит от β для этой модели: планируйте события для своей β'),
        src(x, TN[x.type] && x.facts.scheme ? SL[x.facts.scheme] : ''), x);
    }
    missRow('samplesize', `Сколько наблюдений нужно для ${Math.round(100 * p.target)}% мощности (${D.label})?`);
    for (const x of pick('degradation')) {
      const F = x.facts;
      add(`Что будет при недоборе выборки (${F.label})?`, `План n*=${F.nPlan} даёт мощность ${f(F.pPlan)}` + (F.half != null ? `; при половине плана — ${f(F.half)}` : '') +
        (F.margin != null ? ` (запас над α ${Math.round(100 * F.margin)}% от планового)` : '') + '. Начинать с урезанным бюджетом стоит, только если такая мощность приемлема.', src(x, `${SL[F.scheme]}, β=${F.beta}`), x);
    }
    missRow('degradation', `Что будет при недоборе выборки (${D.label})?`);
    const co = (ses.some(x => x.type === 'power' && x.facts.coincide != null) ? ses.filter(x => x.type === 'power').map(x => Object.assign({ own: true }, x)) : ref.filter(x => x.type === 'power').map(x => Object.assign({ own: false }, x))).filter(x => x.facts.coincide != null);
    if (co.length) add('Совпадают ли схемы при β=1?', co.every(x => x.facts.coincide) ? 'Да: цензурирования нет (проверка согласованности)' : 'Нет — проверьте дизайн: без цензурирования схемы должны совпадать', src(co[0]), co[0]);
    // navigation: where to start
    add('С чего начать?', 'Выберите схему по первой строке; цель по мощности → «Требуемый объём n*» (затем «Деградация мощности», если бюджет меньше); надёжность формулы → «Сходимость χ²»; причины различий схем → «Операционная информация»; калибровка ДИ → «Смещение / СКО / покрытие»; выбор статистики → «Три критерия».', 'навигация', null);
    prog(1, 1);
    const nOwn = own.filter(Boolean).length;
    return {
      label: 'tab:recommendations', colspec: 'p{4.6cm}p{7.4cm}p{3.2cm}',
      header: [H('Вопрос', 'Question'), H('Ответ', 'Answer'), H('Источник', 'Source')],
      rows, bold: rows.map((r, i) => [0, 0, own[i]]),
      title: `Практические рекомендации: ответы выводятся из построенных таблиц (${nOwn ? nOwn + ' из ваших расчётов, остальные из эталона' : 'пока из эталона диссертации'}).`,
      titleTex: 'Practical recommendations distilled from the validation tables.',
      foot: 'Ответы <b>вычисляются</b> по тем же правилам, что в Python (<code>recommendations_table</code>): из таблиц, построенных в этом сеансе для текущего распределения (выделены в столбце «Источник»), а где таблица ещё не построена — из эталонного комплекта диссертации (<code>gen_tables.py all</code>, R=' + (p.refR || 4000) + '). Постройте нужную таблицу или нажмите «Построить весь комплект», чтобы все ответы относились к вашим параметрам.',
      footTex: 'Answers are derived from the facts of the built tables (same rules as the Python package).'
    };
  }

  function convergence(D, R, Sh, p, prog) {
    const sk = p.schemes[0], b = p.betas[0], sc = { kind: sk, beta: b }, j = p.j, rows = [], bold = [], cr = []; let w = 0; const W = sumN(p.ns, 1);
    for (const n of p.ns) {
      const s = C.mcSummary(D, R, Sh, n, sc, p.alpha, j, p.delta, p.R, p.seed);
      const th = C.theorPowerAlt(D, R, Sh, n, sc, p.alpha, j, p.delta, p.infoAt).power, dd = s.power - th;
      rows.push([String(n), f(s.E_events, 0), `${f(s.power)} (${f(s.power_se)})`, f(th), sg(dd), sg(100 * dd / th, 0) + '%', f(s.beta_ach_h1, 2), pb(s)]);
      bold.push([0, 0, 0, 0, Math.abs(dd) > 2 * s.power_se, 0, 0, isFinite(s.p_bind_h1) && s.p_bind_h1 > 0.5]); prog(w += n, W);
      cr.push({ n, E: s.E_events, rel: th > 0 ? dd / th : 0 });
    }
    // reliability thresholds: smallest n from which |rel. err.| stays within tol (same rule as Python)
    const thr = {};
    for (const tol of [0.05, 0.03]) { thr[tol] = null; for (let q = 0; q < cr.length; q++) if (cr.slice(q).every(r => Math.abs(r.rel) <= tol + 5e-4)) { thr[tol] = cr[q]; break; } }
    return {
      facts: { label: D.label, thresholds: thr, beta: b },
      label: `tab:convergence_${D.name}`, colspec: 'rrrrrrrr',
      header: [H('n', '$n$'), H('E[D]', '$E[D]$'), H('Мощн. эмп. (MCSE)', 'Emp. power (MCSE)'), H('Мощн. теор.', 'Theor. power'), H('Δ', '$\\Delta$'), H('Отн. ошибка', 'Rel. err.'), ...DIAG_H],
      rows, bold,
      title: `Сходимость нецентрального χ²-приближения мощности с ростом n (${D.label}, ${SL[sk]}, β=${b}, Δ=${Math.round(100 * p.rel)}%, R=${p.R}).`,
      titleTex: `Convergence of the noncentral-$\\chi^2$ power approximation with $n$ (${D.name}, ${SL[sk]}, $\\beta=${b}$, $\\Delta=${+p.delta.toPrecision(6)}$, $R=${p.R}$).`,
      foot: 'Порог надёжности формулы указывайте в событиях E[D], а не в n. Выделено: |Δ| > 2·MCSE.' + DIAG_FOOT,
      footTex: '\\textbf{Bold} $\\Delta$: empirical and theoretical power differ by $>2\\,$MCSE. Reliability thresholds are in events, not $n$.' + DIAG_TEX
    };
  }

  function critical(D, R, Sh, p, prog) {
    const rows = [];
    for (const q of [1, 2, 3]) for (const a of [0.10, 0.05, 0.01]) rows.push([String(q), f(a, 2), f(C.zcrit(a, false)), f(C.zcrit(a, true)), f(C.critChi2(q, a))]);
    prog(1, 1);
    return {
      label: 'tab:critical_points', colspec: 'llrrr',
      header: [H('p', '$p$'), H('α', '$\\alpha$'), H('z₁₋α', '$z_{1-\\alpha}$'), H('z₁₋α/₂', '$z_{1-\\alpha/2}$'), H('χ²ₚ,₁₋α', '$\\chi^2_{p,1-\\alpha}$')],
      rows, bold: rows.map(() => [0, 0, 0, 0, 0]),
      title: 'Критические точки: квантили z и центрального χ²ₚ,₁₋α (от распределения не зависят).',
      titleTex: 'Critical points of the test criteria: normal quantiles $z$ and the central $\\chi^2_{p,1-\\alpha}$.',
      foot: 'При p=1 двусторонний критерий Вальда на α=0.05 использует χ²=3.841, т.е. |z|>1.960.',
      footTex: 'For $p=1$ the two-sided Wald test at $\\alpha=0.05$ uses $\\chi^2_{1,0.95}=3.841$ ($1.960^2$).'
    };
  }

  function noncentral(D, R, Sh, p, prog) {
    const rows = [];
    for (const l of [1, 2, 5, 10]) rows.push([f(l, 1), ...[1, 2, 3].map(q => f(C.ncx2ppf(0.95, q, l)))]);
    prog(1, 1);
    return {
      label: 'tab:noncentral', colspec: 'lrrr',
      header: [H('λ*', '$\\lambda^*$'), H('p=1', '$p=1$'), H('p=2', '$p=2$'), H('p=3', '$p=3$')],
      rows, bold: rows.map(() => [0, 0, 0, 0]),
      title: '0.95-квантили нецентрального χ²ₚ(λ*) (от распределения не зависят).',
      titleTex: '$0.95$-quantiles of the noncentral $\\chi^2_p(\\lambda^*)$ distribution.',
      foot: 'Это квантили распределения при альтернативе, а не пороги критерия.',
      footTex: 'Quantiles of the \\emph{alternative} distribution, not test thresholds.'
    };
  }
  const BUILD = { power, tests, opinfo, biassd, samplesize, convergence, degradation, recommendations, critical, noncentral };
  // runs a builder and, on failure, says at which stage (engine call and its scheme / beta / n) it failed
  function runStaged(type, D, R, Sh, p, prog) {
    const names = ['mcSummary', 'mcPower', 'mcDesign', 'theorPowerAlt', 'opInfo', 'requiredN'], orig = {}; let stage = 'подготовка таблицы';
    const desc = (nm, a) => { const sc = a.find(x => x && typeof x === 'object' && x.kind && !Array.isArray(x)); const n = typeof a[3] === 'number' ? a[3] : null;
      return nm + (sc ? ` (схема ${SL[sc.kind] || sc.kind}, β=${sc.beta}${n ? ', n=' + n : ''})` : typeof a[3] === 'string' ? ` (схема ${SL[a[3]] || a[3]}, β=${a[4]})` : ''); };
    names.forEach(nm => { orig[nm] = C[nm]; C[nm] = function () { const prev = stage; stage = desc(nm, [...arguments]); const r = orig[nm].apply(this, arguments); stage = prev; return r; }; });
    try { return BUILD[type](D, R, Sh, p, prog); }
    catch (e) { const err = new Error(`этап: ${stage}: ${e && e.message || e}`); err.stage = stage; throw err; }
    finally { names.forEach(nm => { C[nm] = orig[nm]; }); }
  }

  function toLatex(T) {
    // Unicode math in cell text -> LaTeX (Cyrillic text itself needs T2A + babel, see the all-tables export)
    const UM = [[/ℐ([₁₂₃₄₅₆₇₈₉])\1/g, (m, d) => { const k = '₀₁₂₃₄₅₆₇₈₉'.indexOf(d); return `$\\mathcal{I}_{${k}${k}}$`; }], [/ℐ\(θ₁\)/g, '$\\mathcal{I}(\\theta_1)$'], [/ℐ\(θ₀\)/g, '$\\mathcal{I}(\\theta_0)$'], [/ℐ/g, '$\\mathcal{I}$'],
      [/⁽ⁿ⁾/g, '$^{(n)}$'], [/τₙ/g, '$\\tau_n$'], [/∞/g, '$\\infty$'], [/β̂/g, '$\\hat\\beta$'], [/β/g, '$\\beta$'], [/α/g, '$\\alpha$'], [/θ₁/g, '$\\theta_1$'], [/θ₀/g, '$\\theta_0$'], [/χ²/g, '$\\chi^2$'], [/T₀/g, '$T_0$'],
      [/E\[D\]\*/g, '$E[D]^*$'], [/n\*/g, '$n^*$'], [/≈/g, '$\\approx$'], [/≥/g, '$\\ge$'], [/≤/g, '$\\le$'], [/→/g, '$\\to$'], [/·/g, '$\\cdot$'],
      [/−/g, '-'], [/—/g, '---'], [/–/g, '--'], [/…/g, '\\ldots{}'], [/σ/g, '$\\sigma$'], [/×/g, '$\\times$'], [/₁/g, '$_1$'], [/₂/g, '$_2$'], [/\|/g, '$|$']];
    const esc = s => UM.reduce((t, [re, r]) => t.replace(re, r), String(s).replace(/%/g, '\\%').replace(/&/g, '\\&').replace(/_/g, '\\_'));
    let o = '\\begin{table}[htbp]\n\\centering\n\\caption{' + T.titleTex + '}\n\\label{' + T.label + '}\n\\small\n\\begin{tabular}{' + T.colspec + '}\n\\toprule\n';
    o += T.header.map(h => h.t).join(' & ') + ' \\\\\n\\midrule\n';
    T.rows.forEach((r, i) => { o += r.map((c, k) => T.bold[i][k] ? '\\textbf{' + esc(c) + '}' : esc(c)).join(' & ') + ' \\\\\n'; });
    o += '\\bottomrule\n\\end{tabular}\n\\\\[4pt]\n{\\small ' + T.footTex + '}\n\\end{table}\n';
    return o;
  }
  function toCSV(T) {
    const q = s => /[",\n]/.test(s) ? '"' + String(s).replace(/"/g, '""') + '"' : s;
    return [q(T.title), T.header.map(h => q(h.h)).join(','), ...T.rows.map((r, i) => r.map((c, k) => q(c + (T.bold[i][k] ? '*' : ''))).join(',')), '', q(T.foot)].join('\n') + '\n';
  }
  return { BUILD, runStaged, toLatex, toCSV, SL, TN };
})(CRT);
if (typeof module !== 'undefined') module.exports = { CRT, CRTT };
