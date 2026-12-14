"""Reproduce Figures 1-3 and the graphical abstract of the MethodsX article.

    python paper/reproduce_figures.py

Requires numpy, scipy, matplotlib. Takes about one minute.
Output in paper/figures/: vector PDF, 600-dpi TIFF (RGB, LZW) and 300-dpi PNG of each figure, and figdata.json.
"""
import os, sys, json
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
from scipy import stats, optimize
from censtables import core as C, tables as T
OUT = os.path.join(HERE, "figures"); os.makedirs(OUT, exist_ok=True); os.chdir(OUT)

d = {}
# Fig. 2: exact / asymptotic information, Weibull rates (1.0, 0.5), shapes (1.5, 0.7), cause 1
rates, shapes = [1.0, 0.5], [1.5, 0.7]
ns = sorted(set(int(round(x)) for x in np.geomspace(20, 1000, 45)) | {50, 200})
d["ns_f"] = ns
for kind in ("type2", "hybrid"):
    for b in (0.5, 0.75):
        sc = C.Scheme(kind, b); I = C.operational_information("weibull", rates, shapes, sc)
        d[f"f_{kind}_{b}"] = [C.operational_information_n("weibull", rates, shapes, sc, n) / I for n in ns]
# Fig. 3: g(m) near n*, Weibull shapes (1.5, 1.0), Type-II, beta = 0.1, delta = 0.35, information at theta_0
rates2, shapes2 = [1.0, 0.5], [1.5, 1.0]; sc = C.Scheme("type2", 0.1); delta = 0.35
c = C.crit_chi2(1, 0.05)
d["lam_req"] = optimize.brentq(lambda lm: stats.ncx2.sf(c, df=1, nc=lm) - 0.8, 0, 200)
d["ms"] = list(range(1530, 1590))
d["g"] = [m * delta**2 * C.information_n_fixed_alt("weibull", rates2, shapes2, m, sc, 0, delta, "null") for m in d["ms"]]
print("n* exact =", T.required_n_exact("weibull", rates2, shapes2, "type2", 0.1, info_at="null"),
      " n* first-order =", T.required_n("weibull", rates2, shapes2, "type2", 0.1, info_at="null"))
json.dump(d, open("figdata.json", "w"))

# ---------------------------------------------------------------- plotting (publication style)
# ---- publication style: Okabe-Ito palette, Arial-metric sans font, Nature column widths
import json, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, matplotlib.ticker as mt
from matplotlib.patches import FancyBboxPatch, Circle
try: d
except NameError: d = json.load(open("figdata.json"))
MM = 1 / 25.4
OI = dict(black="#000000", orange="#E69F00", sky="#56B4E9", green="#009E73",
          blue="#0072B2", verm="#D55E00", purple="#CC79A7", grey="#7f7f7f")
plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
    "mathtext.fontset": "custom", "mathtext.rm": "Liberation Sans", "mathtext.it": "Liberation Sans:italic",
    "mathtext.bf": "Liberation Sans:bold", "mathtext.cal": "cmsy10",
    "font.size": 7, "axes.labelsize": 7, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 6.5,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.minor.width": 0.4, "ytick.minor.width": 0.4, "xtick.major.size": 3, "ytick.major.size": 3,
    "xtick.minor.size": 1.8, "ytick.minor.size": 1.8, "xtick.direction": "out", "ytick.direction": "out",
    "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 1.0,
    "legend.frameon": False, "legend.handlelength": 1.6, "legend.borderaxespad": 0.2,
    "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 600, "figure.dpi": 150})

def rgb_tif(path):
    """matplotlib writes RGBA TIFF; journals expect RGB without an alpha channel"""
    from PIL import Image
    im = Image.open(path); im.load(); dpi = im.info.get("dpi", (600, 600))
    im.convert("RGB").save(path, compression="tiff_lzw", dpi=dpi)

def save(fig, stem):
    fig.savefig(stem + ".pdf"); fig.savefig(stem + ".tif", dpi=600, pil_kwargs={"compression": "tiff_lzw"})
    rgb_tif(stem + ".tif"); fig.savefig(stem + ".png", dpi=300); plt.close(fig)

def panel(ax, s): ax.text(-0.16, 1.04, s, transform=ax.transAxes, fontsize=8, fontweight="bold", va="bottom")

# ---------------- Fig. 2: two panels (a hybrid, b Type-II), double column 183 mm
mc = {("hybrid", 0.5): [0.921, 0.962], ("hybrid", 0.75): [0.965, 0.978],   # check F, validation_log.txt
      ("type2", 0.5): [1.002, 1.001], ("type2", 0.75): [1.019, 1.000]}
fig, axs = plt.subplots(1, 2, figsize=(183 * MM, 62 * MM), sharey=False)
for ax, kind, ttl, lab in zip(axs, ("hybrid", "type2"), ("Hybrid censoring", "Type-II censoring"), "ab"):
    ax.axhline(1, color=OI["grey"], lw=0.6, ls=(0, (3, 2)), zorder=1)
    for b, c, m in ((0.5, OI["blue"], "o"), (0.75, OI["verm"], "s")):
        ax.plot(d["ns_f"], d[f"f_{kind}_{b}"], ls="none", marker=m, ms=2.6, mfc=c, mec=c, mew=0, zorder=3,
                label=f"Exact, β = {b}")
        ax.plot([50, 200], mc[(kind, b)], ls="none", marker="D", ms=5, mfc="none", mec=c, mew=0.9, zorder=4,
                label=f"Monte-Carlo, β = {b}")
    ax.set_xscale("log"); ax.set_xlim(18, 1100)
    ax.xaxis.set_major_locator(mt.FixedLocator([20, 50, 100, 200, 500, 1000]))
    ax.xaxis.set_major_formatter(mt.FixedFormatter(["20", "50", "100", "200", "500", "1000"]))
    ax.xaxis.set_minor_formatter(mt.NullFormatter())
    ax.set_xlabel("Sample size, $n$"); ax.set_title(ttl, fontsize=7, loc="left", pad=3)
    panel(ax, lab)
axs[0].set_ylim(0.875, 1.005); axs[1].set_ylim(0.99, 1.065)
axs[0].set_ylabel(r"Information ratio, $I^{(n)}_{11}/I_{11}$")
axs[0].legend(loc="lower right", ncol=2, columnspacing=1.0)
fig.tight_layout(w_pad=3); save(fig, "fig2_exact_information")

# ---------------- Fig. 3: single column 89 mm
ms = d["ms"]; g = [x - d["lam_req"] for x in d["g"]]
fig, ax = plt.subplots(figsize=(89 * MM, 60 * MM))
ax.axhline(0, color=OI["grey"], lw=0.6, ls=(0, (3, 2)))
ax.plot(ms, g, color=OI["black"], lw=0.9, drawstyle="steps-mid", zorder=3)
neg = [(m, v) for m, v in zip(ms, g) if v < 0]
ax.plot([m for m, _ in neg], [v for _, v in neg], ls="none", marker="o", ms=2.4, color=OI["verm"], zorder=4,
        label=r"$g(m)<\lambda_{\mathrm{req}}$ (power < 0.80)")
ann = [(1551, "First crossing, $m$ = 1551", (1531, 0.075)), (1560, "Dip below, $m$ = 1560", (1563, -0.06)),
       (1561, "Stable $n^*$ = 1561", (1563, 0.13))]
for m, txt, xy in ann:
    ax.annotate(txt, (m, g[ms.index(m)]), xytext=xy, fontsize=6.3,
                arrowprops=dict(arrowstyle="-", color=OI["grey"], lw=0.5, shrinkA=1, shrinkB=1.5))
ax.set_xlabel("Sample size, $m$"); ax.set_ylabel(r"$g(m)-\lambda_{\mathrm{req}}$")
ax.set_xlim(1528, 1590); ax.legend(loc="upper left")
fig.tight_layout(); save(fig, "fig3_stable_threshold")

# ---------------- Fig. 1 / graphical abstract: workflow
STEPS = [("Input", "Cause-specific\nhazard $\\lambda_j(t;\\,a_j,s_j)$,\none function"),
         ("Design", "Type-I, Type-II,\nhybrid or random\ncensoring at equal\nfailure fraction $\\beta$"),
         ("Information", "Asymptotic $I_{jj}$\nand exact finite-$n$\n$I^{(n)}_{jj}$ (random\nstopping time)"),
         ("Power", "$\\lambda^*=n\\Delta^2I$,\nnoncentral $\\chi^2$;\nWald, LR, score\nby Monte-Carlo"),
         ("Sample size", "Stable $n^*$,\nexpected events,\npower loss\nwhen $n<n^*$")]
def workflow(stem, w_mm, h_mm, fs):
    """strict monochrome flow diagram: square thin grey frames, black text, one muted accent rule"""
    fig = plt.figure(figsize=(w_mm * MM, h_mm * MM)); ax = fig.add_axes([0, 0, 1, 1])
    H = 100 * h_mm / w_mm; ax.set_xlim(0, 100); ax.set_ylim(0, H); ax.axis("off")
    n = len(STEPS); gap = 3.0; bw = (100 - 2 - gap * (n - 1)) / n
    top, bot = H - 2, H * 0.30
    INKG = "#333333"; RULE = "#9a9a9a"
    for i, (t, b) in enumerate(STEPS):
        x = 1 + i * (bw + gap)
        ax.add_patch(plt.Rectangle((x, bot), bw, top - bot, fc="white", ec=INKG, lw=0.5))
        ty = top - 4.2
        ax.text(x + bw / 2, ty, f"{i + 1}. {t}", ha="center", va="center", fontsize=fs, fontweight="bold", color="black")
        ax.plot([x + 2, x + bw - 2], [ty - 3.2] * 2, color=(OI["blue"] if i == 2 else RULE),
                lw=(0.9 if i == 2 else 0.4), solid_capstyle="butt")
        ax.text(x + bw / 2, (ty - 3.2 + bot) / 2, b, ha="center", va="center", fontsize=fs, linespacing=1.35, color="black")
        if i < n - 1:
            ax.annotate("", (x + bw + gap - 0.3, (top + bot) / 2), (x + bw + 0.3, (top + bot) / 2),
                        arrowprops=dict(arrowstyle="-|>", color=INKG, lw=0.5, mutation_scale=5))
    ax.plot([1, 99], [bot * 0.80] * 2, color=RULE, lw=0.4)
    ax.text(50, bot * 0.55, "censtables: Python package and dependency-free browser engine; LaTeX and CSV tables",
            ha="center", va="center", fontsize=fs, color="black")
    ax.text(50, bot * 0.22, "Validated against SciPy, mpmath (25–30 digits) and Monte-Carlo; "
            "Python and JavaScript agree to 4 × 10$^{-13}$", ha="center", va="center", fontsize=fs, color="#444444")
    save(fig, stem)
workflow("fig1_workflow", 183, 60, 7.5)

# ---------------------------------------------------------------- graphical abstract (Elsevier 2.5:1)
# Graphical abstract, Elsevier format: landscape 2.5:1, legible at 200 px height, Arial, one concept
import json, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, matplotlib.ticker as mt
try: d
except NameError: d = json.load(open("figdata.json"))
MM = 1 / 25.4; BLUE = "#0072B2"; INK = "#222222"; GREY = "#8c8c8c"
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans"],
    "mathtext.fontset": "custom", "mathtext.rm": "Liberation Sans", "mathtext.it": "Liberation Sans:italic",
    "mathtext.bf": "Liberation Sans:bold", "font.size": 8.5, "axes.linewidth": 0.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.minor.width": 0.4,
    "xtick.direction": "out", "ytick.direction": "out", "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
    "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})
W, H = 132.8, 53.1                                   # mm, ratio 2.5:1 (Elsevier 1328 x 531 px)
fig = plt.figure(figsize=(W * MM, H * MM))
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")
# left: three-step pipeline, read left to right
steps = [("Hazard", "$\\lambda_j(t;\\,a_j,s_j)$\nfor each cause"),
         ("Information", "asymptotic $I$,\nexact $I^{(n)}$"),
         ("Design", "power and\nstable $n^*$")]
bw, bh, x0, gap, y0 = 20, 22, 3, 5, 17
for i, (t, b) in enumerate(steps):
    x = x0 + i * (bw + gap)
    ax.add_patch(plt.Rectangle((x, y0), bw, bh, fc="white", ec=(BLUE if i == 1 else INK), lw=(1.0 if i == 1 else 0.6)))
    ax.text(x + bw / 2, y0 + bh - 5, t, ha="center", va="center", fontsize=9, fontweight="bold", color=INK)
    ax.text(x + bw / 2, y0 + bh / 2 - 3.2, b, ha="center", va="center", fontsize=8, linespacing=1.3, color=INK)
    if i < 2:
        ax.annotate("", (x + bw + gap - 0.6, y0 + bh / 2), (x + bw + 0.6, y0 + bh / 2),
                    arrowprops=dict(arrowstyle="-|>", color=INK, lw=0.7, mutation_scale=7))
ax.text(x0, y0 + bh + 6, "censtables", fontsize=10, fontweight="bold", color=INK, va="center")
ax.text(x0 + 21, y0 + bh + 6, "competing risks under censoring", fontsize=8.5, color=INK, va="center")
ax.text(x0, 8.5, "Python + browser engine; validated against", fontsize=8.5, color=INK, va="center")
ax.text(x0, 3.8, "SciPy, mpmath and Monte-Carlo simulation", fontsize=8.5, color=INK, va="center")
# right: key result
pa = fig.add_axes([0.655, 0.25, 0.325, 0.60])
ns = d["ns_f"]; y = d["f_hybrid_0.5"]
pa.axhline(1, color=GREY, lw=0.6, ls=(0, (3, 2)))
pa.plot(ns, y, ls="none", marker="o", ms=2.6, color=BLUE, mew=0)
pa.plot([50, 200], [0.921, 0.962], ls="none", marker="D", ms=5, mfc="none", mec=INK, mew=0.8)
pa.set_xscale("log"); pa.set_xlim(18, 1100); pa.set_ylim(0.87, 1.01)
pa.xaxis.set_major_locator(mt.FixedLocator([20, 100, 1000])); pa.xaxis.set_major_formatter(mt.FixedFormatter(["20", "100", "1000"]))
pa.xaxis.set_minor_formatter(mt.NullFormatter()); pa.yaxis.set_major_locator(mt.FixedLocator([0.9, 0.95, 1.0]))
pa.set_xlabel("sample size $n$", fontsize=8, labelpad=1); pa.set_ylabel("$I^{(n)}/I$", fontsize=8.5, labelpad=2)
pa.plot([], [], ls="none", marker="o", ms=2.6, color=BLUE, mew=0, label="exact")
pa.plot([], [], ls="none", marker="D", ms=5, mfc="none", mec=INK, mew=0.8, label="simulation")
pa.legend(loc="lower right", frameon=False, fontsize=7, handletextpad=0.3, borderaxespad=0.1)
fig.text(0.98, 0.93, "Hybrid censoring: exact vs asymptotic", ha="right", fontsize=8.5, fontweight="bold", color=INK)
fig.text(0.98, 0.855, "Weibull, two causes, \u03b2 = 0.5, cause 1", ha="right", fontsize=7, color=INK)
for ext, kw in (("pdf", {}), ("tif", {"dpi": 600, "pil_kwargs": {"compression": "tiff_lzw"}}), ("png", {"dpi": 300})):
    fig.savefig("graphical_abstract." + ext, **kw)
rgb_tif("graphical_abstract.tif")
