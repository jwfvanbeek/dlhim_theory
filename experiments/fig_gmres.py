"""Figure fig_gmres: GMRES iterations against wavenumber for the four problems of Section 5.5, one curve per
preconditioner, with marks where the stand-alone cycle does not reach the tolerance (Section 5.6).

Reads the files exp30_<kind>_<medium><SUFFIX>.npz written by exp30.py (per-wavenumber counts).  For the paper the
trunks trained on the exact objective are used:  SUFFIX=_exact python exp30.py ...   and then
    python fig_gmres.py <dir with the four exp30_*_exact.npz> <output pdf> _exact

Usage: python fig_gmres.py <dir> <output pdf> [suffix]
"""
import sys
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

d0, out = sys.argv[1], sys.argv[2]; suffix = sys.argv[3] if len(sys.argv) > 3 else ""
PROBLEMS = [("H1_smooth", "(a) smooth medium"), ("H1_layered", r"(b) layered, $n^{2}\leq 2.25$"),
            ("H1_strong", r"(c) layered, $n^{2}\leq 9$"), ("R1_const", "(d) Sommerfeld")]
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
BLUE, ORANGE, GREEN, GREY = "#257de0", "#f47230", "#00b894", "#8a8a8a"
MAXCYC = 300
plt.rcParams.update({"font.size": 9, "font.family": "serif", "mathtext.fontset": "cm", "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.linewidth": 0.6})
fig, axes = plt.subplots(2, 2, figsize=(6.9, 5.0), sharex=True, sharey=True)
YTOP, RUG = 40, (-2.2, -4.4, -6.6)                     # rows of marks below the axis: interpolation 4th, 2nd, trained trunk
for ax, (name, title) in zip(axes.ravel(), PROBLEMS):
    d = np.load("%s/exp30_%s%s.npz" % (d0, name, suffix)); kap = d["ktest"]
    key = lambda s, q: [k for k in d.files if k.startswith("nu10|") and s in k and k.endswith("|" + q)]
    series = [("shifted Laplacian", GREY, (0, (1, 1.5)), 1.4, d["shifted|gmres"], None),
              ("interpolation, every 4th node", GREEN, (0, (4, 2)), 1.5, d[key("every 4.", "gmres")[0]], d[key("every 4.", "cycles")[0]]),
              ("interpolation, every 2nd node", ORANGE, "-", 1.5, d[key("every 2.", "gmres")[0]], d[key("every 2.", "cycles")[0]]),
              ("trained trunk, $p=32$", BLUE, "-", 1.9,
               np.max([d[k] for k in key("trunk, (x, kappa)", "gmres")], 0), np.max([d[k] for k in key("trunk, (x, kappa)", "cycles")], 0))]
    for (lab, col, ls, lw, g, cyc), y in zip(series, (None,) + RUG):
        ax.plot(kap, g, color=col, ls=ls, lw=lw, label=lab)
        if cyc is not None:
            bad = ~(cyc < MAXCYC) | ~np.isfinite(cyc)
            ax.plot(kap[bad], np.full(bad.sum(), y), ls="none", marker="|", ms=4.5, mew=1.1, color=col, clip_on=False)
            print("%-11s %-30s GMRES median %.1f max %.1f | stand-alone reached at %d of %d" % (name, lab, np.median(g), g.max(), (~bad).sum(), len(kap)))
        else:
            print("%-11s %-30s GMRES median %.1f max %.1f" % (name, lab, np.median(g), g.max()))
    ax.axhline(0, color=MUTED, lw=0.6)
    ax.set_ylim(-8, YTOP); ax.set_xlim(15.7, 32.3); ax.set_yticks([0, 10, 20, 30, 40]); ax.set_xticks([16, 20, 24, 28, 32])
    ax.grid(axis="y", color=GRID, lw=0.5); ax.set_axisbelow(True)
    ax.set_title(title, fontsize=9, color=INK, loc="left")
    for sp in ("top", "right", "bottom"):
        ax.spines[sp].set_visible(False)
    ax.tick_params(axis="x", length=0)
for ax in axes[1]:
    ax.set_xlabel(r"wavenumber $\kappa$")
for ax in axes[:, 0]:
    ax.set_ylabel("GMRES iterations")
h, l = axes[0, 0].get_legend_handles_labels()
fig.legend(h[::-1], l[::-1], loc="lower center", ncol=2, frameon=False, fontsize=8, handlelength=2.6, columnspacing=2.0)
fig.subplots_adjust(left=0.085, right=0.99, top=0.95, bottom=0.19, wspace=0.09, hspace=0.24)
fig.savefig(out); fig.savefig(out.replace(".pdf", ".png"), dpi=170)
