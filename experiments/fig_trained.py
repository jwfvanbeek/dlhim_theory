"""Figure fig_trained.pdf (gap profiles of the DeepONets trained end to end, Section 5.1) from the output of exp33.
Usage: python3 fig_trained.py <dir with exp33_deeponet_*.npz> <output dir>"""
import sys
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

src, dst = sys.argv[1], sys.argv[2]
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
C = ["#257de0", "#f47230", "#00b894"]                       # categorical slots 1-3 (validated, light surface)
plt.rcParams.update({"font.size": 8.5, "font.family": "serif", "mathtext.fontset": "cm", "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.linewidth": 0.6, "axes.titlesize": 9, "legend.fontsize": 7.5})
NU, j = 10, np.arange(1, 64)


def style(a):
    a.set_yscale("log"); a.set_ylim(1e-7, 3); a.set_xlim(0.5, 63.5)
    a.grid(axis="y", color=GRID, lw=0.5); a.set_axisbelow(True)
    for sp in ("top", "right"):
        a.spines[sp].set_visible(False)


def curve(a, y, col, dashed=False):
    a.plot(j, np.maximum(y, 1e-12), color=col, lw=1.0 if dashed else 1.7, ls=(0, (4, 2)) if dashed else "-")


def smoother(a, wg):
    a.plot(j, np.maximum(wg, 1e-12), color=MUTED, lw=1.2, ls=(0, (1, 2)))


KEY = [Line2D([], [], color=INK, lw=1.7), Line2D([], [], color=INK, lw=1.0, ls=(0, (4, 2))), Line2D([], [], color=MUTED, lw=1.2, ls=(0, (1, 2)))]

# ---------------------------------------------------------------- fig_trained
D = {act: np.load("%s/exp33_deeponet_%s.npz" % (src, act)) for act in ("tanh", "relu")}
wg = np.abs(D["tanh"]["s"]) ** NU
fig, ax = plt.subplots(1, 3, figsize=(7.4, 2.75), sharey=True)
for a, loss in zip(ax, ("error", "energy", "residual")):
    for col, act in zip(C, ("tanh", "relu")):
        curve(a, wg * D[act]["%s_seed0_e" % loss], col); curve(a, wg * D[act]["%s_seed0_sin" % loss], col, True)
    smoother(a, wg); style(a); a.set_title("%s loss" % loss); a.set_xlabel("smoother mode $j$")
ax[0].set_ylabel("per-mode factor")
fig.legend([Line2D([], [], color=C[0], lw=1.7), Line2D([], [], color=C[1], lw=1.7)] + KEY,
           ["$\\tanh$ trunk", "ReLU trunk", "profile $\\gamma_j$", "floor of the trunk", "smoother alone"], frameon=False, loc="lower center", ncol=5, handlelength=2.2)
fig.tight_layout(w_pad=0.6, rect=(0, 0.08, 1, 1)); fig.savefig(dst + "/fig_trained.pdf"); fig.savefig(dst + "/fig_trained.png", dpi=170)
