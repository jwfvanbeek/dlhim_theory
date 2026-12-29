"""fig_cycle.pdf (Figure 1): the hybrid cycle, from the physical problem to the
correction, and its two-grid counterpart. The wave field and the trunk functions
are computed (2D absorbing problem, results/trunk_absorbing_1.npz)."""
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from common import *
plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "cm", "font.size": 8, "pdf.fonttype": 42})
B, O, G, K = "#257de0", "#f47230", "#00b894", "#555555"
W, Ht = 7.2, 3.0
fig = plt.figure(figsize=(W, Ht)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, Ht); ax.axis("off")


def box(x, y, w, h, text="", fc="white", ec=K, lw=.9, size=8, **k):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=.07", fc=fc, ec=ec, lw=lw))
    if text:
        ax.text(x + w/2, y + h/2, text, ha="center", va="center", fontsize=size, linespacing=1.35, **k)


def arrow(p, q, c=K, st="-|>", ls="-", cs="arc3", lw=1.1):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle=st, mutation_scale=9, color=c, lw=lw, ls=ls, connectionstyle=cs, shrinkA=0, shrinkB=0))


def image(x, y, s, v):
    a = fig.add_axes([x/W, y/Ht, s/W, s/Ht]); c = np.sort(abs(v))[-8]
    a.imshow(v.reshape(32, 32).T, origin="lower", cmap="RdBu_r", vmin=-c, vmax=c, interpolation="bicubic"); a.set_xticks([]); a.set_yticks([])
    for t in a.spines.values(): t.set_linewidth(.6); t.set_color(K)


A, pts = absorbing_2d(32, 12); b = np.zeros(1024, complex); b[np.argmin(((pts - [.3, .4])**2).sum(1))] = 1
u = np.linalg.solve(A, b).real; T = np.load("results/trunk_absorbing_1.npz")["T"]
# physical problem
box(.06, 1.42, 1.22, 1.5, fc="#fafafa"); ax.text(.67, 2.83, "physical problem", ha="center", va="top", weight="bold", fontsize=7.5)
image(.33, 1.95, .68, u); ax.text(.67, 1.86, r"$-\Delta u-\kappa^2u=f$", ha="center", va="top"); ax.text(.67, 1.63, r"$\Rightarrow\;\mathbf{Au}=\mathbf{f}$", ha="center", va="top")
# smoother
box(1.62, 1.72, 1.02, .9, "smoother\n" + r"$\nu$ steps" + "\n" + r"$\mathbf{u}\leftarrow \mathbf{u}+\mathbf{B}(\mathbf{f}-\mathbf{Au})$", fc="#f3f3f3", size=7.5)
arrow((1.28, 2.17), (1.62, 2.17))
# neural corrector
box(3.0, 1.42, 4.1, 1.5, fc="#eaf2fd", ec=B); ax.text(3.1, 2.83, "neural corrector", va="top", weight="bold", color=B, fontsize=7.5)
box(3.12, 1.8, .82, .74, "sensor map\n$\\mathbf{E}$"); box(4.3, 1.8, .82, .74, "branch\n$\\mathbf{W}$"); box(5.48, 1.58, 1.5, 1.14)
ax.text(6.23, 2.64, r"trunk $\mathbf{T}$", ha="center", va="top")
for i, k in enumerate((1, 5, 9)): image(5.55 + .47*i, 1.93, .42, T[:, k].real)
ax.text(6.23, 1.86, r"$\tau_1,\ \tau_2,\ \dots,\ \tau_p$", ha="center", va="top", fontsize=7.5)
arrow((2.64, 2.17), (3.12, 2.17)); ax.text(2.82, 2.23, r"$\mathbf{r}$", ha="center", va="bottom")
arrow((3.94, 2.17), (4.3, 2.17)); arrow((5.12, 2.17), (5.48, 2.17)); ax.text(5.3, 2.23, r"$\mathbb{R}^p$", ha="center", va="bottom", fontsize=7)
# two-grid
box(3.0, .1, 4.1, .92, fc="#e6f8f3", ec=G); ax.text(3.1, .95, "two-grid correction", va="top", weight="bold", color="#008f73", fontsize=7.5)
box(3.12, .2, .82, .5, "restriction\n$\\mathbf{T}^\\top$", size=7.5); box(4.24, .2, .94, .5, "coarse solve\n" + r"$(\mathbf{T}^\top\!\mathbf{AT})^{-1}$", size=7.5); box(5.48, .2, 1.5, .5, "prolongation\n$\\mathbf{T}$", size=7.5)
arrow((3.94, .45), (4.24, .45)); arrow((5.18, .45), (5.48, .45))
for x, y in ((3.53, 1.8), (4.71, 1.8), (6.23, 1.58)):
    arrow((x, .7), (x, y), c="#999999", st="-", ls=(0, (3, 2)), lw=.9)
ax.text(4.71, 1.22, "solve", ha="center", va="center", weight="bold", color="white", bbox=dict(boxstyle="round,pad=.28", fc="#008f73", ec="none"))
ax.text(6.23, 1.22, "train", ha="center", va="center", weight="bold", color="white", bbox=dict(boxstyle="round,pad=.28", fc=O, ec="none"))
# loop
arrow((3.0, 1.5), (2.13, 1.72), cs="angle,angleA=180,angleB=-90,rad=5")
ax.text(2.13, 1.43, r"$\mathbf{u}\leftarrow \mathbf{u}+\mathbf{TGr}$, next cycle", ha="center", va="top", fontsize=7.5)
ax.text(2.88, .56, "the same map, read\nas a coarse-grid\ncorrection", ha="right", va="center", fontsize=7.5, color="#008f73", linespacing=1.3)
fig.savefig("../figures/fig_cycle.pdf")
