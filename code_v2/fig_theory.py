"""Figures of Section 4: fig_splitting.pdf (geometry of the splitting and the
gap profile of a trained DeepONet) and fig_bounds.pdf (the lower bound under
mesh refinement, amplified modes, trunk dimension).
Needs results/deeponet_error_0.npz (train_deeponet.py)."""
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common import *
plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "cm", "font.size": 8,
                     "axes.titlesize": 8, "legend.fontsize": 7, "axes.spines.top": False,
                     "axes.spines.right": False, "pdf.fonttype": 42})
B, O, G, K = "#257de0", "#f47230", "#00b894", "#8a8a8a"

# ------------------------------------------------------------ splitting
fig, (b, a) = plt.subplots(1, 2, figsize=(7.2, 2.55), gridspec_kw=dict(width_ratios=[1.25, 1], wspace=.08))
a.set_title("(b) one mode and the trunk space", loc="left")
P, Q, R = np.array([0, 0]), np.array([3.0, 0]), np.array([3.0, 1.9])
C = np.array([1.75, 0])
arr = lambda p, q, c, **k: a.annotate("", q, p, arrowprops=dict(arrowstyle="-|>", color=c, lw=1.5, shrinkA=0, shrinkB=0, **k))
a.plot([-.3, 4.3], [0, 0], color=K, lw=1); a.text(4.75, -.1, r"$\mathrm{range}\,\mathbf{T}$", color="#555", ha="right", va="top")
arr(P, R, "k"); a.text(1.35, 1.08, r"$\boldsymbol{\varphi}_j$", ha="right")
arr(Q, R, B); a.text(3.1, .95, r"$(\mathbf{I}-\mathbf{\Pi}_{\mathbf{A}})\boldsymbol{\varphi}_j$" + "\n" + r"length $\sin\theta_j$", color=B, va="center")
arr(C, R, K, linestyle="--"); a.text(2.17, .86, r"$\mathbf{e}_j$", color="#555", ha="right")
arr(C, Q, O); a.text(2.38, .07, r"$\mathbf{d}_j$", color=O, ha="center", va="bottom")
a.plot([2.84, 2.84, 3], [0, .16, .16], color=K, lw=.8)
t = np.linspace(0, np.arctan2(1.9, 3), 30); a.plot(.75*np.cos(t), .75*np.sin(t), "k", lw=.8); a.text(.86, .17, r"$\theta_j$")
a.plot(*C, "o", ms=3.5, color="#555"); a.plot(*Q, "o", ms=3.5, color=B)
a.text(1.2, -.5, r"correction $\mathbf{TGA}\boldsymbol{\varphi}_j$", ha="center", va="top", color="#555")
a.annotate("", C + [0, -.05], [1.3, -.5], arrowprops=dict(arrowstyle="-", color=K, lw=.6))
a.text(3.45, -.5, r"$\mathbf{\Pi}_{\mathbf{A}}\boldsymbol{\varphi}_j$", ha="center", va="top", color=B)
a.annotate("", Q + [0, -.05], [3.4, -.5], arrowprops=dict(arrowstyle="-", color=B, lw=.6))
a.set_xlim(-.3, 4.75); a.set_ylim(-.95, 2.1); a.set_aspect("equal"); a.axis("off")

N = 63; A, x = dirichlet_1d(N); f = np.load("results/deeponet_error_0.npz")
al, V = np.linalg.eigh(A); V = V/np.sqrt(al); s = 1 - 2/3*al/(2*(N+1)**2)
en = lambda E: np.sqrt(np.einsum("ij,ij->j", E, A @ E))
e = en(V - f["T"] @ (f["G"] @ (A @ V)))
Qt = orth(np.linalg.cholesky(A).T @ f["T"], 1e-13); W = np.linalg.cholesky(A).T @ V
sin = np.linalg.norm(W - Qt @ (Qt.T @ W), axis=0)
j = np.arange(1, N+1); d = abs(s)**NU; g = d*e; m = j <= 32
gap = j[g >= .5*g.max()]
b.axvspan(gap.min()-.5, gap.max()+.5, color=O, alpha=.13, lw=0)
b.semilogy(j[m], d[m], ":", color="#555", lw=1.4); b.semilogy(j[m], e[m], color=G, lw=1.2)
b.semilogy(j[m], g[m], color="k", lw=1.8); b.semilogy(j[m], (d*sin)[m], "--", color=B, lw=1.2)
b.text(1.4, 1.35, r"smoother $|s_j|^\nu$", color="#555")
b.text(31.5, 1.35, r"corrector error $\|\mathbf{e}_j\|_{\mathbf{A}}$", color=G, ha="right")
b.text(18.3, 7e-2, r"product $\gamma_j$", color="k")
b.text(13.2, 3e-4, "representation gap\n" + r"$|s_j|^\nu\sin\theta_j$", color=B)
b.text(gap.mean()+.25, 2.6e-5, "spectral\ngap", color="#b34a10", ha="center", va="bottom", fontsize=7)
b.set_ylim(2e-5, 4); b.set_xlim(1, 32); b.set_xlabel("smoother mode $j$"); b.set_ylabel("energy norm")
b.set_title("(a) gap profile of a trained DeepONet", loc="left"); b.grid(alpha=.25, lw=.5)
print("gap modes", gap, "peak", g.max(), g.argmax()+1)
fig.savefig("../figures/fig_splitting.pdf", bbox_inches="tight")

# ------------------------------------------------------------ bounds
fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.35), gridspec_kw=dict(wspace=.42))
a = ax[0]
for N, c in ((127, B), (255, O), (511, G)):
    j = np.arange(1, 101); f = abs(1 - 4/3*np.sin(j*np.pi/2/(N+1))**2)**NU
    a.plot(j, f, color=c, lw=1.4); a.plot(33, f[32], "o", ms=4.5, color=c)
    print("Poisson bound", N, f[32])
    q = {127: (1.5, .13), 255: (47, .42), 511: (62, .66)}[N]; a.text(*q, f"$N={N}$", color=c, ha="left")
a.axvline(32.5, color=K, lw=.8, ls="--"); a.text(31, .03, "$p=32$", color="#555", ha="right")
a.set_title("(a) Poisson: mesh refinement", loc="left"); a.set_xlabel("smoother mode $j$"); a.set_ylabel(r"$|s_j|^\nu$")
a.set_xlim(0, 100); a.set_ylim(0, 1.05)
a = ax[1]; k, N = 32, 127; j = np.arange(1, 56); h = 1/(N+1)
sf = lambda k, N: 1 - 2/3*(4*(N+1)**2*np.sin(np.arange(1, N+1)*np.pi/2/(N+1))**2 - k*k)/(2*(N+1)**2 - k*k)
f = abs(sf(k, N))**NU; amp = f[:55] > 1
a.axhspan(1, 1.3, color=O, alpha=.13, lw=0); a.axhline(1, color="k", lw=.7)
a.vlines(j, 0, f[:55], color=np.where(amp, O, B), lw=1); a.plot(j[amp], f[:55][amp], "o", ms=3, color=O); a.plot(j[~amp], f[:55][~amp], "o", ms=3, color=B)
a.text(15, 1.13, r"amplified, $n_-=%d$" % amp.sum(), color="#b34a10"); a.text(25, .72, "damped by\nthe smoother", color=B)
a.set_title(r"(b) Helmholtz, $\kappa=32$", loc="left"); a.set_xlabel("smoother mode $j$"); a.set_ylim(0, 1.3); a.set_xlim(0, 56); a.set_ylabel(r"$|s_j|^\nu$")
a = ax[2]; a.axhspan(1, 1.3, color=O, alpha=.13, lw=0); a.axhline(1, color="k", lw=.7)
for k, N, c in ((16, 63, B), (32, 127, O), (64, 255, G)):
    q = np.sort(abs(sf(k, N))**NU)[::-1]; n = (sf(k, N) > 1).sum(); p = np.arange(0, 65); p = p[p < N]
    a.plot(p, q[p], color=c, lw=1.4); a.plot(n, q[n], "o", ms=4.5, color=c); print("kappa", k, "n-", n, "bound at n-", q[n])
    r = {16: (.8, .06), 32: (22.5, .5), 64: (42, .57)}[k]; a.text(*r, rf"$\kappa={k}$", color=c)
a.text(63, 1.13, "no contraction", color="#b34a10", ha="right")
a.set_title("(c) Helmholtz: trunk dimension", loc="left"); a.set_xlabel("trunk dimension $p$"); a.set_ylabel(r"lower bound $|s|_{(p+1)}^\nu$")
a.set_xlim(0, 64); a.set_ylim(0, 1.3)
for a in ax: a.grid(alpha=.25, lw=.5)
fig.savefig("../figures/fig_bounds.pdf", bbox_inches="tight")
