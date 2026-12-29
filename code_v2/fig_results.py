"""fig_trunk.pdf (Section 5.2), fig_helm.pdf (5.3) and fig_media.pdf (5.4).
Profiles, trunk dimensions and media: train_media.py and train_deeponet_helmholtz.py, seed 0.
Values marked TABLE are those of Tables 3 and 4 (ranges over seeds)."""
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common import *
plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "cm", "font.size": 8, "axes.linewidth": .7, "axes.grid": True,
                     "grid.color": "#dddddd", "grid.linewidth": .5, "axes.axisbelow": True, "pdf.fonttype": 42, "legend.frameon": False,
                     "axes.titlesize": 8, "axes.spines.top": False, "axes.spines.right": False})
B, O, G, Y, K = "#257de0", "#f47230", "#00b894", "#f2a600", "#8a8a8a"
SH = "#fdebe2"


def profile(kap, p, seed=0):
    f = np.load(f"results/media_const_{kap}_p{p}_{seed}.npz"); N = 4*kap-1; A, _ = dirichlet_1d(N, kap)
    al, V = np.linalg.eigh(A); s = 1 - 2/3*al/A[0, 0]; X = np.linalg.matrix_power(smoother(A, 2/3)[0], NU)
    return abs(s)**NU, np.linalg.norm(galerkin_cycle(A, X, np.linalg.qr(f["T"][0])[0]) @ V, axis=0), float(f["bound"][0])


# ------------------------------------------------------------ Section 5.2
fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.25), gridspec_kw={"width_ratios": [1.15, 1, 1.1]}, constrained_layout=True)
a = ax[0]; s, g, b = profile(32, 32); j = np.arange(1, len(s)+1)
print("kappa 32, p 32: profile inside the trunk band", g[:32].min(), g[:32].max(), "mode 33", g[32], "bound", b)
a.axvspan(1, 10.5, color=SH, lw=0); a.axhline(1, color="k", lw=.6)
a.semilogy(j, s, ":", color="#555", lw=1.3); a.semilogy(j, np.maximum(g, 1e-9), color=G, lw=1.6); a.axhline(b, color="k", lw=.8, ls="--")
a.axvline(32.5, color=K, lw=.8, ls=(0, (2, 2))); a.set_xlim(1, 64); a.set_ylim(1e-6, 8)
a.text(1.6, 3, "amplified", ha="left", color="#b34a10", fontsize=7)
a.text(63, .17, "lower bound", ha="right", fontsize=7); a.text(31.5, 2.2e-6, "$p=32$", ha="right", color="#555", fontsize=7)
a.text(20, 1.7, "smoother alone", color="#555", fontsize=7); a.text(13, 1.5e-3, "trained\ntrunk", color="#008f73", fontsize=7)
a.set_xlabel("smoother mode $j$"); a.set_ylabel(r"gap profile $\gamma_j$"); a.set_title(r"(a) all $p$ slowest modes are removed", loc="left")
a = ax[1]; A, _ = dirichlet_1d(127, 32); S = smoother(A, 2/3)[0]; q = np.sort(abs(np.linalg.eigvalsh(S)))[::-1]**NU
a.axhspan(1, 1.3, color=SH, lw=0); a.axhline(1, color="k", lw=.6); a.plot(np.arange(0, 41), q[:41], color="k", lw=1.2, ls="--")
for p in (8, 10, 32):
    f = np.load(f"results/media_const_32_p{p}_0.npz"); a.plot(p, f["norm"][0], "o", color=G, ms=5.5, mec="white", mew=.6); print("p", p, "bound", f["bound"][0], "norm", f["norm"][0])
a.axvline(10, color=K, lw=.8, ls=(0, (2, 2))); a.text(10.8, .06, "$p=n_-$", color="#555", fontsize=7); a.set_ylim(0, 1.3); a.set_xlim(0, 40)
a.text(39, 1.2, "no contraction", ha="right", color="#b34a10", fontsize=7); a.text(20.5, .62, "lower bound", fontsize=7); a.text(12, 1.03, "trained trunks", color="#008f73", fontsize=7, va="bottom")
a.set_xlabel("trunk dimension $p$"); a.set_ylabel("norm of one cycle"); a.set_title(r"(b) $p\geq n_-$ is needed", loc="left")
a = ax[2]          # TABLE 3, complex problems, and Appendix C.1 for the trained branch
D = [("Sommerf.\n$\\kappa=16$", .1182, (.1182, .1182), (.1205, .1206), (.1176, .1176)), ("Sommerf.\n$\\kappa=32$", .1275, (.1275, .1275), (.1304, .1308), (.1270, .1270)),
     ("absorbing\n$p=64$", .2816, (.2820, .2825), (.289, .291), (.259, .259)), ("absorbing\n$p=32$", .6476, (.6477, .6486), (.752, .773), (.597, .600))]
a.axhline(1, color="k", lw=.8, ls="--")
for i, (n, b, *v) in enumerate(D):
    for d, (lo, hi), c, m, l in zip((-.2, 0, .2), v, ("k", O, B), ("_", "o", "s"), ("floor of the trunk", "norm, Galerkin branch", r"$\rho(\mathbf{U})$, Galerkin branch")):
        a.plot([i+d]*2, [lo/b, hi/b], color=c, lw=3 if m != "_" else 1.5, solid_capstyle="round"); a.plot(i+d, (lo+hi)/2/b, m, color=c, ms=4.5 if m != "_" else 8, mew=1.6 if m == "_" else 0, label=l if i == 0 else None)
a.plot(3.36, .6482/.6476, "D", color=G, ms=4.5, mew=0, label="norm, trained branch"); a.set_xticks(range(4)); a.set_xticklabels([d[0] for d in D], fontsize=6.3); a.set_ylim(.88, 1.42); a.grid(axis="x", visible=False)
a.legend(loc="upper left", fontsize=6.5, handletextpad=.3, borderaxespad=.1, labelspacing=.25); a.set_ylabel("divided by the bound"); a.set_title("(c) complex problems", loc="left")
fig.savefig("../figures/fig_trunk.pdf"); plt.close(fig)

# ------------------------------------------------------------ Section 5.3
fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.35), constrained_layout=True); ks = [16, 32, 64]
T = {"trunk objective": (G, "o", [.1015, .1184, .1276], None),                                                # TABLE 4
     "end to end, error loss": (B, "s", [(.39, .46), (.82, .83), (1.19, 1.20)], [(.16, .19), (.46, .53), (3, 3)]),
     "end to end, residual loss": (Y, "^", [(.59, .61), (1.08, 1.08), (1.21, 1.21)], [(.20, .21), (.80, .83), (1.17, 1.18)]),
     "untrained": (O, "v", None, [(.43, .49), (1.01, 1.09), (1.17, 1.18)])}
for a, q, t in ((ax[0], 2, "(a) branch as trained"), (ax[1], 3, "(b) Galerkin branch, same trunks")):
    a.axhspan(1, 3, color=SH, lw=0); a.axhline(1, color="k", lw=.6)
    for n, d in T.items():
        y = d[2] if n == "trunk objective" else d[q]
        if y is None: continue
        y = np.array([np.mean(u) for u in y]); a.semilogy(range(3), np.minimum(y, 2.6), d[1]+"-", color=d[0], ms=4.5, lw=1.3, mec="white", mew=.4, label=n)
    a.set_xticks(range(3)); a.set_xticklabels(ks); a.set_xlabel(r"wavenumber $\kappa$"); a.set_ylim(.08, 3); a.set_yticks([.1, .2, .5, 1, 2]); a.set_yticklabels(["0.1", "0.2", "0.5", "1", "2"]); a.minorticks_off(); a.set_title(t, loc="left")
    a.text(-.1, 2.2, "divergence", color="#b34a10", fontsize=7)
ax[1].text(1.93, 2.3, ">1.3", color=B, ha="right", fontsize=7); ax[0].set_ylabel(r"convergence factor $\rho(\mathbf{U})$")
h, l = ax[0].get_legend_handles_labels(); h2, l2 = ax[1].get_legend_handles_labels(); h.append(h2[l2.index("untrained")]); l.append("untrained trunk")
a = ax[2]; s, g, b = profile(64, 64); f = np.load("results/deeponet_helmholtz_64_0.npz"); j = np.arange(1, len(s)+1)
a.axvspan(1, 20.5, color=SH, lw=0); a.axhline(1, color="k", lw=.6); a.semilogy(j, s, ":", color="#555", lw=1.3); a.semilogy(j, f["gamma"], color=B, lw=1.4); a.semilogy(j, g, color=G, lw=1.6)
print("kappa 64: end to end, amplified modes with gamma < 1:", (f["gamma"][:20] < 1).sum(), " trunk objective, max over amplified modes", g[:20].max())
a.set_xlim(1, 110); a.set_ylim(1e-6, 30); a.set_xlabel("smoother mode $j$"); a.set_ylabel(r"gap profile $\gamma_j$"); a.set_title(r"(c) $\kappa=64$, mode by mode", loc="left"); a.text(2, 9, "amplified", ha="left", color="#b34a10", fontsize=7)
fig.legend(h + [plt.Line2D([], [], color="#555", ls=":")], l + ["smoother alone"], loc="outside lower center", ncol=5, fontsize=7, handlelength=1.6, columnspacing=1.2)
fig.savefig("../figures/fig_helm.pdf"); plt.close(fig)

# ------------------------------------------------------------ Section 5.4
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.3), sharey=True, constrained_layout=True)
for a, m, t in ((ax[0], "layered2.25", r"(a) weak contrast, $\eta^2\leq2.25$"), (ax[1], "layered9", r"(b) strong contrast, $\eta^2\leq9$")):
    for k, c, l in (("24", Y, r"trunk input $x$, trained at $\kappa=24$"), ("input", G, r"trunk input $(x,\kappa)$")):
        f = np.load(f"results/media_{m}_{k}_p32_0.npz"); a.semilogy(f["kappa"], f["norm"]/f["bound"], color=c, lw=1.4, label=l)
        if k == "24": a.semilogy(f["kappa"], f["floor"]/f["bound"], color=c, lw=1, ls="--", label=r"its floor")
        print(m, k, "median", np.median(f["norm"]/f["bound"]).round(3), "max", (f["norm"]/f["bound"]).max().round(2), "floor max", (f["floor"]/f["bound"]).max().round(3))
    a.semilogy(f["kappa"], 1/f["bound"], color="k", lw=.8, ls=":", label=r"$\|\mathbf{U}\|=1$"); a.set_ylim(.9, 100); a.set_xlim(16, 32); a.set_xlabel(r"wavenumber $\kappa$"); a.set_title(t, loc="left")
    a.set_yticks([1, 10, 100]); a.set_yticklabels(["1", "10", "100"])
ax[0].set_ylabel("norm of one cycle / bound"); ax[0].legend(loc="upper left", fontsize=7, ncol=2, handlelength=1.8, columnspacing=1)
fig.savefig("../figures/fig_media.pdf")
