"""fig_waves.pdf: a time-harmonic wave from a point source in the unit square,
absorbing on all sides, kappa = 12, 32 x 32 nodes; error left by smoothing alone
and by the hybrid cycle (trunk trained on the trunk objective, p = 32).
Needs results/trunk_absorbing_1.npz (train_trunk.py absorbing 1)."""
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common import *
plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "cm", "font.size": 8, "axes.titlesize": 8,
                     "legend.fontsize": 7, "pdf.fonttype": 42})
B, O, G, K = "#257de0", "#f47230", "#00b894", "#8a8a8a"
A, pts = absorbing_2d(32, 12); S, _ = smoother(A, .8); X = np.linalg.matrix_power(S, NU)
src = np.argmin(((pts - [.3, .4])**2).sum(1)); b = np.zeros(1024, complex); b[src] = 1
u = np.linalg.solve(A, b)
cyc = {"smoothing alone": X}
cyc["untrained trunk"] = galerkin_cycle(A, X, orth(untrained_trunk(pts, 32, np.ones(1024), 0, True), 1e-12))
cyc["trained trunk"] = galerkin_cycle(A, X, np.load("results/trunk_absorbing_1.npz")["T"])
K0 = 12; H = {}; E = {}
for n, U in cyc.items():
    e = u.copy(); h = [1.0]
    for k in range(1, K0+1):
        e = U @ e; h.append(np.linalg.norm(e)/np.linalg.norm(u))
        if k == 3: E[n] = e.copy()
    H[n] = h; print(n, "rho %.3f norm %.3f" % (max(abs(np.linalg.eigvals(U))), np.linalg.norm(U, 2)), "err after 3: %.3g, 12: %.3g" % (h[3], h[-1]))
fig, ax = plt.subplots(1, 4, figsize=(7.2, 2.1), gridspec_kw=dict(width_ratios=[1, 1, 1, 1.45], wspace=.38))
c = np.sort(abs(u.real))[-8]
for a, v, t in ((ax[0], u, "(a) wave field"), (ax[1], E["smoothing alone"], "(b) smoothing alone"),
                (ax[2], E["trained trunk"], "(c) hybrid cycle")):
    im = a.imshow(v.real.reshape(32, 32).T, origin="lower", extent=(0, 1, 0, 1), cmap="RdBu_r", vmin=-c, vmax=c, interpolation="bicubic")
    a.set_title(t, loc="left"); a.set_xticks([0, 1]); a.set_yticks([0, 1])
ax[0].plot(.3, .4, "k+", ms=5)
cb = fig.colorbar(im, ax=ax[:3].tolist(), orientation="horizontal", fraction=.06, pad=.16, aspect=45); cb.set_ticks([-c, 0, c]); cb.set_ticklabels(["$-$", "0", "$+$"])
a = ax[3]
for (n, h), col, mk in zip(H.items(), (K, O, G), "s^o"):
    a.semilogy(h, color=col, marker=mk, ms=3, lw=1.3)
    a.text(*{"smoothing alone": (.4, 2.2), "untrained trunk": (5.2, .33), "trained trunk": (.4, 2e-3)}[n], n, color=col if n != "smoothing alone" else "#555")
a.axhline(1, color="k", lw=.6); a.set_title("(d) relative error", loc="left"); a.set_xlabel("cycles"); a.set_ylim(3e-4, 20)
a.grid(alpha=.25, lw=.5); a.spines[["top", "right"]].set_visible(False); a.set_xlim(0, K0)
fig.savefig("../figures/fig_waves.pdf", bbox_inches="tight")
