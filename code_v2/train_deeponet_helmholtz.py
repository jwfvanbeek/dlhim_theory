"""DeepONet with a linear branch trained end to end on the error loss, for the 1D
Helmholtz problem with Dirichlet conditions, kappa h = 1/4 (rows of Table 4): tanh trunk,
Adam 1e-3, minibatches of 128 Gaussian random fields of correlation length 0.1.
Usage: python train_deeponet_helmholtz.py KAPPA P [seed] [steps]; MAXSEC as in train_media.py.
Saves results/deeponet_helmholtz_KAPPA_SEED.npz"""
import os, sys, time
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np
from common import *

kap, p = float(sys.argv[1]), int(sys.argv[2]); seed = int(sys.argv[3]) if len(sys.argv) > 3 else 0
steps = int(sys.argv[4]) if len(sys.argv) > 4 else 100000
N = 4*int(kap) - 1; A, x = dirichlet_1d(N, kap); Ai = np.linalg.inv(A); mb = 128
w, V = np.linalg.eigh(np.exp(-(x[:, None]-x)**2/(2*.1**2))); keep = w > 1e-12*w[-1]; L = V[:, keep]*np.sqrt(w[keep]); AiL = Ai @ L
rng = np.random.default_rng(seed); z = x[:, None]; bf = (x*(1-x))[:, None]; P = []
for a, b in [(1, 128), (128, 128), (128, p)]:
    c = 1/np.sqrt(a); P += [rng.uniform(-c, c, (a, b)), rng.uniform(-c, c, b)]
P.append(np.zeros((p, N))); n = len(P); m = [0*q for q in P]; v = [0*q for q in P]
ck = f"results/ck_deeponet_{kap:g}_{seed}.npz"; first, limit = 1, float(os.environ.get("MAXSEC", "inf")); out = f"results/deeponet_helmholtz_{kap:g}_{seed}.npz"
if os.path.exists(out): sys.exit()
if os.path.exists(ck):
    f = np.load(ck); first = int(f["t"]) + 1; P, m, v = ([f[f"{c}{i}"] for i in range(n)] for c in "Pmv")
t0 = time.time()
for t in range(first, steps+1):
    if time.time() - t0 > limit:
        np.savez(ck, t=t-1, **{f"{c}{i}": q[i] for c, q in (("P", P), ("m", m), ("v", v)) for i in range(n)}); print(f"deeponet {kap:g}: stopped after {t-1}"); sys.exit()
    xi = np.random.default_rng([seed, t]).standard_normal((L.shape[1], mb)); f = L @ xi
    h1 = np.tanh(z @ P[0] + P[1]); h2 = np.tanh(h1 @ P[2] + P[3]); T = bf*(h2 @ P[4] + P[5]); c = P[6] @ f
    D = 2*(T @ c - AiL @ xi)/mb
    g3 = bf*(D @ c.T); g2 = (g3 @ P[4].T)*(1-h2**2); g1 = (g2 @ P[2].T)*(1-h1**2)
    gr = [z.T @ g1, g1.sum(0), h1.T @ g2, g2.sum(0), h2.T @ g3, g3.sum(0), (T.T @ D) @ f.T]
    for i in range(n):
        m[i] = .9*m[i] + .1*gr[i]; v[i] = .999*v[i] + .001*gr[i]**2
        P[i] = P[i] - 1e-3*(m[i]/(1-.9**t))/(np.sqrt(v[i]/(1-.999**t)) + 1e-8)
h2 = np.tanh(np.tanh(z @ P[0] + P[1]) @ P[2] + P[3]); T = bf*(h2 @ P[4] + P[5]); S, _ = smoother(A, 2/3); X = np.linalg.matrix_power(S, NU)
al, V = np.linalg.eigh(A); s = 1 - 2/3*al/A[0, 0]; U = X - T @ (P[6] @ (A @ X)); gam = np.linalg.norm(U @ V, axis=0)
print(f"deeponet error loss kappa={kap:g} p={p} seed {seed}: rho {max(abs(np.linalg.eigvals(U))):.4f} norm {np.linalg.norm(U, 2):.4f} "
      f"amplified {(s > 1).sum()}, met {((gam < 1) & (s > 1)).sum()}; numerical rank of the trunk {(np.linalg.svd(T, compute_uv=False) > 1e-8*np.linalg.norm(T, 2)).sum()}", flush=True)
np.savez_compressed(out, T=T, G=P[6], gamma=gam, s=s)
