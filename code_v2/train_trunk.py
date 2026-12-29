"""Train a trunk alone on the trunk objective (exact trace formula, ridge 1e-8)
with Adam, step 1e-3, and evaluate it with the Galerkin branch.

Usage: python train_trunk.py PROBLEM [seed] [steps]
PROBLEM: poisson | h16 | h32 | absorbing.  Saves results/trunk_PROBLEM_SEED.npz"""
import os, sys, time
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np
import scipy.sparse as sp
from common import *

name = sys.argv[1]
seed = int(sys.argv[2]) if len(sys.argv) > 2 else 0
if name == "poisson":
    A, pts = dirichlet_1d(63); p, om, steps, bf = 32, 2/3, 100000, pts*(1-pts)
elif name == "h16":
    A, pts = dirichlet_1d(63, 16); p, om, steps, bf = 16, 2/3, 100000, pts*(1-pts)
elif name == "h32":
    A, pts = dirichlet_1d(127, 32); p, om, steps, bf = 32, 2/3, 100000, pts*(1-pts)
elif name == "absorbing":
    A, pts = absorbing_2d(32, 12); p, om, steps, bf = 32, 0.8, 30000, np.ones(1024)
if len(sys.argv) > 3:
    steps = int(sys.argv[3])
cplx = np.iscomplexobj(A)
S, d = smoother(A, om)
X = np.linalg.matrix_power(S, NU)
# inner product: energy for SPD A, Euclidean otherwise (constant diagonal, or complex)
M = A if name == "poisson" else np.eye(len(A))
R = np.linalg.cholesky(M).conj().T                     # <v,w> = (Rw)^*(Rv)
Y = R @ X @ np.linalg.inv(R)                           # X in orthonormal coordinates
sv = np.linalg.svd(Y, compute_uv=False)
# Y and Y^* are applied as nu sparse products with the smoother, as in the paper
Sy = R @ S @ np.linalg.inv(R)
Sy[abs(Sy) < 1e-14] = 0
Sa = sp.csr_matrix(Sy.conj().T); Sy = sp.csr_matrix(Sy)


def power(Z, Q):
    for _ in range(NU):
        Q = Z @ Q
    return Q


tr = (sv**2).sum()

rng = np.random.default_rng(seed)
z = np.asarray(pts, float).reshape(len(A), -1)
sz = [z.shape[1], 128, 128, 2*p if cplx else p]
P = []
for a, b in zip(sz[:-1], sz[1:]):
    P += [rng.standard_normal((a, b)) * np.sqrt(2/(a+b)), np.zeros(b)]
m = [0*q for q in P]; v = [0*q for q in P]
bf = bf[:, None]


def net():
    h1 = np.tanh(z @ P[0] + P[1]); h2 = np.tanh(h1 @ P[2] + P[3])
    return h1, h2, bf * (h2 @ P[4] + P[5])


def evaluate():
    out = net()[2]
    Q = np.linalg.qr(R @ (out[:, :p] + 1j*out[:, p:] if cplx else out))[0]
    B = np.linalg.solve(R, Q)
    return B, np.linalg.norm(Y - Q @ (Q.conj().T @ Y), 2), galerkin_cycle(A, X, B)


# optional checkpointing: MAXSEC=150 stops after 150 s; the next call resumes
ck = f"results/ck_{name}_{seed}.npz"; first = 1; limit = float(os.environ.get("MAXSEC", "inf"))
os.makedirs("results", exist_ok=True)
if limit < np.inf and os.path.exists(ck):
    f = np.load(ck); first = int(f["t"]) + 1
    if first > steps: sys.exit()
    P, m, v = ([f[f"{c}{i}"] for i in range(6)] for c in "Pmv")
t0 = time.time()
for t in range(first, steps + 1):
    if time.time() - t0 > limit:
        np.savez(ck, t=t-1, **{f"{c}{i}": q[i] for c, q in (("P", P), ("m", m), ("v", v)) for i in range(6)})
        print(f"  stopped after step {t-1}", flush=True); sys.exit()
    h1, h2, out = net()
    T = out[:, :p] + 1j*out[:, p:] if cplx else out
    Q = R @ T if name == "poisson" else T
    G = Q.conj().T @ Q
    lam = np.linalg.eigvalsh(G)[-1]
    Gi = np.linalg.inv(G + 1e-8 * lam * np.eye(p))     # ridge; lam held constant in the gradient
    FQ = power(Sa, Q)
    CQ = power(Sy, FQ)
    Gam = -(CQ @ Gi - Q @ (Gi @ (FQ.conj().T @ FQ) @ Gi)) / tr
    Gam = 2 * (R.conj().T @ Gam if name == "poisson" else Gam)
    g3 = bf * (np.hstack([Gam.real, Gam.imag]) if cplx else Gam)
    g2 = (g3 @ P[4].T) * (1 - h2**2)
    g1 = (g2 @ P[2].T) * (1 - h1**2)
    gr = [z.T @ g1, g1.sum(0), h1.T @ g2, g2.sum(0), h2.T @ g3, g3.sum(0)]
    for i in range(6):
        m[i] = .9*m[i] + .1*gr[i]; v[i] = .999*v[i] + .001*gr[i]**2
        P[i] = P[i] - 1e-3 * (m[i]/(1-.9**t)) / (np.sqrt(v[i]/(1-.999**t)) + 1e-8)
    if t % max(steps//10, 1) == 0 and t < steps:
        q = evaluate(); print(f"  step {t}: floor {q[1]:.5g} Galerkin norm {np.linalg.norm(R @ q[2] @ np.linalg.inv(R), 2):.5g}", flush=True)
B, floor, U = evaluate()
nrm = np.linalg.norm(R @ U @ np.linalg.inv(R), 2)
print(f"{name} seed {seed} steps {steps}: bound {sv[p]:.5g} floor {floor:.5g} "
      f"Galerkin norm {nrm:.5g} rho {max(abs(np.linalg.eigvals(U))):.5g} "
      f"[{time.time()-t0:.0f} s]", flush=True)
os.makedirs("results", exist_ok=True)
np.savez_compressed(f"results/trunk_{name}_{seed}.npz", T=B)
if limit < np.inf:
    np.savez(ck, t=steps)
