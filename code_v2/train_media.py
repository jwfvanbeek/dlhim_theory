"""Trunks for one-dimensional Helmholtz problems with Dirichlet conditions, N = 127 (4 kappa - 1 for `const`),
trained on the exact trunk objective in the inner product of B^{-1} (ridge 1e-8, Adam,
step 1e-3), as in Sections 5.2 and 5.4.

Usage: python train_media.py MEDIUM KAPPA P [seed] [steps]
MEDIUM: const | smooth | layered 2.25 | layered 9   (quote names with a space)
KAPPA:  a number (trunk input x), or "input" (trunk input (x, kappa), four wavenumbers
        per step, uniform in [16, 32]).
MAXSEC=150 stops after 150 s; the next call resumes. Saves results/media_*.npz with the
bound, floor, Galerkin norm and rho(U): at KAPPA for `const`, at 81 wavenumbers otherwise."""
import os, sys, time
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np
from common import *

med, kap, p = sys.argv[1], sys.argv[2], int(sys.argv[3])
seed = int(sys.argv[4]) if len(sys.argv) > 4 else 0
steps = int(sys.argv[5]) if len(sys.argv) > 5 else 100000
N, om = 4*int(float(kap)) - 1 if med == "const" else 127, 2/3; h = 1/(N+1)      # kappa h = 1/4 for `const`
x = np.arange(1, N+1)*h; n2 = np.ones(N) if med == "const" else MEDIA[med](x)
inp = kap == "input"; bf = (x*(1-x))[:, None]
tag = f"{med.replace(' ', '')}_{kap}_p{p}_{seed}"


def sym(k):      # S in B^{-1}-orthonormal coordinates: tridiagonal, diagonal 1-om; r scales the trunk
    r = np.sqrt(2/h**2 - np.atleast_1d(k)[:, None]**2*n2)
    return r[:, :, None], (om/h**2/(r[:, :-1]*r[:, 1:]))[:, :, None]


def apply(o, Q, m):
    for _ in range(m):
        Y = (1-om)*Q; Y[:, 1:] += o*Q[:, :-1]; Y[:, :-1] += o*Q[:, 1:]; Q = Y
    return Q


def full(k):
    r, o = sym(k); return np.linalg.matrix_power((1-om)*np.eye(N) + np.diag(o[0, :, 0], 1) + np.diag(o[0, :, 0], -1), NU), r[0]


grid = np.linspace(16, 32, 161) if inp or med != "const" else np.array([float(kap)]); trg = np.array([(full(k)[0]**2).sum() for k in grid])
rng = np.random.default_rng(seed)
sz = [1 + inp, 128, 128, p]; P = []
for a, b in zip(sz[:-1], sz[1:]):
    P += [rng.standard_normal((a, b))*np.sqrt(2/(a+b)), np.zeros(b)]
m = [0*q for q in P]; v = [0*q for q in P]


def net(k):
    z = np.stack([np.tile(x, (len(k), 1)), np.repeat((k[:, None]-24)/8, N, 1)], 2) if inp else np.tile(x[:, None], (len(k), 1, 1))
    h1 = np.tanh(z @ P[0] + P[1]); h2 = np.tanh(h1 @ P[2] + P[3])
    return z, h1, h2, bf*(h2 @ P[4] + P[5])


ck = f"results/ck_media_{tag}.npz"; first, limit = 1, float(os.environ.get("MAXSEC", "inf"))
out = f"results/media_{tag}.npz"
if os.path.exists(out): sys.exit()
if os.path.exists(ck):
    f = np.load(ck); first = int(f["t"]) + 1; P, m, v = ([f[f"{c}{i}"] for i in range(6)] for c in "Pmv")
t0 = time.time()
for t in range(first, steps+1):
    if time.time() - t0 > limit:
        np.savez(ck, t=t-1, **{f"{c}{i}": q[i] for c, q in (("P", P), ("m", m), ("v", v)) for i in range(6)})
        print(f"{tag}: stopped after step {t-1}", flush=True); sys.exit()
    k = np.random.default_rng([seed, t]).uniform(16, 32, 4) if inp else np.array([float(kap)])
    r, o = sym(k); z, h1, h2, T = net(k); Q = r*T
    G = Q.transpose(0, 2, 1) @ Q; lam = np.linalg.eigvalsh(G)[:, -1]
    Gi = np.linalg.inv(G + 1e-8*lam[:, None, None]*np.eye(p))
    F = apply(o, Q, NU); C = apply(o, F, NU)
    g3 = -2*r*(C @ Gi - Q @ (Gi @ (F.transpose(0, 2, 1) @ F) @ Gi))/np.interp(k, grid, trg)[:, None, None]/len(k)
    g3 = bf*g3; g2 = (g3 @ P[4].T)*(1-h2**2); g1 = (g2 @ P[2].T)*(1-h1**2)
    f2 = lambda a, b: a.reshape(-1, a.shape[2]).T @ b.reshape(-1, b.shape[2])
    gr = [f2(z, g1), g1.sum((0, 1)), f2(h1, g2), g2.sum((0, 1)), f2(h2, g3), g3.sum((0, 1))]
    for i in range(6):
        m[i] = .9*m[i] + .1*gr[i]; v[i] = .999*v[i] + .001*gr[i]**2
        P[i] = P[i] - 1e-3*(m[i]/(1-.9**t))/(np.sqrt(v[i]/(1-.999**t)) + 1e-8)
ks = np.array([float(kap)]) if med == "const" else np.linspace(16, 32, 81); R = []; Ts = []
for k in ks:
    X, r = full(k); T = net(np.array([k]))[3][0]; Q = np.linalg.qr(r*T)[0]; A = dirichlet_1d(N, k, lambda y: n2)[0]
    As = A/r/r.T; U = X - Q @ np.linalg.solve(Q.T @ As @ Q, Q.T @ (As @ X))
    R.append((np.linalg.svd(X, compute_uv=False)[p], np.linalg.norm(X - Q @ (Q.T @ X), 2), np.linalg.norm(U, 2), max(abs(np.linalg.eigvals(U))))); Ts.append(T)
R = np.array(R).T
np.savez_compressed(out, kappa=ks, bound=R[0], floor=R[1], norm=R[2], rho=R[3], T=np.array(Ts))
q = R[1:]/R[0]; print(f"{tag}, {steps} steps: bound {R[0].min():.4g}-{R[0].max():.4g}; floor/bound median {np.median(q[0]):.4f} max {q[0].max():.4f}; "
    f"norm/bound {np.median(q[1]):.4f} {q[1].max():.4f}; rho/bound max {q[2].max():.4f}; norm<1 at {(R[2] < 1).sum()} of {len(ks)}", flush=True)
