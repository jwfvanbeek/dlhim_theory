"""Untrained-trunk baseline for Table 4 (six problems of Table 3, p = 32 for
absorbing boundaries). Galerkin branch on a trunk at initialisation.
Prints, per problem and truncation tolerance, the median and range over seeds.
Usage: python untrained_trunk.py [number of seeds]"""
import sys
import numpy as np
from common import *

SEEDS = int(sys.argv[1]) if len(sys.argv) > 1 else 10


def problems():
    for k, N, p in [(16, 63, 16), (32, 127, 32), (64, 255, 64)]:
        A, x = dirichlet_1d(N, k)
        yield f"1D Dirichlet kappa={k}", A, x, x * (1 - x), p, 2 / 3, False
    A, x = sommerfeld_1d(64, 16)
    yield "1D Sommerfeld kappa=16", A, x, x, 16, 2 / 3, True
    A, X = dirichlet_2d(31, 12)
    yield "2D Dirichlet kappa=12", A, X, X[:, 0]*(1-X[:, 0])*X[:, 1]*(1-X[:, 1]), 32, 0.8, False
    A, X = absorbing_2d(32, 12)
    yield "2D absorbing kappa=12", A, X, np.ones(len(X)), 32, 0.8, True


def rng(v, f="%.3g"):
    return (f + " (" + f + "-" + f + ")") % (np.median(v), min(v), max(v))


for name, A, pts, bf, p, om, cplx in problems():
    S, d = smoother(A, om)
    X = np.linalg.matrix_power(S, NU)
    bound = np.linalg.svd(X, compute_uv=False)[p]
    s, V = np.linalg.eig(S)
    amp = np.where(abs(s) > 1)[0]
    V = V / np.linalg.norm(V, axis=0)
    print(f"{name}: bound {bound:.4f}, amplified modes {len(amp)}")
    for tol in (1e-8, 1e-10, 1e-12):
        r = []
        for seed in range(SEEDS):
            Q = orth(untrained_trunk(pts, p, bf, seed, cplx), tol)
            U = galerkin_cycle(A, X, Q)
            floor = np.linalg.norm(X - Q @ (Q.conj().T @ X), 2)
            e = np.linalg.norm(U @ V[:, amp], axis=0)       # = |s_j|^nu ||e_j||
            r.append((Q.shape[1], floor, np.linalg.norm(U, 2),
                      max(abs(np.linalg.eigvals(U))), (e < 1).sum()))
        r = np.array(r)
        print(f"  tol {tol:.0e}: rank {rng(r[:,0],'%d')}  floor {rng(r[:,1])}  "
              f"norm {rng(r[:,2])}  rho {rng(r[:,3])}  modes met {rng(r[:,4],'%d')}", flush=True)
