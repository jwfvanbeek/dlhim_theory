"""DeepONet with a linear branch, trained end to end on the error loss
(first row of Table 2): Poisson 1D, N = 63, p = 32, tanh trunk, 1e5 Adam steps
of size 1e-3, minibatches of 32 white-noise right-hand sides.
Usage: python train_deeponet.py [seed]. Saves results/deeponet_error_SEED.npz"""
import os, sys, time
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np
from common import *

seed = int(sys.argv[1]) if len(sys.argv) > 1 else 0
N, p, steps, m_b = 63, 32, 100000, 32
A, x = dirichlet_1d(N); Ai = np.linalg.inv(A)
rng = np.random.default_rng(seed)
z = x[:, None]; bf = (x*(1-x))[:, None]
P = []
for a, b in [(1, 128), (128, 128), (128, p)]:
    c = 1/np.sqrt(a); P += [rng.uniform(-c, c, (a, b)), rng.uniform(-c, c, b)]
P.append(np.zeros((p, N)))
m = [0*q for q in P]; v = [0*q for q in P]
t0 = time.time()
for t in range(1, steps + 1):
    f = rng.standard_normal((N, m_b))
    h1 = np.tanh(z @ P[0] + P[1]); h2 = np.tanh(h1 @ P[2] + P[3]); T = bf*(h2 @ P[4] + P[5])
    c = P[6] @ f
    D = 2*(T @ c - Ai @ f)/m_b
    g3 = bf*(D @ c.T); g2 = (g3 @ P[4].T)*(1-h2**2); g1 = (g2 @ P[2].T)*(1-h1**2)
    gr = [z.T @ g1, g1.sum(0), h1.T @ g2, g2.sum(0), h2.T @ g3, g3.sum(0), (T.T @ D) @ f.T]
    for i in range(7):
        m[i] = .9*m[i] + .1*gr[i]; v[i] = .999*v[i] + .001*gr[i]**2
        P[i] = P[i] - 1e-3*(m[i]/(1-.9**t))/(np.sqrt(v[i]/(1-.999**t)) + 1e-8)
h2 = np.tanh(np.tanh(z @ P[0] + P[1]) @ P[2] + P[3]); T = bf*(h2 @ P[4] + P[5])
S, _ = smoother(A, 2/3); X = np.linalg.matrix_power(S, NU)
U = (np.eye(N) - T @ P[6] @ A) @ X
al, V = np.linalg.eigh(A); V = V/np.sqrt(al)
E = V - T @ (P[6] @ (A @ V)); e = np.sqrt(np.einsum('ij,ij->j', E, A @ E))
s = 1 - 2/3*al/(2*(N+1)**2)
print(f"error loss seed {seed}: rho {max(abs(np.linalg.eigvals(U))):.4f} "
      f"max gamma {max(abs(s)**NU*e):.4f} learned {(e <= .5).sum()} [{time.time()-t0:.0f} s]", flush=True)
os.makedirs("results", exist_ok=True)
np.savez_compressed(f"results/deeponet_error_{seed}.npz", T=T, G=P[6])
