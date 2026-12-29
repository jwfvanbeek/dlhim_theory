"""Appendix C.1: train a dense complex branch on the branch objective J_T,
evaluated exactly, for the 2D absorbing problem (kappa = 12, p = 32) on the
trunks of train_trunk.py. Adam, 2e4 steps, constant step.
Usage: python train_branch.py SEED [galerkin|zero] [step size] [steps]"""
import os, sys, time
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
from common import *

seed = int(sys.argv[1]); start = sys.argv[2] if len(sys.argv) > 2 else "galerkin"
lr = float(sys.argv[3]) if len(sys.argv) > 3 else 1e-3
steps = int(sys.argv[4]) if len(sys.argv) > 4 else 20000
A, pts = absorbing_2d(32, 12); S, _ = smoother(A, .8); X = np.linalg.matrix_power(S, NU)
Q = np.linalg.qr(np.load(f"results/trunk_absorbing_{seed}.npz")["T"])[0]
AX = A @ X; tr = np.linalg.norm(X)**2
H = AX @ AX.conj().T; C = Q.conj().T @ X @ AX.conj().T        # J_T = |Q^* X - G A X|_F^2 / tr
G = np.linalg.solve(Q.T @ A @ Q, Q.T)
if start == "zero":
    G = np.zeros_like(G)


def report(tag):
    U = X - Q @ (G @ AX)
    print(f"  {tag}: norm {np.linalg.norm(U, 2):.4f} rho {max(abs(np.linalg.eigvals(U))):.4f} "
          f"J_T {np.linalg.norm(Q.conj().T @ X - G @ AX)**2/tr:.3g}", flush=True)


print(f"seed {seed} from {start}, step {lr}: bound {np.linalg.svd(X, compute_uv=False)[32]:.4f} "
      f"floor {np.linalg.norm(X - Q @ (Q.conj().T @ X), 2):.4f}, rms entry of G {np.sqrt(np.mean(abs(G)**2)):.2g}")
report("start"); t0 = time.time()
g = np.zeros((2,) + G.shape); m, v = 0*g, 0*g
for t in range(1, steps + 1):
    D = 2*(G @ H - C)/tr
    g[0], g[1] = D.real, D.imag
    m = .9*m + .1*g; v = .999*v + .001*g*g
    d = lr*(m/(1-.9**t))/(np.sqrt(v/(1-.999**t)) + 1e-12)
    G = G - (d[0] + 1j*d[1])
    if t in (steps//4, steps//2, steps):
        report(f"step {t}")
print(f"  [{time.time()-t0:.0f} s]")
