"""Galerkin branch for the 2D absorbing problem (kappa=12, p=32, 64): exact
minimiser of the trunk objective (singular vectors), trained trunk of
train_trunk.py, and the effect of the scaling of the boundary rows of A."""
import os
from common import *
A, pts = absorbing_2d(32, 12); S, _ = smoother(A, .8); X = np.linalg.matrix_power(S, NU)
m = np.full(32, 1.); m[0] = m[-1] = .5; w = np.kron(m, m)
u, sv, _ = np.linalg.svd(X)
forms = {"symmetric rows": A, "finite-difference rows": A/w[:, None], "rows scaled by w^-1/2": A/np.sqrt(w)[:, None]}
trunks = {("singular vectors", p): u[:, :p] for p in (32, 64)}
for seed in (0, 1):
  if os.path.exists(f"results/trunk_absorbing_{seed}.npz"):
    trunks[(f"trained, seed {seed}", 32)] = np.load(f"results/trunk_absorbing_{seed}.npz")["T"]
for (t, p), Q in trunks.items():
    Q = np.linalg.qr(Q)[0]
    print(f"{t}, p={p}: bound {sv[p]:.4f} floor {np.linalg.norm(X - Q@(Q.conj().T@X), 2):.4f}")
    for n, F in forms.items():
        for h, W in (("transpose", Q.T), ("conjugate transpose", Q.conj().T)):
            Ac = W @ F @ Q
            U = X - Q @ np.linalg.solve(Ac, W @ (F @ X))
            print(f"    {n:24s} {h:20s} norm {np.linalg.norm(U,2):.4f} rho {max(abs(np.linalg.eigvals(U))):.4f} cond(A_c) {np.linalg.cond(Ac):.0f}")
