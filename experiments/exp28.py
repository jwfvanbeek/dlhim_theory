"""exp28 -- the ridge in the trunk objective against orthogonalising the trunk inside the loss.

The trunk objective needs (T^* T)^{-1}, and a trunk network at initialisation is numerically rank-deficient (Remark on
the ridge in the paper).  Two ways to handle this are compared, on minibatches of 128, Adam with constant step 1e-3:
  ridge   (T^* T + eps * lambda_max I)^{-1} in the training loss, eps = 1e-8 (as everywhere else) or another value
  qr      no ridge: T = Q R (thin QR) and  L_B = 1 - ||Q^* Y||_F^2 / ||Y||_F^2 .  This is the same objective as the
          unridged one; its gradient with respect to T is  -2 (I - Q Q^*) Y Y^* Q R^{-*} / ||Y||_F^2 , which needs the
          inverse of R instead of the inverse of T^* T = R^* R, so the condition number enters once and not squared.
Problems (dlhim.py): helm16 = Helmholtz 1D, kappa = 16, N = 63, p = 16;  poisson1d = Poisson 1D, N = 63, p = 32,
  where the minimum of the objective (1.6e-10) is below the ridge and the ridge visibly limits the result.
Reported, evaluated exactly without any ridge: as in exp26 (bound, floor, Galerkin norm, rho, L), and sigma_p/sigma_1 of T.

Usage:  python exp28.py <helm16|poisson1d> <ridge|qr> [eps]          e.g.  python exp28.py poisson1d ridge 1e-12
Environment: STEPS (100000), SEEDS (2), BATCH (128).   Needs dlhim.py, nnlib.py.
"""
import os, sys, time
import numpy as np
from dlhim import Setup, new_trunk, trunk_eval, trunk_grad, evaluate, fmt
from nnlib import Adam

ROWS = {"helm16": ("D1", 16, 63, 16), "poisson1d": ("P1", 0, 63, 32)}
STEPS = int(os.environ.get("STEPS", 100000)); SEEDS = int(os.environ.get("SEEDS", 2)); BATCH = int(os.environ.get("BATCH", 128))


def train(P, p, seed, method, eps):
    rng = np.random.default_rng(seed)
    par = new_trunk(P, p, rng); opt = Adam(par, 1e-3); bad = 0
    for k in range(STEPS):
        T, cache = trunk_eval(par, P, p)
        sc = 1 / np.linalg.norm(T, 2); T = sc * T
        xi = rng.standard_normal((P.N, BATCH))
        if P.cplx:
            xi = (xi + 1j * rng.standard_normal((P.N, BATCH))) / np.sqrt(2)
        Y = P.smooth(xi); tot = (np.abs(Y) ** 2).sum()
        if method == "ridge":
            Tc = T.conj().T; H = Tc @ T
            M = np.linalg.inv(H + eps * np.linalg.eigvalsh(H).max() * np.eye(p))
            CT = Y @ (Y.conj().T @ T)
            Gd = -2 * (CT @ M - T @ (M @ (Tc @ CT) @ M)) / tot
        else:
            Q, R = np.linalg.qr(T)
            B = Y @ (Y.conj().T @ Q); B = B - Q @ (Q.conj().T @ B)            # (I - Q Q^*) Y Y^* Q
            try:
                Gd = -2 * np.linalg.solve(R, B.conj().T).conj().T / tot      # B R^{-*}
            except np.linalg.LinAlgError:
                Gd = np.full_like(B, np.nan)
        if not np.isfinite(Gd).all():
            bad += 1; continue                                               # skip a step with a singular R
        par = opt.step(par, trunk_grad(par, P, cache, sc * Gd))
    return par, bad


if __name__ == "__main__":
    if len(sys.argv) < 3:
        print(__doc__); sys.exit()
    name, method = sys.argv[1], sys.argv[2]; eps = float(sys.argv[3]) if len(sys.argv) > 3 else 1e-8
    kind, kappa, N, p = ROWS[name]; P = Setup(kind, float(kappa), N)
    print("exp28 %s: %s | p = %d | %s, minibatch %d, %d steps"
          % (name, P.describe(), p, "ridge %g" % eps if method == "ridge" else "QR inside the loss, no ridge", BATCH, STEPS), flush=True)
    for seed in range(SEEDS):
        t0 = time.time(); par, bad = train(P, p, seed, method, eps)
        T, _ = trunk_eval(par, P, p); sv = np.linalg.svd(T, compute_uv=False)
        print("   seed %d (%.0f s): %s | sigma_p/sigma_1 of T %.1e | steps skipped %d"
              % (seed, time.time() - t0, fmt(evaluate(P, par, p)), sv[-1] / sv[0], bad), flush=True)
