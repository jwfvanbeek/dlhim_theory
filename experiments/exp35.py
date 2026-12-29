"""exp35 -- end-to-end training with SMOOTH right-hand sides (answer to: "white noise handicaps end-to-end training").

The end-to-end column of the comparison table (exp17, part train) trains trunk and linear branch together on the
error loss  E ||M f - u||_2^2  or on the residual loss  E ||A M f - f||_2^2  with WHITE-NOISE right-hand sides f.  The literature (HINTS, Kopanicakova & Karniadakis)
trains on smooth right-hand sides drawn from a Gaussian random field.  Here the same training is repeated with
      f ~ N(0, K),   K(x, y) = exp(-|x - y|^2 / (2 ell^2)),   ell = 0.1 by default (their value),
and, as a control under identical code, with white noise (DATA=white; this is exp17 again).  For complex problems the
real and imaginary parts are drawn independently.

Everything else as in exp17: DeepONet with a linear branch, M = T W, W = 0 initially, trunk network d -> 128 -> 128 -> p
(tanh) times the boundary factor, divided by its spectral norm at initialisation; Adam, constant step 1e-3, minibatches
of 128, STEPS steps.  Problems (dlhim.py): D1 = Helmholtz 1D Dirichlet, R1 = 1D Sommerfeld, D2 = 2D Dirichlet,
R2 = 2D absorbing; Jacobi, nu = 10.

Reported per seed (exact): the bound sigma_{p+1}; norm and rho of the cycle with the trained branch; how many amplified
modes meet the requirement ||e_j|| < |s_j|^{-nu}; and rho and norm with the Galerkin branch on the trained trunk, with
the floor of that trunk and its numerical rank.

Usage:  python exp35.py <D1|R1|D2|R2> <kappa> <N> <p>
   the six rows of the table:  D1 16 63 16 | D1 32 127 32 | D1 64 255 64 | R1 16 64 16 | D2 12 31 32 | R2 12 32 32
Environment: LOSS (error | residual), DATA (grf | white), ELL (0.1), STEPS (100000; exp17 used 50000 for D2, R2 and
N = 255), SEEDS (2), BATCH (128).      All twelve runs, four at a time:  bash run_exp35.sh
Needs dlhim.py, nnlib.py.
"""
import os, sys, time
import numpy as np
from nnlib import Adam
from dlhim import Setup, trunk_eval, trunk_grad, new_trunk, orth, NU

DATA = os.environ.get("DATA", "grf"); ELL = float(os.environ.get("ELL", 0.1)); LOSS = os.environ.get("LOSS", "error")
assert LOSS in ("error", "residual") and DATA in ("grf", "white")
STEPS = int(os.environ.get("STEPS", 100000)); SEEDS = int(os.environ.get("SEEDS", 2)); BATCH = int(os.environ.get("BATCH", 128))


def sampler(P):
    if DATA == "white":
        Lk = None
    else:
        D2 = ((P.X[:, None, :] - P.X[None, :, :]) ** 2).sum(-1)
        Lk = np.linalg.cholesky(np.exp(-0.5 * D2 / ELL**2) + 1e-8 * np.eye(P.N))
    def draw(rng):
        F = rng.standard_normal((P.N, BATCH))
        if P.cplx:
            F = (F + 1j * rng.standard_normal((P.N, BATCH))) / np.sqrt(2)
        return F if Lk is None else Lk @ F
    return draw, Lk


def stats(P, TM, p):
    U = P.Snu - TM @ (P.A @ P.Snu)
    e = np.linalg.norm(P.Psi - TM @ (P.A @ P.Psi), axis=0)
    a = slice(0, P.namp)
    return np.linalg.norm(U, 2), np.abs(np.linalg.eigvals(U)).max(), int((e[a] < np.abs(P.s[a]) ** (-NU)).sum()), int((e <= 0.5).sum())


def run(kind, kappa, N, p):
    P = Setup(kind, kappa, N); draw, Lk = sampler(P)
    extra = ""
    if Lk is not None:
        sv = np.linalg.svd(Lk, compute_uv=False)
        c = np.linalg.norm(Lk.T @ (P.Psi[:, :P.namp] / np.linalg.norm(P.Psi[:, :P.namp], axis=0)), axis=0)
        extra = (" | data: ell = %g, numerical rank of the covariance (1e-6 relative) %d of %d, std of the data along the amplified modes "
                 "%.1e to %.1e (largest overall %.1f)" % (ELL, int((sv > 1e-3 * sv[0]).sum()), P.N, c.min(), c.max(), sv[0]))
    print("exp35 %s | p = %d | bound %.4f | %s loss, DATA = %s, minibatch %d, %d steps%s" % (P.describe(), p, P.sig[p], LOSS, DATA, BATCH, STEPS, extra), flush=True)
    Ainv = np.linalg.inv(P.A); Ah = P.A.conj().T
    cn = 1.0 / np.linalg.norm(Ainv, 2) if LOSS == "error" else 1.0 / np.linalg.norm(P.A, 2)          # scale of the loss, as in exp17
    for seed in range(SEEDS):
        rng = np.random.default_rng(seed); t0 = time.time()
        par = new_trunk(P, p, rng)
        T0, _ = trunk_eval(par, P, p); scale = 1 / np.linalg.norm(T0, 2)
        Wr = np.zeros((2 if P.cplx else 1, p, P.N)); opt = Adam(par + [Wr])
        for k in range(STEPS):
            T, cache = trunk_eval(par, P, p); T = scale * T
            Wb = Wr[0] + 1j * Wr[1] if P.cplx else Wr[0]
            F = draw(rng); WF = Wb @ F
            Y = cn**2 * ((T @ WF - Ainv @ F) if LOSS == "error" else Ah @ (P.A @ (T @ WF) - F)) / BATCH
            gW = (T.conj().T @ Y) @ F.conj().T
            new = opt.step(par + [Wr], trunk_grad(par, P, cache, scale * (Y @ WF.conj().T)) + [np.stack([gW.real, gW.imag]) if P.cplx else np.real(gW)[None]])
            par, Wr = new[:-1], new[-1]
        T, _ = trunk_eval(par, P, p); T = scale * T; Wb = Wr[0] + 1j * Wr[1] if P.cplx else Wr[0]
        n1, r1, m1, l1 = stats(P, T @ Wb, p)
        Q = orth(T); n2, r2, m2, _ = stats(P, Q @ np.linalg.solve(Q.T @ P.A @ Q, Q.T), p)
        fl = np.linalg.norm(P.Snu - Q @ (Q.conj().T @ P.Snu), 2)
        print("   seed %d (%.0f s): trained branch: norm %.3f, rho %.4f, amplified modes met %d of %d, learned %d | Galerkin on its trunk: norm %.3f, "
              "rho %.4f, met %d | floor of its trunk %.4f, rank %d of %d"
              % (seed, time.time() - t0, n1, r1, m1, P.namp, l1, n2, r2, m2, fl, Q.shape[1], p), flush=True)


if __name__ == "__main__":
    if len(sys.argv) < 5:
        print(__doc__)
    else:
        run(sys.argv[1], float(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]))
