"""exp27 -- one trunk for a range of wavenumbers (Section 5.4), trained on MINIBATCHES.  Successor of exp18.

Problems (as in exp18; Jacobi omega = 2/3, nu = 10, p = 32, kappa in [16, 32]):
  H1  heterogeneous medium, Dirichlet:  -u'' - kappa^2 n(x)^2 u = f, N = 127 interior points, h = 1/(N+1)
        medium "smooth":  n^2 = 1 + 0.5 sin(2 pi x);   "layered": n^2 = 1 for x < 1/2, 2.25 beyond;
        medium "strong":  n^2 = 1 for x < 1/2, 9 beyond;   "const": n^2 = 1
      real symmetric, non-constant Jacobi diagonal: inner product of B^{-1}
  R1  constant medium, Dirichlet at 0, Sommerfeld u' - i kappa u = 0 at 1, 128 unknowns, h = 1/128
      complex symmetric: Euclidean inner product, complex-valued trunk (2p real outputs)
Three trunks (network 1 or 2 -> 128 -> 128 -> p, tanh, boundary factor):
  single  depends on x only, trained at kappa = 24
  fixed   depends on x only, trained on kappa ~ U[16, 32], four wavenumbers per step
  param   depends on (x, kappa), trained in the same way
Training.  Sampled trunk objective: for each wavenumber of the step, BATCH random vectors xi are drawn, white in the
  inner product of the problem, and smoothed with nu Jacobi steps, Y = S^nu xi (products with A only);
      L_B(T) = ||(I - Pi_T) Y||^2 / ||Y||^2     (norms and projector in that inner product).
  Adam, constant step 1e-3; ridge 1e-8 times the largest eigenvalue on the p x p matrix, in the training loss only.
  With EXACT=1 the objective is evaluated exactly instead (this is exp18; control).
Evaluation (exact) at 81 wavenumbers in [16, 32] and at kappa = 13, 14, 15, 33, 34, 35, each with a Galerkin solve for
  that wavenumber: bound sigma_{p+1}, floor of the trunk (ideal branch), norm and rho of the Galerkin cycle, ||U^k|| for
  k = 1..5, and the best trunk for each kappa with the Galerkin branch ("oracle").  Statistics and trunk parameters are
  saved in exp27_<kind>_<medium>_<mode>.npz (the preconditioning experiment reads the parameters from there).

Usage:  python exp27.py <H1|R1> <smooth|layered|strong|const> <single|fixed|param>        or     python exp27.py selftest
  The nine runs behind the tables of the paper:
     H1 smooth single, H1 smooth param, H1 layered single, H1 layered param, H1 strong single, H1 strong fixed,
     H1 strong param, R1 const single, R1 const param
Environment: STEPS (100000), SEEDS (2), BATCH (128), EXACT (0).   Needs nnlib.py.
"""
import os, sys, time
import numpy as np
from nnlib import mlp_init, mlp_fwd, mlp_bwd, Adam

NU, P, W_HID, OMEGA = 10, 32, 128, 2.0 / 3.0
KLO, KHI, K0 = 16.0, 32.0, 24.0
KPOW = 5
BATCH = int(os.environ.get("BATCH", 128)); EXACT = int(os.environ.get("EXACT", 0))


class Problem:
    def __init__(self, kind, medium, kappa, N=127, full=True):
        """full=False: only what a training step on minibatches needs (A, S, weights); no powers, no spectra."""
        self.kind = kind
        if kind == "H1":
            h = 1.0 / (N + 1); x = np.arange(1, N + 1) * h
            n2 = {"smooth": 1 + 0.5 * np.sin(2 * np.pi * x), "layered": np.where(x < 0.5, 1.0, 2.25),
                  "strong": np.where(x < 0.5, 1.0, 9.0), "const": np.ones(N)}[medium]
            A = (2 * np.eye(N) - np.eye(N, k=1) - np.eye(N, k=-1)) / h**2 - kappa**2 * np.diag(n2)
            self.bf = (4 * x * (1 - x))[:, None]
        else:
            N = N + 1; h = 1.0 / N; x = np.arange(1, N + 1) * h
            A = (2 * np.eye(N) - np.eye(N, k=1) - np.eye(N, k=-1)) / h**2 - kappa**2 * np.eye(N) + 0j
            A[-1, -1] = 1 / h**2 - kappa**2 / 2 - 1j * kappa / h
            self.bf = x[:, None].copy()
        self.A, self.x, self.N = A, x, N
        self.cplx = kind == "R1"
        b = OMEGA / np.diag(A)
        self.w = np.ones(N) if self.cplx else 1 / np.sqrt(b)          # W = B^{-1/2}; requires a positive diagonal
        assert self.cplx or (b > 0).all()
        self.S = np.eye(N) - b[:, None] * A
        if full:
            self.Snu = np.linalg.matrix_power(self.S, NU)
            self.X = (self.w[:, None] * self.Snu) / self.w[None, :]   # the smoothing operator in coordinates where the norm is Euclidean

    def sample(self, rng, batch):
        """Y = X xi for `batch` white vectors xi (in the W-coordinates), with nu products with S."""
        xi = rng.standard_normal((self.N, batch))
        if self.cplx:
            xi = (xi + 1j * rng.standard_normal((self.N, batch))) / np.sqrt(2)
        Y = xi / self.w[:, None]
        for _ in range(NU):
            Y = self.S @ Y
        return self.w[:, None] * Y

    def spectrum(self):
        U, sig, _ = np.linalg.svd(self.X)
        return U, sig, np.linalg.eigvals(self.S)


def trunk_eval(par, pr, kappa, mode):
    kin = (kappa - K0) / (KHI - KLO) * 2
    Xin = np.hstack([pr.x[:, None], np.full((pr.N, 1), kin)]) if mode == "param" else pr.x[:, None]
    Tau, cache = mlp_fwd(par, Xin)
    T = pr.bf * (Tau[:, :P] + 1j * Tau[:, P:]) if pr.cplx else pr.bf * Tau
    return T, cache


def trunk_grad(par, pr, cache, Gd):
    d = np.hstack([Gd.real, Gd.imag]) if pr.cplx else np.real(Gd)
    return mlp_bwd(par, cache, pr.bf * d)


def loss_and_grad(pr, T, Y=None, ridge=1e-8):
    """Trunk objective and Gd with dL = Re tr(dT^* Gd).  Y given: sampled on the columns of Y; Y = None: exact."""
    Tt = pr.w[:, None] * T
    H = Tt.conj().T @ Tt
    M = np.linalg.inv(H + ridge * np.linalg.eigvalsh(H).max() * np.eye(P))
    if Y is None:
        C = pr.X @ pr.X.conj().T; CT, tot = C @ Tt, np.trace(C).real
    else:
        CT, tot = Y @ (Y.conj().T @ Tt), (np.abs(Y) ** 2).sum()
    val = 1 - np.trace(M @ (Tt.conj().T @ CT)).real / tot
    Gt = -2 * (CT @ M - Tt @ (M @ (Tt.conj().T @ CT) @ M)) / tot
    return val, pr.w[:, None] * Gt


def cycle_stats(pr, T):
    """bound, floor of this trunk (ideal branch), Galerkin norm and rho, distance to resonance, ..."""
    U, sig, s = pr.spectrum()
    Tt = pr.w[:, None] * T
    Q, sv, _ = np.linalg.svd(Tt, full_matrices=False); Q = Q[:, sv > 1e-9 * sv[0]]
    floor = np.linalg.norm(pr.X - Q @ (Q.conj().T @ pr.X), 2)
    G = np.linalg.solve(T.T @ pr.A @ T, T.T)                            # transposed Galerkin branch
    Uc = (np.eye(pr.N) - T @ G @ pr.A) @ pr.Snu
    Uw = (pr.w[:, None] * Uc) / pr.w[None, :]                           # the cycle in coordinates where the norm is Euclidean
    gal = np.linalg.norm(Uw, 2)
    pw, Uk = [], np.eye(pr.N)
    for k in range(KPOW):                                               # ||U^k||, k = 1..KPOW: transient growth
        Uk = Uk @ Uw; pw.append(np.linalg.norm(Uk, 2))
    rho = np.max(np.abs(np.linalg.eigvals(Uc)))
    To = U[:, :P] / pr.w[:, None]                                       # oracle: the p leading left singular vectors
    Uo = (np.eye(pr.N) - To @ np.linalg.solve(To.T @ pr.A @ To, To.T) @ pr.A) @ pr.Snu
    ora = np.linalg.norm((pr.w[:, None] * Uo) / pr.w[None, :], 2)
    return (sig[P], floor, gal, rho, np.abs(1 - s).min(), int((np.abs(s) > 1).sum()), ora) + tuple(pw)


def train(kind, medium, mode, seed, nsteps):
    rng = np.random.default_rng(seed)
    cplx = kind == "R1"
    par = mlp_init([2 if mode == "param" else 1, W_HID, W_HID, 2 * P if cplx else P], rng)
    opt = Adam(par)
    pr0 = Problem(kind, medium, K0, full=bool(EXACT)) if mode == "single" else None
    for k in range(nsteps):
        kappas = [K0] if mode == "single" else rng.uniform(KLO, KHI, 4)
        grads = None
        for kap in kappas:
            pr = pr0 if pr0 is not None else Problem(kind, medium, kap, full=bool(EXACT))
            T, cache = trunk_eval(par, pr, kap, mode)
            sc = 1 / np.linalg.norm(T, 2)
            _, Gd = loss_and_grad(pr, sc * T, None if EXACT else pr.sample(rng, BATCH))
            g = trunk_grad(par, pr, cache, sc * Gd / len(kappas))
            grads = g if grads is None else [a + b for a, b in zip(grads, g)]
        par = opt.step(par, grads)
    return par


def run(kind, medium, mode, seeds, nsteps):
    ktest = np.concatenate([np.linspace(KLO, KHI, 81), [13.0, 14.0, 15.0, 33.0, 34.0, 35.0]])
    I = np.arange(len(ktest)) < 81
    out = {}
    print("exp27 %s %s %s: %s, %d steps" % (kind, medium, mode, "EXACT objective" if EXACT else "minibatch %d per wavenumber" % BATCH, nsteps), flush=True)
    for seed in range(seeds):
        t0 = time.time(); par = train(kind, medium, mode, seed, nsteps); sec = time.time() - t0
        rows = []
        for kap in ktest:
            pr = Problem(kind, medium, kap)
            T, _ = trunk_eval(par, pr, kap, mode); T = T / np.linalg.norm(T, 2)
            rows.append(cycle_stats(pr, T))
        R = np.array(rows)                       # bound, floor, galerkin, rho, resonance, n_amp, oracle, ||U^k|| k=1..KPOW
        rg, rf = R[:, 2] / R[:, 0], R[:, 1] / R[:, 0]
        PW = R[:, 7:7 + KPOW]
        print(" seed %d (%.0f s) | table: floor/bound median %.3f max %.2f | Galerkin norm/bound median %.3f max %.2f | ||U|| < 1 at %d of 81 "
              "(oracle: %d) | median Galerkin norm %.3f, median bound %.3f | amplified modes %d..%d"
              % (seed, sec, np.median(rf[I]), rf[I].max(), np.median(rg[I]), rg[I].max(), int((R[I, 2] < 1).sum()), int((R[I, 6] < 1).sum()),
                 np.median(R[I, 2]), np.median(R[I, 0]), int(R[I, 5].min()), int(R[I, 5].max())), flush=True)
        worst = np.argsort(-rg * I)[:3]
        print("     worst inside: " + "; ".join("kappa %.1f: Galerkin %.3f, floor %.3f, bound %.3f, oracle %.3f, resonance %.1e"
                                               % (ktest[i], R[i, 2], R[i, 1], R[i, 0], R[i, 6], R[i, 4]) for i in worst), flush=True)
        print("     rho < 1 at %d of 81, ||U^2|| < 1 at %d of 81 | rho/bound: median %.3f, max %.2f | largest ||U^k|| inside: %s"
              % (int((R[I, 3] < 1).sum()), int((PW[I, 1] < 1).sum()), np.median(R[I, 3] / R[I, 0]), (R[I, 3] / R[I, 0]).max(),
                 ", ".join("k=%d: %.3g" % (k + 1, PW[I, k].max()) for k in range(KPOW))), flush=True)
        for i in worst:
            print("     kappa %.1f: ||U^k||, k=1..%d: %s | rho %.3g" % (ktest[i], KPOW, " ".join("%.3g" % v for v in PW[i]), R[i, 3]), flush=True)
        print("     outside: " + "; ".join("kappa %g: Galerkin %.3f (bound %.3f)" % (ktest[i], R[i, 2], R[i, 0]) for i in np.where(~I)[0]), flush=True)
        out["seed%d" % seed] = R
        for i, q in enumerate(par):
            out["par_seed%d_%d" % (seed, i)] = q
    np.savez("exp27_%s_%s_%s%s.npz" % (kind, medium, mode, "_exact" if EXACT else ""), ktest=ktest, **out)


def selftest():
    rng = np.random.default_rng(0)
    for kind, medium in (("H1", "layered"), ("R1", "const")):
        pr = Problem(kind, medium, 21.3, N=31)
        # the sampled objective is the exact one in expectation: compare the second moments
        Y = pr.sample(rng, 200000); C = pr.X @ pr.X.conj().T
        print("selftest %s %s: sampled second moment against X X^*: relative error %.3f" % (kind, medium, np.linalg.norm(Y @ Y.conj().T / 200000 - C) / np.linalg.norm(C)))
        for mode in ("fixed", "param"):
            par = mlp_init([2 if mode == "param" else 1, W_HID, W_HID, 2 * P if pr.cplx else P], rng)
            Y = pr.sample(rng, 64)
            T, cache = trunk_eval(par, pr, 21.3, mode)
            Tt = pr.w[:, None] * T; rid = 1e-4 * np.linalg.eigvalsh(Tt.conj().T @ Tt).max()
            _, Gd = loss_and_grad(pr, T, Y, ridge=1e-4)
            g = trunk_grad(par, pr, cache, Gd)
            def L(par):
                T, _ = trunk_eval(par, pr, 21.3, mode); Tt = pr.w[:, None] * T
                return 1 - np.trace(np.linalg.solve(Tt.conj().T @ Tt + rid * np.eye(P), Tt.conj().T @ Y @ (Y.conj().T @ Tt))).real / (np.abs(Y) ** 2).sum()
            i = np.unravel_index(np.argmax(np.abs(g[2])), g[2].shape); eps = 1e-6
            pp = [q.copy() for q in par]; pp[2][i] += eps; pm = [q.copy() for q in par]; pm[2][i] -= eps
            print("   %-5s gradient of the sampled objective: analytic %.6e, finite difference %.6e" % (mode, g[2][i], (L(pp) - L(pm)) / (2 * eps)))


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(__doc__)
    elif sys.argv[1] == "selftest":
        selftest()
    else:
        run(sys.argv[1], sys.argv[2], sys.argv[3], int(os.environ.get("SEEDS", 2)), int(os.environ.get("STEPS", 100000)))
