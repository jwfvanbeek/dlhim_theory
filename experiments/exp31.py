"""exp31 -- three small gaps of the main text, on MINIBATCHES (successor of parts of exp12, exp17 and exp21).

All trainings: Adam with a constant step 1e-3, 128 random vectors per step, smoothed with nu = 10 Jacobi steps (products
with A only); trunk network d -> 128 -> 128 -> p (tanh) times a boundary factor; ridge 1e-8 in the trunk objective, in
the training loss only.  Everything that is reported is evaluated exactly, without the ridge.

Parts
  pdim     Trunk dimension against the number of amplified modes (Section 5.4).  Helmholtz 1D, Dirichlet, kappa = 32,
           N = 127 (10 amplified modes), p = 8, 10, 13.  Trunk objective as in exp26 (dlhim.py), 1e5 steps.
           Reported: bound sigma_{p+1}, floor of the trunk, norm and rho of the Galerkin cycle.

  joint <poisson|helm16>
           Separate against joint training (Section 5.3, Appendix "Training trunk and branch separately").
           poisson: Poisson 1D, N = 63, p = 32.     helm16: Helmholtz 1D, Dirichlet, kappa = 16, N = 63, p = 16.
           With Y = S^nu xi the smoothed minibatch, the sampled squared Frobenius norm of the cycle is
                 F(T, G) = ||(I - T G A) Y||_F^2 / ||Y||_F^2           (Euclidean inner product, as in dlhim.py).
           (a) separate: the trunk on the trunk objective (STEPS steps), then
                 (a1) the Galerkin branch on it, nothing trained;
                 (a2) a dense branch (p x N, from zero) trained on F with the trunk frozen and orthonormalised (STEPS steps).
                      In the Euclidean inner product the minimiser of F over G is the ideal branch Q^T A^{-1}.
           (b) joint: trunk network and dense branch (from zero) trained together on F, 2 STEPS steps; reported with the
               trained branch and with the Galerkin branch on the jointly trained trunk.
           The branch is stored as G = BSCALE * Gs and Adam acts on Gs, so that its step of 1e-3 is BSCALE * 1e-3 in the
           entries of G (the entries of the ideal branch are between 1e-5 and 1e-2; BSCALE = 1e-2 by default).  The trunk
           is divided by its spectral norm in every step, as in the trunk objective.
           Reported: norm of one cycle (energy norm for poisson, Euclidean for helm16) and rho, against the bound.

  varcoef <coef|fixed>
           The variable-coefficient row of the master table.  -(k u')' = f, k = exp(sum_l a_l sin(l pi x)), a ~ U(-1,1)^3,
           N = 63, p = 16; k at the half points.  The Jacobi diagonal is not constant, so the trunk objective is taken in
           the inner product of B^{-1} (as in exp27): xi is white in that inner product.  Four fresh coefficients per
           step, 128 vectors each.
             coef    trunk input (x, log k at 16 sensors)          fixed   trunk input x only
           Evaluated at 20 test coefficients (seed 999, not used in training) with the Galerkin branch for each:
           bound |s|_(p+1)^nu, floor of the trunk (B^{-1} norm), energy norm and rho of the Galerkin cycle.

Usage:  python exp31.py pdim | joint poisson | joint helm16 | varcoef coef | varcoef fixed | selftest
Environment: STEPS (100000), SEEDS (2), BATCH (128), BSCALE (1e-2), EXACT (0; 1: pdim and varcoef use the EXACT trunk
objective, matrix-free for pdim and for each sampled coefficient in varcoef; the coefficients are still sampled).      Needs dlhim.py and nnlib.py.
The trained networks are saved as exp31_<part>...npz.
"""
import os, sys, time
import numpy as np
from nnlib import mlp_init, mlp_fwd, mlp_bwd, Adam
from dlhim import Setup, train_trunk, trunk_eval, trunk_grad, new_trunk, evaluate, fmt, orth, NU, W_HID

STEPS = int(os.environ.get("STEPS", 100000)); SEEDS = int(os.environ.get("SEEDS", 2))
BATCH = int(os.environ.get("BATCH", 128)); BSCALE = float(os.environ.get("BSCALE", 1e-2)); EXACT = int(os.environ.get("EXACT", 0))


# ------------------------------------------------------------------ pdim
def part_pdim():
    P = Setup("D1", 32.0, 127)
    print("exp31 pdim: %s | %s, %d steps" % (P.describe(), "EXACT objective, matrix-free" if EXACT else "minibatch %d" % BATCH, STEPS), flush=True)
    for p in (8, 10, 13):
        for seed in range(SEEDS):
            t0 = time.time(); par = train_trunk(P, p, seed, STEPS, batch=BATCH, exact=("mf" if EXACT else False))
            np.savez("exp31_pdim%s_p%d_seed%d.npz" % ("_exact" if EXACT else "", p, seed), *par)
            print("   p = %2d seed %d (%.0f s): %s" % (p, seed, time.time() - t0, fmt(evaluate(P, par, p))), flush=True)


# ------------------------------------------------------------------ joint
def draw(P, rng):
    xi = rng.standard_normal((P.N, BATCH))
    Y = P.smooth(xi)
    return Y, P.Asp @ Y, (Y**2).sum()


def F_and_grads(T, G, Y, Z, tot):
    """F = ||Y - T G Z||_F^2 / tot with Z = A Y, and its gradients with respect to T and G."""
    GZ = G @ Z; R = Y - T @ GZ
    return (R**2).sum() / tot, -2 * (R @ GZ.T) / tot, -2 * (T.T @ R) @ Z.T / tot


def cycle_stats(P, TG):
    """Norm (energy for SPD, Euclidean otherwise) and spectral radius of U = (I - TG A) S^nu."""
    U = P.Snu - TG @ (P.A @ P.Snu)
    if P.spd:
        Lc = np.linalg.cholesky(P.A); nrm = np.linalg.norm(np.linalg.solve(Lc, (Lc.T @ U).T).T, 2)
    else:
        nrm = np.linalg.norm(U, 2)
    return nrm, np.abs(np.linalg.eigvals(U)).max()


def galerkin(P, Q):
    return Q @ np.linalg.solve(Q.T @ P.A @ Q, Q.T)


def part_joint(which):
    kind, kappa, N, p = {"poisson": ("P1", 0.0, 63, 32), "helm16": ("D1", 16.0, 63, 16)}[which]
    P = Setup(kind, kappa, N)
    print("exp31 joint %s: %s | p = %d | bound %.4g | minibatch %d, STEPS = %d, BSCALE = %g"
          % (which, P.describe(), p, P.sig[p], BATCH, STEPS, BSCALE), flush=True)
    chk = sorted({STEPS // 10, STEPS // 2, STEPS})
    for seed in range(SEEDS):
        # (a) separate
        t0 = time.time(); par = train_trunk(P, p, seed, STEPS, batch=BATCH)
        r = evaluate(P, par, p)
        print(" seed %d (a) trunk on L (%.0f s): %s" % (seed, time.time() - t0, fmt(r)), flush=True)
        print("        (a1) Galerkin branch:               norm %.4g (%.3g x bound), rho %.4g" % (r["norm"], r["norm"] / r["bound"], r["rho"]), flush=True)
        Q = orth(trunk_eval(par, P, p)[0]); rk = Q.shape[1]
        rng = np.random.default_rng(1000 + seed)
        Gs = np.zeros((rk, P.N)); opt = Adam([Gs]); t0 = time.time()
        for it in range(1, STEPS + 1):
            Y, Z, tot = draw(P, rng)
            _, _, dG = F_and_grads(Q, BSCALE * Gs, Y, Z, tot)
            Gs = opt.step([Gs], [BSCALE * dG])[0]
            if it in chk:
                nn, rr = cycle_stats(P, Q @ (BSCALE * Gs))
                print("        (a2) branch trained on F, step %7d: norm %.4g (%.3g x bound), rho %.4g (%.0f s)"
                      % (it, nn, nn / r["bound"], rr, time.time() - t0), flush=True)
        np.savez("exp31_joint_%s_sep_seed%d.npz" % (which, seed), *par, G=BSCALE * Gs)
        # (b) joint
        rng = np.random.default_rng(seed)
        par = new_trunk(P, p, rng); Gs = np.zeros((p, P.N)); opt = Adam(par + [Gs]); t0 = time.time()
        chk2 = sorted({STEPS // 5, STEPS, 2 * STEPS})
        for it in range(1, 2 * STEPS + 1):
            T, cache = trunk_eval(par, P, p); sc = 1 / np.linalg.norm(T, 2)
            Y, Z, tot = draw(P, rng)
            _, dT, dG = F_and_grads(sc * T, BSCALE * Gs, Y, Z, tot)
            new = opt.step(par + [Gs], trunk_grad(par, P, cache, sc * dT) + [BSCALE * dG]); par, Gs = new[:-1], new[-1]
            if it in chk2:
                T, _ = trunk_eval(par, P, p); T = T / np.linalg.norm(T, 2)
                nn, rr = cycle_stats(P, T @ (BSCALE * Gs)); rj = evaluate(P, par, p)
                print("        (b) joint on F, step %7d: norm %.4g (%.3g x bound), rho %.4g | its trunk: floor %.4g, with Galerkin branch "
                      "norm %.4g, rho %.4g, rank %d (%.0f s)" % (it, nn, nn / rj["bound"], rr, rj["floor"], rj["norm"], rj["rho"], rj["rank"],
                                                                 time.time() - t0), flush=True)
        np.savez("exp31_joint_%s_joint_seed%d.npz" % (which, seed), *par, G=BSCALE * Gs)


# ------------------------------------------------------------------ varcoef
NV, PV, OMEGA = 63, 16, 2.0 / 3.0
HV = 1.0 / (NV + 1); XV = np.arange(1, NV + 1) * HV; XH = (np.arange(NV + 1) + 0.5) * HV
XS = np.linspace(0, 1, 18)[1:-1]; BFV = (4 * XV * (1 - XV))[:, None]


def kfun(a, t):
    return np.exp(sum(a[l] * np.sin((l + 1) * np.pi * t) for l in range(3)))


class VC:
    def __init__(self, a):
        kh = kfun(a, XH)
        self.A = (np.diag(kh[:-1] + kh[1:]) - np.diag(kh[1:-1], 1) - np.diag(kh[1:-1], -1)) / HV**2
        b = OMEGA / np.diag(self.A)
        self.w = 1 / np.sqrt(b)                                   # B^{-1/2}
        self.S = np.eye(NV) - b[:, None] * self.A
        self.sens = np.log(kfun(a, XS))

    def sample(self, rng):
        if EXACT:                                                 # all of X = W S^nu W^{-1}: the exact objective of this coefficient
            return (self.w[:, None] * np.linalg.matrix_power(self.S, NU)) / self.w[None, :]
        Y = rng.standard_normal((NV, BATCH)) / self.w[:, None]
        for _ in range(NU):
            Y = self.S @ Y
        return self.w[:, None] * Y                                # in coordinates where the B^{-1} norm is Euclidean


def vc_trunk(par, pb, coef):
    Xin = np.hstack([XV[:, None], np.tile(pb.sens, (NV, 1))]) if coef else XV[:, None]
    Tau, cache = mlp_fwd(par, Xin)
    return BFV * Tau, cache


def vc_loss(pb, T, Y, ridge=1e-8):
    Tt = pb.w[:, None] * T; H = Tt.T @ Tt
    M = np.linalg.inv(H + ridge * np.linalg.eigvalsh(H).max() * np.eye(PV))
    CT = Y @ (Y.T @ Tt); tot = (Y**2).sum()
    return 1 - np.trace(M @ (Tt.T @ CT)) / tot, pb.w[:, None] * (-2 * (CT @ M - Tt @ (M @ (Tt.T @ CT) @ M)) / tot)


def vc_eval(par, coef, test):
    rows = []
    for pb in test:
        T, _ = vc_trunk(par, pb, coef)
        Snu = np.linalg.matrix_power(pb.S, NU)
        X = (pb.w[:, None] * Snu) / pb.w[None, :]
        sig = np.linalg.svd(X, compute_uv=False)
        Q = orth(pb.w[:, None] * T)
        floor = np.linalg.norm(X - Q @ (Q.T @ X), 2)
        Qe = orth(T); U = Snu - Qe @ np.linalg.solve(Qe.T @ pb.A @ Qe, Qe.T @ (pb.A @ Snu))
        Lc = np.linalg.cholesky(pb.A)
        rows.append([sig[PV], floor, np.linalg.norm(np.linalg.solve(Lc, (Lc.T @ U).T).T, 2), np.abs(np.linalg.eigvals(U)).max(), Q.shape[1]])
    return np.array(rows)


def part_varcoef(variant):
    coef = variant == "coef"
    test = [VC(a) for a in np.random.default_rng(999).uniform(-1, 1, (20, 3))]
    print("exp31 varcoef %s: N = %d, p = %d, 4 coefficients per step, %s, %d steps"
          % (variant, NV, PV, "EXACT objective for each coefficient" if EXACT else "minibatch %d each" % BATCH, STEPS), flush=True)
    for seed in range(SEEDS):
        rng = np.random.default_rng(seed)
        par = mlp_init([17 if coef else 1, W_HID, W_HID, PV], rng); opt = Adam(par); t0 = time.time()
        for it in range(STEPS):
            grads = None
            for a in rng.uniform(-1, 1, (4, 3)):
                pb = VC(a); T, cache = vc_trunk(par, pb, coef); sc = 1 / np.linalg.norm(T, 2)
                _, Gd = vc_loss(pb, sc * T, pb.sample(rng))
                g = mlp_bwd(par, cache, BFV * (sc * Gd / 4))
                grads = g if grads is None else [u + v for u, v in zip(grads, g)]
            par = opt.step(par, grads)
        np.savez("exp31_varcoef_%s%s_seed%d.npz" % (variant, "_exact" if EXACT else "", seed), *par)
        R = vc_eval(par, coef, test); rf, rg = R[:, 1] / R[:, 0], R[:, 2] / R[:, 0]
        print(" seed %d (%.0f s): bound %.3f to %.3f (median %.4f) | floor: median %.4f, floor/bound median %.3f max %.3f | Galerkin cycle "
              "(energy norm): median %.4f, norm/bound median %.3f max %.3f | rho median %.4f max %.4f | rank %d to %d"
              % (seed, time.time() - t0, R[:, 0].min(), R[:, 0].max(), np.median(R[:, 0]), np.median(R[:, 1]), np.median(rf), rf.max(),
                 np.median(R[:, 2]), np.median(rg), rg.max(), np.median(R[:, 3]), R[:, 3].max(), int(R[:, 4].min()), int(R[:, 4].max())), flush=True)


# ------------------------------------------------------------------ checks
def selftest():
    rng = np.random.default_rng(0); eps = 1e-6
    P = Setup("D1", 16.0, 31); p = 5
    T = rng.standard_normal((P.N, p)); G = 1e-3 * rng.standard_normal((p, P.N)); E1 = rng.standard_normal(T.shape); E2 = rng.standard_normal(G.shape)
    global BATCH
    Y, Z, tot = draw(P, rng); f = lambda T, G: F_and_grads(T, G, Y, Z, tot)[0]
    _, dT, dG = F_and_grads(T, G, Y, Z, tot)
    print("selftest F: gradient in T %.6e vs %.6e | in G %.6e vs %.6e"
          % ((dT * E1).sum(), (f(T + eps * E1, G) - f(T - eps * E1, G)) / (2 * eps), (dG * E2).sum(), (f(T, G + eps * E2) - f(T, G - eps * E2)) / (2 * eps)))
    b0 = BATCH; BATCH = 100000; Y, Z, tot = draw(P, rng); BATCH = b0
    U = (np.eye(P.N) - T @ G @ P.A) @ P.Snu
    print("   F on 1e5 samples %.5f, exact ||U||_F^2/||S^nu||_F^2 %.5f" % (F_and_grads(T, G, Y, Z, tot)[0], np.linalg.norm(U, "fro") ** 2 / np.linalg.norm(P.Snu, "fro") ** 2))
    pb = VC(rng.uniform(-1, 1, 3)); T = rng.standard_normal((NV, PV)); E = rng.standard_normal(T.shape); Y = pb.sample(rng)
    v, Gd = vc_loss(pb, T, Y, ridge=0)
    print("selftest varcoef: gradient %.6e vs %.6e" % ((Gd * E).sum(), (vc_loss(pb, T + eps * E, Y, 0)[0] - vc_loss(pb, T - eps * E, Y, 0)[0]) / (2 * eps)))
    Snu = np.linalg.matrix_power(pb.S, NU); X = (pb.w[:, None] * Snu) / pb.w[None, :]
    s = np.linalg.eigvals(pb.S).real
    print("   X symmetric to %.1e; sigma_(p+1) %.6f against |s|_(p+1)^nu %.6f" % (np.abs(X - X.T).max(), np.linalg.svd(X, compute_uv=False)[PV], np.sort(np.abs(s))[::-1][PV] ** NU))


if __name__ == "__main__":
    a = sys.argv[1:]
    if not a:
        print(__doc__)
    elif a[0] == "pdim":
        part_pdim()
    elif a[0] == "joint":
        part_joint(a[1])
    elif a[0] == "varcoef":
        part_varcoef(a[1])
    else:
        selftest()
