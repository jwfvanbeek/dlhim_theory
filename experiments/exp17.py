"""exp17 -- Helmholtz beyond the model case (experiment E2 of the draft).

Problems (Jacobi omega = 2/3 in 1D, 4/5 in 2D; nu = 10; Euclidean inner product, which is that of B^{-1}
up to a factor whenever the Jacobi diagonal is constant):
  D1  1D, Dirichlet, real indefinite:    -u'' - kappa^2 u = f, N interior points, h = 1/(N+1)
  R1  1D, Dirichlet at 0, Sommerfeld u' - i kappa u = 0 at 1: complex symmetric, N unknowns, h = 1/N
  D2  2D, Dirichlet on the unit square, 5-point stencil, n x n points, real indefinite
  R2  2D, first-order absorbing condition on all four sides, n x n points including the boundary, complex symmetric

Parts (python exp17.py <part> [options]; see PLAN at the bottom or run `python exp17.py plan`):
  train   DeepONet with a linear branch trained with Adam on minibatches (error or residual loss)
  floor   trunk trained on the squared floor profile  ||(I - Pi_T) S^nu||_F^2 / ||S^nu||_F^2,
          then evaluated with the (transposed) Galerkin branch and with a least-squares branch
  sweep   D1 only: the same, with kappa^2 moved towards an eigenvalue (distance to resonance)

Reported for every corrector: ||U||_2 and rho(U); the bounds sigma_{p+1}(S^nu) and |s|_(p+1)^nu; the number of
amplified modes; the corrector error e_j on the amplified modes against the requirement |s_j|^{-nu}; the distance to
resonance min_j |1 - s_j|.
"""
import sys, time
import numpy as np
from nnlib import mlp_init, mlp_fwd, mlp_bwd, Adam

NU, W_HID = 10, 128


# ------------------------------------------------------------------ problems
def problem(kind, kappa, N, shift=0.0):
    """Returns A, Jacobi B (vector), mesh points X (N x d), boundary factor (N x 1)."""
    if kind == "D2":
        n = N; h = 1.0 / (n + 1)
        L1 = (2 * np.eye(n) - np.eye(n, k=1) - np.eye(n, k=-1)) / h**2
        A = np.kron(L1, np.eye(n)) + np.kron(np.eye(n), L1) - (kappa**2 + shift) * np.eye(n * n)
        xg = np.arange(1, n + 1) * h
        X = np.stack(np.meshgrid(xg, xg, indexing="ij"), -1).reshape(-1, 2)
        bf = (16 * X[:, 0] * (1 - X[:, 0]) * X[:, 1] * (1 - X[:, 1]))[:, None]
        omega = 0.8
    elif kind == "D1":
        h = 1.0 / (N + 1)
        A = (2 * np.eye(N) - np.eye(N, k=1) - np.eye(N, k=-1)) / h**2 - (kappa**2 + shift) * np.eye(N)
        X = (np.arange(1, N + 1) * h)[:, None]; bf = 4 * X * (1 - X); omega = 2.0 / 3.0
    elif kind == "R1":
        h = 1.0 / N
        A = (2 * np.eye(N) - np.eye(N, k=1) - np.eye(N, k=-1)) / h**2 - kappa**2 * np.eye(N) + 0j
        A[-1, -1] = 1 / h**2 - kappa**2 / 2 - 1j * kappa / h
        X = (np.arange(1, N + 1) * h)[:, None]; bf = X.copy(); omega = 2.0 / 3.0
    elif kind == "R2":
        # unit square, first-order absorbing condition du/dn - i kappa u = 0 on all four sides; n x n points including
        # the boundary, h = 1/(n-1); symmetric vertex-centred form (lumped mass), so A is complex symmetric
        n = N; h = 1.0 / (n - 1)
        K1 = (2 * np.eye(n) - np.eye(n, k=1) - np.eye(n, k=-1)) / h; K1[0, 0] = K1[-1, -1] = 1 / h
        W1 = h * np.eye(n); W1[0, 0] = W1[-1, -1] = h / 2
        E1 = np.zeros((n, n)); E1[0, 0] = E1[-1, -1] = 1.0
        A = (np.kron(K1, W1) + np.kron(W1, K1) - kappa**2 * np.kron(W1, W1)
             - 1j * kappa * (np.kron(E1, W1) + np.kron(W1, E1))) / h**2
        xg = np.arange(n) * h
        X = np.stack(np.meshgrid(xg, xg, indexing="ij"), -1).reshape(-1, 2)
        bf = np.ones((n * n, 1)); omega = 0.8
    else:
        raise ValueError(kind)
    return A, omega / np.diag(A), X, bf


class Setup:
    def __init__(self, kind, kappa, N, shift=0.0):
        self.kind, self.kappa = kind, kappa
        self.A, self.b, self.X, self.bf = problem(kind, kappa, N, shift)
        self.N = self.A.shape[0]
        self.cplx = np.iscomplexobj(self.A)
        self.S = np.eye(self.N) - self.b[:, None] * self.A
        self.Snu = np.linalg.matrix_power(self.S, NU)
        if self.cplx:
            s, Psi = np.linalg.eig(self.S)
        else:                                    # symmetric pencil: S = I - B A, B SPD diagonal
            bh = np.sqrt(self.b)
            mu, Wv = np.linalg.eigh(bh[:, None] * self.A * bh[None, :])
            s, Psi = 1 - mu, bh[:, None] * Wv
        o = np.argsort(-np.abs(s))
        self.s, self.Psi = s[o], Psi[:, o] / np.linalg.norm(Psi[:, o], axis=0)
        self.sig = np.linalg.svd(self.Snu, compute_uv=False)
        self.namp = int((np.abs(self.s) > 1).sum())
        self.res = np.abs(1 - self.s).min()

    def describe(self):
        return ("%s kappa=%g N=%d | amplified modes %d (sigma>=1: %d) | distance to resonance %.1e | cond(Psi) %.1f"
                % (self.kind, self.kappa, self.N, self.namp, int((self.sig >= 1).sum()), self.res,
                   np.linalg.cond(self.Psi) if self.cplx else 1.0))


# ------------------------------------------------------------------ trunk (real, or complex with 2p real outputs)
def trunk_eval(par, P, p):
    Tau, cache = mlp_fwd(par, P.X)
    T = P.bf * (Tau[:, :p] + 1j * Tau[:, p:]) if P.cplx else P.bf * Tau
    return T, cache


def trunk_grad(par, P, cache, Gd):
    """Gd with dL = Re tr(dT^* Gd)."""
    d = np.hstack([Gd.real, Gd.imag]) if P.cplx else np.real(Gd)
    return mlp_bwd(par, cache, P.bf * d)


def new_trunk(P, p, rng):
    return mlp_init([P.X.shape[1], W_HID, W_HID, 2 * p if P.cplx else p], rng)


# ------------------------------------------------------------------ evaluation
def branch(P, T, kind):
    if kind == "galerkin":                       # plain transpose, also for complex symmetric A
        return np.linalg.solve(T.T @ P.A @ T, T.T)
    AT = P.A @ T                                 # least squares / minimal residual: argmin ||A T c - r||
    return np.linalg.solve(AT.conj().T @ AT, AT.conj().T)


def evaluate(P, T, M, p, label):
    U = (np.eye(P.N) - M @ P.A) @ P.Snu
    nrm = np.linalg.norm(U, 2); rho = np.max(np.abs(np.linalg.eigvals(U)))
    e = np.linalg.norm(P.Psi - M @ (P.A @ P.Psi), axis=0)
    Q, sv, _ = np.linalg.svd(T, full_matrices=False); Q = Q[:, sv > 1e-9 * sv[0]]
    sin = np.linalg.norm(P.Psi - Q @ (Q.conj().T @ P.Psi), axis=0)
    a = slice(0, P.namp)
    need = np.abs(P.s[a]) ** (-NU)
    print("   %-28s ||U||_2 %8.3f  rho %7.4f | bounds: sigma_(p+1) %.4f, |s|_(p+1)^nu %.4f | amplified modes: %d of %d with e_j < |s_j|^-nu, "
          "max e_j %.3f, max sin(theta_j) %.3f | learned (e_j<=1/2): %d | rank %d"
          % (label, nrm, rho, P.sig[p], np.abs(P.s[p]) ** NU, int((e[a] < need).sum()), P.namp,
             e[a].max() if P.namp else 0, sin[a].max() if P.namp else 0, int((e <= 0.5).sum()), Q.shape[1]), flush=True)
    return dict(norm=nrm, rho=rho, e=e, sin=sin)


# ------------------------------------------------------------------ part: trunk trained on the floor profile
def train_floor(P, p, seed, nsteps, lr=1e-3):
    rng = np.random.default_rng(seed)
    par = new_trunk(P, p, rng)
    C = P.Snu @ P.Snu.conj().T
    tot = np.trace(C).real
    opt = Adam(par, lr)
    for k in range(nsteps):
        T, cache = trunk_eval(par, P, p)
        sc = 1 / np.linalg.norm(T, 2); T = sc * T
        Tc = T.conj().T
        H = Tc @ T
        M = np.linalg.inv(H + 1e-8 * np.linalg.eigvalsh(H).max() * np.eye(p))
        CT = C @ T
        Gd = -2 * (CT @ M - T @ (M @ (Tc @ CT) @ M)) / tot
        par = opt.step(par, trunk_grad(par, P, cache, sc * Gd))
    T, _ = trunk_eval(par, P, p)
    return T / np.linalg.norm(T, 2)


def floor_loss(P, T):
    Q, _ = np.linalg.qr(T)
    return 1 - np.linalg.norm(Q.conj().T @ P.Snu, "fro") ** 2 / np.linalg.norm(P.Snu, "fro") ** 2


def part_floor(kind, kappa, N, p, seeds, nsteps, shift=0.0):
    P = Setup(kind, kappa, N, shift)
    print(P.describe() + " | p = %d" % p, flush=True)
    out = []
    for seed in range(seeds):
        t0 = time.time()
        T = train_floor(P, p, seed, nsteps)
        ideal = 1 - (P.sig[:p] ** 2).sum() / (P.sig**2).sum()
        print("  seed %d: objective %.3e (minimum possible %.3e), %.0f s" % (seed, floor_loss(P, T), ideal, time.time() - t0), flush=True)
        Q, sv, _ = np.linalg.svd(T, full_matrices=False)
        r1 = evaluate(P, T, Q @ Q.conj().T @ np.linalg.inv(P.A), p, "ideal branch (needs A^-1)")
        Ac = T.T @ P.A @ T
        print("     coarse matrix: smallest |eigenvalue| / largest = %.1e" % (np.abs(np.linalg.eigvals(Ac)).min() / np.abs(np.linalg.eigvals(Ac)).max()))
        r2 = evaluate(P, T, T @ branch(P, T, "galerkin"), p, "Galerkin branch")
        r3 = evaluate(P, T, T @ branch(P, T, "ls"), p, "least-squares branch")
        out.append([r1["norm"], r1["rho"], r2["norm"], r2["rho"], r3["norm"], r3["rho"], P.sig[p], np.abs(P.s[p]) ** NU, P.res])
    return np.array(out)


# ------------------------------------------------------------------ part: minibatch DeepONet
def part_train(kind, kappa, N, p, loss, batch, seeds, nsteps, lr=1e-3):
    P = Setup(kind, kappa, N)
    print(P.describe() + " | p = %d, %s loss, minibatch %d" % (p, loss, batch), flush=True)
    Ainv = np.linalg.inv(P.A)
    Ah = P.A.conj().T
    cn = 1.0 / np.linalg.norm(Ainv, 2) if loss == "error" else 1.0 / np.linalg.norm(P.A, 2)   # scale of the loss
    out = []
    for seed in range(seeds):
        rng = np.random.default_rng(seed)
        par = new_trunk(P, p, rng)
        T0, _ = trunk_eval(par, P, p); scale = 1 / np.linalg.norm(T0, 2)
        Wr = np.zeros((2 if P.cplx else 1, p, P.N))
        opt = Adam(par + [Wr], lr)
        for k in range(nsteps):
            T, cache = trunk_eval(par, P, p); T = scale * T
            Wb = Wr[0] + 1j * Wr[1] if P.cplx else Wr[0]
            F = rng.standard_normal((P.N, batch))
            if P.cplx:
                F = (F + 1j * rng.standard_normal((P.N, batch))) / np.sqrt(2)
            WF = Wb @ F
            if loss == "error":
                Y = cn**2 * (T @ WF - Ainv @ F) / batch                    # G = Y F^*
            else:
                Y = cn**2 * (Ah @ (P.A @ (T @ WF) - F)) / batch
            gT = Y @ WF.conj().T                                           # G W^*
            gW = (T.conj().T @ Y) @ F.conj().T                             # T^* G
            gWr = np.stack([gW.real, gW.imag]) if P.cplx else np.real(gW)[None]
            new = opt.step(par + [Wr], trunk_grad(par, P, cache, scale * gT) + [gWr])
            par, Wr = new[:-1], new[-1]
        T, _ = trunk_eval(par, P, p); T = scale * T
        Wb = Wr[0] + 1j * Wr[1] if P.cplx else Wr[0]
        print("  seed %d:" % seed, flush=True)
        r1 = evaluate(P, T, T @ Wb, p, "trained branch")
        r2 = evaluate(P, T, T @ branch(P, T, "galerkin"), p, "Galerkin branch, same trunk")
        r3 = evaluate(P, T, T @ branch(P, T, "ls"), p, "least-squares, same trunk")
        out.append([r1["norm"], r1["rho"], r2["norm"], r2["rho"], r3["norm"], r3["rho"], P.sig[p], np.abs(P.s[p]) ** NU, P.res])
    return np.array(out)


# ------------------------------------------------------------------ gradient checks
def selftest():
    for kind, kappa, N in (("D1", 16.0, 31), ("R1", 16.0, 32), ("D2", 6.0, 7)):
        P = Setup(kind, kappa, N); p = 4
        rng = np.random.default_rng(0); par = new_trunk(P, p, rng)
        C = P.Snu @ P.Snu.conj().T; tot = np.trace(C).real
        def L(par):
            T, _ = trunk_eval(par, P, p); H = T.conj().T @ T
            return 1 - np.trace(np.linalg.solve(H + 1e-4 * np.eye(p), T.conj().T @ C @ T)).real / tot
        T, cache = trunk_eval(par, P, p); M = np.linalg.inv(T.conj().T @ T + 1e-4 * np.eye(p)); CT = C @ T
        g = trunk_grad(par, P, cache, -2 * (CT @ M - T @ (M @ (T.conj().T @ CT) @ M)) / tot)
        i = np.unravel_index(np.argmax(np.abs(g[2])), g[2].shape); eps = 1e-6
        pp = [q.copy() for q in par]; pp[2][i] += eps; pm = [q.copy() for q in par]; pm[2][i] -= eps
        print("selftest %s floor objective: analytic %.6e, finite difference %.6e" % (kind, g[2][i], (L(pp) - L(pm)) / (2 * eps)))
        # minibatch losses
        F = rng.standard_normal((P.N, 5)) + (1j * rng.standard_normal((P.N, 5)) if P.cplx else 0)
        Wr = rng.standard_normal((2 if P.cplx else 1, p, P.N)) * 1e-3; Ainv = np.linalg.inv(P.A)
        for loss in ("error", "residual"):
            def Lm(par, Wr):
                T, _ = trunk_eval(par, P, p); Wb = Wr[0] + 1j * Wr[1] if P.cplx else Wr[0]
                R = (T @ Wb - Ainv) @ F if loss == "error" else P.A @ T @ Wb @ F - F
                return 0.5 * np.linalg.norm(R) ** 2
            T, cache = trunk_eval(par, P, p); Wb = Wr[0] + 1j * Wr[1] if P.cplx else Wr[0]; WF = Wb @ F
            Y = (T @ WF - Ainv @ F) if loss == "error" else P.A.conj().T @ (P.A @ (T @ WF) - F)
            g = trunk_grad(par, P, cache, Y @ WF.conj().T); gW = (T.conj().T @ Y) @ F.conj().T
            i = np.unravel_index(np.argmax(np.abs(g[2])), g[2].shape)
            pp = [q.copy() for q in par]; pp[2][i] += eps; pm = [q.copy() for q in par]; pm[2][i] -= eps
            Wp = Wr.copy(); Wp[-1, 1, 2] += eps; Wm = Wr.copy(); Wm[-1, 1, 2] -= eps
            gw = gW.imag[1, 2] if P.cplx else gW.real[1, 2]
            print("   %-8s loss: trunk %.6e vs %.6e | branch %.6e vs %.6e"
                  % (loss, g[2][i], (Lm(pp, Wr) - Lm(pm, Wr)) / (2 * eps), gw, (Lm(par, Wp) - Lm(par, Wm)) / (2 * eps)))


# ------------------------------------------------------------------ run plan
PLAN = """
# 1D, real, Dirichlet; kappa h = 1/4, so 5, 10, 20 amplified modes; trunk dimension scaled with kappa
A1  python exp17.py train D1 16 63  16 <error|residual> <32|128>     # and: D1 32 127 32,  D1 64 255 64
A2  python exp17.py floor D1 16 63  16                                # and: D1 32 127 32,  D1 64 255 64,  D1 64 255 32
A3  python exp17.py sweep D1 16 63  16                                # distance to resonance 3e-3 ... 1e-5
A4  python exp17.py floor D1 32 127 <8|10|13>                         # p below / at / above the 10 amplified modes
# 1D, complex symmetric (Sommerfeld condition at x = 1)
B1  python exp17.py floor R1 16 64  16      and   R1 32 128 32
B2  python exp17.py train R1 16 64  16 <error|residual> 128
# 2D, real, Dirichlet, 31 x 31 points, 8 amplified modes
C1  python exp17.py floor D2 12 31 32
C2  python exp17.py train D2 12 31 32 <error|residual> 128
# 2D, complex symmetric (absorbing condition on all sides), 32 x 32 points
D1  python exp17.py floor R2 12 32 32
D2  python exp17.py train R2 12 32 32 <error|residual> 128
Environment: STEPS (default 100000; 50000 suggested for D2 and N = 255), SEEDS (default 2).
"""

if __name__ == "__main__":
    import os
    part = sys.argv[1]
    nsteps = int(os.environ.get("STEPS", 100000)); seeds = int(os.environ.get("SEEDS", 2))
    if part == "plan":
        print(PLAN)
    elif part == "selftest":
        selftest()
    elif part == "describe":
        for kind, kappa, N in (("D1", 16, 63), ("D1", 32, 127), ("D1", 64, 255), ("R1", 16, 64), ("R1", 32, 128), ("D2", 12, 31)):
            P = Setup(kind, float(kappa), N)
            print(P.describe(), "| sigma_33 %.3f, |s|_33^nu %.3f" % (P.sig[32], np.abs(P.s[32]) ** NU))
    else:
        kind, kappa, N, p = sys.argv[2], float(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
        tag = "%s_%s_k%g_N%d_p%d" % (part, kind, kappa, N, p)
        if part == "floor":
            res = part_floor(kind, kappa, N, p, seeds, nsteps)
        elif part == "train":
            loss, batch = sys.argv[6], int(sys.argv[7]); tag += "_%s_b%d" % (loss, batch)
            res = part_train(kind, kappa, N, p, loss, batch, seeds, nsteps)
        elif part == "sweep":
            P0 = Setup(kind, kappa, N)
            j = int(np.argmin(np.abs(1 - P0.s))); mu = (1 - P0.s[j]) / P0.b[0]      # eigenvalue of A nearest zero
            res = []
            for d in (3e-3, 1e-3, 1e-4, 1e-5):
                shift = mu - np.sign(mu) * d / P0.b[0]                              # leaves |1 - s_j| = d (to first order)
                res.append(part_floor(kind, kappa, N, p, 1, nsteps, shift=float(np.real(shift)))[0])
            res = np.array(res)
        np.save("exp17_" + tag + ".npy", res)
