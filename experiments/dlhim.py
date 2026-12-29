"""dlhim -- shared code for the reruns with minibatch objectives (exp26 and later).

Problems (discretisations as in exp17, so that the bounds are the same numbers as before; nu = 10 Jacobi steps):
  P1  Poisson 1D, Dirichlet, N interior points, h = 1/(N+1)                         Jacobi omega = 2/3
  P2  Poisson on the unit square, 5-point stencil, N x N interior points            omega = 4/5
  D1  Helmholtz 1D, Dirichlet:  -u'' - kappa^2 u = f                                omega = 2/3
  R1  Helmholtz 1D, Dirichlet at 0, Sommerfeld u' - i kappa u = 0 at 1; N unknowns, h = 1/N, complex symmetric
  D2  Helmholtz on the unit square, Dirichlet, N x N interior points                omega = 4/5
  R2  Helmholtz on the unit square, first-order absorbing condition on all sides, N x N points including the
      boundary, complex symmetric
Trunk network: d -> 128 -> 128 -> p (tanh), times a boundary factor; 2p real outputs for complex problems.

Trunk objective (Section "Objectives for the trunk and for the branch" of the paper), in the Euclidean inner product:
      L(T) = ||(I - Pi_T) S^nu||_F^2 / ||S^nu||_F^2 .
  SAMPLED (default): each step draws `batch` random vectors xi, smooths them, Y = S^nu xi (nu sparse products with A
  per vector, no matrix S^nu is formed), and uses  L_B(T) = ||(I - Pi_T) Y||_F^2 / ||Y||_F^2 .
  EXACT (exact=True): the trace formula with C = S^nu (S^nu)^*, as in exp17 (dense n x n matrices).
  EXACT, MATRIX-FREE (exact="mf"): the same objective with C T = S^nu ((S^nu)^* T), i.e. 2 p nu sparse products with A
  and A^* per step and nothing of size n x n; the constant ||S^nu||_F^2 in the denominator is estimated once.
  Adam with a constant step 1e-3.  A ridge of 1e-8 times its largest eigenvalue is added to the p x p matrix T^* T in the
  training loss only.
Evaluation (always exact, from the orthogonalised trunk, no ridge): the lower bound sigma_{p+1}(S^nu), the floor of the
  trunk ||(I - Pi_T) S^nu||_2, and norm and spectral radius of the cycle with the Galerkin branch formed with the
  transpose.  The norm of the cycle is the energy norm for the Poisson problems and the Euclidean norm otherwise.
"""
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import LinearOperator, svds, eigs
from nnlib import mlp_init, mlp_fwd, mlp_bwd, Adam

NU, W_HID, BIG = 10, 128, 1500


# ------------------------------------------------------------------ problems
def problem(kind, kappa, N):
    """Returns A, the Jacobi vector b = omega / diag(A), the mesh points X (n x d), the boundary factor (n x 1)."""
    if kind in ("P1", "P2"):
        kappa = 0.0
    if kind in ("D2", "P2"):
        n = N; h = 1.0 / (n + 1)
        L1 = (2 * np.eye(n) - np.eye(n, k=1) - np.eye(n, k=-1)) / h**2
        A = np.kron(L1, np.eye(n)) + np.kron(np.eye(n), L1) - kappa**2 * np.eye(n * n)
        xg = np.arange(1, n + 1) * h
        X = np.stack(np.meshgrid(xg, xg, indexing="ij"), -1).reshape(-1, 2)
        bf = (16 * X[:, 0] * (1 - X[:, 0]) * X[:, 1] * (1 - X[:, 1]))[:, None]
        omega = 0.8
    elif kind in ("D1", "P1"):
        h = 1.0 / (N + 1)
        A = (2 * np.eye(N) - np.eye(N, k=1) - np.eye(N, k=-1)) / h**2 - kappa**2 * np.eye(N)
        X = (np.arange(1, N + 1) * h)[:, None]; bf = 4 * X * (1 - X); omega = 2.0 / 3.0
    elif kind == "R1":
        h = 1.0 / N
        A = (2 * np.eye(N) - np.eye(N, k=1) - np.eye(N, k=-1)) / h**2 - kappa**2 * np.eye(N) + 0j
        A[-1, -1] = 1 / h**2 - kappa**2 / 2 - 1j * kappa / h
        X = (np.arange(1, N + 1) * h)[:, None]; bf = X.copy(); omega = 2.0 / 3.0
    elif kind == "R2":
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
    def __init__(self, kind, kappa, N):
        self.kind, self.kappa = kind, kappa
        self.A, self.b, self.X, self.bf = problem(kind, kappa, N)
        self.N = self.A.shape[0]
        self.cplx = np.iscomplexobj(self.A); self.spd = kind in ("P1", "P2")
        self.Asp = sp.csr_matrix(self.A)
        S = np.eye(self.N) - self.b[:, None] * self.A
        if self.cplx:
            self.Snu = np.linalg.matrix_power(S, NU)
            s, Psi = np.linalg.eig(S)
            self.sig = np.linalg.svd(self.Snu, compute_uv=False)
        else:                                     # the Jacobi diagonal is constant for these problems: S is symmetric
            s, Psi = np.linalg.eigh((S + S.T) / 2)
            self.Snu = (Psi * s**NU) @ Psi.T
            self.sig = np.sort(np.abs(s) ** NU)[::-1]
        o = np.argsort(-np.abs(s))
        self.s, self.Psi = s[o], Psi[:, o] / np.linalg.norm(Psi[:, o], axis=0)
        self.namp = int((np.abs(self.s) > 1).sum())

    def smooth(self, Y):
        """S^nu Y with nu sparse products with A."""
        for _ in range(NU):
            Y = Y - self.b[:, None] * (self.Asp @ Y)
        return Y

    def smooth_adj(self, V):
        """(S^nu)^* V with nu sparse products with A^* (S = I - B A, so S^* = I - A^* B^*)."""
        if not hasattr(self, "AspH"):
            self.AspH = self.Asp.conj().T.tocsr()
        for _ in range(NU):
            V = V - self.AspH @ (np.conj(self.b)[:, None] * V)
        return V

    def describe(self):
        return ("%s kappa=%g, %d unknowns, %d amplified modes (sigma >= 1: %d)"
                % (self.kind, self.kappa, self.N, self.namp, int((self.sig >= 1).sum())))


# ------------------------------------------------------------------ trunk network
def new_trunk(P, p, rng):
    return mlp_init([P.X.shape[1], W_HID, W_HID, 2 * p if P.cplx else p], rng)


def trunk_eval(par, P, p):
    Tau, cache = mlp_fwd(par, P.X)
    T = P.bf * (Tau[:, :p] + 1j * Tau[:, p:]) if P.cplx else P.bf * Tau
    return T, cache


def trunk_grad(par, P, cache, Gd):
    """Gd with dL = Re tr(dT^* Gd)."""
    d = np.hstack([Gd.real, Gd.imag]) if P.cplx else np.real(Gd)
    return mlp_bwd(par, cache, P.bf * d)


def train_trunk(P, p, seed, nsteps, batch=128, exact=False, lr=1e-3, ridge=1e-8):
    """Adam on the trunk objective.  exact=False: sampled on minibatches (default).  exact=True: exact, with the dense
    matrix C = S^nu (S^nu)^* (as in exp17).  exact="mf": exact and MATRIX-FREE, C T = S^nu ((S^nu)^* T) with 2 p nu sparse
    products with A and A^* per step; the same objective as exact=True up to the constant in the denominator.
    Returns the network parameters."""
    rng = np.random.default_rng(seed)
    par = new_trunk(P, p, rng); opt = Adam(par, lr)
    if exact == "mf":                             # only a scale: ||S^nu||_F^2 estimated once from 1024 probes
        totC = (np.abs(P.smooth(np.random.default_rng(12345).standard_normal((P.N, 1024)))) ** 2).sum() / 1024
    elif exact:
        C = P.Snu @ P.Snu.conj().T; totC = np.trace(C).real
    for k in range(nsteps):
        T, cache = trunk_eval(par, P, p)
        sc = 1 / np.linalg.norm(T, 2); T = sc * T
        Tc = T.conj().T; H = Tc @ T
        M = np.linalg.inv(H + ridge * np.linalg.eigvalsh(H).max() * np.eye(p))
        if exact == "mf":                         # C T = S^nu ((S^nu)^* T): 2 p nu products with A, nothing dense
            CT, tot = P.smooth(P.smooth_adj(T)), totC
        elif exact:
            CT, tot = C @ T, totC
        else:
            xi = rng.standard_normal((P.N, batch))
            if P.cplx:
                xi = (xi + 1j * rng.standard_normal((P.N, batch))) / np.sqrt(2)
            Y = P.smooth(xi); CT, tot = Y @ (Y.conj().T @ T), (np.abs(Y) ** 2).sum()
        Gd = -2 * (CT @ M - T @ (M @ (Tc @ CT) @ M)) / tot
        par = opt.step(par, trunk_grad(par, P, cache, sc * Gd))
    return par


# ------------------------------------------------------------------ evaluation
def orth(T, tol=1e-9):
    Q, sv, _ = np.linalg.svd(T, full_matrices=False)
    return Q[:, sv > tol * sv[0]]


def _norm2(M):
    if M.shape[0] <= BIG:
        return np.linalg.norm(M, 2)
    return svds(LinearOperator(M.shape, matvec=lambda v: M @ v, rmatvec=lambda v: M.conj().T @ v, dtype=M.dtype),
                k=1, return_singular_vectors=False)[0]


def _rho(M):
    if M.shape[0] <= BIG:
        return np.abs(np.linalg.eigvals(M)).max()
    return np.abs(eigs(LinearOperator(M.shape, matvec=lambda v: M @ v, dtype=M.dtype), k=1, which="LM",
                       return_eigenvectors=False)).max()


def evaluate(P, par, p):
    """Exact evaluation of a trained trunk on the problem P (which may be a finer mesh than the one trained on)."""
    T, _ = trunk_eval(par, P, p); Q = orth(T)
    E = P.Snu - Q @ (Q.conj().T @ P.Snu)
    U = P.Snu - Q @ np.linalg.solve(Q.T @ P.A @ Q, Q.T @ (P.A @ P.Snu))        # Galerkin branch, plain transpose
    if P.spd:                                                                # energy norm: || L^T U L^-T ||_2, A = L L^T
        Lc = np.linalg.cholesky(P.A); nrm = _norm2(np.linalg.solve(Lc, (Lc.T @ U).T).T)
    else:
        nrm = _norm2(U)
    a = slice(0, P.namp)
    sin = np.linalg.norm(P.Psi[:, a] - Q @ (Q.conj().T @ P.Psi[:, a]), axis=0)
    return dict(bound=P.sig[p], floor=_norm2(E), L=np.linalg.norm(E, "fro") ** 2 / (P.sig**2).sum(),
                Lmin=(P.sig[p:] ** 2).sum() / (P.sig**2).sum(), norm=nrm, rho=_rho(U),
                met=int((np.abs(P.s[a]) ** NU * sin < 1).sum()), namp=P.namp, rank=Q.shape[1])


def fmt(r):
    return ("bound %.4g | floor %.4g, Galerkin norm %.4g, rho %.4g | L %.3e (min %.3e) | amplified modes met %d of %d | rank %d"
            % (r["bound"], r["floor"], r["norm"], r["rho"], r["L"], r["Lmin"], r["met"], r["namp"], r["rank"]))
