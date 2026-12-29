"""Matrices, smoothers and trunks shared by the scripts of this folder.

Written for the checks of CAMWA_paper_v2.tex (December 2026); needs numpy and
scipy only. Notation as in the paper: S = I - omega D^{-1} A, nu smoothing
steps, trunk T (n x p), Galerkin branch G = (T^T A T)^{-1} T^T with the plain
transpose, one cycle U = (I - T G A) S^nu.
"""
import numpy as np
import scipy.linalg as sl

NU = 10


# ---------------------------------------------------------------- problems
def dirichlet_1d(N, kappa=0.0, n2=None):
    """-u'' - kappa^2 n(x)^2 u on (0,1), u(0)=u(1)=0, h = 1/(N+1)."""
    h = 1.0 / (N + 1)
    x = np.arange(1, N + 1) * h
    A = (2 * np.eye(N) - np.eye(N, k=1) - np.eye(N, k=-1)) / h**2
    return A - np.diag(kappa**2 * (np.ones(N) if n2 is None else n2(x))), x


def sommerfeld_1d(N, kappa):
    """u(0)=0, u'(1) = i kappa u(1); h = 1/N, half cell at x = 1."""
    h = 1.0 / N
    x = np.arange(1, N + 1) * h
    A = ((2 * np.eye(N) - np.eye(N, k=1) - np.eye(N, k=-1)) / h**2).astype(complex)
    A -= kappa**2 * np.eye(N)
    A[-1, :] = 0
    A[-1, -1] = 1 / h**2 - kappa**2 / 2 - 1j * kappa / h
    A[-1, -2] = -1 / h**2
    return A, x


def dirichlet_2d(N, kappa=0.0):
    A, x = dirichlet_1d(N)
    I = np.eye(N)
    X, Y = np.meshgrid(x, x, indexing="ij")
    return (np.kron(A, I) + np.kron(I, A) - kappa**2 * np.eye(N * N),
            np.column_stack([X.ravel(), Y.ravel()]))


def absorbing_2d(N, kappa):
    """d_n u = i kappa u on the four sides, N x N nodes with the boundary,
    h = 1/(N-1). Symmetric (lumped, half cells) scaling."""
    h = 1.0 / (N - 1)
    x = np.arange(N) * h
    K = 2 * np.eye(N) - np.eye(N, k=1) - np.eye(N, k=-1)
    K[0, 0] = K[-1, -1] = 1
    K = K / h
    m = np.full(N, h); m[0] = m[-1] = h / 2
    M = np.diag(m)
    B = np.zeros((N, N)); B[0, 0] = B[-1, -1] = 1
    A = (np.kron(K, M) + np.kron(M, K) - kappa**2 * np.kron(M, M)
         - 1j * kappa * (np.kron(B, M) + np.kron(M, B)))
    X, Y = np.meshgrid(x, x, indexing="ij")
    return A, np.column_stack([X.ravel(), Y.ravel()])


MEDIA = {
    "smooth": lambda x: 1 + 0.5 * np.sin(2 * np.pi * x),
    "layered 2.25": lambda x: np.where(x < 0.5, 1.0, 2.25),
    "layered 9": lambda x: np.where(x < 0.5, 1.0, 9.0),
}


# ---------------------------------------------------------------- cycle
def smoother(A, omega):
    d = np.diag(A)
    return np.eye(len(A)) - omega * A / d[:, None], d


def galerkin_cycle(A, X, Q):
    """U = (I - Q (Q^T A Q)^{-1} Q^T A) X for a basis Q of the trunk."""
    return X - Q @ np.linalg.solve(Q.T @ A @ Q, Q.T @ (A @ X))


# ---------------------------------------------------------------- untrained trunk
def untrained_trunk(points, p, factor, seed, cplx=False, width=128):
    """tanh network d -> width -> width -> p at initialisation. Weights and
    biases uniform on (-m^{-1/2}, m^{-1/2}), m the number of inputs of a layer."""
    rng = np.random.default_rng(seed)
    t = np.asarray(points, float).reshape(len(points), -1)
    q = 2 * p if cplx else p
    for k, (a, b) in enumerate([(t.shape[1], width), (width, width), (width, q)]):
        c = 1 / np.sqrt(a)
        t = t @ rng.uniform(-c, c, (a, b)) + rng.uniform(-c, c, b)
        if k < 2:
            t = np.tanh(t)
    if cplx:
        t = t[:, :p] + 1j * t[:, p:]
    return factor[:, None] * t


def orth(T, tol):
    """Orthonormal basis of the directions with singular value > tol * largest."""
    Q, s, _ = np.linalg.svd(T, full_matrices=False)
    return Q[:, s > tol * s[0]]
