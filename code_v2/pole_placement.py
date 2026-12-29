"""Remark 10: a trunk of dimension p < n_- can give rho(U) < 1, but not a
contraction in norm. N = 15, kappa = 8, nu = 2, p = 1 (random trunk), n_- = 2."""
from common import *
A, _ = dirichlet_1d(15, 8.); S, _ = smoother(A, 2/3); X = np.linalg.matrix_power(S, 2)
T = np.random.default_rng(0).standard_normal((15, 1)); w, V = np.linalg.eigh(X); b = V.T @ T[:, 0]
target = w.copy(); bad = abs(w) >= .9; target[bad] = np.linspace(.5, .85, bad.sum())
K = np.array([np.prod(w[i]-target)/np.prod(np.delete(w[i]-w, i)) for i in range(15)])/b @ V.T
G = K @ np.linalg.inv(A @ X); U = (np.eye(15) - T @ G[None] @ A) @ X
print(f"n_- = {(np.linalg.eigvalsh(A) < 0).sum()}, p = 1: rho(S^nu) = {max(abs(w)):.3f}, rho(U) = {max(abs(np.linalg.eigvals(U))):.3f}, norm(U) = {np.linalg.norm(U, 2):.1f}")
