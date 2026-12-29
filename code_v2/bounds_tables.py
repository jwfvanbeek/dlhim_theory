"""Recomputes the numbers of the paper that need no training: lower bounds and
numbers of amplified modes of Tables 3, 4 and 7, the examples of Section 5.2
(p = 8, 10, 13; nu = 10, 20, 40), the ranges of Section 5.4 and the aliasing
bounds of Appendix C.1. The variable-coefficient row of Table 7 is not included."""
from common import *


def row(name, A, om, p, nu=NU):
    S, d = smoother(A, om); X = np.linalg.matrix_power(S, nu)
    if np.isrealobj(A):                       # inner product of B^{-1}
        r = np.sqrt(d); X = r[:, None]*X/r[None]
    sv = np.linalg.svd(X, compute_uv=False); s = abs(np.linalg.eigvals(S))
    print(f"{name:32s} p={p:3d} bound={sv[p]:.6g}  modes |s|>1: {(s>1).sum()}  sing. values >=1: {(sv>=1).sum()}")
    return s


print("--- Tables 3 and 4")
for k, N, p in [(16, 63, 16), (32, 127, 32), (64, 255, 64), (64, 255, 32)]:
    row(f"1D Dirichlet kappa={k}", dirichlet_1d(N, k)[0], 2/3, p)
for k, N, p in [(16, 64, 16), (32, 128, 32), (24, 128, 32)]:
    row(f"1D Sommerfeld kappa={k}", sommerfeld_1d(N, k)[0], 2/3, p)
row("2D Dirichlet kappa=12", dirichlet_2d(31, 12)[0], .8, 32)
for p in (32, 64):
    row("2D absorbing kappa=12", absorbing_2d(32, 12)[0], .8, p)
print("--- Table 7")
for N in (63, 127, 255, 511):
    row(f"1D Poisson N={N}", dirichlet_1d(N)[0], 2/3, 32)
row("2D Poisson 31x31", dirichlet_2d(31)[0], .8, 32)
t = np.sin(np.arange(1, 64)*np.pi/128)**2
print("2D Poisson 63x63 (closed form)", np.sort(abs(1-.8*(t[:, None]+t)).ravel())[::-1][32]**10)
print("--- Section 5.2")
for p in (8, 10, 13):
    row("kappa=32, N=127", dirichlet_1d(127, 32)[0], 2/3, p)
for nu in (10, 20, 40):
    s = row(f"kappa=32, N=63, nu={nu}", dirichlet_1d(63, 32)[0], 2/3, 16, nu); a = s[s > 1]
    print(f"    amplification {min(a)**nu:.3g} to {max(a)**nu:.3g}, weakest mode {100*min(a)**(2*nu)/(s**(2*nu)).sum():.3g} % of tr")
print("--- Section 5.4, 81 wavenumbers in [16,32]")
for m, f in MEDIA.items():
    c, mn, b = [], [], []
    for k in np.linspace(16, 32, 81):
        A = dirichlet_1d(127, k, f)[0]; q = 1/np.sqrt(np.diag(A)); s = 1 - 2/3*np.linalg.eigvalsh(q[:, None]*A*q)
        c.append((s > 1).sum()); mn.append(min(abs(1-s))); b.append(np.sort(abs(s))[::-1][32]**10)
    print(f"{m:14s} amplified {min(c)}-{max(c)}, min|1-s| {min(mn):.2g}, bound {min(b):.3f}-{max(b):.3f}")
print("--- Appendix C.1, sensors at the midpoints of m equal cells")
for N, ms in ((63, (32,)), (127, (32, 64)), (255, (32, 64)), (511, (32, 64))):
    A, x = dirichlet_1d(N); al, V = np.linalg.eigh(A); X = np.linalg.matrix_power(smoother(A, 2/3)[0], 10)
    Y = (V*np.sqrt(al)) @ V.T @ X @ (V/np.sqrt(al)) @ V.T; Ai = (V/np.sqrt(al)) @ V.T
    for m in ms:
        R = np.array([np.interp((np.arange(m)+.5)/m, np.r_[0, x, 1], np.r_[0, e, 0]) for e in np.eye(N)]).T
        print(f"N={N} m={m}: {np.linalg.norm(Y @ sl.null_space(R @ A @ X @ Ai), 2):.4g}")
