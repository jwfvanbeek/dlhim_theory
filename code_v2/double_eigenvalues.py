"""Question on cond(Psi): on the square the smoother has double eigenvalues, so
the condition number of an eigenvector matrix depends on the basis chosen."""
from common import *
for name, A, om in (("1D Sommerfeld kappa=32", sommerfeld_1d(128, 32)[0], 2/3), ("2D absorbing kappa=12", absorbing_2d(32, 12)[0], .8)):
    S, _ = smoother(A, om); ev, V = np.linalg.eig(S)
    D = abs(ev[:, None]-ev); np.fill_diagonal(D, 9)
    used = np.zeros(len(ev), bool); C = []
    for i in range(len(ev)):
        if not used[i]:
            g = np.where((abs(ev-ev[i]) < 1e-8) & ~used)[0]; used[g] = True; C.append(np.linalg.qr(V[:, g])[0])
    print(f"{name}: {(D.min(1) < 1e-10).sum()} of {len(ev)} eigenvalues repeated; cond(Psi) as returned by eig "
          f"{np.linalg.cond(V):.1f}, with orthonormal bases of the eigenspaces {np.linalg.cond(np.hstack(C)):.1f}")
