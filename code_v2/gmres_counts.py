"""GMRES and stand-alone counts of Table 6 for the methods without training:
interpolation from every 2nd / 4th node, shifted Laplacian, smoothing only, and
the best possible trunk. Takes a few minutes."""
from common import *


def gmres(A, Minv, b, tol=1e-8, mx=200):
    Q = [b/np.linalg.norm(b)]; H = np.zeros((mx+1, mx), complex); be = np.linalg.norm(b)
    for j in range(mx):
        v = A @ (Minv @ Q[j])
        for _ in (0, 1):
            for i in range(j+1):
                c = np.vdot(Q[i], v); H[i, j] += c; v = v - c*Q[i]
        H[j+1, j] = np.linalg.norm(v); Q.append(v/H[j+1, j])
        e = np.zeros(j+2, complex); e[0] = be
        y = np.linalg.lstsq(H[:j+2, :j+1], e, rcond=None)[0]
        if np.linalg.norm(e - H[:j+2, :j+1] @ y) <= tol*be:
            return j+1
    return mx


def interpolation(N, s):
    return np.array([np.maximum(0, 1 - abs(np.arange(N) - c)/s) for c in range(s-1, N, s)]).T


rng = np.random.default_rng(0)
for m in list(MEDIA) + ["Sommerfeld"]:
    R = {k: [] for k in ("smoothing only", "every 2nd", "every 4th", "shifted Laplacian", "best trunk")}; sa = {2: 0, 4: 0}
    for k in np.linspace(16, 32, 81):
        z = (1 + .5j)*k**2
        if m == "Sommerfeld":
            A, _ = sommerfeld_1d(128, k); As = A.copy(); i = np.arange(127); h = 1/128
            As[i, i] = 2/h**2 - z; As[-1, -1] = 1/h**2 - z/2 - 1j*k/h
        else:
            A, x = dirichlet_1d(127, k, MEDIA[m]); As = dirichlet_1d(127)[0] - np.diag(z*MEDIA[m](x))
        N = len(A); S, d = smoother(A, 2/3); X = np.linalg.matrix_power(S, 10); Ai = np.linalg.inv(A)
        bs = [rng.standard_normal(N) for _ in range(3)]
        run = lambda key, M: R[key].append(np.mean([gmres(A, M, b) for b in bs]))
        run("smoothing only", (np.eye(N) - X) @ Ai); run("shifted Laplacian", np.linalg.inv(As))
        for s, key in ((2, "every 2nd"), (4, "every 4th")):
            U = galerkin_cycle(A, X, interpolation(N, s)); run(key, (np.eye(N) - U) @ Ai)
            U300 = np.linalg.matrix_power(U, 300) if max(abs(np.linalg.eigvals(U))) < 1 else None
            sa[s] += U300 is not None and all(np.linalg.norm(A @ (U300 @ (Ai @ b))) <= 1e-8*np.linalg.norm(b) for b in bs)
        r = np.ones(N) if m == "Sommerfeld" else np.sqrt(d)
        run("best trunk", (np.eye(N) - galerkin_cycle(A, X, np.linalg.svd(r[:, None]*X/r)[0][:, :32]/r[:, None])) @ Ai)
    print(m, {k: "%.1f / %.1f" % (np.median(v), max(v)) for k, v in R.items()}, "stand-alone", {k: int(v) for k, v in sa.items()}, flush=True)
