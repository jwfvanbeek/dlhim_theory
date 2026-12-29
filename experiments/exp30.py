"""exp30 -- the cycle as a preconditioner for GMRES (Section 5.5), with the trunks of exp27 (trained on minibatches).
Successor of exp19 (part solve) and exp24 (part base).  No training: it reads exp27_<kind>_<medium>_<mode>.npz.

Problems: those of exp27 (H1 with media smooth / layered / strong; R1 = Sommerfeld), N = 127 (128 for R1), p = 32,
81 wavenumbers in [16, 32].  At each wavenumber and for each coarse space:
    preconditioner = one cycle from a zero initial guess: nu Jacobi steps (omega = 2/3), then the Galerkin correction
                     (coarse basis orthogonalised, relative singular values below 1e-9 dropped; plain transpose)
    GMRES   right-preconditioned, no restart, iterations to a relative residual of 1e-8, mean of 3 random right-hand sides
    cycles  the same cycle as a stand-alone iteration, cycles to 1e-8 (at most 300)
Coarse spaces:
    none                       nu Jacobi steps only
    best trunk for each kappa  the p leading left singular vectors of the smoothing operator
    exp27 trunks               single (x only, trained at kappa = 24), fixed (x only, trained on the range),
                               param ((x, kappa)); every seed in the file
    linear interpolation       hat functions on every 2nd / 4th node (p = 63 / 31; 64 / 32 for R1)
and, without a cycle, the shifted Laplacian: GMRES preconditioned by the exact inverse of A - 0.5 i kappa^2 n^2.
Run for nu = 10 (the value the trunks were trained for) and nu = 3.

Usage:  python exp30.py <H1|R1> <smooth|layered|strong|const>          (about a minute each)
Needs exp27.py, nnlib.py and the .npz files of exp27 in the current directory.
Environment: SUFFIX (empty; "_exact" reads the trunks of `EXACT=1 python exp27.py ...`, exp27_<...>_exact.npz).
"""
import os, sys
import numpy as np
SUFFIX = __import__("os").environ.get("SUFFIX", "")
from exp27 import Problem, P, OMEGA, KLO, KHI, trunk_eval

TOL, MAXCYC, BETA = 1e-8, 300, 0.5
PEAKS = (22.6, 27.4, 29.4, 31.0, 32.0)


def smoother_matrix(A, nu):
    """Sm with  x_nu = Sm r  after nu Jacobi steps from zero, i.e. Sm = (I - S^nu) A^{-1}."""
    b = OMEGA / np.diag(A)
    S = np.eye(len(A)) - b[:, None] * A
    Sm, Si = np.zeros_like(A), np.eye(len(A), dtype=A.dtype)
    for _ in range(nu):
        Sm = Sm + Si * b[None, :]
        Si = Si @ S
    return Sm


def cycle_matrix(A, T, nu):
    """Minv with  I - Minv A = (I - T G A) S^nu,  G the (transposed) Galerkin branch; T = None: smoothing only."""
    Sm = smoother_matrix(A, nu)
    if T is None:
        return Sm
    Q, sv, _ = np.linalg.svd(T, full_matrices=False)
    Q = Q[:, sv > 1e-9 * sv[0]]
    return Sm + Q @ np.linalg.solve(Q.T @ A @ Q, Q.T) @ (np.eye(len(A)) - A @ Sm)


def gmres_its(K, b, tol=TOL):
    """Full GMRES on K y = b (K = A Minv, right preconditioning): iterations to ||b - K y|| <= tol ||b||."""
    n = len(b); beta = np.linalg.norm(b)
    V = np.zeros((n, n + 1), dtype=K.dtype); H = np.zeros((n + 1, n), dtype=K.dtype)
    V[:, 0] = b / beta
    for m in range(n):
        w = K @ V[:, m]
        for _ in range(2):                                          # two orthogonalisation passes
            c = V[:, :m + 1].conj().T @ w; H[:m + 1, m] += c; w = w - V[:, :m + 1] @ c
        H[m + 1, m] = np.linalg.norm(w)
        e1 = np.zeros(m + 2, dtype=K.dtype); e1[0] = beta
        y = np.linalg.lstsq(H[:m + 2, :m + 1], e1, rcond=None)[0]
        if np.linalg.norm(e1 - H[:m + 2, :m + 1] @ y) <= tol * beta or abs(H[m + 1, m]) < 1e-14 * beta:
            return m + 1
        V[:, m + 1] = w / H[m + 1, m]
    return n


def cycle_its(Rp, b, tol=TOL):
    """Stand-alone iteration with residual propagator Rp = I - A Minv: cycles to tol, or MAXCYC + 1 if not reached."""
    r, n0 = b.copy(), np.linalg.norm(b)
    for k in range(1, MAXCYC + 1):
        r = Rp @ r
        nr = np.linalg.norm(r)
        if nr <= tol * n0:
            return k
        if not np.isfinite(nr) or nr > 1e12 * n0:
            break
    return MAXCYC + 1


def hats(x, c):
    """Piecewise-linear hat functions on every c-th node (zero at x = 0; a half hat at the last node if it is kept)."""
    Xc = x[c - 1::c]
    return np.maximum(0.0, 1 - np.abs(x[:, None] - Xc[None, :]) / Xc[0])


def coarse_spaces(kind, medium, x):
    out = [("no coarse correction", lambda pr, kap: None),
           ("best trunk for each kappa", lambda pr, kap: np.linalg.svd(pr.X)[0][:, :P] / pr.w[:, None])]
    names = {"single": "trunk, x only, trained at kappa=24", "fixed": "trunk, x only, trained on range", "param": "trunk, (x, kappa)"}
    for mode in ("single", "fixed", "param"):
        fn = "exp27_%s_%s_%s%s.npz" % (kind, medium, mode, SUFFIX)
        if not os.path.exists(fn):
            continue
        d = np.load(fn)
        for seed in range(10):
            if "par_seed%d_0" % seed not in d.files:
                break
            par = [d["par_seed%d_%d" % (seed, i)] for i in range(6)]
            out.append(("%s, seed %d" % (names[mode], seed), lambda pr, kap, par=par, mode=mode: trunk_eval(par, pr, kap, mode)[0]))
    for c in (2, 4):
        out.append(("linear interpolation, every %d. node, p = %d" % (c, hats(x, c).shape[1]), lambda pr, kap, c=c: hats(pr.x, c)))
    return out


def run(kind, medium, nrhs=3):
    ktest = np.linspace(KLO, KHI, 81)
    ipk = [int(np.argmin(np.abs(ktest - k))) for k in PEAKS]
    probs = [Problem(kind, medium, k) for k in ktest]
    N = probs[0].N; rng = np.random.default_rng(7)
    Bs = rng.standard_normal((nrhs, N)) + (1j * rng.standard_normal((nrhs, N)) if probs[0].cplx else 0)
    print("exp30 %s %s: N = %d, p = %d, 81 wavenumbers in [16, 32], %d random right-hand sides, tolerance %.0e; peak wavenumbers "
          "listed: %s" % (kind, medium, N, P, nrhs, TOL, ", ".join("%.1f" % k for k in PEAKS)), flush=True)
    d0 = np.diag(Problem(kind, medium, 0.0).A).real
    G = np.array([np.mean([gmres_its(pr.A @ np.linalg.inv(pr.A - 1j * BETA * np.diag(d0 - np.diag(pr.A).real)), b + 0j) for b in Bs])
                  for pr in probs])
    print(" shifted Laplacian, beta = %.1f, exact inverse:  GMRES median %5.1f / max %5.1f | at the peaks: %s"
          % (BETA, np.median(G), G.max(), "  ".join("%.0f" % G[j] for j in ipk)), flush=True)
    res = {"shifted|gmres": G}
    spaces = coarse_spaces(kind, medium, probs[0].x)
    for nu in (10, 3):
        print(" nu = %d   [GMRES: median / max over kappa | stand-alone cycles: median / max, reached at .. of 81 | spectral radius of "
              "the cycle: max over kappa, and < 1 at .. of 81 | at the peaks: GMRES (cycles; - = not reached)]" % nu, flush=True)
        for label, getT in spaces:
            G, C, rho = np.zeros(81), np.zeros(81), np.zeros(81)
            for i, pr in enumerate(probs):
                Minv = cycle_matrix(pr.A, getT(pr, ktest[i]), nu)
                K = pr.A @ Minv; Rp = np.eye(N) - K
                G[i] = np.mean([gmres_its(K, b) for b in Bs]); C[i] = np.mean([cycle_its(Rp, b) for b in Bs])
                rho[i] = np.abs(np.linalg.eigvals(Rp)).max()
            ok = C <= MAXCYC
            cyc = "%5.0f / %4.0f" % (np.median(C[ok]), C[ok].max()) if ok.any() else "    - /    -"
            print("   %-44s GMRES %5.1f / %5.1f | cycles %s, %2d of 81 | rho max %7.3g, < 1 at %2d | %s"
                  % (label, np.median(G), G.max(), cyc, int(ok.sum()), rho.max(), int((rho < 1).sum()),
                     "  ".join("%.0f (%s)" % (G[j], "%.0f" % C[j] if ok[j] else "-") for j in ipk)), flush=True)
            res["nu%d|%s|gmres" % (nu, label)] = G; res["nu%d|%s|cycles" % (nu, label)] = C; res["nu%d|%s|rho" % (nu, label)] = rho
    np.savez("exp30_%s_%s%s.npz" % (kind, medium, SUFFIX), ktest=ktest, **res)


if __name__ == "__main__":
    if len(sys.argv) < 3:
        print(__doc__)
    else:
        run(sys.argv[1], sys.argv[2])
