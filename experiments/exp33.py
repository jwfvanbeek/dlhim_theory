"""exp33 -- correctors trained end to end, rerun with the trained profiles saved (for Figures fig_trained and fig_arch).

This repeats, in one script on nnlib.py, the trainings behind Section 5.2 and Appendix "Other architectures":
the minibatch part of exp9 (white-noise right-hand sides) and both parts of exp10.  Same initialisation, same random
streams and same updates as those scripts, so the numbers should agree with the tables of the paper.

Common: 1D, N = 63, Jacobi omega = 2/3, nu = 10, p = 32, trunk 1 -> 128 -> 128 -> p times x(1-x), Adam 1e-3, 1e5 steps.

Parts
  deeponet <tanh|relu>
        Poisson.  DeepONet with a linear branch, M = T W, W = 0 initially; trunk and branch trained together on fresh
        minibatches of 32 white-noise right-hand sides; losses  error  E||M f - u||_2^2,  energy  E||M f - u||_A^2,
        residual  E||A M f - f||_2^2.  Reported per seed: learned modes (||e_j||_A <= 1/2), rho(U), peak of the gap
        profile, largest representation gap and branch gap with their modes, representable modes (sin theta_j <= 1/2).
  hints Poisson.  Nonlinear branch N(r) = ||r|| T beta(r / ||r||), beta a ReLU network N -> 128 -> 128 -> p with biases;
        error loss, minibatches of 32.  The profile is measured mode by mode as Theorem (representation floor)(i)
        prescribes: error +-phi_j, nu sweeps, correction, energy of the result (maximum over the sign).  Also: the rate of
        the nonlinear iteration from ten random initial errors, and the best linear fit J on 400 smoothed residuals.
  mionet
        -(k u')' = f, k = exp(sum_l a_l sin(l pi x)), a ~ U(-1,1)^3.  M(k) = T diag(c(k)) W with c a tanh network
        16 -> 64 -> p on k at 16 sensors (no output bias), W linear, W = 0 initially.  Loss exact in f (white noise),
        averaged over 8 fresh coefficients per step; error and residual loss.  Evaluated at 5 test coefficients in the
        smoother modes of A(k): profile, its two parts, rho(U), and the Galerkin branch on the same trunk.

Usage:  python exp33.py deeponet tanh | deeponet relu | hints | mionet
Environment: SEEDS (3), STEPS (100000).      Needs nnlib.py.     Output: exp33_<part>.npz (profiles of every seed).
"""
import os, sys, time
import numpy as np
from nnlib import mlp_init, mlp_fwd, mlp_bwd, Adam

N, NU, P, W_HID, OMEGA = 63, 10, 32, 128, 2.0 / 3.0
STEPS = int(os.environ.get("STEPS", 100000)); SEEDS = int(os.environ.get("SEEDS", 3))
H = 1.0 / (N + 1); X = np.arange(1, N + 1) * H; BX = (X * (1 - X))[:, None]


def kfun(a, t):
    return np.exp(sum(a[l] * np.sin((l + 1) * np.pi * t) for l in range(3)))


def matrix(a):
    kh = kfun(a, np.arange(0, N + 1) * H + H / 2)
    return (np.diag(kh[:-1] + kh[1:]) - np.diag(kh[1:-1], 1) - np.diag(kh[1:-1], -1)) / H**2


def smoother(A):
    """S and the A-orthonormal smoother modes phi_j with factors s_j, smoothest first."""
    b = OMEGA / np.diag(A); Bh = np.sqrt(b)
    mu, Wv = np.linalg.eigh(Bh[:, None] * A * Bh[None, :])
    s = 1 - mu; phi = (Bh[:, None] * Wv) / np.sqrt(mu); o = np.argsort(-s)
    return np.eye(N) - b[:, None] * A, phi[:, o], s[o]


def nA(A, V):
    return np.sqrt(np.einsum("ij,ij->j", V, A @ V))


def proj_A(A, T, tol=1e-9):
    lam, Q = np.linalg.eigh(A); Ah = (Q * np.sqrt(lam)) @ Q.T
    U, sv, _ = np.linalg.svd(Ah @ T, full_matrices=False); Qr = U[:, sv > tol * sv[0]]
    return np.linalg.solve(Ah, Qr) @ (Qr.T @ Ah), Qr.shape[1]


def trunk(par, act="tanh"):
    Tau, cache = mlp_fwd(par, X[:, None], act)
    return BX * Tau, cache


def split(A, T, M, S, phi, s):
    """Profile of the linear corrector M = T G and its two parts; rho(U); the Galerkin branch on the same trunk."""
    wg = np.abs(s) ** NU
    e = nA(A, phi - M @ A @ phi)
    Pi, rk = proj_A(A, T)
    sin = nA(A, phi - Pi @ phi); dl = nA(A, (Pi - M @ A) @ phi)
    Snu = np.linalg.matrix_power(S, NU)
    rho = np.abs(np.linalg.eigvals((np.eye(N) - M @ A) @ Snu)).max()
    rhog = np.abs(np.linalg.eigvals((np.eye(N) - Pi) @ Snu)).max()
    return dict(e=e, sin=sin, dl=dl, wg=wg, rho=rho, rhog=rhog, rank=rk, learned=int((e <= 0.5).sum()), rep=int((sin <= 0.5).sum()))


def line(d):
    g, r, b = d["wg"] * d["e"], d["wg"] * d["sin"], d["wg"] * d["dl"]
    return ("learned %2d | rho %.3f | peak %.3f at %2d | repr gap %.3f (%d) | branch gap %.3f (%d) | representable %2d | Galerkin on this trunk: rho %.3f"
            % (d["learned"], d["rho"], g.max(), g.argmax() + 1, r.max(), r.argmax() + 1, b.max(), b.argmax() + 1, d["rep"], d["rhog"]))


# ------------------------------------------------------------------ deeponet
def part_deeponet(act):
    A = matrix(np.zeros(3)); Ainv = np.linalg.inv(A); S, phi, s = smoother(A)
    out = {"s": s}
    print("exp33 deeponet, %s trunk: minibatch 32, %d steps" % (act, STEPS), flush=True)
    for loss, q in (("error", 0), ("energy", 1), ("residual", 2)):
        Aq = np.linalg.matrix_power(A, q) if q else np.eye(N)
        rows = []
        for seed in range(SEEDS):
            rng = np.random.default_rng(seed); t0 = time.time()
            par = mlp_init([1, W_HID, W_HID, P], rng)
            T0, _ = trunk(par, act); scale = 1 / np.linalg.norm(T0, 2)
            Wb = np.zeros((P, N)); opt = Adam(par + [Wb], 1e-3)
            for k in range(STEPS):
                T, cache = trunk(par, act); T = scale * T
                F = rng.standard_normal((N, 32))
                G = Aq @ (((T @ Wb - Ainv) @ F) @ F.T) / 32
                new = opt.step(par + [Wb], mlp_bwd(par, cache, BX * (scale * (G @ Wb.T)), act) + [T.T @ G])
                par, Wb = new[:-1], new[-1]
            T, _ = trunk(par, act); T = scale * T
            d = split(A, T, T @ Wb, S, phi, s); g = d["wg"] * d["e"]
            rows.append([d["learned"], d["rho"], g.max()])
            print("   %-8s seed %d (%.0f s): %s" % (loss, seed, time.time() - t0, line(d)), flush=True)
            for k2 in ("e", "sin", "dl"):
                out["%s_seed%d_%s" % (loss, seed, k2)] = d[k2]
        R = np.array(rows)
        print("   %-8s medians over %d seeds: learned %g, rho %.3f, peak %.3f" % (loss, SEEDS, np.median(R[:, 0]), np.median(R[:, 1]), np.median(R[:, 2])), flush=True)
    np.savez("exp33_deeponet_%s.npz" % act, **out)


# ------------------------------------------------------------------ hints
def part_hints():
    A = matrix(np.zeros(3)); Ainv = np.linalg.inv(A); S, phi, s = smoother(A)
    Snu = np.linalg.matrix_power(S, NU); wg = np.abs(s) ** NU
    out = {"s": s}
    print("exp33 hints: nonlinear branch, error loss, minibatch 32, %d steps" % STEPS, flush=True)
    for seed in range(SEEDS):
        rng = np.random.default_rng(seed); t0 = time.time()
        par_t = mlp_init([1, W_HID, W_HID, P], rng); par_b = mlp_init([N, W_HID, W_HID, P], rng)
        T0, _ = trunk(par_t); scale = 1 / np.linalg.norm(T0, 2)
        opt = Adam(par_t + par_b, 1e-3)

        def corrector(par_t, par_b, R):
            nr = np.linalg.norm(R, axis=0, keepdims=True) + 1e-300
            Beta, cb = mlp_fwd(par_b, (R / nr).T, "relu")
            T, ct = trunk(par_t); T = scale * T
            return (T @ Beta.T) * nr, (Beta, cb, T, ct, nr)

        for k in range(STEPS):
            F = rng.standard_normal((N, 32))
            Cor, (Beta, cb, T, ct, nr) = corrector(par_t, par_b, F)
            G = (Cor - Ainv @ F) / 32
            g_t = mlp_bwd(par_t, ct, BX * (scale * ((G * nr) @ Beta)))
            g_b = mlp_bwd(par_b, cb, (G * nr).T @ T, "relu")
            new = opt.step(par_t + par_b, g_t + g_b); par_t, par_b = new[:len(par_t)], new[len(par_t):]
        T, _ = trunk(par_t); T = scale * T
        Pi, rk = proj_A(A, T); sin = nA(A, phi - Pi @ phi); floor = wg * sin
        Es = Snu @ phi; gam = np.zeros((2, N))
        for sign, col in ((1, 0), (-1, 1)):
            gam[col] = nA(A, sign * Es - corrector(par_t, par_b, A @ (sign * Es))[0])
        gmax = gam.max(0)
        Rs = A @ Snu @ rng.standard_normal((N, 400)); Cs, _ = corrector(par_t, par_b, Rs)
        J = Cs @ np.linalg.pinv(Rs); defect = np.linalg.norm(Cs - J @ Rs) / np.linalg.norm(Cs)
        rates = []
        for t in range(10):
            e = rng.standard_normal(N); hist = []
            for c in range(60):
                e = Snu @ e; e = e - corrector(par_t, par_b, (A @ e)[:, None])[0][:, 0]; hist.append(np.sqrt(e @ A @ e))
            rates.append((hist[-1] / hist[-21]) ** (1 / 20))
        rhoJ = np.abs(np.linalg.eigvals((np.eye(N) - J @ A) @ Snu)).max()
        print("   seed %d (%.0f s): learned %d | peak %.3f at %d | floor peak %.3f at %d | min gamma/floor %.2f | representable %d (rank %d) | "
              "observed rate %.3f (%.3f to %.3f) | rho(U_J) %.3f | misfit of J %.2f"
              % (seed, time.time() - t0, int((gmax / np.maximum(wg, 1e-300) <= 0.5).sum()), gmax.max(), gmax.argmax() + 1, floor.max(), floor.argmax() + 1,
                 np.min((gmax / np.maximum(floor, 1e-300))[wg > 1e-8]), int((sin <= 0.5).sum()), rk, np.median(rates), min(rates), max(rates), rhoJ, defect), flush=True)
        out["seed%d_gamma" % seed] = gmax; out["seed%d_floor" % seed] = floor
    np.savez("exp33_hints.npz", **out)


# ------------------------------------------------------------------ mionet
def part_mionet():
    xs = np.linspace(0, 1, 16)
    test_a = np.random.default_rng(123).uniform(-1, 1, (5, 3))
    out = {"test_a": test_a}
    print("exp33 mionet: 8 coefficients per step, loss exact in f, %d steps" % STEPS, flush=True)
    for q in (0, 2):
        name = {0: "error", 2: "residual"}[q]
        for seed in range(SEEDS):
            rng = np.random.default_rng(seed); t0 = time.time()
            par_t = mlp_init([1, W_HID, W_HID, P], rng)
            par_c = mlp_init([16, 64, P], rng); par_c[-1] = np.zeros_like(par_c[-1])          # no output bias
            Wb = np.zeros((P, N))
            T0, _ = trunk(par_t); scale = 1 / np.linalg.norm(T0, 2)
            opt = Adam(par_t + par_c + [Wb], 1e-3)
            for k in range(STEPS):
                aa = rng.uniform(-1, 1, (8, 3))
                T, ct = trunk(par_t); T = scale * T
                Cc, cc = mlp_fwd(par_c, np.array([kfun(a, xs) for a in aa]))
                gT = np.zeros_like(T); gC = np.zeros_like(Cc); gW = np.zeros_like(Wb)
                for b in range(8):
                    A = matrix(aa[b]); D = Cc[b]; DW = D[:, None] * Wb
                    G = (T @ DW - np.linalg.inv(A)) / 8
                    if q:
                        G = A @ (A @ G)
                    TG = T.T @ G
                    gT += G @ DW.T; gW += D[:, None] * TG; gC[b] = (TG * Wb).sum(1)
                g_c = mlp_bwd(par_c, cc, gC); g_c[-1] = np.zeros_like(g_c[-1])
                new = opt.step(par_t + par_c + [Wb], mlp_bwd(par_t, ct, BX * (scale * gT)) + g_c + [gW])
                par_t, par_c, Wb = new[:len(par_t)], new[len(par_t):-1], new[-1]
            T, _ = trunk(par_t); T = scale * T
            rows = []
            for i, a in enumerate(test_a):
                A = matrix(a); S, phi, s = smoother(A)
                c = mlp_fwd(par_c, kfun(a, xs)[None, :])[0][0]
                d = split(A, T, T @ (c[:, None] * Wb), S, phi, s)
                rows.append([d["learned"], d["rho"], (d["wg"] * d["e"]).max(), (d["wg"] * d["sin"]).max(), (d["wg"] * d["dl"]).max(), d["rep"], d["rhog"]])
                for k2 in ("e", "sin"):
                    out["%s_seed%d_k%d_%s" % (name, seed, i, k2)] = d[k2]
                out["k%d_s" % i] = s
            R = np.array(rows)
            print("   %-8s seed %d (%.0f s) | at the 5 test coefficients: learned %s | rho %s | peak %s | repr gap %s | branch gap %s | representable %s | Galerkin rho %s"
                  % (name, seed, time.time() - t0, R[:, 0].astype(int), np.round(R[:, 1], 3), np.round(R[:, 2], 3), np.round(R[:, 3], 3), np.round(R[:, 4], 3),
                     R[:, 5].astype(int), np.round(R[:, 6], 3)), flush=True)
            out["%s_seed%d_rows" % (name, seed)] = R
        Rall = np.concatenate([out["%s_seed%d_rows" % (name, sd)] for sd in range(SEEDS)])
        print("   %-8s medians over seeds and coefficients: learned %g | rho %.2f (range %.2f to %.2f) | repr gap %.3f | branch gap %.3f | representable %g | Galerkin rho %.3f"
              % ((name, np.median(Rall[:, 0]), np.median(Rall[:, 1]), Rall[:, 1].min(), Rall[:, 1].max()) + tuple(np.median(Rall[:, j]) for j in (3, 4, 5, 6))), flush=True)
    np.savez("exp33_mionet.npz", **out)


if __name__ == "__main__":
    a = sys.argv[1:]
    if not a:
        print(__doc__)
    elif a[0] == "deeponet":
        part_deeponet(a[1])
    elif a[0] == "hints":
        part_hints()
    else:
        part_mionet()
