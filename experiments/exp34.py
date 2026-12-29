"""exp34 -- trunk and branch objectives on the wavenumber-range problems (those of the range table, exp27):
trunk and branch trained SEPARATELY (trunk first, then the branch) and JOINTLY.

Problems, as in exp27 (N = 127 or 128, p = 32, nu = 10, Jacobi omega = 2/3):
   H1 smooth | H1 layered | H1 strong   heterogeneous media, Dirichlet (inner product of B^{-1})
   R1 const                             constant medium with a Sommerfeld condition (complex symmetric, Euclidean)
Everything is written in the coordinates in which the norm of the problem is Euclidean: T~ = W T, Y = X xi, and the
scaled matrix A~ = W^{-1} A W^{-1} (H1; its eigenvalues are 1 - s_j, between about -0.02 and 4/3) or A~ = c A with the
real scalar c = omega / (2/h^2 - kappa^2) (R1).  With the branch G~ in these coordinates the cycle is (I - T~ G~ A~) X.

Objective for the branch, and for trunk and branch together (Section "Objectives for the trunk and for the branch"):
       F(T, G) = ||(I - T~ G~ A~) Y||_F^2 / ||Y||_F^2 ,      Y = X xi  (128 smoothed random vectors per wavenumber),
the sampled squared Frobenius norm of the cycle; for a fixed trunk it is the branch objective J_T plus a constant.
Adam, constant step 1e-3.  The separate runs reuse the trunks of exp27 (trained on the trunk objective, STEPS steps).

EXACT (default 1): F is evaluated EXACTLY for each problem, with all of X in the place of the minibatch Y,
       F(T, G) = ||(I - T~ G~ A~) X||_F^2 / ||X||_F^2 ,
so that on the range only the wavenumber is sampled (four per step), not the objective of a wavenumber.  The separate
runs then read the exact-objective trunks of exp27, exp27_<kind>_<medium>_<mode>_exact.npz (SUFFIX, default "_exact"
when EXACT=1).  EXACT=0 gives the minibatch version (128 smoothed random vectors per wavenumber, SUFFIX "").

Parts
  one    ONE WAVENUMBER, kappa = 24.  The branch is a p x N matrix, G~ = OSCALE * Gs, zero at the start (as in exp31).
           separate   trunk of exp27_<kind>_<medium>_single.npz (x only, trained at kappa = 24), frozen and orthonormalised
                      (QR); the branch trained on F for STEPS steps.
           joint      a new trunk network (x only) and the branch matrix, from scratch, trained together on F for JSTEPS
                      steps; the trunk is used as it comes out of the network (no normalisation, no QR, no ridge).
         Reported at kappa = 24: bound, floor of the trunk, norm and rho with the Galerkin branch and with the trained one.
         Fast: about a quarter of an hour per problem and seed in the session that wrote it.
  sep    RANGE kappa in [16, 32], SEPARATE.  Trunk of exp27_<kind>_<medium>_param.npz (input (x, kappa)), frozen, QR for
         each wavenumber.  The branch has to depend on kappa; four wavenumbers ~ U[16, 32] per step.
           dense    G~(kappa) = OSCALE * net(kappa) reshaped to p x N; network 1 -> 128 -> 128 -> pN, zero at the start.
                    No inverse of any kind.  F is a convex quadratic in G~, but a branch that is a smooth function of
                    kappa cannot follow the poles of the ideal branch at the resonant wavenumbers.
           coarse   (only with BRANCH=coarse or BRANCH=dense,coarse)  G~(kappa) = Ac(kappa)^{-1} Q^T with a LEARNED
                    coarse matrix Ac(kappa) = CSCALE (I + net(kappa)), p x p.  The Galerkin branch, Ac = Q^T A~ Q, is in
                    this family and is smooth in kappa.  NOTE: in tests this did not train (F stays near 0.85 where the
                    Galerkin branch gives 0.003): the Galerkin coarse matrix is indefinite, the start is definite, and
                    between them lies a singular matrix, where F is infinite.
  joint  RANGE, JOINT.  A new (x, kappa) trunk network and a dense branch network, both from scratch, trained together
         on F for JSTEPS steps.
         In tests of 2e4 to 5e4 steps on H1 smooth the range branches were still far from the bound (norm about 0.8
         to 1 where the Galerkin branch gives 0.11); what 1e5 and 2e5 steps give was not tested.  Slow: 26 to 28 ms per
         step in the session, i.e. several hours per problem there.
Evaluation of sep and joint (exact) at the 81 wavenumbers of the table, for each branch and for the Galerkin branch on
  the same trunk: norm of one cycle and rho as ratios to the bound sigma_{p+1}; number of wavenumbers with ||U|| < 1
  and with rho < 1; the three worst wavenumbers with their distance to resonance.

Usage:  python exp34.py <one|sep|joint> <H1|R1> <smooth|layered|strong|const>          python exp34.py selftest
Environment: EXACT (1), SUFFIX, STEPS (100000), JSTEPS (2 STEPS), SEEDS (2), BATCH (128), BRANCH (dense), CSCALE (0.1),
  OSCALE (200): scale of the branch in the separate runs;  JOSCALE (20): the same in the joint runs.  Joint training is
  sensitive to it: on H1 smooth at kappa = 24, 2e5 steps, one seed, the joint run gave a one-cycle norm of 1.09 with
  scale 200 and 0.71 with scale 20 (bound 0.109; separate: 0.1095).  TNORM (0): 1 divides the trunk by its spectral
  norm in the joint run of part one (it did not help: 1.14).
Needs exp27.py, nnlib.py and the exp27 .npz files of the problem (single for one, param for sep).
Output: exp34_<part>_<kind>_<medium><SUFFIX>.npz.
"""
import os, sys, time
import numpy as np
from nnlib import mlp_init, mlp_fwd, mlp_bwd, Adam
from exp27 import Problem, trunk_eval, trunk_grad, cycle_stats, NU, P, W_HID, OMEGA, KLO, KHI, K0, BATCH

STEPS = int(os.environ.get("STEPS", 100000)); JSTEPS = int(os.environ.get("JSTEPS", 2 * STEPS)); SEEDS = int(os.environ.get("SEEDS", 2))
OSCALE = float(os.environ.get("OSCALE", 200.0)); CSCALE = float(os.environ.get("CSCALE", 0.1)); BRANCHES = os.environ.get("BRANCH", "dense").split(","); TNORM = int(os.environ.get("TNORM", 0))
JOSCALE = float(os.environ.get("JOSCALE", 20.0)); SOSCALE = OSCALE
EXACT = int(os.environ.get("EXACT", 1)); SUFFIX = os.environ.get("SUFFIX", "_exact" if EXACT else "")
HOW = "EXACT objective for each wavenumber" if EXACT else "minibatch %d per wavenumber" % BATCH
KTEST = np.linspace(KLO, KHI, 81)


def kin(kappa):
    return np.array([[(kappa - K0) / (KHI - KLO) * 2]])


def scaled(pr, kappa):
    """Returns the function V -> A~ V and the factor that turns G~ into G (G = G~ * gfac, columnwise)."""
    if pr.cplx:
        c = OMEGA / (2 * pr.N**2 - kappa**2)
        return (lambda V: c * (pr.A @ V)), c * np.ones(pr.N)
    return (lambda V: (pr.A @ (V / pr.w[:, None])) / pr.w[:, None]), 1 / pr.w


def probes(pr, rng):
    """The vectors the objective is evaluated on: all of X = W S^nu W^{-1} (exact), or a smoothed minibatch."""
    return pr.X if EXACT else pr.sample(rng, BATCH)


def F_grads(Tt, Gt, Y, Z):
    """F = ||Y - T~ G~ Z||^2 / ||Y||^2, and D_T, D_G with dF = Re tr(dT^H D_T) + Re tr(dG^H D_G)."""
    tot = (np.abs(Y) ** 2).sum(); GZ = Gt @ Z; R = Y - Tt @ GZ
    return (np.abs(R) ** 2).sum() / tot, -2 * (R @ GZ.conj().T) / tot, -2 * (Tt.conj().T @ R) @ Z.conj().T / tot


def c2r(D, cplx):
    return np.concatenate([D.real.ravel(), D.imag.ravel()])[None, :] if cplx else np.real(D).ravel()[None, :]


def r2c(o, shape, cplx):
    o = o.ravel(); n = shape[0] * shape[1]
    return (o[:n] + 1j * o[n:]).reshape(shape) if cplx else o.reshape(shape)


def new_branch(nout, cplx, rng):
    net = mlp_init([1, W_HID, W_HID, nout * (2 if cplx else 1)], rng)
    net[-2] = np.zeros_like(net[-2]); net[-1] = np.zeros_like(net[-1])
    return net


def branch_eval(net, kind_b, Q, kappa, cplx):
    """G~ and what the backward pass needs.  Q: orthonormal trunk in the scaled coordinates (None for joint)."""
    o, cache = mlp_fwd(net, kin(kappa))
    if kind_b == "dense":
        return OSCALE * r2c(o, (P, Q.shape[0] if Q is not None else o.size // (P * (2 if cplx else 1))), cplx), (cache, None)
    Ninv = np.linalg.inv(CSCALE * (np.eye(P) + r2c(o, (P, P), cplx)))
    return Ninv @ Q.T, (cache, Ninv)


def branch_grad(net, kind_b, Q, aux, DG, cplx):
    cache, Ninv = aux
    if kind_b == "dense":
        return mlp_bwd(net, cache, OSCALE * c2r(DG, cplx))
    DM = DG @ Q.conj()                                   # G~ = M Q^T
    return mlp_bwd(net, cache, CSCALE * c2r(-Ninv.conj().T @ DM @ Ninv.conj().T, cplx))


def qr_trunk(par, pr, kappa):
    T, _ = trunk_eval(par, pr, kappa, "param")
    Q, _ = np.linalg.qr(pr.w[:, None] * T)
    return Q


def evaluate(kind, medium, trunk_of, branches, label):
    """trunk_of(pr, kappa) -> T~ ; branches: dict name -> function (pr, kappa, T~) -> G~."""
    rows = {k: [] for k in branches}; ref = []
    for kap in KTEST:
        pr = Problem(kind, medium, kap); Tt = trunk_of(pr, kap); Aop, gfac = scaled(pr, kap)
        T = Tt / pr.w[:, None]
        st = cycle_stats(pr, T)                          # bound, floor, Galerkin norm, rho, resonance, ...
        ref.append(st[:5])
        AX = Aop(pr.X)
        for name, bf in branches.items():
            Uw = pr.X - Tt @ (bf(pr, kap, Tt) @ AX)
            rows[name].append([np.linalg.norm(Uw, 2), np.abs(np.linalg.eigvals(Uw)).max()])
    ref = np.array(ref); bound = ref[:, 0]
    def show(name, nrm, rho):
        w3 = np.argsort(-nrm / bound)[:3]
        print("   %-34s norm/bound median %.3f max %.3g | ||U|| < 1 at %2d of 81 | rho/bound median %.3f max %.3g | rho < 1 at %2d | worst: %s"
              % (name, np.median(nrm / bound), (nrm / bound).max(), int((nrm < 1).sum()), np.median(rho / bound), (rho / bound).max(), int((rho < 1).sum()),
                 "; ".join("kappa %.1f norm %.3g (resonance %.0e)" % (KTEST[i], nrm[i], ref[i, 4]) for i in w3)), flush=True)
    print("  %s: floor of the trunk / bound: median %.3f, max %.3f" % (label, np.median(ref[:, 1] / bound), (ref[:, 1] / bound).max()), flush=True)
    show("Galerkin branch", ref[:, 2], ref[:, 3])
    out = {"ref": ref}
    for name in branches:
        R = np.array(rows[name]); show(name, R[:, 0], R[:, 1]); out[name] = R
    return out


# ------------------------------------------------------------------ separate
def part_sep(kind, medium):
    D = np.load("exp27_%s_%s_param%s.npz" % (kind, medium, SUFFIX)); cplx = kind == "R1"; out = {}
    print("exp34 sep %s %s: trunks of exp27 (param%s), branches %s, %s, %d steps, OSCALE %g"
          % (kind, medium, SUFFIX, BRANCHES, HOW, STEPS, OSCALE), flush=True)
    for seed in range(SEEDS):
        if "par_seed%d_0" % seed not in D.files:
            break
        par = [D["par_seed%d_%d" % (seed, i)] for i in range(6)]
        nets = {}
        for kb in BRANCHES:
            rng = np.random.default_rng(100 + seed); t0 = time.time()
            N = Problem(kind, medium, K0, full=False).N
            net = new_branch(P * N if kb == "dense" else P * P, cplx, rng); opt = Adam(net)
            for it in range(STEPS):
                grads = None
                for kap in rng.uniform(KLO, KHI, 4):
                    pr = Problem(kind, medium, kap, full=bool(EXACT)); Q = qr_trunk(par, pr, kap)
                    Y = probes(pr, rng); Z = scaled(pr, kap)[0](Y)
                    Gt, aux = branch_eval(net, kb, Q, kap, cplx)
                    _, _, DG = F_grads(Q, Gt, Y, Z)
                    g = branch_grad(net, kb, Q, aux, DG / 4, cplx)
                    grads = g if grads is None else [a + b for a, b in zip(grads, g)]
                net = opt.step(net, grads)
            nets[kb] = net
            print(" seed %d: %s branch trained (%.0f s)" % (seed, kb, time.time() - t0), flush=True)
            for i, q in enumerate(net):
                out["%s_seed%d_%d" % (kb, seed, i)] = q
        res = evaluate(kind, medium, lambda pr, kap: qr_trunk(par, pr, kap),
                       {"trained branch, " + kb: (lambda pr, kap, Tt, kb=kb: branch_eval(nets[kb], kb, Tt, kap, cplx)[0]) for kb in BRANCHES},
                       "seed %d, trunk of exp27" % seed)
        for k, v in res.items():
            out["seed%d_%s" % (seed, k)] = v
    np.savez("exp34_sep_%s_%s%s.npz" % (kind, medium, SUFFIX), ktest=KTEST, **out)


# ------------------------------------------------------------------ joint
def part_joint(kind, medium):
    global OSCALE
    OSCALE = JOSCALE
    cplx = kind == "R1"; out = {}
    print("exp34 joint %s %s: trunk (x, kappa) and dense branch from scratch, %s, %d steps, OSCALE %g"
          % (kind, medium, HOW, JSTEPS, OSCALE), flush=True)
    N = Problem(kind, medium, K0, full=False).N
    for seed in range(SEEDS):
        rng = np.random.default_rng(seed); t0 = time.time()
        par = mlp_init([2, W_HID, W_HID, 2 * P if cplx else P], rng); net = new_branch(P * N, cplx, rng)
        opt = Adam(par + net)
        for it in range(JSTEPS):
            grads = None
            for kap in rng.uniform(KLO, KHI, 4):
                pr = Problem(kind, medium, kap, full=bool(EXACT))
                T, cache = trunk_eval(par, pr, kap, "param"); Tt = pr.w[:, None] * T
                Y = probes(pr, rng); Z = scaled(pr, kap)[0](Y)
                o, cb = mlp_fwd(net, kin(kap)); Gt = OSCALE * r2c(o, (P, N), cplx)
                _, DT, DG = F_grads(Tt, Gt, Y, Z)
                g = trunk_grad(par, pr, cache, pr.w[:, None] * DT / 4) + mlp_bwd(net, cb, OSCALE * c2r(DG / 4, cplx))
                grads = g if grads is None else [a + b for a, b in zip(grads, g)]
            new = opt.step(par + net, grads); par, net = new[:6], new[6:]
        print(" seed %d: trained jointly (%.0f s)" % (seed, time.time() - t0), flush=True)
        res = evaluate(kind, medium, lambda pr, kap: pr.w[:, None] * trunk_eval(par, pr, kap, "param")[0],
                       {"branch trained jointly": lambda pr, kap, Tt: OSCALE * r2c(mlp_fwd(net, kin(kap))[0], (P, N), cplx)},
                       "seed %d, trunk trained jointly" % seed)
        for k, v in res.items():
            out["seed%d_%s" % (seed, k)] = v
        for i, q in enumerate(par + net):
            out["par_seed%d_%d" % (seed, i)] = q
    np.savez("exp34_joint_%s_%s%s.npz" % (kind, medium, SUFFIX), ktest=KTEST, **out)


# ------------------------------------------------------------------ one wavenumber
def part_one(kind, medium):
    """kappa = 24 only: the branch is a p x N matrix (no network), as in exp31."""
    global OSCALE
    cplx = kind == "R1"; out = {}; kap = K0
    pr = Problem(kind, medium, kap); Aop, _ = scaled(pr, kap); N = pr.N; AX = Aop(pr.X)
    D = np.load("exp27_%s_%s_single%s.npz" % (kind, medium, SUFFIX))
    print("exp34 one %s %s: kappa = %g only, branch = p x N matrix, %s, STEPS %d, JSTEPS %d, OSCALE %g, JOSCALE %g"
          % (kind, medium, kap, "EXACT objective" if EXACT else "minibatch %d" % BATCH, STEPS, JSTEPS, OSCALE, JOSCALE), flush=True)
    def stats(Tt, Gt):
        Uw = pr.X - Tt @ (Gt @ AX)
        return np.linalg.norm(Uw, 2), np.abs(np.linalg.eigvals(Uw)).max()
    def report(label, Tt, Gt):
        st = cycle_stats(pr, Tt / pr.w[:, None])
        print("   %-40s bound %.4f | floor of the trunk %.4f | Galerkin branch: norm %.4f, rho %.4f | trained branch: norm %.4f, rho %.4f"
              % ((label, st[0], st[1], st[2], st[3]) + stats(Tt, Gt)), flush=True)
    for seed in range(SEEDS):
        if "par_seed%d_0" % seed not in D.files:
            break
        par = [D["par_seed%d_%d" % (seed, i)] for i in range(6)]
        Q, _ = np.linalg.qr(pr.w[:, None] * trunk_eval(par, pr, kap, "single")[0])
        rng = np.random.default_rng(100 + seed); Gs = np.zeros((2 if cplx else 1, P, N)); opt = Adam([Gs]); t0 = time.time()
        toG = lambda Gs: OSCALE * (Gs[0] + 1j * Gs[1] if cplx else Gs[0])
        toD = lambda DG: OSCALE * (np.stack([DG.real, DG.imag]) if cplx else np.real(DG)[None])
        for it in range(STEPS):
            Y = probes(pr, rng)
            Gs = opt.step([Gs], [toD(F_grads(Q, toG(Gs), Y, AX if EXACT else Aop(Y))[2])])[0]
        report("seed %d, separate (%.0f s):" % (seed, time.time() - t0), Q, toG(Gs)); out["sep_G_seed%d" % seed] = toG(Gs)
        rng = np.random.default_rng(seed); t0 = time.time(); OSCALE = JOSCALE
        par = mlp_init([1, W_HID, W_HID, 2 * P if cplx else P], rng); Gs = np.zeros((2 if cplx else 1, P, N)); opt = Adam(par + [Gs])
        for it in range(JSTEPS):
            T, cache = trunk_eval(par, pr, kap, "single"); Y = probes(pr, rng)
            sc = 1 / np.linalg.norm(T, 2) if TNORM else 1.0
            _, DT, DG = F_grads(sc * pr.w[:, None] * T, toG(Gs), Y, AX if EXACT else Aop(Y))
            new = opt.step(par + [Gs], trunk_grad(par, pr, cache, sc * pr.w[:, None] * DT) + [toD(DG)]); par, Gs = new[:6], new[6]
        T = trunk_eval(par, pr, kap, "single")[0]
        report("seed %d, joint (%.0f s):" % (seed, time.time() - t0), pr.w[:, None] * T / (np.linalg.norm(T, 2) if TNORM else 1.0), toG(Gs))
        out["joint_G_seed%d" % seed] = toG(Gs); OSCALE = SOSCALE
        for i, q in enumerate(par):
            out["joint_par_seed%d_%d" % (seed, i)] = q
    np.savez("exp34_one_%s_%s%s.npz" % (kind, medium, SUFFIX), **out)


# ------------------------------------------------------------------ checks
def selftest():
    rng = np.random.default_rng(0); eps = 1e-6
    for kind, medium in (("H1", "layered"), ("R1", "const")):
        cplx = kind == "R1"; kap = 21.3; pr = Problem(kind, medium, kap); Aop, gfac = scaled(pr, kap); N = pr.N
        par = mlp_init([2, W_HID, W_HID, 2 * P if cplx else P], rng)
        T, cache = trunk_eval(par, pr, kap, "param"); Tt = pr.w[:, None] * T; Q, _ = np.linalg.qr(Tt)
        Y = pr.sample(rng, 64); Z = Aop(Y)
        # the scaled form is the cycle: (I - T~ G~ A~) X = W (I - T G A) S^nu W^{-1}
        Gt = rng.standard_normal((P, N)) * 0.1 + (1j * rng.standard_normal((P, N)) * 0.1 if cplx else 0)
        U1 = pr.X - Tt @ (Gt @ Aop(pr.X)); G = Gt * gfac[None, :]
        U2 = (pr.w[:, None] * ((np.eye(N) - T @ G @ pr.A) @ pr.Snu)) / pr.w[None, :]
        Gg = np.linalg.solve(Q.T @ Aop(Q), Q.T); Ug = pr.X - Q @ (Gg @ Aop(pr.X))
        print("selftest %s %s: scaled cycle against the cycle %.1e | Galerkin in the coarse family: norm %.6f, cycle_stats %.6f"
              % (kind, medium, np.abs(U1 - U2).max(), np.linalg.norm(Ug, 2), cycle_stats(pr, T)[2]))
        for kb in ("dense", "coarse"):
            net = mlp_init([1, W_HID, W_HID, (P * N if kb == "dense" else P * P) * (2 if cplx else 1)], rng)
            net[-2] *= 0.01; net[-1] *= 0.01
            f = lambda nn: F_grads(Q, branch_eval(nn, kb, Q, kap, cplx)[0], Y, Z)[0]
            Gb, aux = branch_eval(net, kb, Q, kap, cplx); g = branch_grad(net, kb, Q, aux, F_grads(Q, Gb, Y, Z)[2], cplx)
            E = [rng.standard_normal(q.shape) for q in net]
            fd = (f([q + eps * e for q, e in zip(net, E)]) - f([q - eps * e for q, e in zip(net, E)])) / (2 * eps)
            print("   %-6s branch gradient: %.6e vs %.6e" % (kb, sum((a * e).sum() for a, e in zip(g, E)), fd))
        net = mlp_init([1, W_HID, W_HID, P * N * (2 if cplx else 1)], rng); net[-2] *= 0.01; net[-1] *= 0.01
        def fj(pp):
            Tj = pr.w[:, None] * trunk_eval(pp, pr, kap, "param")[0]
            return F_grads(Tj, OSCALE * r2c(mlp_fwd(net, kin(kap))[0], (P, N), cplx), Y, Z)[0]
        _, DT, _ = F_grads(Tt, OSCALE * r2c(mlp_fwd(net, kin(kap))[0], (P, N), cplx), Y, Z)
        g = trunk_grad(par, pr, cache, pr.w[:, None] * DT); E = [rng.standard_normal(q.shape) for q in par]
        fd = (fj([q + eps * e for q, e in zip(par, E)]) - fj([q - eps * e for q, e in zip(par, E)])) / (2 * eps)
        print("   joint, trunk gradient: %.6e vs %.6e" % (sum((a * e).sum() for a, e in zip(g, E)), fd))


if __name__ == "__main__":
    a = sys.argv[1:]
    if not a:
        print(__doc__)
    elif a[0] == "sep":
        part_sep(a[1], a[2])
    elif a[0] == "joint":
        part_joint(a[1], a[2])
    elif a[0] == "one":
        part_one(a[1], a[2])
    else:
        selftest()
