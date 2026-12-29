"""exp26 -- the master table (Section 5.3) with trunks trained on MINIBATCHES.

For each row: a trunk network is trained on the sampled trunk objective (128 random vectors per step, smoothed with nu = 10
Jacobi steps; Adam, constant step 1e-3; see dlhim.py), and then evaluated exactly with the Galerkin branch: lower bound
sigma_{p+1}(S^nu), floor of the trunk, norm and spectral radius of one cycle.  Rows with "->" evaluate the same trained
trunk on finer meshes without retraining.  The trained network is saved as exp26_<row>_seed<k>.npz (for the figure and
for the preconditioning experiments).

Rows (problem, unknowns, p, steps):
  poisson1d   P1  N = 63        p = 32   1e5     -> N = 127, 255, 511
  poisson2d   P2  31 x 31       p = 32   5e4     -> 63 x 63
  helm16      D1  kappa = 16, N = 63     p = 16   1e5
  helm32      D1  kappa = 32, N = 127    p = 32   1e5
  helm64      D1  kappa = 64, N = 255    p = 64   5e4
  helm64p32   D1  kappa = 64, N = 255    p = 32   5e4
  somm16      R1  kappa = 16, N = 64     p = 16   1e5
  somm32      R1  kappa = 32, N = 128    p = 32   1e5
  helm2d      D2  kappa = 12, 31 x 31    p = 32   5e4
  abs2d       R2  kappa = 12, 32 x 32    p = 32   3e4
  abs2dp64    R2  kappa = 12, 32 x 32    p = 64   3e4
The row with a variable coefficient is not in this script yet.

Usage:  python exp26.py <row> [<row> ...]      or     python exp26.py all
Environment: SEEDS (2), BATCH (128), EXACT (0; 1 = exact objective with dense matrices, 2 = exact and matrix-free), STEPS (overrides the number of steps).
Needs dlhim.py and nnlib.py in the same directory.
"""
import os, sys, time
import numpy as np
from dlhim import Setup, train_trunk, evaluate, fmt

ROWS = {  # name: (kind, kappa, N, p, steps, finer meshes)
    "poisson1d": ("P1", 0, 63, 32, 100000, (127, 255, 511)),
    "poisson2d": ("P2", 0, 31, 32, 50000, (63,)),
    "helm16": ("D1", 16, 63, 16, 100000, ()),
    "helm32": ("D1", 32, 127, 32, 100000, ()),
    "helm64": ("D1", 64, 255, 64, 50000, ()),
    "helm64p32": ("D1", 64, 255, 32, 50000, ()),
    "somm16": ("R1", 16, 64, 16, 100000, ()),
    "somm32": ("R1", 32, 128, 32, 100000, ()),
    "helm2d": ("D2", 12, 31, 32, 50000, ()),
    "abs2d": ("R2", 12, 32, 32, 30000, ()),
    "abs2dp64": ("R2", 12, 32, 64, 30000, ()),
}
SEEDS = int(os.environ.get("SEEDS", 2)); BATCH = int(os.environ.get("BATCH", 128)); EXACT = int(os.environ.get("EXACT", 0))


def run(name):
    kind, kappa, N, p, steps, finer = ROWS[name]
    steps = int(os.environ.get("STEPS", steps))
    P = Setup(kind, float(kappa), N)
    print("%s: %s | p = %d | %s, %d steps" % (name, P.describe(), p, ("EXACT objective" + (", matrix-free" if EXACT == 2 else "")) if EXACT else "minibatch %d" % BATCH, steps), flush=True)
    fine = [(M, Setup(kind, float(kappa), M)) for M in finer]
    res = []
    for seed in range(SEEDS):
        t0 = time.time(); par = train_trunk(P, p, seed, steps, batch=BATCH, exact=("mf" if EXACT == 2 else bool(EXACT))); sec = time.time() - t0
        np.savez("exp26_%s%s_seed%d.npz" % (name, ("_exactmf" if EXACT == 2 else "_exact") if EXACT else "", seed), *par)
        r = evaluate(P, par, p); res.append(r)
        print("   seed %d (%.0f s): %s" % (seed, sec, fmt(r)), flush=True)
        for M, PM in fine:
            print("      -> N = %d: %s" % (M, fmt(evaluate(PM, par, p))), flush=True)
    nr = [r["norm"] for r in res]
    print("   table: bound %.3g | norm of one cycle %.3g to %.3g (%.1f%% to %.1f%% above the bound)"
          % (res[0]["bound"], min(nr), max(nr), 100 * (min(nr) / res[0]["bound"] - 1), 100 * (max(nr) / res[0]["bound"] - 1)), flush=True)


if __name__ == "__main__":
    names = sys.argv[1:]
    if not names:
        print(__doc__); sys.exit()
    for name in (ROWS if names == ["all"] else names):
        run(name)
