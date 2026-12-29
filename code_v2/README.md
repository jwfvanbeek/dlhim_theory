# code_v2: checks and figures made for CAMWA_paper_v2.tex (December 2026)

Python 3 with numpy, scipy and matplotlib. No deep-learning framework. Run the
scripts from this folder; printed output is kept in `results/`, figures go to
`../figures/`. These scripts were written independently of the code behind
Tables 2-7 and share nothing with it, except the row and column of Tables 3 and 4 named below.

| script | what it does | time | used in the paper |
|---|---|---|---|
| `common.py` | matrices, smoothers, Galerkin cycle, untrained trunk | - | - |
| `untrained_trunk.py` | untrained-trunk baseline, 6 problems, 10 seeds, 3 tolerances | 2 min | Table 4, column "untrained" |
| `train_deeponet.py` | DeepONet, linear branch, error loss (row 1 of Table 2) | 1 min | data of Figure 3(a) |
| `train_trunk.py` | trunk objective, exact, Adam 1e-3: `poisson`, `h16`, `h32`, `absorbing` | 1 min; `absorbing` 6 min | Table 3 (absorbing, p = 32, seeds 0-7), Figures 1, 2 |
| `train_branch.py` | branch objective on the trunks above, from the Galerkin branch or from zero | 30-90 s per run | Appendix C.1 |
| `fig_cycle.py` | `fig_cycle.pdf` | 5 s | Figure 1 |
| `fig_theory.py` | `fig_splitting.pdf`, `fig_bounds.pdf` | 5 s | Figures 3, 4 |
| `fig_waves.py` | `fig_waves.pdf` | 10 s | Figure 2 |
| `check_theory.py` | every statement of Section 4 on small matrices, random trunks and branches | 5 s | check of Section 4, Appendix A.2 |
| `bounds_tables.py` | lower bounds, amplified modes, aliasing bounds | 1 min | check of Tables 3, 4, 7, Sections 5.2, 5.4, C.1 |
| `relabel_gmres.py` | `fig_gmres_eta.pdf`: the authors' figure with eta for the refractive index | 5 s | Figure 9 |
| `relabel_trained.py` | `fig_trained_gap.pdf`: the authors' figure with "representation gap" in the legend | 5 s | Figure 5 |
| `train_media.py` | trunk objective, 1D Helmholtz: constant medium (kappa = 32 with p = 8, 10, 32; kappa = 64) and layered media, with x or (x, kappa) as input | 1-3 min; with kappa 8 min | data of Figures 6(a,b), 7(c), 8 |
| `train_deeponet_helmholtz.py` | DeepONet trained end to end on the error loss, kappa = 32 and 64 | 1-4 min | data of Figure 7(c); check of Table 4 |
| `fig_results.py` | `fig_trunk.pdf`, `fig_helm.pdf`, `fig_media.pdf` | 10 s | Figures 6, 7, 8 (6(c), 7(a,b) from the values of Tables 3, 4) |
| `gmres_counts.py` | GMRES counts of the untrained methods | 3 min | check of Table 6 |
| `double_eigenvalues.py` | cond(Psi) and repeated eigenvalues | 10 s | Lemma 19 |
| `pole_placement.py` | p < n_- with rho(U) < 1 | 1 s | Remark 10 |
| `absorbing_galerkin.py` | Galerkin norm on exact and trained trunks, scaling of A | 1 min | check of Table 3 |

Order for a full rerun: `train_deeponet.py 0`, `train_trunk.py absorbing 1`, then the figures.

`absorbing`: seeds 0-7 give floors 0.6477-0.6486, Galerkin norms 0.752-0.773 and rho 0.597-0.600
(`results/train_trunk_absorbing.txt`). With an earlier, algebraically equivalent
version of the script, seed 0 ended with floor 0.6490, norm 1.18 and rho 0.606.
`MAXSEC=150 python train_trunk.py absorbing 0` stops after 150 s and resumes at the next call.
