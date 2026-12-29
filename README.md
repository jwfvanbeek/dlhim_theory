# dlhim_theory

Code for the numerical experiments of

> J. W. van Beek, V. Dolean, F. Richard,
> *Train the trunk, solve for the branch: a two-grid theory of deep-learning hybrid solvers for diffusion and
> wave problems.*

Everything is plain Python with NumPy and SciPy (double precision, CPU). The networks, their gradients and the
Adam optimiser are written by hand; no deep-learning framework is needed. Figures need Matplotlib, and the two
`relabel_*.py` scripts also need `pdflatex`.

## Layout

| Path | Content |
|---|---|
| `experiments/` | the trainings behind the tables: `nnlib.py` (network and Adam), `dlhim.py` (problems, smoother, trunk objective, evaluation), one script per experiment (`exp*.py`, each with a docstring that states setup and usage), the command lines of the long runs (`run_exp*.sh`), two figure scripts, `results/` (logs) and `trained/` (saved networks for the figure) |
| `code_v2/` | a second, independent code: checks of the theory and of the tables, further runs, and most figures. It has its own `README.md` and `results/`, and shares no code with `experiments/` |
| `figures/` | the figures of the paper as PDF; the scripts of `code_v2/` write here |

The scripts of each folder are run from inside that folder, for example `cd experiments; python3 exp26.py helm16`.
Environment variables such as `SEEDS`, `STEPS` and `EXACT` are described in the docstrings.

## Which script produced what

Numbering as in the paper: Sections 5.1 to 5.5 answer the questions Q1 to Q5.

| In the paper | Script | Output |
|---|---|---|
| Figure 1 (the cycle) | `code_v2/fig_cycle.py` | `figures/fig_cycle.pdf` |
| Figure 2 (wave field and errors) | `code_v2/train_trunk.py absorbing 1`, `code_v2/fig_waves.py` | `code_v2/results/fig_waves.txt` |
| Figures 3, 4 (splitting; lower bound) | `code_v2/train_deeponet.py 0`, `code_v2/fig_theory.py` | `code_v2/results/fig_theory.txt` |
| Table 2 and Figure 5 (DeepONets trained end to end, 5.1) | `experiments/exp33.py deeponet tanh`, `exp33.py deeponet relu`; `experiments/fig_trained.py trained ../figures`; `code_v2/relabel_trained.py` | `experiments/results/exp33_results.txt` |
| Table 3 (trunks trained on the trunk objective, 5.2) | `experiments/exp26.py` with `EXACT=2` | `experiments/results/exp26_results.txt` |
| Table 3, row absorbing, p = 32 (eight seeds) | `code_v2/train_trunk.py absorbing <seed>` | `code_v2/results/train_trunk_absorbing.txt` |
| Section 5.2, sampled objective; kappa = 32 with p = 10 | `experiments/exp26.py` (minibatches), `experiments/exp31.py pdim` | `experiments/results/exp26_results.txt`, `exp31_results.txt` |
| Figure 6 (trained trunks: profile, trunk dimension, complex problems) | `code_v2/train_media.py`, `code_v2/fig_results.py` | `code_v2/results/train_media.txt`, `fig_results.txt` |
| Table 4 (comparison with end-to-end training, 5.3) | `experiments/exp35.py`, `run_exp35.sh` | `experiments/results/exp35_results.txt` |
| Table 4, column "untrained" | `code_v2/untrained_trunk.py` | `code_v2/results/untrained_trunk.txt` |
| Section 5.3, remark on white-noise right-hand sides | `experiments/exp35.py` with `DATA=white` (error loss); `experiments/exp17.py train ...` (both losses) | `experiments/results/exp35_results.txt` (control); no log of `exp17.py` is included |
| Figure 7 (convergence factor against the wavenumber; profiles at kappa = 64) | `code_v2/train_deeponet_helmholtz.py`, `code_v2/train_media.py`, `code_v2/fig_results.py` | `code_v2/results/fig_results.txt` |
| Table 5 (one trunk for a range of wavenumbers, 5.4) | `experiments/exp27.py`, `run_exp27.sh` (two seeds); for strong contrast with input (x, kappa) two more runs of `code_v2/train_media.py` | `experiments/results/exp27_results.txt`, `code_v2/results/train_media.txt` |
| Figure 8 (norm against the wavenumber, layered media) | `code_v2/train_media.py`, `code_v2/fig_results.py` | `code_v2/results/train_media.txt` |
| Table 6 and Figure 9 (GMRES, 5.5) | `experiments/exp30.py` (reads the trunks saved by `exp27.py`); `experiments/fig_gmres.py results ../figures/fig_gmres.pdf _exact`; `code_v2/relabel_gmres.py` | `experiments/results/exp30_results.txt`, `exp30_*_exact.npz` |
| Appendix C.1, trained branch, absorbing boundaries | `code_v2/train_branch.py` | `code_v2/results/train_branch.txt` |
| Appendix C.1, trained branch, Sommerfeld, kappa = 24 | `experiments/exp34.py`, `run_exp34.sh` | `experiments/results/exp34_results.txt` |
| Appendix C.1, bound for a branch that samples the residual | `code_v2/bounds_tables.py` | `code_v2/results/bounds_tables.txt` |
| Appendix C.2, Table 7 (diffusion, finer meshes, variable coefficient) | `experiments/exp26.py poisson1d poisson2d`; `experiments/exp31.py varcoef coef`, `exp31.py varcoef fixed` | `experiments/results/exp26_results.txt`, `exp31_results.txt` |
| Appendix C.3, ridge against orthogonalising inside the loss | `experiments/exp28.py` | `experiments/results/exp28_results.txt` |
| Checks: Section 4 on small matrices; bounds of Tables 3, 4, 7; classical GMRES counts; Remark 10; Lemma 19 | `code_v2/check_theory.py`, `bounds_tables.py`, `gmres_counts.py`, `pole_placement.py`, `double_eigenvalues.py`, `absorbing_galerkin.py` | `code_v2/results/*.txt` |

## Notes

- Long runs were made on a laptop (Apple MacBook Pro, M5); a single training takes between one and
  thirty-five minutes. The logs state where each run was made.
- The logs also contain runs that are not reported in the paper, and `exp33.py` and `exp31.py` contain parts
  (nonlinear branch, MIONet, further trunk dimensions) whose results are no longer in it.
- `exp30.py` needs the trunks `exp27_*_exact.npz` written by `exp27.py`; they are not included (rerun
  `run_exp27.sh`). Its per-wavenumber output for the paper is in `experiments/results/`.

## Licence

The code in `experiments/` and `code_v2/` (scripts, logs and saved networks) is released under the MIT licence,
see `LICENSE`. The licence does not cover the files in `figures/`: they are figures of the paper and are included
only so that the scripts that read or overwrite them can be run.
