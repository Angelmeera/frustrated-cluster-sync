# Frustrated cluster synchronization

Code, notebooks and data for *Frustrated cluster synchronization in networks with attractive and repulsive couplings*
(manuscript in `paper/`).

**Question.** When do networks with both attractive and repulsive links hold identical oscillators in stable,
separate synchronized clusters at fixed phase offsets?

**Main points.**
* Stability of a cluster pattern θ* is decided by the *pattern Laplacian*, with weights `A_ij cos(θ*_j − θ*_i)`, not
  by the in-phase signed Laplacian. With an almost equitable partition (AEP) it splits into quotient and transverse parts.
* A π-gauge maps every pattern with offsets in {0, π} to in-phase synchronization of a re-signed network. The new
  cases are *frustrated* patterns (splay states, twisted rings), for which repulsion between clusters can synchronize
  clusters whose own signed coupling cannot.

## Layout

| Folder | Contents |
|---|---|
| `src/signedsync.py` | Shared module: signed blocks, Laplacians, AEP check and spectrum split, pattern Laplacian and stability, π-gauge, transverse bracket, fractal scale-free networks (Yakubo–Fujiki), percolation, Kuramoto simulator, first- and second-order locked-state response. |
| `tests/` | `python -m pytest tests` (28 tests): every formula in `paper/theory.tex` and the module. |
| `notebooks/` | One notebook per experiment, numbered 01–09. Run from inside `notebooks/`. |
| `results/expNN/` | Data (`.npy`/`.npz`) and figures written by notebook NN. |
| `paper/` | `manuscript.tex/.pdf` (the paper), `theory.tex/.pdf` (statements and proofs), `literature_check.md`. |

## Setup

```
pip install -r requirements.txt
python -m pytest tests
cd notebooks && jupyter notebook
```

Random seeds are fixed in each notebook (2026, 2611, 3003, 404, 505, 606, 707, 808, 909 for experiments 01–09).

## Conventions

* `A` symmetric, entries may be negative. `L = D − A`.
* Kuramoto: `dθ_i/dt = ω_i + σ Σ_j A_ij sin(θ_j − θ_i)`. The Jacobian at a locked state is `−σ L(θ*)`.

## Experiments

| # | Notebook | Result |
|---|---|---|
| 01 | `01_repulsion_stabilizes_clusters.ipynb` | Two clusters with signed Toeplitz blocks inside and uniform repulsion `−w` between. Anti-phase state is stable iff `w > −μ_min/m`; repulsion rescues blocks that cannot sync alone. Theory matches simulation everywhere except degenerate points (`w = 0` and exactly on the boundary). |
| 02 | `02_many_clusters.ipynb` | (a) All-to-all repulsion: splay has `k − 3` zero quotient eigenvalues (neutral, as in Anderson et al. 2012). (b) Ring of clusters: twist `q` stable iff `cos(2πq/k) < 0`; 29/29 non-neutral patterns agree with simulation; random starts pick the twist with neighbours closest to anti-phase. (c) Ring of 6 with signed Toeplitz blocks: rescue threshold `w*(q) = −μ_min/(−2m·cos(2πq/k))` matches simulation. |
| 03 | `03_noisy_partitions.ipynb` | Noisy (δ-QEP) versions of exp 01/02. (A) Two anti-phase clusters: every network with `‖ΔL(θ*)‖₂ < λ₂` stays stable (Weyl), failures start between 1× and ~5× that; nearer the rescue threshold less noise is tolerated. (B) Ring of 6 at 120°: intra-cluster spread grows linearly with the equitable error δ and like `1/λ₂`; linear response `d = L(θ*)⁺ r` matches simulation (median error 0.27%). |
| 04 | `04_lorenz_linear_coupling.ipynb` | Lorenz nodes, linear x-coupling, two signed Toeplitz blocks. MSF along the 2-node quotient trajectory predicts within-cluster sync in 40/43 runs. No rescue: with linear coupling repulsion always lowers κ = σ(μ + m a). Strong repulsion instead freezes the clusters at an antisymmetric fixed point (oscillation death); at 2σm|a| ≥ 10 the network diverges. |
| 05 | `05_basins_and_gauge.ipynb` | π-gauge: shifting every other cluster by π maps the repulsive ring exactly onto an attractive ring (odd k keeps one repulsive link). Basins: even k → q = k/2 dominates (in-phase of the gauged ring, Wiley–Strogatz–Girvan 2006); odd k → q = (k±1)/2 split ~50/50. m = 4 clusters match m = 1 single oscillators. Patterns with offsets only 0/π reduce to in-phase sync of a signed network. |
| 06 | `06_nonuniform_aep.ipynb` | Non-uniform AEPs: transverse bracket min(μ_p+s_p) − ‖P⊥CP⊥‖ ≤ λ⊥ ≤ min(μ_p+s_p) holds 650/650. Sparse repulsion needs more than the uniform threshold; rescue impossible when σ₂(B) = r on unstable modes (predicted 150/150). Simulation 40/40. |
| 07 | `07_fractal_percolation.ipynb` | Frustrated 3-cluster splay on Yakubo–Fujiki FSFN clusters (G^B, G^A; the networks of Meera, Samuel & Tiwari, IJMPC 2027) under bond percolation. (A) Splay repulsion rescues signed FSFN clusters, w* inside the bracket, sims 8/8. (B) Damage inside clusters: theory = simulation 90/90, pattern survives to p = 0.1, far below p_c. (C) Damage between clusters: anti-phase pair stays exact, splay spreads 0.32 rad at 5% damage. |
| 08 | `08_heterogeneous_frequencies.ipynb` | Ring of 6 signed clusters, frustrated (q=2) vs gaugeable (q=3) twist at equal λ⊥. Frequencies constant on cells keep clusters exact; first-order shift identical for both, matches simulation. Gaugeable branch is odd in δω (same fold for ±δω); frustrated is not and folds earlier (1.78 vs 3.38). Past the fold: gaugeable drifts, frustrated relocks into another state. (D) Quadratic term explains exp 07 damage saturation: second order ≤ exact ≤ first order in 28/28. |
| 09 | `09_stuart_landau.ipynb` | Stuart–Landau nodes. Full diffusive coupling: transverse Floquet exponent = ε × Kuramoto eigenvalue (to 1e-8), threshold exact at all ε. x-only coupling: gaugeable keeps Kuramoto threshold; frustrated threshold drops (0.91 w* at ε=0.1, confirmed by simulation), and oscillation death caps the window from above. |

## License

MIT, see `LICENSE`.
