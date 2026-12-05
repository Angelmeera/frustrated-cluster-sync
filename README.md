# Repulsion-rescued cluster synchronization

Code, notebooks and data for *Repulsion-rescued cluster synchronization in signed oscillator networks: collinear and
non-collinear patterns* (manuscript in `paper/`).

**Question.** When do networks with both attractive and repulsive links hold identical oscillators in stable,
separate synchronized clusters at fixed phase offsets?

**Main points.**
* At a cluster pattern θ* the Jacobian is the signed Laplacian of `W* = A ∘ cos Δ` (Menara et al. 2022 for the general
  sign rule). With an almost equitable partition (AEP) it splits into quotient and transverse parts.
* **Rescue theorem** (Finsler's lemma on the AEP transverse space). Write the network as `A_in + w A_out`. If the links between clusters act attractively in `W*`,
  the clusters are stable for all `w > w*` iff the intra-cluster part is positive on `ker M`, with explicit two-sided
  bounds on `w*`; otherwise the stable range of `w` is bounded. Uniform links, rings, splays, perfect matchings and the
  triangular J1–J2 120° state (rescue for J2/J1 < 1/6) are corollaries.
* **Collinear vs non-collinear.** Patterns with offsets in {0, π} (collinear) reduce to in-phase sync of a re-signed
  network by a π (Mattis) gauge and stay exact equilibria under any damage between clusters. Non-collinear patterns
  (splays, most twisted rings) have `B* = A ∘ sin Δ ≠ 0`; on unbalanced networks a rescued pattern must be non-collinear: defects between clusters displace them with explicit
  two-sided bounds, and under frequency disorder their folds are asymmetric: near the rescue threshold one side folds at
  `λ⊥²/(4|c₂ u·v|)` with `c₂` from `B*` (saddle-node normal form), followed by relocking.

## Layout

| Folder | Contents |
|---|---|
| `src/signedsync.py` | Shared module: signed blocks, Laplacians, AEP check and spectrum split, pattern Laplacian and stability, π-gauge, transverse bracket, strict pattern test (`holds_pattern`, `settle_time`), fractal scale-free networks (Yakubo–Fujiki), percolation, Kuramoto simulator, first- and second-order locked-state response. |
| `tests/` | `python -m pytest tests` (28 tests): every formula in `paper/theory.tex` and the module. |
| `notebooks/` | One notebook per experiment, numbered 01–11. Run from inside `notebooks/`. |
| `results/expNN/` | Data (`.npy`/`.npz`) and figures written by notebook NN. |
| `paper/` | `manuscript.tex/.pdf` (the paper), `theory.tex/.pdf` (statements and proofs), `literature_check.md`. |

## Setup

```
pip install -r requirements.txt
python -m pytest tests
cd notebooks && jupyter notebook
```

Random seeds are fixed in each notebook (2026, 2611, 3003, 404, 505, 606, 707, 808, 909 for experiments 01–09; 1010, 2000–2005 and 3000+ for 10; 4242 for 11).
A run counts as holding the pattern only if every node ends within 1e-3 rad of its cluster mean and the offsets match
(within 0.05 rad), after a settling time of 8 e-folds of the slowest mode (200–3000 time units).

## Conventions

* `A` symmetric, entries may be negative. `L = D − A`.
* Kuramoto: `dθ_i/dt = ω_i + σ Σ_j A_ij sin(θ_j − θ_i)`. The Jacobian at a locked state is `−σ L(θ*)`.

## Experiments

| # | Notebook | Result |
|---|---|---|
| 01 | `01_repulsion_stabilizes_clusters.ipynb` | Two clusters with signed Toeplitz blocks inside and uniform repulsion `−w` between. Anti-phase state is stable iff `w > −μ_min/m`; repulsion rescues blocks that cannot sync alone. Theory matches simulation at all 600 grid points with `w > 0`; the 11 misses are at `w = 0`, where the clusters decouple. |
| 02 | `02_many_clusters.ipynb` | (a) All-to-all repulsion: splay has `k − 3` zero quotient eigenvalues (neutral, as in Anderson et al. 2012). (b) Ring of clusters: twist `q` stable iff `cos(2πq/k) < 0`; 29/29 non-neutral patterns agree with simulation; random starts pick the twist with neighbours closest to anti-phase. (c) Ring of 6 with signed Toeplitz blocks: rescue threshold `w*(q) = −μ_min/(−2m·cos(2πq/k))` matches simulation. |
| 03 | `03_noisy_partitions.ipynb` | Noisy (δ-QEP) versions of exp 01/02. (A) Two anti-phase clusters: every network with `‖ΔL(θ*)‖₂ < λ₂` stays stable (Weyl), failures start between 1× and ~5× that; nearer the rescue threshold less noise is tolerated. (B) Ring of 6 at 120°: intra-cluster spread grows linearly with the equitable error δ and like `1/λ₂`; linear response `d = L(θ*)⁺ r` matches simulation (median error 0.39%); the bound `S δ/λ⊥` holds in 259/259 runs (median looseness 11.6). |
| 04 | `04_lorenz_linear_coupling.ipynb` | Lorenz nodes, linear x-coupling, two signed Toeplitz blocks. MSF along the 2-node quotient trajectory predicts within-cluster sync in 40/43 runs. With fixed quotient, repulsion always lowers κ = σ(μ + m a); but strong repulsion instead freezes the clusters at an antisymmetric fixed point (oscillation death), which does synchronize clusters with μ_min < 0 (a rescue by a different mechanism); at 2σm|a| ≥ 10 the network diverges. |
| 05 | `05_basins_and_gauge.ipynb` | π-gauge: shifting every other cluster by π maps the repulsive ring exactly onto an attractive ring (odd k keeps one repulsive link). Basins: even k → q = k/2 dominates (in-phase of the gauged ring, Wiley–Strogatz–Girvan 2006); odd k → q = (k±1)/2 split ~50/50. m = 4 clusters match m = 1 single oscillators. Patterns with offsets only 0/π reduce to in-phase sync of a signed network. |
| 06 | `06_nonuniform_aep.ipynb` | Non-uniform AEPs: transverse bracket min(μ_p+s_p) − ‖P⊥CP⊥‖ ≤ λ⊥ ≤ min(μ_p+s_p) holds 650/650. Sparse repulsion needs more than the uniform threshold; no rescue for these particular blocks when σ₂(B) = r on unstable modes (150/150); this is not general (exp 10 has a perfect matching that is rescued). Simulation 40/40. |
| 07 | `07_fractal_percolation.ipynb` | Frustrated 3-cluster splay on Yakubo–Fujiki FSFN clusters (G^B, G^A; the networks of Meera, Samuel & Tiwari, IJMPC 2027) under bond percolation. (A) Splay repulsion rescues signed FSFN clusters, w* inside the bracket, sims 8/8. (B) Damage inside clusters: theory = simulation 90/90, pattern survives to p = 0.1, far below p_c (this tolerance holds for collinear patterns too, see exp 10). (C) Damage between clusters: anti-phase pair stays exact, splay spreads 0.32 rad at 5% damage. |
| 08 | `08_heterogeneous_frequencies.ipynb` | Ring of 6 signed clusters, non-collinear (q=2) vs collinear (q=3) twist at equal λ⊥. Frequencies constant on cells keep clusters exact; first-order shift identical for both, matches simulation. Gaugeable branch is odd in δω (same fold for ±δω); frustrated is not and folds earlier (1.78 vs 3.38). Past the fold: gaugeable drifts, frustrated relocks into another state. (D) The ordering second order ≤ exact ≤ first order seen in 28/28 FSFN cases does not hold in general and is not used in the paper. |
| 09 | `09_stuart_landau.ipynb` | Stuart–Landau nodes. Full diffusive coupling: transverse Floquet exponent = ε × Kuramoto eigenvalue (to 1e-8), threshold exact at all ε. x-only coupling: gaugeable keeps Kuramoto threshold; frustrated threshold drops (0.91 w* at ε=0.1, confirmed by simulation), and oscillation death caps the window from above. |
| 10 | `10_revision_checks.ipynb` | Checks for the revision. (A) Rescue theorem on 400 random signed AEPs: criterion right in 399/400 (the other is marginal, λ⊥ ≡ 0), exact w* inside the Weyl/Schur bounds in 349/349; a perfect matching of triangles is rescued (w* = 0.5); triangular J1–J2 120° state stable for J2/J1 < 0.1686 at L = 24 (→ 1/6). (B) FSFN fragmentation is class-independent: splay and anti-phase pair both survive p = 0 with 4 links per node, both go neutral when the inter-cluster graph splits. (C) Same W*, q=2 vs q=3: every single defect displaces the non-collinear pattern (‖P⊥r‖ as predicted), none moves the collinear one. (D) Folds on rings of 6 and 8, attractive and signed cells: non-collinear folds first in every direction, asymmetric (up to 1.8), relocks in 20/24; collinear symmetric to 1e-3. |
| 11 | `11_fold_normal_form.ipynb` | Fold asymmetry theorem. (A) J1–J2: 120° state is the classical ground state only for J2/J1 < 1/8 (Luttinger–Tisza), transversely stable for J2/J1 < 1/6 (stiffness 3J1/2 − 9J2). (B) At finite margin, the second-order Jacobian L0 + sL1 + s²L2 predicts the ± fold gap of exp 10 D with correlation 0.96 and the side that folds first in 94% of 120 directions. (C) Near the rescue threshold, non-collinear splays fold on one side at λ²/(4|c2 u·v|) (exact/predicted 0.98–1.14 at λ = 0.001), the other side 23× to 3.6×10⁵ later; collinear pairs fold symmetrically, independent of λ. |

## License

MIT, see `LICENSE`.
