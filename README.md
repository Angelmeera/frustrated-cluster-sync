# Which phase patterns can attraction hold?

Code, notebooks and data for *Which phase patterns can attraction hold? An exact rule for identical Kuramoto oscillators*
(A. Meera and A. K. Tiwari), and for earlier results on clusters held together by repulsion.

**Question.** Which phase-locked patterns of identical Kuramoto oscillators can attractive links alone hold, which need
repulsive links, and how much repulsion do those need at least?

**The rule and what follows from it** (`src/pattern_rule.py`, notebooks 14–17).
* **Rule** (Theorem 1). Mark the distinct phases of a pattern on the circle and measure the gaps between neighbours. Some
  network with only attractive links holds the pattern linearly stably iff all gaps are below 90°, or exactly one gap is at
  least 90° (and below 180°) and the tangents of all gaps have a negative sum. So attraction holds no pattern with two to
  four distinct phases, and none that leaves an arc of 102.55° or more empty. For a single ring the condition was known
  (one-way links: Rogge and Aeyels 2004; symmetric links: Bronski, DeVille and Ferguson 2016; tangent form and 1.79 rad:
  Menara et al. 2022). New is that it is necessary for every attractive network: at equal circulating force, none is
  stiffer against relative shifts of its clusters than the ring through its phases (Lemma 1).
* **Nonlinear form** (Theorem 2). In a connected attractive network a forbidden pattern is not even Lyapunov stable. Links
  inside clusters may have either sign; Corollary 1 gives the exact strength between clusters that makes up for them.
* **Price** (Theorem 3). Lower bounds on the repulsion, or on the frequency differences, that a forbidden pattern takes.
  The bound on the repulsion is attained for three equal clusters 120° apart (Corollary 4); the limit of 102.55° moves only
  a little if the natural frequencies differ a little (Corollary 5). Proposition 1: links of either sign hold a pattern iff
  its phases take one or at least three values modulo 180°.
* **Reach** (Theorem 4). The same rule with `T = Γ/Γ'` in place of `tan` for a class of odd couplings, among them
  `sin x + b sin 2x` with `-1/8 <= b < 1/2`. It fails for `-1/2 < b < -1/8` and for directed links, which can hold even
  three clusters 120° apart.

**Clusters held by repulsion** (`src/signedsync.py`, notebooks 01–13; not part of the paper above).
* At a cluster pattern θ* the Jacobian is the signed Laplacian of `W* = A ∘ cos Δ`. With an almost equitable partition
  (AEP) it splits into quotient and transverse parts.
* **Rescue theorem** (Finsler's lemma on the AEP transverse space). Write the network as `A_in + w A_out`. If the links
  between clusters are positive semidefinite in `W*` on the transverse space, a rescue exists iff the intra-cluster part
  is positive definite on `ker M`; the exact threshold is a generalized eigenvalue of a Schur complement, with simple
  two-sided bounds. Uniform links, rings, splays, perfect matchings and the triangular J1–J2 120° state (rescue for
  J2/J1 < 1/6) are corollaries.
* **Collinear vs non-collinear.** Patterns with offsets in {0, π} (collinear) have `B* = A ∘ sin Δ = 0`. When every link
  between clusters is attractive in `W*`, a balanced cell graph lets a π gauge turn the rescue into rescue by attraction,
  and on an unbalanced cell graph the rescued pattern must be non-collinear (without that sign condition a collinear
  rescue on an unbalanced graph exists, exp 12 B). A defect on a link between two clusters displaces a non-collinear
  pattern unless those two clusters are in phase or anti-phase.
* **Folds under frequency disorder.** `B*` sets the quadratic coefficient `c₂` of the normal form
  `s(u·v − b a) = λa − c₂a² − c₃,eff a³`. Near the rescue threshold a non-collinear branch with non-uniform links folds
  on one side at `λ⊥²/(4|c₂ u·v|)`; collinear patterns and uniform links give `c₂ = 0` and symmetric folds (or none,
  if `c₃,eff < 0`). Relocking past the fold seen in exp 10 D is a feature of that design, not a general law.

## Layout

| Folder | Contents |
|---|---|
| `src/pattern_rule.py` | The rule, its limiting angles, the signed construction, the bounds on repulsion and frequencies, thresholds for clusters, the rule for other couplings, directed counterexamples, and searches that do not use the rule (all attractive weights, least repulsion, networks pushed to the edge of stability). |
| `src/signedsync.py` | Shared module: signed blocks, Laplacians, AEP check and spectrum split, pattern Laplacian and stability, π-gauge, transverse bracket, strict pattern test (`holds_pattern`, `settle_time`), fractal scale-free networks (Yakubo–Fujiki), percolation, Kuramoto simulator, first- and second-order locked-state response. |
| `tests/` | `python -m pytest tests` (77 tests): both modules and the statements of the paper that can be checked numerically. |
| `notebooks/` | One notebook per experiment, numbered 01–17. Run from inside `notebooks/`. |
| `results/expNN/` | Data (`.npy`/`.npz`) and figures written by notebook NN. |
| `scripts/make_figures.py` | Draws the three figures of the paper from the stored results: `python scripts/make_figures.py` (`--pdf DIR` for vector files, `--clusters` for the figures of notebooks 01–13). |

## Setup

```
pip install -r requirements.txt
python -m pytest tests
cd notebooks && jupyter notebook
```

Random seeds are fixed in each notebook (2026, 2611, 3003, 404, 505, 606, 707, 808, 909 for experiments 01–09; 1010, 2000–2005 and 3000+ for 10; 4242 for 11; 1204, 1205, 1212 and replays of the earlier streams for 12; 1313–1315 and a replay of 909 for 13; 1414, 1415, 1420–1427, 1430, 1440, 1450 for 14; 1510–1513, 1520–1527, 1535, 1538, 1540, 1550, 1560, 1570, 1580 for 15; 1610, 1620–1624, 1640, 1650, 1651 and 1660–1711 for 16; 1700 with the case for 17).
In notebooks 01–13 a run counts as holding the pattern only if every node ends within 1e-3 rad of its cluster mean and the offsets match
(within 0.05 rad), after a settling time of 8 e-folds of the slowest mode (200–3000 time units).

## Conventions

* `A` symmetric, entries may be negative. `L = D − A`.
* Kuramoto: `dθ_i/dt = ω_i + σ Σ_j A_ij sin(θ_j − θ_i)`. The Jacobian at a locked state is `−σ L(θ*)`.

## Experiments

| # | Notebook | Result |
|---|---|---|
| 01 | `01_repulsion_stabilizes_clusters.ipynb` | Two clusters with signed Toeplitz blocks inside and uniform repulsion `−w` between. Anti-phase state is stable iff `w > −μ_min/m`; repulsion rescues blocks that cannot sync alone. Theory matches simulation at all 600 grid points with `w > 0`; the 11 misses are at `w = 0`, where the clusters decouple. |
| 02 | `02_many_clusters.ipynb` | (a) All-to-all repulsion: splay has `k − 3` zero quotient eigenvalues (neutral, as in Anderson et al. 2012). (b) Ring of clusters: twist `q` stable iff `cos(2πq/k) < 0`; 29/29 non-neutral patterns agree with simulation; random starts pick the twist with neighbours closest to anti-phase. (c) Ring of 6 with signed Toeplitz blocks: rescue threshold `w*(q) = −μ_min/(−2m·cos(2πq/k))` matches simulation. |
| 03 | `03_noisy_partitions.ipynb` | Noisy (δ-QEP) versions of exp 01/02. (A) Two anti-phase clusters: every network with `‖ΔL(θ*)‖₂ < λ₂` stays stable (Weyl), failures start between 1× and ~5× that; nearer the rescue threshold less noise is tolerated. (B) Ring of 6 at 120°: intra-cluster spread grows linearly with the equitable error δ and like `1/λ₂`; one Newton step `d = L(A∘cosΔ)⁺ r` matches simulation (median error 0.39%; 0.56% with `(L*₀)⁺ r`); the bound `S δ/λ⊥` holds in 259/259 runs (median looseness 4.6 in matched ℓ2 norms, 11.6 against the largest node spread). |
| 04 | `04_lorenz_linear_coupling.ipynb` | Lorenz nodes, linear x-coupling, two signed Toeplitz blocks. MSF along the 2-node quotient trajectory predicts within-cluster sync in 40/43 runs. With fixed quotient, repulsion always lowers κ = σ(μ + m a); but strong repulsion instead freezes the clusters at an antisymmetric fixed point (oscillation death), which does synchronize clusters with μ_min < 0 (a rescue by a different mechanism); at 2σm|a| ≥ 10 the network diverges. |
| 05 | `05_basins_and_gauge.ipynb` | π-gauge: shifting every other cluster by π maps the repulsive ring exactly onto an attractive ring (odd k keeps one repulsive link). Basins: even k → q = k/2 dominates (in-phase of the gauged ring, Wiley–Strogatz–Girvan 2006); odd k → q = (k±1)/2 split ~50/50. m = 4 clusters match m = 1 single oscillators. Patterns with offsets only 0/π reduce to in-phase sync of a signed network. |
| 06 | `06_nonuniform_aep.ipynb` | Non-uniform AEPs: transverse bracket min(μ_p+s_p) − ‖P⊥CP⊥‖ ≤ λ⊥ ≤ min(μ_p+s_p) holds 650/650. Sparse repulsion needs more than the uniform threshold; the kernel criterion of the rescue theorem agrees with the computed thresholds in 150/150 anti-phase and 150/150 splay networks. Simulation 40/40. |
| 07 | `07_fractal_percolation.ipynb` | Non-collinear 3-cluster splay on Yakubo–Fujiki FSFN clusters (G^B, G^A; the networks of Meera, Samuel & Tiwari, IJMPC 2026) under bond percolation. (A) Splay repulsion rescues signed FSFN clusters, w* inside the bracket, sims 8/8. (B) Damage inside clusters: theory = simulation 90/90, pattern survives to p = 0.1, far below p_c (this tolerance holds for collinear patterns too, see exp 10). (C) Damage between clusters: anti-phase pair stays exact, splay spreads 0.32 rad at 5% damage. |
| 08 | `08_heterogeneous_frequencies.ipynb` | Ring of 6 signed clusters, non-collinear (q=2) vs collinear (q=3) twist at equal λ⊥. Frequencies constant on cells keep clusters exact; first-order shift identical for both, matches simulation. The collinear branch is odd in δω (same fold for ±δω); the non-collinear one is not and folds earlier here (1.78 vs 3.38). Past the fold the collinear branch drifts and the non-collinear one relocks into another state. (D) The ordering second order ≤ exact ≤ first order seen in 28/28 FSFN cases does not hold in general and is not used in the paper. |
| 09 | `09_stuart_landau.ipynb` | Stuart–Landau nodes. Full diffusive coupling: transverse Floquet exponent = ε × Kuramoto eigenvalue (to 1e-8), threshold exact at all ε. x-only coupling: the collinear pattern keeps the Kuramoto threshold; the non-collinear threshold drops (0.91 w* at ε=0.1, confirmed by simulation), and oscillation death caps the window from above. |
| 10 | `10_revision_checks.ipynb` | Checks for the revision. (A) Rescue theorem on 400 random signed AEPs: criterion right in 399/400 (the other is marginal, λ⊥ ≡ 0), exact w* inside the Weyl/Schur bounds in 349/349; a perfect matching of triangles is rescued (w* = 0.5); triangular J1–J2 120° state stable for J2/J1 < 0.1686 at L = 24 (→ 1/6). (B) FSFN fragmentation is class-independent: splay and anti-phase pair both survive p = 0 with 4 links per node, both go neutral when the inter-cluster graph splits. (C) Same W*, q=2 vs q=3: every defect on a link between clusters at 120° displaces the non-collinear pattern (‖P⊥r‖ as predicted), none moves the collinear one. (D) Folds on rings of 6 and 8, attractive and signed cells: non-collinear folds first in 236/240 signed directions, asymmetric (up to 1.8), relocks in 20/24 into the alternating state of the comparison ring; collinear symmetric to 1e-3. |
| 11 | `11_fold_normal_form.ipynb` | Fold asymmetry theorem. (A) J1–J2: 120° state is the classical ground state only for J2/J1 < 1/8 (Luttinger–Tisza), transversely stable for J2/J1 < 1/6 (stiffness 3J1/2 − 9J2). (B) At finite margin, the second-order Jacobian L0 + sL1 + s²L2 predicts the ± fold gap of exp 10 D with correlation 0.96 and the side that folds first in 94% of 120 directions. (C) Near the rescue threshold, non-collinear splays fold on one side at λ²/(4|c2 u·v|) (exact/predicted 0.97–1.14 at λ = 0.001; 1.000–1.034 with the corrected formula of exp 12), the other side 23× to 3.6×10⁵ later; collinear pairs fold symmetrically, independent of λ. |
| 12 | `12_third_revision_checks.ipynb` | Checks for the third revision. (A) Exact w* (Schur complement, generalized eigenvalue) equals bisection to 4e-13 on the 270 networks of exp 10 A with w* > 0; 79 have w* = 0. (B) Collinear (0,0,π) pattern rescued on an unbalanced cell graph when one link violates the sign condition (w* = 0.05, sims 3/3 at 1.5w*, 0/3 at 0.5w*). (C) Corollary 4 needs the sign condition (λ⊥ = −0.303w with G* connected); a defect at offset 0 does not displace a non-collinear pattern. (D) No perfect matching of the Fig. 2 block rescues (720/720). (E) dim K of the plotted fragmentation networks. (F) First-order operators: Newton step L(A∘cosΔ)⁺r (0.39%) vs d1 = (L*0)⁺r (0.56%); FSFN at 5–60% removal. (G) Fold normal form with c3,eff and b: uniform links give c2 = 0 and symmetric λ^{3/2} folds; corrected fold formula 1.000–1.034. (H) Folds per signed direction, relocking target. (I) Lorenz clusters synchronized by oscillation death, 16/16. |
| 13 | `13_submission_checks.ipynb` | Prints the remaining quoted numbers (272 grid points per twist, t_c = √5 − 3, 19 distinct ring spectra, sparse splay zeros, FSFN sizes and thresholds, FSFN 5% damage spreads, Stuart–Landau absolute couplings 0.694 and 0.608) and checks Corollary 3(a) at cos = 0, s_p > 0 under a stable quotient (3834/3834), and the gcd connectivity rule for cyclic-shift links (disconnected in 15.6% of r = 4 and 71.3% of r = 2 draws). |
| 14 | `14_which_patterns_need_repulsion.ipynb` | The rule. (B) Agrees with a search over all attractive weights for 600/600 random patterns (293 of them decided by the inequality); the best attainable λ₂ changes sign where the two sides of the rule are equal (160 patterns). (C) 3288 stable unsynchronized states of attractive networks built around a ring, more than half of them plain rings: no violation (notebook 15 B has a sharper test). (D) Signed construction stable 1000/1000; no attractive network holds two gaps ≥ 90°. (E) Frequencies that replace repulsion respect the lower bound in terms of λ₂(L*). (F) Simulated clusters on both sides of the limit, one noise sample each (see 15 C). (G) Limits for sin x + b sin 2x. |
| 15 | `15_price_and_reach.ipynb` | (A) Least repulsion and least frequency cost of forbidden patterns by linear programming against the bounds of Theorem 3; 3776 signed and 2903 attractive random networks, no violation. (B) 600 attractive networks pushed to the edge of stability: 431 with a gap above 90°, no violation, ratio of the two sides up to 0.9991. (C) Beyond the limit the pattern is a saddle: about half of the runs synchronize, the others end in the partner state below the limit. (D) Thresholds of Corollary 1, 1500/1500. (E) Borderline patterns are not local minima of the energy. (F) Signed construction 5000/5000 and its three exceptions. (G) Rule for sin x + b sin 2x (1200/1200), its failure for b < −1/8, and the directed counterexample. |
| 16 | (A) In 3000 random attractive equilibria the links across every gap carry the same force, and the ring through the phases with this force is never less stiff than the network (Lemma 1); for 12 evenly spaced phases the best network of equal total weight has twice the margin of the ring. (B) Bound of Theorem 3 with the term λ₂(L*): attained by the networks of Corollary 4, respected by 1607 random signed networks. (C) 3000 random forbidden patterns: least repulsion 1.76 times the best bound in the median, less than 3 times in 95.5%; near four phases 90° apart the bound is far too low (0.013 against 1.00). (D) Corollary 5: slope 0.802 at the limit, no violation in 5000 held states. (E) One-way rings obey the rule (20,000/20,000); six oscillators with directed attractive links hold three clusters 120° apart, with a small basin. (F) Counts of discarded draws and medians for the pushed networks of 15 B, limits for sin x + b sin 2x, oscillators with inertia. |
| 17 | `17_diluted_clusters.ipynb` | Five clusters that are fractal scale-free networks (294 oscillators) whose links are kept with probability 1, 0.8, 0.6288 (percolation threshold), 0.4 or 0.2: a widest gap of 95° is held in 40/40 runs each, one of 98° in none, although at 0.2 the largest piece has 3% of a cluster. |

Numbers of theorems and figures in `src/signedsync.py`, the older tests and notebooks 01–13 follow release v1.0, and those
in notebook 14 an unpublished draft: its Propositions 1, 2, 3 are now Proposition 1, Theorem 3 and Proposition 2, and its Corollary 1 is
now Corollary 2. The bounds in notebook 15 A are special cases of Theorem 3.

## License

MIT, see `LICENSE`.
