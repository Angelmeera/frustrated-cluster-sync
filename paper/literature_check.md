# Literature check (30 Nov 2026)

Question: is "repulsion between clusters stabilizes synchrony inside clusters whose own (signed) coupling cannot synchronize them" already published?

> **Superseded (5 Dec 2026).** The adversarial review of 3 Dec found close prior art that this check missed: Menara et al.,
> Nat. Commun. 13, 4721 (2022) (cos-weighted pattern Laplacian with the sign rule); Ermentrout (1992); Bronski & DeVille
> (2014); Okuda (1993) and Kori & Kuramoto (2001) on cluster states; Schaub et al. (2016) Eqs. 39–40 and Tiberi et al.
> (2017) for the AEP split; the triangular J1–J2 120° state and Dey, Andrade & Vojta, PRB (2020) for the damage
> dichotomy; Chernyshev & Zhitomirsky (2006); Watanabe & Strogatz; Medvedev & Tang (2015). The manuscript is reframed
> accordingly: the general rescue theorem, the explicit signed-AEP formulas and the non-collinear (B* ≠ 0) effects are
> what remains new. The table below is kept as the record of the first check.

Answer (30 Nov, superseded): not found. Closest work and how ours differs:

| Work | What it does | Difference from ours |
|---|---|---|
| Schaub et al., Chaos 26, 094821 (2016), arXiv:1608.04283, Sec. IV | Signed external equitable partitions, "bipolar" cluster sync | Uses Altafini's signed Laplacian `D_abs − A` and requires **structurally balanced** networks, which are gauge-equivalent to unsigned ones. Their signed Kuramoto model is `θ̇ = −B_σ sin(B_σᵀθ)` (opposing rule). Our model is the standard Kuramoto model with signed `A` (repelling rule, Paper 2's Laplacian), networks need not be balanced, and stability depends on the pattern via `A_ij cos Δθ`. |
| Anderson et al., arXiv:1112.0060 (2012) | M groups, attractive inside, repulsive between, all-to-all, Ott–Antonsen | Finds a neutral manifold of dimension M−2. Our Exp 02(a) reproduces this neutrality exactly. They have no signed intra-cluster coupling and no rescue effect; our ring topology removes the neutrality. |
| Menara et al., IEEE TCNS (2019), arXiv:1806.06083 | Stability conditions for cluster sync of heterogeneous Kuramoto | Read 1 Dec. Positive weights only (a_ij>0); A3 = external equitable (our AEP), A2 = equal ω within clusters; sufficient M-matrix condition: intra dominates inter, or frequencies differ enough. We show the opposite mechanism, with exact conditions. |
| Hong & Strogatz, PRE 85, 056210 (2012) | Conformists and contrarians | Repulsion is a node property, mean field; no partition theory. |
| Leyva et al., PRE 74, 056112 (2006) | Sparse repulsive links enhance global synchronization | Global sync of non-identical units, not cluster patterns. |
| Maistrenko et al., PRE 89, 060901 (2014) | Solitary states with attractive/repulsive groups | Global coupling; desynchronization route. |
| Nag Chowdhury et al., PRE 109, 044314 (2024) | Repulsive spanning trees create clusters | Read 1 Dec. Stuart–Landau, coupling on x only; repulsive spanning tree gives two clusters π apart (antisync), quotient MSF, frustration index. Clusters are gaugeable in our sense. |
| Yoon & Kuehn, arXiv:2602.11981 (2026) | Antipodal and rotating-wave states on static signed networks are hard to stabilize | Read 1 Dec. Same cos-weighted Jacobian (so credit it as standard). Block nets with uniform a>0>b: antipodal generically unstable except M=2 (gaugeable); splay M≥3 set aside as neutral under all-to-all. LEGI circulant band nets: single-oscillator rotating waves, stable in narrow p windows. Not covered by our Cor ring (neighbour-only links); our focus (transverse problem) is empty for them. |
| Saxena et al., arXiv:2605.15628 (2026) | Multi-cluster chimeras with nonlocal repulsion: antiphase or splay clusters | Ring geometry, no partition/spectral theory. |

All three read in full (1 Dec 2026). Manuscript intro now has a 'Relation to the closest work' paragraph. Novelty claims C1–C4 stand.

## Signed-Laplacian definiteness (gaugeable baseline), checked 1 Dec 2026
- Zelazo & Bürger, CDC 2014, arXiv:1408.2187: one negative edge, PSD iff |w| ≤ 1/R_eff.
- Chen, Khong & Georgiou, ACC 2016: several negative edges, geometric and passivity conditions.
- W. Chen et al., IFAC-PapersOnLine 49(22), 97–102 (2016), doi:10.1016/j.ifacol.2016.10.379: resistive-network view.
These settle stability of gaugeable patterns once the gauge map is applied; the manuscript cites them and claims nothing new there.
