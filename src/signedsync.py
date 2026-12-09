"""Shared tools for cluster synchronization on signed networks.

Conventions
-----------
* ``A`` is a symmetric weighted adjacency matrix. Entries may be negative
  (repulsive links). The diagonal is ignored.
* ``L = D - A`` is the (signed) graph Laplacian, with D the diagonal of row sums.
  Attractive-only networks give a positive semidefinite L.
* Paper 2 (Solis-Perales et al. 2025) writes the coupling matrix as ``C = -L``
  (negative semidefinite when stable). ``paper2_C`` returns C, ``paper2_adjacency``
  returns the matching A, so that ``laplacian(paper2_adjacency(...)) == -paper2_C(...)``.
* Kuramoto model:  dtheta_i/dt = omega_i + sigma * sum_j A_ij sin(theta_j - theta_i).
  Its Jacobian at a phase-locked state theta* is  -sigma * L(theta*), where
  L(theta*) is the Laplacian of the "pattern" weights A_ij cos(theta*_j - theta*_i).
  So theta* is linearly stable iff L(theta*) is PSD with a single zero eigenvalue.
* A partition is a list of lists of node indices (the cells / clusters).
"""
from __future__ import annotations

import numpy as np
from scipy.integrate import solve_ivp
from scipy.linalg import null_space

# ---------------------------------------------------------------------------
# Matrices
# ---------------------------------------------------------------------------

def laplacian(A: np.ndarray) -> np.ndarray:
    """Signed Laplacian L = D - A (diagonal of A ignored)."""
    A = np.array(A, dtype=float)
    np.fill_diagonal(A, 0.0)
    return np.diag(A.sum(axis=1)) - A


def paper2_C(n: int, u: float, v: float) -> np.ndarray:
    """Coupling matrix C of Theorem 1 in Solis-Perales et al., Mathematics 13, 2741 (2025).

    Off-diagonal entry at distance d = |i-j| is u, u+v, -u for (d-1) mod 3 = 0, 1, 2.
    Diagonal makes every row sum zero. Stable means: one zero eigenvalue, rest negative.
    """
    if n < 2:
        raise ValueError("n must be >= 2")
    C = np.zeros((n, n))
    pattern = (u, u + v, -u)
    for d in range(1, n):
        w = pattern[(d - 1) % 3]
        idx = np.arange(n - d)
        C[idx, idx + d] = w
        C[idx + d, idx] = w
    np.fill_diagonal(C, -C.sum(axis=1))
    return C


def paper2_adjacency(n: int, u: float, v: float) -> np.ndarray:
    """Adjacency (off-diagonal of C, zero diagonal) for the Paper 2 network."""
    A = paper2_C(n, u, v).copy()
    np.fill_diagonal(A, 0.0)
    return A


def block_network(blocks, inter) -> np.ndarray:
    """Assemble a network from intra-cluster blocks and inter-cluster weights.

    blocks : list of square adjacency matrices, one per cluster (signed allowed).
    inter  : k x k array. inter[p][q] is the weight of EVERY link between cluster p
             and cluster q (complete, uniform bipartite connection). Use 0 for none.
             Uniform blocks guarantee the cluster partition is an exact AEP.
    Returns (A, partition).
    """
    sizes = [len(b) for b in blocks]
    n = sum(sizes)
    starts = np.cumsum([0] + sizes)
    A = np.zeros((n, n))
    partition = []
    for p, b in enumerate(blocks):
        sl = slice(starts[p], starts[p + 1])
        A[sl, sl] = b
        partition.append(list(range(starts[p], starts[p + 1])))
    inter = np.asarray(inter, dtype=float)
    for p in range(len(blocks)):
        for q in range(len(blocks)):
            if p != q:
                A[starts[p]:starts[p + 1], starts[q]:starts[q + 1]] = inter[p, q]
    np.fill_diagonal(A, 0.0)
    return A, partition


def complete_block(m: int, a: float = 1.0) -> np.ndarray:
    """Complete graph on m nodes with uniform weight a."""
    B = a * np.ones((m, m))
    np.fill_diagonal(B, 0.0)
    return B

# ---------------------------------------------------------------------------
# Partitions, AEPs and quotients (Timofeyev & Patania, Chaos 35, 093109, 2025)
# ---------------------------------------------------------------------------

def indicator(partition, n: int) -> np.ndarray:
    """n x k indicator matrix P with P[i, l] = 1 if node i is in cell l."""
    P = np.zeros((n, len(partition)))
    for l, cell in enumerate(partition):
        P[list(cell), l] = 1.0
    if not np.allclose(P.sum(axis=1), 1.0):
        raise ValueError("partition must cover every node exactly once")
    return P


def quotient(L: np.ndarray, partition) -> np.ndarray:
    """Quotient matrix L_pi = (P^T P)^{-1} P^T L P (average row sums of blocks)."""
    P = indicator(partition, len(L))
    return np.linalg.solve(P.T @ P, P.T @ L @ P)


def equitable_error(L: np.ndarray, partition, norm: str = "fro") -> float:
    """||P L_pi - L P||. Zero iff the partition is an AEP of L; <= delta for a delta-QEP."""
    P = indicator(partition, len(L))
    E = P @ quotient(L, partition) - L @ P
    return float(np.linalg.norm(E, ord=norm))


def is_aep(L: np.ndarray, partition, tol: float = 1e-9) -> bool:
    return equitable_error(L, partition) <= tol * max(1.0, np.abs(L).max())


def mirror_partition(n: int):
    """Cells {i, n-1-i}: an exact equitable partition of any symmetric Toeplitz matrix
    (so of every Paper 2 matrix)."""
    cells = [[i, n - 1 - i] for i in range(n // 2)]
    if n % 2:
        cells.append([n // 2])
    return cells


def split_spectrum(L: np.ndarray, partition):
    """Split a symmetric L into quotient (structural) and transverse eigenvalues.

    Quotient eigenvalues: L restricted to vectors constant on cells (col space of P).
    Transverse eigenvalues: L restricted to the orthogonal complement.
    For an exact AEP both subspaces are invariant and the two lists together are the
    full spectrum of L. For a delta-QEP they are the compressions (Rayleigh-Ritz values).
    Returns (quotient_eigs, transverse_eigs), each sorted ascending.
    """
    n = len(L)
    P = indicator(partition, n)
    Qs, _ = np.linalg.qr(P)              # orthonormal basis of col(P)
    Qt = null_space(P.T)                 # orthonormal basis of its complement
    Ls = 0.5 * (L + L.T)
    q = np.linalg.eigvalsh(Qs.T @ Ls @ Qs)
    t = np.linalg.eigvalsh(Qt.T @ Ls @ Qt) if Qt.size else np.array([])
    return np.sort(q), np.sort(t)

# ---------------------------------------------------------------------------
# Phase-locked patterns
# ---------------------------------------------------------------------------

def pattern_laplacian(A: np.ndarray, theta: np.ndarray) -> np.ndarray:
    """Laplacian of the weights A_ij cos(theta_j - theta_i) (Kuramoto Jacobian = -sigma * this)."""
    dth = theta[None, :] - theta[:, None]
    return laplacian(A * np.cos(dth))


def cluster_pattern(partition, phases, n: int) -> np.ndarray:
    """Node phases equal to phases[p] on every node of cell p."""
    theta = np.zeros(n)
    for cell, ph in zip(partition, phases):
        theta[list(cell)] = ph
    return theta


def splay_phases(k: int) -> np.ndarray:
    """k clusters evenly spaced around the circle: 0, 2pi/k, ..., 2pi(k-1)/k."""
    return 2 * np.pi * np.arange(k) / k


def twist_phases(k: int, q: int) -> np.ndarray:
    """Twisted pattern on a ring of k clusters: cluster p at phase 2*pi*q*p/k."""
    return 2 * np.pi * q * np.arange(k) / k


def ring_inter(k: int, w: float) -> np.ndarray:
    """k x k inter-cluster weight matrix for a ring of clusters: weight w between
    neighbouring clusters p and p+1 (mod k), 0 otherwise. Use w < 0 for repulsion."""
    W = np.zeros((k, k))
    for p in range(k):
        W[p, (p + 1) % k] = W[(p + 1) % k, p] = w
    return W


def all_to_all_inter(k: int, w: float) -> np.ndarray:
    """k x k inter-cluster weight matrix with weight w between every pair of clusters."""
    W = w * np.ones((k, k))
    np.fill_diagonal(W, 0.0)
    return W


def winding_number(phases) -> int:
    """Winding number of a ring of phases: sum of wrapped neighbour differences / 2pi."""
    ph = np.asarray(phases, dtype=float)
    d = np.angle(np.exp(1j * (np.roll(ph, -1) - ph)))
    return int(np.rint(d.sum() / (2 * np.pi)))


def pattern_stability(A: np.ndarray, partition, phases, tol: float = 1e-9) -> dict:
    """Linear stability of the cluster pattern theta_i = phases[cell(i)] (identical omegas).

    Returns a dict with quotient / transverse eigenvalues of L(theta*) (the one zero
    eigenvalue from the global phase shift is removed from the quotient list) and flags.
    Also reports whether theta* is an equilibrium at all (residual of the vector field).
    """
    n = len(A)
    theta = cluster_pattern(partition, phases, n)
    resid = (A * np.sin(theta[None, :] - theta[:, None])).sum(axis=1)
    Lt = pattern_laplacian(A, theta)
    q, t = split_spectrum(Lt, partition)
    q_nz = np.delete(q, np.argmin(np.abs(q)))  # drop the global-rotation zero mode
    return {
        "is_equilibrium": bool(np.max(np.abs(resid)) < 1e-9 * max(1.0, np.abs(A).max())),
        "residual": float(np.max(np.abs(resid))),
        "quotient_eigs": q_nz,
        "transverse_eigs": t,
        "quotient_stable": bool(q_nz.size == 0 or q_nz.min() > tol),
        "transverse_stable": bool(t.size == 0 or t.min() > tol),
        "stable": bool((q_nz.size == 0 or q_nz.min() > tol) and (t.size == 0 or t.min() > tol)),
        "aep_error": equitable_error(Lt, partition),
    }

# ---------------------------------------------------------------------------
# Kuramoto simulation and cluster metrics
# ---------------------------------------------------------------------------

def kuramoto_rhs(A: np.ndarray, omega, sigma: float = 1.0):
    """Right-hand side, using sum_j A_ij sin(th_j - th_i) = Im(e^{-i th_i} (A e^{i th})_i):
    one (sparse) matrix-vector product per call instead of n^2 sines."""
    A = np.array(A, dtype=float)
    np.fill_diagonal(A, 0.0)
    omega = np.broadcast_to(np.asarray(omega, dtype=float), (len(A),))
    if np.count_nonzero(A) < 0.2 * A.size:
        from scipy.sparse import csr_matrix
        A = csr_matrix(A)

    def f(t, theta):
        z = np.exp(1j * theta)
        return omega + sigma * np.imag(np.conj(z) * (A @ z))

    return f


def simulate_kuramoto(A, theta0, omega=0.0, sigma=1.0, t_end=100.0, n_eval=1000,
                      rtol=1e-8, atol=1e-8):
    """Integrate the Kuramoto model. Returns (t, theta) with theta of shape (n, len(t))."""
    sol = solve_ivp(kuramoto_rhs(A, omega, sigma), (0.0, t_end), np.asarray(theta0, float),
                    t_eval=np.linspace(0.0, t_end, n_eval), rtol=rtol, atol=atol)
    if not sol.success:
        raise RuntimeError(sol.message)
    return sol.t, sol.y


def order_parameter(theta: np.ndarray, nodes=None) -> np.ndarray:
    """|mean exp(i theta)| over the given nodes; works on (n,) or (n, T) arrays."""
    th = theta if nodes is None else theta[list(nodes)]
    return np.abs(np.exp(1j * th).mean(axis=0))


def cluster_metrics(theta: np.ndarray, partition) -> dict:
    """Intra-cluster coherence, wrapped mean-phase offsets (relative to cell 0) and
    the cluster mean phases themselves."""
    means = [np.exp(1j * theta[list(c)]).mean() for c in partition]
    intra = np.array([abs(m) for m in means])
    offsets = np.array([np.angle(m / means[0]) for m in means])
    return {"intra_order": intra, "min_intra_order": float(intra.min()), "offsets": offsets,
            "mean_phases": np.angle(np.array(means))}


def holds_pattern(theta: np.ndarray, partition, phases, spread_tol: float = 1e-3, tol: float = 0.05) -> bool:
    """True if every node is within spread_tol rad of its cluster's circular mean and the cluster phases match
    `phases` up to a global rotation (each offset within tol). This is the synchronization criterion used
    throughout the paper (spread_tol = 1e-3 rad)."""
    if max_intra_spread(theta, partition) >= spread_tol:
        return False
    m = cluster_metrics(theta, partition)
    target = np.angle(np.exp(1j * (np.asarray(phases) - phases[0])))
    err = np.abs(np.angle(np.exp(1j * (m["offsets"] - target))))
    return bool(err.max() < tol)


def settle_time(A: np.ndarray, theta: np.ndarray, base: float = 200.0, cap: float = 3000.0, efolds: float = 8.0) -> float:
    """Integration time: at least `efolds` e-folding times of the slowest non-rotational linear mode of the
    target pattern (so slowly converging or slowly diverging states are resolved), between base and cap."""
    ev = np.sort(np.linalg.eigvalsh(pattern_laplacian(A, theta)))
    ev = np.delete(ev, np.argmin(np.abs(ev)))
    slow = np.min(np.abs(ev)) if ev.size else 1.0
    return float(np.clip(efolds / max(slow, 1e-12), base, cap))


def wrapped_spread(theta: np.ndarray) -> float:
    """Largest phase distance from the circular mean (handles 2*pi wrap-around)."""
    z = np.exp(1j * theta)
    return float(np.max(np.abs(np.angle(z / z.mean()))))


def max_intra_spread(theta: np.ndarray, partition) -> float:
    """Largest wrapped_spread over all clusters (how far any node sits from its cluster mean)."""
    return max(wrapped_spread(theta[list(c)]) for c in partition)

# ---------------------------------------------------------------------------
# Approximate partitions (delta-QEPs) and linear response
# ---------------------------------------------------------------------------

def perturb_weights(A: np.ndarray, eps: float, rng, mask=None, relative: bool = True) -> np.ndarray:
    """Symmetric Gaussian noise on existing links.

    Each link (i, j) with A_ij != 0 (and mask[i, j] True, if a mask is given) becomes
    A_ij * (1 + eps * xi) if relative, else A_ij + eps * xi, with xi ~ N(0, 1) and xi_ij = xi_ji.
    The result is no longer an exact AEP in general: it is a delta-QEP with delta = equitable_error.
    """
    n = len(A)
    Xi = rng.standard_normal((n, n))
    Xi = np.triu(Xi, 1)
    Xi = Xi + Xi.T
    on = (A != 0)
    if mask is not None:
        on &= np.asarray(mask, dtype=bool)
    np.fill_diagonal(on, False)
    B = np.array(A, dtype=float)
    B[on] = A[on] * (1 + eps * Xi[on]) if relative else A[on] + eps * Xi[on]
    return B


def inter_mask(partition, n: int) -> np.ndarray:
    """Boolean n x n mask, True for pairs in different cells."""
    lab = np.empty(n, dtype=int)
    for l, c in enumerate(partition):
        lab[list(c)] = l
    return lab[:, None] != lab[None, :]


def pattern_residual(A: np.ndarray, theta: np.ndarray) -> np.ndarray:
    """Kuramoto vector field (identical omegas, sigma = 1) at theta: zero iff theta is locked."""
    return (A * np.sin(theta[None, :] - theta[:, None])).sum(axis=1)


def linear_response(A: np.ndarray, theta: np.ndarray) -> dict:
    """First-order shift of a nearly-locked state.

    Near theta, f(theta + d) ~ r - L(theta) d with r = pattern_residual. The locked state of
    the perturbed network is at d = L(theta)^+ r (pseudo-inverse removes the rotation mode).
    Returns d, ||r||, lambda_2 of L(theta) and the bound ||d|| <= ||r|| / lambda_2
    (valid when L(theta) is PSD with a simple zero eigenvalue).
    """
    Lt = pattern_laplacian(A, theta)
    r = pattern_residual(A, theta)
    d = np.linalg.pinv(Lt, rcond=1e-10) @ r
    ev = np.sort(np.linalg.eigvalsh(0.5 * (Lt + Lt.T)))
    lam2 = ev[1] if len(ev) > 1 else np.nan
    return {"shift": d, "res_norm": float(np.linalg.norm(r)), "lambda2": float(lam2),
            "bound": float(np.linalg.norm(r) / lam2) if lam2 > 0 else np.inf}


# ---------------------------------------------------------------------------
# Gauge (pi-shift) equivalence and non-uniform AEP brackets
# ---------------------------------------------------------------------------

def pi_gauge(A: np.ndarray, partition, flipped_cells) -> tuple:
    """Shift every node of the cells in `flipped_cells` by pi.

    Kuramoto with sine coupling is invariant under theta_i -> theta_i + pi*g_i together with
    A_ij -> (-1)^(g_i + g_j) A_ij. Returns (gauged A, phase shift vector pi*g).
    """
    n = len(A)
    g = np.zeros(n)
    for c in flipped_cells:
        g[list(partition[c])] = 1.0
    s = 1.0 - 2.0 * g
    return np.outer(s, s) * A, np.pi * g


def transverse_bracket(A: np.ndarray, partition, phases) -> dict:
    """Two-sided bound on the smallest transverse eigenvalue of L(theta*) for any AEP.

    lower = min_p (mu_min(L_p) + s_p) - ||P_perp C P_perp||_2,  upper = min_p (mu_min(L_p) + s_p),
    where L_p is the Laplacian of the cell's own links, s_p the (constant) inter-cell degree of the
    pattern Laplacian and C its inter-cell off-diagonal part. Equal to the exact value when every
    inter-cell block is uniform (C maps transverse vectors to zero).
    """
    n = len(A)
    theta = cluster_pattern(partition, phases, n)
    Lt = pattern_laplacian(A, theta)
    inter = inter_mask(partition, n)
    W = np.where(inter, A * np.cos(theta[None, :] - theta[:, None]), 0.0)
    vals = []
    for c in partition:
        c = list(c)
        Lp = laplacian(np.where(inter, 0.0, A)[np.ix_(c, c)])
        mu = split_spectrum(Lp, [list(range(len(c)))])[1]
        sp = W[c].sum(axis=1).mean()
        vals.append((mu.min() if mu.size else np.inf) + sp)
    P = indicator(partition, n)
    Pperp = np.eye(n) - P @ np.linalg.pinv(P)
    off = np.linalg.norm(Pperp @ W @ Pperp, 2)
    exact = split_spectrum(Lt, partition)[1].min()
    return {"exact": float(exact), "upper": float(min(vals)), "lower": float(min(vals) - off),
            "offdiag_norm": float(off)}


# ---------------------------------------------------------------------------
# Hierarchical fractal scale-free networks and bond percolation
# ---------------------------------------------------------------------------

def uv_flower(u: int, v: int, generations: int) -> np.ndarray:
    """Adjacency of the (u,v)-flower (Rozenfeld, Havlin & ben-Avraham, NJP 9, 175, 2007).

    Generation 1 is a cycle of u + v nodes; each step replaces every link by two parallel
    paths of u and v links. Fractal for u, v >= 2. For (2,2) the bond-percolation threshold
    is the RG fixed point of p' = 1 - (1 - p^2)^2, p_c = (sqrt(5) - 1) / 2.
    """
    w = u + v
    edges = [(i, (i + 1) % w) for i in range(w)]
    n = w
    for _ in range(generations - 1):
        new = []
        for a, b in edges:
            for length in (u, v):
                path = [a] + list(range(n, n + length - 1)) + [b]
                n += length - 1
                new += list(zip(path[:-1], path[1:]))
        edges = new
    A = np.zeros((n, n))
    for a, b in edges:
        A[a, b] = A[b, a] = 1.0
    return A


def bond_percolate(A: np.ndarray, p: float, rng, mask=None) -> np.ndarray:
    """Keep each (undirected) link with probability p; links outside `mask` are always kept."""
    keep = np.triu(rng.random(A.shape) < p, 1)
    keep = keep | keep.T
    if mask is not None:
        keep = keep | ~mask
    return np.where(keep, A, 0.0)


def largest_component_fraction(A: np.ndarray) -> float:
    from scipy.sparse.csgraph import connected_components
    _, lab = connected_components(np.abs(A) > 0, directed=False)
    return float(np.bincount(lab).max() / len(A))


# Yakubo-Fujiki hierarchical fractal scale-free networks (FSFN), as used by
# Meera, Samuel & Tiwari, Int. J. Mod. Phys. C (2027) 2750178, doi:10.1142/S0129183127501786.
FSFN_GENERATORS = {
    # roots 0 and 1; 6 nodes, 8 edges, root degree 2, root-root distance 3
    "B": [(0, 2), (0, 3), (1, 4), (1, 5), (2, 4), (2, 5), (3, 4), (3, 5)],   # triangle-free, p_c = 0.6288
    "A": [(0, 2), (0, 3), (1, 4), (1, 5), (2, 3), (2, 4), (3, 5), (4, 5)],   # two triangles, p_c = 0.6961
}


def fsfn(generator: str, t: int) -> np.ndarray:
    """Adjacency of G_t: G_0 is one edge; every edge of G_{t-1} is replaced by a copy of the
    generator, its two roots identified with the edge's endpoints."""
    gen = FSFN_GENERATORS[generator]
    n_gen = 1 + max(max(e) for e in gen)
    edges, n = [(0, 1)], 2
    for _ in range(t):
        new = []
        for a, b in edges:
            lab = {0: a, 1: b}
            for v in range(2, n_gen):
                lab[v] = n; n += 1
            new += [(lab[x], lab[y]) for x, y in gen]
        edges = new
    A = np.zeros((n, n))
    for a, b in edges:
        A[a, b] = A[b, a] = 1.0
    return A


def fsfn_threshold(generator: str) -> float:
    """Exact bond-percolation threshold: nontrivial fixed point of pi(p), the probability that
    the generator's two roots stay connected when each edge is kept with probability p."""
    from itertools import combinations
    from scipy.optimize import brentq
    from scipy.sparse.csgraph import connected_components
    gen = FSFN_GENERATORS[generator]; me = len(gen); ng = 1 + max(max(e) for e in gen)
    c = np.zeros(me + 1)
    for j in range(me + 1):
        for sub in combinations(gen, j):
            M = np.zeros((ng, ng))
            for x, y in sub: M[x, y] = M[y, x] = 1
            _, lab = connected_components(M, directed=False)
            c[j] += lab[0] == lab[1]
    pi = lambda p: sum(c[j] * p**j * (1 - p)**(me - j) for j in range(me + 1))
    return float(brentq(lambda p: pi(p) - p, 0.05, 0.99))


# ---------------------------------------------------------------------------
# Locked states beyond first order (experiments 08 and 07D)
# ---------------------------------------------------------------------------

def quadratic_term(A: np.ndarray, theta: np.ndarray, d: np.ndarray) -> np.ndarray:
    """Second-order term of the Kuramoto field at theta: Q_i = -1/2 sum_j A_ij sin(theta_j - theta_i) (d_j - d_i)^2.
    It vanishes when every linked pair has sin(theta_j - theta_i) = 0 (offsets 0 or pi: collinear patterns)."""
    dth = theta[None, :] - theta[:, None]
    dd = d[None, :] - d[:, None]
    return -0.5 * (A * np.sin(dth) * dd ** 2).sum(axis=1)


def second_order_response(A: np.ndarray, theta: np.ndarray, domega=None) -> dict:
    """Shift of the locked state to second order: d1 = L^+ r, d2 = d1 + L^+ Q(d1), with
    r = domega + pattern_residual (sigma = 1) and L = pattern_laplacian(A, theta)."""
    r = pattern_residual(A, theta) + (0.0 if domega is None else np.asarray(domega, float))
    Lp = np.linalg.pinv(pattern_laplacian(A, theta), rcond=1e-10)
    d1 = Lp @ r
    return {"first": d1, "second": d1 + Lp @ quadratic_term(A, theta, d1)}


def locked_state(A: np.ndarray, theta0: np.ndarray, domega=None, iters: int = 60, tol: float = 1e-11):
    """Newton solve of domega_i + sum_j A_ij sin(theta_j - theta_i) = 0 from theta0 (sigma = 1).
    Returns (theta, converged)."""
    th = np.array(theta0, float)
    dom = 0.0 if domega is None else np.asarray(domega, float)
    for _ in range(iters):
        r = dom + pattern_residual(A, th)
        if np.abs(r).max() < tol:
            return th, True
        th = th + np.linalg.pinv(pattern_laplacian(A, th), rcond=1e-10) @ r
    return th, False


# ---------------------------------------------------------------------------
# Rescue threshold (Theorem 5) and fold normal form (Theorem 13)
# ---------------------------------------------------------------------------

def transverse_basis(partition, n: int) -> np.ndarray:
    """Orthonormal basis (n x (n - k)) of the transverse space X: zero sum on every cell."""
    cols = []
    for c in partition:
        Y = np.zeros((n, len(c) - 1))
        Y[list(c), :] = null_space(np.ones((1, len(c))))
        cols.append(Y)
    return np.hstack(cols)


def rescue_analysis(A_in: np.ndarray, A_out: np.ndarray, partition, phases, tol: float = 1e-9) -> dict:
    """Theorem 5 for A(w) = A_in + w A_out at the cluster pattern `phases`.

    H = L(A_in)|_X, M = L(A_out o cos Delta)|_X, K = ker M. If M is PSD, a rescue exists iff H is positive
    definite on K, and then the exact threshold is the generalized eigenvalue
        w* = max(0, -lambda_min(M_R^{-1/2} S M_R^{-1/2})),
    with S = H_RR - H_RK H_KK^{-1} H_KR the Schur complement on R = K^perp in X. Also returns the Weyl lower bound
    and the Schur upper bound max(0, -lambda_min(S)) / gamma of the paper.
    """
    n = len(A_in)
    th = cluster_pattern(partition, phases, n)
    X = transverse_basis(partition, n)
    H = X.T @ laplacian(A_in) @ X
    H = 0.5 * (H + H.T)
    M = X.T @ laplacian(A_out * np.cos(th[None, :] - th[:, None])) @ X
    M = 0.5 * (M + M.T)
    em, V = np.linalg.eigh(M)
    scale = max(1.0, np.abs(em).max())
    out = {"M_psd": bool(em.min() > -tol * scale), "dimK": int((np.abs(em) <= tol * scale).sum()),
           "muH": float(np.linalg.eigvalsh(H).min()), "H": H, "M": M}
    out["lam"] = lambda w: float(np.linalg.eigvalsh(H + w * M).min())
    if not out["M_psd"]:
        return out
    K, R = V[:, em <= tol * scale], V[:, em > tol * scale]
    out["HK_min"] = float(np.linalg.eigvalsh(K.T @ H @ K).min()) if K.shape[1] else np.inf
    out["rescuable"] = bool(out["HK_min"] > tol)
    out["lower"] = max(0.0, -out["muH"] / em.max())
    if out["rescuable"]:
        if K.shape[1]:
            HKK, HKR, HRR = K.T @ H @ K, K.T @ H @ R, R.T @ H @ R
            S = HRR - HKR.T @ np.linalg.solve(HKK, HKR)
        else:
            S = R.T @ H @ R
        MR = R.T @ M @ R
        gam = float(np.linalg.eigvalsh(MR).min())
        er, Vr = np.linalg.eigh(MR)
        MRih = Vr @ np.diag(er ** -0.5) @ Vr.T
        out["exact"] = max(0.0, -float(np.linalg.eigvalsh(MRih @ S @ MRih).min()))
        out["upper"] = max(0.0, -float(np.linalg.eigvalsh(S).min())) / gam
    return out


def normal_form_coefficients(A: np.ndarray, theta: np.ndarray, u=None) -> dict:
    """Coefficients of the reduced equation s (u.v - b a) = lambda a - c2 a^2 - c3eff a^3 (Theorem 13).

    lambda, v: smallest nonzero eigenvalue of L* = L(A o cos Delta) and its unit eigenvector (assumed simple);
    c2 = <v, Q(v)> = (1/2) sum_{i<j} B*_ij (v_j - v_i)^3, c3 = (1/6) sum_{i<j} W*_ij (v_j - v_i)^4,
    c3eff = c3 + 2 Q(v).G Q(v) and b = -2 Q(v).G u, where G is the pseudo-inverse of L* on span{v, 1}^perp.
    """
    n = len(theta)
    D = theta[None, :] - theta[:, None]
    W, B = A * np.cos(D), A * np.sin(D)
    L = laplacian(W)
    ev, V = np.linalg.eigh(L + np.ones((n, n)) * (1e3 / n))
    lam, v = float(ev[0]), V[:, 0]
    Dv = v[None, :] - v[:, None]
    c2 = 0.25 * float((B * Dv ** 3).sum())
    c3 = float((W * Dv ** 4).sum()) / 12.0
    Qv = quadratic_term(A, theta, v)
    Pi = np.eye(n) - np.outer(v, v) - np.ones((n, n)) / n
    G = np.linalg.pinv(Pi @ L @ Pi, rcond=1e-12)
    out = {"lam": lam, "v": v, "gap": float(ev[1] - ev[0]), "c2": c2, "c3": c3,
           "c3eff": c3 + 2.0 * float(Qv @ G @ Qv)}
    if u is not None:
        u = np.asarray(u, float)
        out["b"] = -2.0 * float(Qv @ G @ u)
        out["uv"] = float(u @ v)
    return out
