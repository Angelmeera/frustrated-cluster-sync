"""Which phase patterns can a network with only attractive links hold?

Identical Kuramoto oscillators, symmetric weights. Implements the rule of the paper (Theorem 1), its limiting angles,
the signed construction, the lower bounds on the repulsion or the frequency differences a forbidden pattern needs, and
numerical searches that do not use the rule and serve as checks.
"""
import numpy as np
from scipy.optimize import brentq, linprog, minimize_scalar

TAU = 2 * np.pi


def gaps(phases) -> np.ndarray:
    """Gaps between neighbouring phases on the circle, in cyclic order (they sum to 2 pi)."""
    ph = np.sort(np.mod(phases, TAU))
    return np.diff(np.append(ph, ph[0] + TAU))


def attraction_suffices(phases) -> bool:
    """Theorem 1: True iff some network with nonnegative weights holds these k >= 2 distinct phases linearly stably.
    Gaps within 1e-12 of 90 or 180 degrees count as equal to them, because sums of phases are rounded."""
    g = np.sort(gaps(phases))
    rest, gmax = g[:-1], g[-1]
    if gmax < np.pi / 2 - 1e-12:
        return True
    if gmax >= np.pi - 1e-12 or rest[-1] >= np.pi / 2 - 1e-12:
        return False
    return bool(gmax <= np.pi / 2 + 1e-12 or np.tan(rest).sum() < -np.tan(gmax))


def largest_gap_limit(k=None) -> float:
    """Supremum of the largest gap attraction allows with k >= 5 distinct phases (k=None: any number of phases)."""
    if k is None:
        return TAU - brentq(lambda y: np.tan(y) - y, np.pi + 1e-6, 1.5 * np.pi - 1e-9)
    if k < 5:
        raise ValueError("attraction holds no pattern with fewer than five distinct phases")
    y = brentq(lambda y: np.tan(y) - (k - 1) * np.tan(y / (k - 1)), np.pi + 1e-6, 1.5 * np.pi - 1e-9)
    return TAU - y


def laplacian(W) -> np.ndarray:
    return np.diag(W.sum(1)) - W


def differences(phases) -> np.ndarray:
    phases = np.asarray(phases, float)
    return phases[None, :] - phases[:, None]


def is_stable(A, phases, tol: float = 1e-9) -> bool:
    """Linear stability modulo rotation of an equilibrium: second eigenvalue of L(A o cos) positive."""
    w = np.linalg.eigvalsh(laplacian(A * np.cos(differences(phases))))
    return bool(w[0] > -tol and w[1] > tol)


def stability_margin(A, phases) -> float:
    """lambda_2(L*): minimum of y^T L* y over unit vectors y orthogonal to 1 (negative if the pattern is unstable)."""
    return algebraic_connectivity(A * np.cos(differences(phases)))


def algebraic_connectivity(A) -> float:
    """Smallest eigenvalue of the Laplacian of A on the vectors orthogonal to 1."""
    n = len(A)
    Q = np.linalg.qr(np.c_[np.ones(n), np.eye(n)[:, 1:]])[0][:, 1:]
    return float(np.linalg.eigvalsh(Q.T @ laplacian(A) @ Q)[0])


def ring_weights(phases, sign: float = 1.0) -> np.ndarray:
    """Ring through phases given in cyclic order, weights sign/sin(gap): always an equilibrium."""
    k = len(phases)
    A = np.zeros((k, k))
    for i, g in enumerate(gaps(phases)):
        A[i, (i + 1) % k] = A[(i + 1) % k, i] = sign / np.sin(g)
    return A


def opposite(a, b, tol: float = 1e-9) -> bool:
    return bool(abs(np.cos(b - a) + 1) < tol ** 2 / 2 + 1e-15)


def signed_network_exists(phases) -> bool:
    """Proposition 1: True iff some network with links of either sign holds the phases linearly stably, that is, iff they
    take one value or at least three different values modulo pi."""
    values = []
    for p in phases:
        if all(abs(np.sin(p - v)) > 1e-9 for v in values):
            values.append(p)
    return len(values) != 2


def signed_weights(phases) -> np.ndarray:
    """Sum over all triples of phases without an opposite pair of triangles that hold their triple."""
    k = len(phases)
    A = np.zeros((k, k))
    for i in range(k):
        for j in range(i + 1, k):
            for l in range(j + 1, k):
                e = [(i, j), (j, l), (l, i)]
                if any(opposite(phases[a], phases[b]) for a, b in e):
                    continue
                d = [phases[b] - phases[a] for a, b in e]
                eps = np.sign(sum(1 / np.tan(x) for x in d))
                for (a, b), x in zip(e, d):
                    A[a, b] += eps / np.sin(x)
                    A[b, a] = A[a, b]
    return A


def best_attractive(phases, tol: float = 1e-8, itmax: int = 400, sign_only: bool = False, G=np.sin, dG=np.cos):
    """Largest stability margin (minimum of y^T L* y over unit y orthogonal to 1) over all nonnegative weights of total 1
    that make the phases an equilibrium. Cutting-plane linear programs; independent of the rule. Returns (attained value,
    upper bound); both are -inf if no nonnegative weights give an equilibrium. sign_only stops once the sign is certain.
    G, dG: odd coupling function and its derivative."""
    ph = np.asarray(phases, float)
    k = len(ph)
    I, J = np.triu_indices(k, 1)
    m = len(I)
    d = ph[J] - ph[I]
    c = dG(d)
    eq = np.zeros((k, m))
    eq[I, np.arange(m)] = G(d)
    eq[J, np.arange(m)] = -G(d)
    Q = np.linalg.qr(np.c_[np.ones(k), np.eye(k)[:, 1:]])[0][:, 1:]
    cuts = list(Q.T)
    best, ub = -np.inf, np.inf
    for _ in range(itmax):
        V = np.array(cuts)
        F = (V[:, J] - V[:, I]) ** 2 * c
        r = linprog(np.r_[np.zeros(m), -1], A_ub=np.c_[-F, np.ones(len(V))], b_ub=np.zeros(len(V)),
                    A_eq=np.vstack([np.c_[eq, np.zeros(k)], np.r_[np.ones(m), 0]]), b_eq=np.r_[np.zeros(k), 1],
                    bounds=[(0, None)] * m + [(None, None)], method="highs")
        if r.status == 2:
            return -np.inf, -np.inf
        ub = r.x[m]
        W = np.zeros((k, k))
        W[I, J] = r.x[:m] * c
        w, U = np.linalg.eigh(Q.T @ laplacian(W + W.T) @ Q)
        best = max(best, w[0])
        if ub - best < tol or (sign_only and (best > 1e-7 or ub < -1e-7)):
            break
        cuts += [Q @ U[:, i] for i in range(min(2, k - 1))]
    return best, ub


def running_sum(phases):
    """Cut the circle in the widest gap. Returns (x, h, S, tau): for every oscillator its phase x counted from the cut and
    the running sum h of the tangents of the gaps below it, the total S of these tangents, and tau = |tan| of the widest
    gap (0 if it is pi or larger). Phases may repeat; all gaps but the widest must be below pi/2."""
    ph = np.mod(phases, TAU)
    order = np.argsort(ph)
    g = gaps(ph)
    m = int(g.argmax())
    order, small = np.roll(order, -m - 1), np.roll(g, -m - 1)[:-1]
    if len(small) and small.max() >= np.pi / 2:
        raise ValueError("two gaps of pi/2 or more")
    x, h = np.zeros(len(ph)), np.zeros(len(ph))
    x[order], h[order] = np.r_[0, np.cumsum(small)], np.r_[0, np.cumsum(np.tan(small))]
    return x, h, h.max(), (-np.tan(g[m]) if g[m] < np.pi else 0.0)


def _pair_terms(x, y, a):
    """(q, X^2) of Theorem 3 for all pairs of oscillators with different y."""
    I, J = np.triu_indices(len(x), 1)
    X, d = y[J] - y[I], x[J] - x[I]
    keep = np.abs(X) > 1e-12
    X, d = X[keep], d[keep]
    return X * (a * np.sin(d) - X * np.cos(d)), X ** 2


def _maximize(f, lo, hi):
    """Maximum of a quasiconcave function on (lo, hi), hi possibly infinite."""
    if not np.isfinite(hi):
        hi = lo + 1
        while f(2 * hi) > f(hi) * (1 + 1e-9) and hi < 1e6:
            hi *= 2
        hi *= 2
    r = minimize_scalar(lambda t: -f(t), bounds=(lo, hi), method="bounded", options=dict(xatol=1e-10 * hi))
    return -r.fun


def repulsion_needed(phases) -> float:
    """Special case of Theorem 3(a) without the term lambda_2(L*): the constant kappa |y|^2 / M for steps in proportion to
    tan(g_m), or for one arc between two wide gaps. A signed network that holds this forbidden pattern at equal frequencies
    has repulsive links between different phases of total strength at least this constant times the algebraic connectivity
    of its attractive links. One entry of phases per oscillator. See price_bound for the full bound."""
    ph = np.sort(np.mod(phases, TAU))
    n, g = len(ph), gaps(phases)
    if np.sort(g)[-2] >= np.pi / 2 - 1e-9:
        best, wide = 0.0, np.flatnonzero(g > np.pi / 2 + 1e-9)  # no bound if the second-largest gap is exactly pi/2
        for i in wide:
            for j in wide[wide > i]:
                y = (np.arange(n) > i) & (np.arange(n) <= j)
                q, X2 = _pair_terms(ph, y.astype(float), 0.0)
                best = max(best, q.min() / q.max() * y.sum() * (n - y.sum()) / n)
        return float(best)
    x, h, S, tau = running_sum(ph)
    if S <= tau or g.max() <= np.pi / 2:
        return 0.0

    def bound(a):
        q, X2 = _pair_terms(x, h, a)
        return (q / X2).min() / q.max()
    return float(_maximize(bound, 1.0, S / tau if tau > 0 else np.inf) * np.sum((h - h.mean()) ** 2))


def frequencies_needed(phases) -> float:
    """Special case of Theorem 3 for steps in proportion to tan(g_m), without the term lambda_2(L*): the constant
    kappa |h|^2 / a. With attractive links only and coupling strength 1, a pattern that violates the rule needs
    sum_i omega_i h_i of at least this constant times the algebraic connectivity."""
    x, h, S, tau = running_sum(phases)
    if S <= tau:
        return 0.0

    def bound(a):
        q, X2 = _pair_terms(x, h, a)
        return (q / X2).min() / a
    return float(_maximize(bound, 1.0, S / tau if tau > 0 else np.inf) * np.sum((h - h.mean()) ** 2))


def price_bound(phases, y, a, margin: float = 0.0, connectivity: float = 1.0) -> float:
    """Theorem 3(a): lower bound on the total repulsion between oscillators with different y in a network that holds the
    phases at equal frequencies with lambda_2(L*) = margin and lambda_2(L(A_+)) = connectivity. y must depend only on the
    phase and make all q >= 0 (Lemma 2 for a = 1, an arc between two gaps of at least 90 degrees for a = 0)."""
    y = np.asarray(y, float)
    q, X2 = _pair_terms(np.asarray(phases, float), y, a)
    if q.min() < -1e-12:
        raise ValueError("some q is negative")
    return float((margin + (q / X2).min() * connectivity) * np.sum((y - y.mean()) ** 2) / q.max())


def best_price_bound(phases, margin: float = 0.0, connectivity: float = 1.0, seed: int = 0, generations: int = 150,
                     size: int = 200):
    """Largest value of price_bound over the steps t_m of Lemma 2 (differential evolution over log t_m), one oscillator
    per phase. For a forbidden pattern that is not borderline. Returns (bound, steps, widest gap last)."""
    rng = np.random.default_rng(seed)
    g = gaps(phases)
    g = np.roll(g, -int(g.argmax()) - 1)
    small, k = g[:-1], len(g)
    x = np.r_[0, np.cumsum(small)]
    I, J = np.triu_indices(k, 1)
    s, c = np.sin(x[J] - x[I]), np.cos(x[J] - x[I])
    tau = -np.tan(g[-1]) if g[-1] < np.pi else 0.0
    narrow = small < np.pi / 2 - 1e-9
    top = np.where(narrow, np.log(np.tan(np.where(narrow, small, 1.0))) - 1e-12, np.log(1 + tau) + 9)
    low = np.where(narrow, top - 7, np.log(1 + tau) - 6)

    def value(u):
        t = np.exp(u)
        y = np.c_[np.zeros(len(u)), np.cumsum(t, 1)]
        X = y[:, J] - y[:, I]
        q = X * (s - X * c)
        b = (margin + (q / X ** 2).min(1) * connectivity) * ((y - y.mean(1, keepdims=True)) ** 2).sum(1) / q.max(1)
        return np.where((t.sum(1) > tau) & (q.min(1) > 0), b, np.minimum(t.sum(1) - tau, 0) - 1)

    u = low + (top - low) * rng.random((size, k - 1)) ** 0.5
    u[0], u[1:size // 3] = top, top - rng.exponential(0.2, (size // 3 - 1, k - 1))
    f = value(u)
    for _ in range(generations):
        i, j, l = rng.integers(0, size, (3, size))
        base = np.where(rng.random(size) < 0.5, f.argmax(), i)
        new = u[base] + rng.uniform(0.3, 0.9, (size, 1)) * (u[j] - u[l])
        new = np.clip(np.where(rng.random(u.shape) < 0.8, new, u), low, top)
        fn = value(new)
        better = fn > f
        u[better], f[better] = new[better], fn[better]
    return float(f.max()), np.exp(u[f.argmax()])


def frequency_constant(Y):
    """Corollary 5: K(Y). Attractive links hold phases on an arc of length Y < 4.4934 only if the deviations of the natural
    frequencies have norm at least sigma K(Y) lambda_2(L(A)) |x - mean(x)|, with x the positions on the arc."""
    return (np.sin(Y) / Y - np.cos(Y)) / (1 - np.cos(Y))


def cheapest_splay(m: int, margin: float, connectivity: float, inside: float = 100.0):
    """Corollary 4: signed network that holds three clusters of m >= 2 oscillators 120 degrees apart with
    lambda_2(L*) = margin, lambda_2(L(A_+)) = connectivity and the least possible repulsion
    m (2 margin + connectivity). Returns (A, phases); inside is the weight of the links inside the clusters."""
    c, r = connectivity / 3, (connectivity + 2 * margin) / 3
    same, shifted = np.eye(m), np.roll(np.eye(m), 1, 1)
    A = np.kron(np.eye(3), inside * (1 - np.eye(m)))
    for p in range(3):
        a, b = slice(p * m, p * m + m), slice((p + 1) % 3 * m, (p + 1) % 3 * m + m)
        A[a, b] = c * same - r * shifted
        A[b, a] = A[a, b].T
    return A, np.repeat(np.arange(3) * TAU / 3, m)


def least_cost(phases, cost: str = "repulsion", tol: float = 1e-6, itmax: int = 300) -> float:
    """Smallest total repulsion (cost='repulsion', equal frequencies) or smallest sum omega_i h_i (cost='frequency',
    attractive links only) over all networks that hold the phases at least marginally and whose attractive links have
    algebraic connectivity at least 1. Cutting-plane linear programs, one oscillator per phase; a lower bound that
    converges to the optimum."""
    ph = np.asarray(phases, float)
    k = len(ph)
    I, J = np.triu_indices(k, 1)
    m = len(I)
    d = ph[J] - ph[I]
    c, s = np.cos(d), np.sin(d)
    Q = np.linalg.qr(np.c_[np.ones(k), np.eye(k)[:, 1:]])[0][:, 1:]
    eq = np.zeros((k, m))
    eq[I, np.arange(m)], eq[J, np.arange(m)] = s, -s
    if cost == "repulsion":
        obj, kw = np.r_[np.zeros(m), np.ones(m)], dict(A_eq=np.c_[eq, -eq], b_eq=np.zeros(k))
        bounds = [(0, None)] * (2 * m)
    else:
        h = running_sum(ph)[1]
        obj, kw = np.r_[s * (h[J] - h[I]), np.zeros(m)], {}
        bounds = [(0, None)] * m + [(0, 0)] * m
    hold, conn = list(Q.T), list(Q.T)
    if cost != "repulsion":
        hold.append(h)  # keeps the first programs bounded
    for _ in range(itmax):
        F = np.array([(v[J] - v[I]) ** 2 * c for v in hold])
        G = np.array([(v[J] - v[I]) ** 2 for v in conn])
        r = linprog(obj, A_ub=-np.vstack([np.c_[F, -F], np.c_[G, 0 * G]]),
                    b_ub=np.r_[np.zeros(len(F)), -np.ones(len(G))], bounds=bounds, method="highs", **kw)
        if r.status != 0:
            return np.inf
        W, P = np.zeros((k, k)), np.zeros((k, k))
        W[I, J], P[I, J] = (r.x[:m] - r.x[m:]) * c, r.x[:m]
        w, U = np.linalg.eigh(Q.T @ laplacian(W + W.T) @ Q)
        p, V = np.linalg.eigh(Q.T @ laplacian(P + P.T) @ Q)
        if w[0] > -tol and p[0] > 1 - tol:
            break
        hold.append(Q @ U[:, 0])
        conn.append(Q @ V[:, 0])
    return float(r.fun)


def cluster_network(phases, own, w: float) -> np.ndarray:
    """Clusters with own weight matrices own[p] (links of either sign), in cyclic order of their phases; oscillators of
    neighbouring clusters joined by attractive links of weight w / (n_p n_{p+1} sin g_p)."""
    k, size = len(phases), [len(c) for c in own]
    start = np.r_[0, np.cumsum(size)]
    A = np.zeros((start[-1],) * 2)
    for p, g in enumerate(gaps(phases)):
        a, b = slice(start[p], start[p + 1]), slice(start[(p + 1) % k], start[(p + 1) % k + 1])
        A[a, a] = own[p]
        A[a, b] = w / (size[p] * size[(p + 1) % k] * np.sin(g))
        A[b, a] = A[a, b].T
    return A


def cluster_threshold(phases, own) -> float:
    """Corollary 1: cluster_network holds an allowed pattern iff w exceeds this value (phases in cyclic order)."""
    c = 1 / np.tan(gaps(phases))
    return max(max(0.0, -algebraic_connectivity(M)) * len(M) / (c[p - 1] + c[p]) if len(M) > 1 else 0.0
               for p, M in enumerate(own))


def general_rule(phases, G, dG, c: float) -> bool:
    """The rule for an odd coupling function G with derivative dG, G > 0 on (0, pi) and dG changing sign at c; valid if
    T = G/dG satisfies the conditions of Appendix B, for example for sin x + b sin 2x with -1/8 <= b < 1/2 (Theorem 4)."""
    g = np.sort(gaps(phases))
    if g[-1] < c:
        return True
    if g[-1] >= np.pi or g[-2] >= c:
        return False
    return bool(np.sum(G(g[:-1]) / dG(g[:-1])) < -G(g[-1]) / dG(g[-1]))


def directed_example():
    """Directed attractive links (A[i, j]: from j to i) that hold phases 0, 80, 160, 240 degrees linearly stably, which no
    symmetric attractive network can do. Returns (A, phases)."""
    s = np.sin(np.radians([0, 80, 120, 160]))
    A = np.zeros((4, 4))
    A[0, 2], A[0, 3] = 0.003, 0.003 * s[3] / s[2]
    A[1, 0], A[1, 2], A[1, 3] = 0.922 + 0.225 * s[3] / s[1], 0.922, 0.225
    A[2, 1] = A[2, 3] = 0.136
    return A, np.radians([0, 80, 160, 240])


def directed_splay():
    """Directed attractive links (A[i, j]: from j to i) that hold three clusters of two oscillators 120 degrees apart
    linearly stably. Oscillators are ordered a1, b1, a2, b2, a3, b3. Returns (A, phases)."""
    A = np.zeros((6, 6))
    for p in range(3):
        a, b = 2 * p, 2 * p + 1
        an, al, bl = 2 * ((p + 1) % 3), 2 * ((p - 1) % 3), 2 * ((p - 1) % 3) + 1
        A[a, an] = A[a, bl] = 1
        A[b, a], A[b, an], A[b, al], A[b, bl] = 55, 45, 20, 25
    return A, np.repeat(np.arange(3) * TAU / 3, 2)


def _locked(A, x):
    """Newton's method for a locked state near x. Returns (phases, stability margin) or None."""
    for _ in range(12):
        D = differences(x)
        r = (A * np.sin(D)).sum(1)
        if np.abs(r).max() < 1e-13:
            break
        step = np.linalg.lstsq(laplacian(A * np.cos(D)), r, rcond=1e-12)[0]
        if np.abs(step).max() > 0.3:
            return None
        x = x + step
    D = differences(x)
    lam = stability_margin(A, x)
    return (x, lam) if np.abs((A * np.sin(D)).sum(1)).max() < 1e-11 and lam > 1e-9 else None


def pushed_states(seed: int, trials: int, counts=None) -> np.ndarray:
    """Stable states of attractive networks with extra links, pushed to the edge of stability: all links across the
    widest gap are weakened step by step until any further step destroys the state. One row per network: number of
    distinct phases, largest gap, ratio of the sum of the other tangents to |tan| of the largest gap (nan if the gap is
    below 90 deg), rule holds, links beyond a ring, links longer than 90 deg, oscillators. A dict passed as counts
    receives the numbers of draws, of draws discarded for each reason, and of states with a gap above 90 deg at the start."""
    counts = {} if counts is None else counts
    counts.update(draws=0, no_extra_link=0, no_stable_state=0, synchronized=0, wide_at_start=0)
    rng = np.random.default_rng(seed)
    out = []
    while len(out) < trials:
        counts["draws"] += 1
        k = int(rng.integers(5, 13))
        per = rng.integers(1, 3, size=k) if rng.random() < 0.6 else np.ones(k, int)
        site = np.repeat(np.arange(k), per)
        n = len(site)
        x = (np.arange(k) * TAU / k + 0.05 * rng.normal(size=k))[site]
        dist = np.abs((site[None] - site[:, None] + k // 2) % k - k // 2)
        p = np.where(dist <= 1, 1.0, np.where(dist == 2, rng.choice([0.3, 0.8]), rng.choice([0, 0.05, 0.2])))
        A = np.triu(np.exp(rng.choice([0.2, 0.7, 1.2]) * rng.normal(size=(n, n))) * (rng.random((n, n)) < p), 1)
        A = A + A.T
        extra = int(((A > 0) & (dist > 1)).sum() / 2)
        if not extra:
            counts["no_extra_link"] += 1
            continue
        for _ in range(3000):
            z = np.exp(1j * x)
            x = x + 0.5 / A.sum(1).max() * np.imag(np.conj(z) * (A @ z))
        state = _locked(A, x)
        if state is None or abs(np.exp(1j * state[0]).mean()) > 1 - 1e-9:
            counts["no_stable_state" if state is None else "synchronized"] += 1
            continue
        x = state[0]
        counts["wide_at_start"] += int(gaps(x).max() > np.pi / 2)
        for _ in range(3):
            s = np.sort(np.mod(x, TAU))
            g = gaps(x)
            rel = np.mod(x - s[g.argmax()] - g.max() / 2, TAU)
            across = np.abs(rel[None] - rel[:, None]) > np.pi  # links whose shorter arc contains the widest gap
            f = 0.93
            while 1 - f > 1e-7:
                B = np.where(across, A * f, A)
                state = _locked(B, x)
                if state is None:
                    f = 1 - (1 - f) / 4
                else:
                    A, x = B, state[0]
        g = np.sort(gaps(x))
        g = g[g > 1e-6]
        ratio = np.tan(g[:-1]).sum() / -np.tan(g[-1]) if g[-1] > np.pi / 2 > g[-2] else np.nan
        ok = g[-1] < np.pi / 2 or (g[-1] < np.pi and ratio < 1)
        long = int(((np.cos(differences(x)) < 0) & (A > 0)).sum() / 2)
        out.append((len(g), g[-1], ratio, ok, extra, long, n))
    return np.array(out, float)


def random_stable_states(seed: int, trials: int) -> np.ndarray:
    """Relax random networks with only attractive links from wide-gap starts, polish with Newton's method, and return
    (number of distinct phases, largest gap, rule holds) for every stable state other than full synchrony."""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(trials):
        n = int(rng.integers(5, 16))
        g = rng.uniform(1.0, 1.85)
        while True:
            r = rng.dirichlet(np.full(n - 1, rng.choice([2.0, 20.0, 200.0]))) * (TAU - g)
            if r.max() < 3.0 and r.min() > 1e-3:
                break
        x = np.r_[0, np.cumsum(r)]
        A = ring_weights(x)
        extra = np.triu(rng.random((n, n)) * (rng.random((n, n)) < rng.choice([0, 0.1, 0.3])), 1)
        A = A + rng.choice([0.01, 0.1, 1.0]) * (extra + extra.T)
        assert A.min() >= 0
        x = x + rng.normal(size=n) * rng.choice([0.01, 0.1, 0.5])
        h = 0.3 / A.sum(1).max()
        for _ in range(3000):
            z = np.exp(1j * x)
            x = x + h * np.imag(np.conj(z) * (A @ z))
        for _ in range(30):
            D = differences(x)
            x = x + np.linalg.lstsq(laplacian(A * np.cos(D)), (A * np.sin(D)).sum(1), rcond=1e-10)[0]
        D = differences(x)
        w = np.linalg.eigvalsh(laplacian(A * np.cos(D)))
        if np.abs((A * np.sin(D)).sum(1)).max() > 1e-9 or w[1] < 1e-7 or w[0] < -1e-9:
            continue
        if abs(np.exp(1j * x).mean()) > 1 - 1e-9:
            continue
        g = gaps(x)
        out.append((int((g > 1e-6).sum()), g.max(), attraction_suffices(x)))
    return np.array(out, float)
