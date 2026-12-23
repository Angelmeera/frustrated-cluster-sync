"""Which phase patterns can a network with only attractive links hold?

Identical Kuramoto oscillators, symmetric weights. Implements the rule of the paper (Theorem 1), its limiting angles,
the signed construction of Proposition 1, and a numerical search that does not use the rule and serves as a check.
"""
import numpy as np
from scipy.optimize import brentq, linprog

TAU = 2 * np.pi


def gaps(phases) -> np.ndarray:
    """Gaps between neighbouring phases on the circle, in cyclic order (they sum to 2 pi)."""
    ph = np.sort(np.mod(phases, TAU))
    return np.diff(np.append(ph, ph[0] + TAU))


def attraction_suffices(phases) -> bool:
    """Theorem 1: True iff some network with nonnegative weights holds these k >= 2 distinct phases linearly stably."""
    g = np.sort(gaps(phases))
    rest, gmax = g[:-1], g[-1]
    if gmax < np.pi / 2:
        return True
    if gmax >= np.pi or rest[-1] >= np.pi / 2:
        return False
    return bool(gmax == np.pi / 2 or np.tan(rest).sum() < -np.tan(gmax))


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


def ring_weights(phases, sign: float = 1.0) -> np.ndarray:
    """Ring through phases given in cyclic order, weights sign/sin(gap): always an equilibrium."""
    k = len(phases)
    A = np.zeros((k, k))
    for i, g in enumerate(gaps(phases)):
        A[i, (i + 1) % k] = A[(i + 1) % k, i] = sign / np.sin(g)
    return A


def signed_weights(phases) -> np.ndarray:
    """Proposition 1: sum over triples of phases (no two equal or opposite) of triangles that hold their triple."""
    k = len(phases)
    A = np.zeros((k, k))
    for i in range(k):
        for j in range(i + 1, k):
            for l in range(j + 1, k):
                e = [(i, j), (j, l), (l, i)]
                d = [phases[b] - phases[a] for a, b in e]
                eps = np.sign(sum(1 / np.tan(x) for x in d))
                for (a, b), x in zip(e, d):
                    A[a, b] += eps / np.sin(x)
                    A[b, a] = A[a, b]
    return A


def best_attractive(phases, tol: float = 1e-8, itmax: int = 400, sign_only: bool = False):
    """Largest second eigenvalue of L(A o cos) over all nonnegative weights of total 1 that make the phases an
    equilibrium. Cutting-plane linear programs; independent of the rule. Returns (attained value, upper bound);
    both are -inf if no nonnegative weights give an equilibrium. sign_only stops once the sign is certain."""
    ph = np.asarray(phases, float)
    k = len(ph)
    I, J = np.triu_indices(k, 1)
    m = len(I)
    d = ph[J] - ph[I]
    c = np.cos(d)
    eq = np.zeros((k, m))
    eq[I, np.arange(m)] = np.sin(d)
    eq[J, np.arange(m)] = -np.sin(d)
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
