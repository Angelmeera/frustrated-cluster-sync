"""Fifth revision: Corollary 6(c), the role of repulsion in collinear patterns, and the three-cell splay."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import signedsync as ss  # noqa: E402

TRI = np.array([[0, 1, -0.6], [1, 0, 1], [-0.6, 1, 0]])


def _net337(w, keep_small):
    inter = -w * (np.ones((3, 3)) - np.eye(3))
    if not keep_small:
        inter[0, 1] = inter[1, 0] = 0.0
    return ss.block_network([TRI, TRI, ss.complete_block(7)], inter)


def test_corollary6c_deleting_gauge_repulsive_links_lowers_threshold():
    phases = np.array([0.0, 0.0, np.pi])
    for keep, expected in ((True, 0.2 / 4), (False, 0.2 / 7)):
        A0, part = _net337(0.0, keep)
        A1, _ = _net337(1.0, keep)
        ra = ss.rescue_analysis(A0, A1 - A0, part, phases)
        assert ra["rescuable"]
        assert abs(ra["exact"] - expected) < 1e-9


def test_corollary6c_loewner_order_on_random_collinear_patterns():
    rng = np.random.default_rng(5)
    checked = 0
    for _ in range(400):
        k, m = int(rng.integers(2, 5)), int(rng.integers(2, 5))
        n = k * m
        part = [list(range(p * m, (p + 1) * m)) for p in range(k)]
        A = np.zeros((n, n))
        for p in range(k):
            for q in range(p + 1, k):
                for _ in range(2):
                    perm = rng.permutation(m)
                    wgt = rng.normal()
                    for a in range(m):
                        A[part[p][a], part[q][perm[a]]] += wgt
                        A[part[q][perm[a]], part[p][a]] += wgt
        for p in range(k):
            for a in range(m):
                for b in range(a + 1, m):
                    A[part[p][a], part[p][b]] = A[part[p][b], part[p][a]] = rng.choice([1.0, -0.5])
        th = ss.cluster_pattern(part, np.pi * rng.integers(0, 2, k), n)
        W = A * np.cos(th[None, :] - th[:, None])
        cell = np.repeat(np.arange(k), m)
        Ad = np.where((cell[:, None] != cell[None, :]) & (W < 0), 0.0, A)
        assert np.abs(ss.pattern_residual(Ad, th)).max() < 1e-12
        D = ss.pattern_laplacian(Ad, th) - ss.pattern_laplacian(A, th)
        assert np.linalg.eigvalsh(D).min() > -1e-10
        checked += 1
    assert checked == 400


def test_attractive_links_cannot_rescue_the_splay():
    m, k = 6, 3
    cell = np.zeros((m, m))
    for a in range(m):
        cell[a, (a + 1) % m] = cell[(a + 1) % m, a] = 1.0
    cell[0, 3] = cell[3, 0] = -1.2
    Ain, part = ss.block_network([cell] * k, np.zeros((k, k)))
    Aout = np.zeros_like(Ain)
    for p in range(k):
        for q in range(p + 1, k):
            for sh in (0, 1):
                for a in range(m):
                    Aout[part[p][a], part[q][(a + sh) % m]] = Aout[part[q][(a + sh) % m], part[p][a]] = 1.0
    phi = ss.splay_phases(k)
    rep = ss.rescue_analysis(Ain, -Aout, part, phi)
    att = ss.rescue_analysis(Ain, Aout, part, phi)
    assert rep["rescuable"] and abs(rep["exact"] - 2.2398) < 1e-3
    assert np.linalg.eigvalsh(att["M"]).max() < 0
    assert all(att["lam"](w) <= att["muH"] + 1e-12 for w in (0.1, 1.0, 10.0, 100.0))
