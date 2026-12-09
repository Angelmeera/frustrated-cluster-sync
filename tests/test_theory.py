"""Numerical checks of the statements of paper/theory.tex (the earlier theory note) that the manuscript keeps."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import signedsync as ss  # noqa: E402

rng = np.random.default_rng(7)


def random_signed_block(m, rng):
    B = rng.normal(0, 1, (m, m))
    B = np.triu(B, 1)
    return B + B.T


def test_theorem1_invariance_general_aep():
    # AEP with NON-uniform inter blocks: each row of block (p,q) sums to d_pq
    m = 4
    blocks = [random_signed_block(m, rng) for _ in range(3)]
    A, part = ss.block_network(blocks, np.zeros((3, 3)))
    # inter block between cells 0 and 1: a signed circulant pattern (row sums constant)
    circ = np.array([[0.8, -0.3, 0.5, 0.0]])
    Cb = np.array([np.roll(circ[0], s) for s in range(m)])
    A[0:4, 4:8] = Cb; A[4:8, 0:4] = Cb.T
    A[4:8, 8:12] = -0.4 * Cb; A[8:12, 4:8] = -0.4 * Cb.T
    assert ss.is_aep(ss.laplacian(A), part)
    phases = [0.0, 0.7, 2.1]
    th = ss.cluster_pattern(part, phases, 12)
    Lt = ss.pattern_laplacian(A, th)
    assert ss.is_aep(Lt, part)                       # Lemma 2
    q, t = ss.split_spectrum(Lt, part)
    assert np.allclose(np.sort(np.r_[q, t]), np.linalg.eigvalsh(Lt))   # Theorem 1


def test_corollary_uniform_transverse_formula():
    sizes = [3, 5, 4]
    blocks = [random_signed_block(n, rng) for n in sizes]
    W = np.array([[0, -0.6, 0.3], [-0.6, 0, -0.9], [0.3, -0.9, 0]])
    A, part = ss.block_network(blocks, W)
    phases = np.array([0.0, 2.0, 4.1])
    th = ss.cluster_pattern(part, phases, sum(sizes))
    _, t = ss.split_spectrum(ss.pattern_laplacian(A, th), part)
    pred = []
    for p, (B, n) in enumerate(zip(blocks, sizes)):
        mu = ss.split_spectrum(ss.laplacian(B), [list(range(n))])[1]
        s_p = sum(sizes[q] * W[p, q] * np.cos(phases[q] - phases[p]) for q in range(3) if q != p)
        pred.extend(mu + s_p)
    assert np.allclose(np.sort(pred), t)


def test_two_cluster_unequal_threshold_and_quotient():
    n1, n2, w = 4, 7, 0.37
    B1, B2 = random_signed_block(n1, rng), random_signed_block(n2, rng)
    A, part = ss.block_network([B1, B2], [[0, -w], [-w, 0]])
    res = ss.pattern_stability(A, part, [0, np.pi])
    assert np.allclose(res["quotient_eigs"], [(n1 + n2) * w])
    inph = ss.pattern_stability(A, part, [0, 0])
    assert np.allclose(inph["quotient_eigs"], [-(n1 + n2) * w])


def test_ring_twist_quotient_eigs():
    k, m, w = 7, 3, 0.5
    for q in range(k):
        c = np.cos(2 * np.pi * q / k)
        A, part = ss.block_network([ss.complete_block(m)] * k, ss.ring_inter(k, -w))
        res = ss.pattern_stability(A, part, ss.twist_phases(k, q))
        pred = np.sort([m * (-w * c) * (2 - 2 * np.cos(2 * np.pi * j / k)) for j in range(1, k)])
        assert np.allclose(np.sort(res["quotient_eigs"]), pred, atol=1e-9)
        assert np.allclose(res["transverse_eigs"].min(), m * 1.0 - 2 * m * w * c)


def test_all_to_all_splay_quotient_eigs():
    m, w = 5, 0.5
    for k in range(3, 9):
        A, part = ss.block_network([ss.complete_block(m)] * k, ss.all_to_all_inter(k, -w))
        res = ss.pattern_stability(A, part, ss.splay_phases(k))
        pred = np.sort([m * w * k / 2] * 2 + [0.0] * (k - 3))
        assert np.allclose(np.sort(res["quotient_eigs"]), pred, atol=1e-9)


def test_weyl_robustness():
    m = 5
    B = ss.paper2_adjacency(m, 1.0, -1.4)
    for _ in range(200):
        w = rng.uniform(0.3, 1.0)
        A0, part = ss.block_network([B, B], [[0, -w], [-w, 0]])
        th = ss.cluster_pattern(part, [0, np.pi], 2 * m)
        L0 = ss.pattern_laplacian(A0, th)
        lam2 = np.sort(np.linalg.eigvalsh(L0))[1]
        A = ss.perturb_weights(A0, rng.uniform(0, 1.0), rng)
        L = ss.pattern_laplacian(A, th)
        dL = np.linalg.norm(L - L0, 2)
        E = A - A0
        assert dL <= 2 * np.abs(E).sum(axis=1).max() + 1e-12      # Gershgorin bound
        if dL < lam2:
            assert np.sort(np.linalg.eigvalsh(L))[1] > 0


def test_transverse_residual_bound_by_delta():
    k, m = 6, 5
    B = ss.paper2_adjacency(m, 1.0, -1.0)
    A0, part = ss.block_network([B] * k, ss.ring_inter(k, -0.6))
    phases = ss.twist_phases(k, 2)
    th = ss.cluster_pattern(part, phases, k * m)
    P = ss.indicator(part, k * m)
    Proj = np.eye(k * m) - P @ np.linalg.solve(P.T @ P, P.T)
    smax = max(np.sum(np.sin(phases - phases[p]) ** 2) for p in range(k))
    for eps in (0.01, 0.1, 0.5):
        A = ss.perturb_weights(A0, eps, rng, mask=ss.inter_mask(part, k * m))
        r_perp = Proj @ ss.pattern_residual(A, th)
        delta = ss.equitable_error(ss.laplacian(A), part)
        assert np.linalg.norm(r_perp) <= np.sqrt(smax) * delta + 1e-12


def test_splay_sparse_corollary():
    rng = np.random.default_rng(11)
    m, r, w = 8, 3, 0.7
    for k in (3, 4, 5):
        blocks = [ss.paper2_adjacency(m, 1.0, -1.5)] * k
        A, part = ss.block_network(blocks, ss.all_to_all_inter(k, 0.0))
        for p in range(k):
            for q in range(p + 1, k):
                S = np.roll(np.eye(m), 1, axis=1)
                B = sum(np.linalg.matrix_power(S, int(c)) for c in rng.choice(m, r, replace=False))
                B = B[rng.permutation(m)][:, rng.permutation(m)]
                A[p*m:(p+1)*m, q*m:(q+1)*m] = -w * B
                A[q*m:(q+1)*m, p*m:(p+1)*m] = -w * B.T
        res = ss.pattern_stability(A, part, ss.splay_phases(k))
        assert res["is_equilibrium"]
        q = np.sort(res["quotient_eigs"])
        assert np.allclose(q[-2:], r * w * k / 2) and np.allclose(q[:-2], 0, atol=1e-9)
        b = ss.transverse_bracket(A, part, ss.splay_phases(k))
        mu = ss.split_spectrum(ss.laplacian(blocks[0]), [list(range(m))])[1].min()
        assert np.isclose(b["upper"], mu + r * w)
        assert b["lower"] - 1e-9 <= b["exact"] <= b["upper"] + 1e-9
