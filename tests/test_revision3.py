"""Checks of the statements added or corrected in the third revision of paper/manuscript.tex
(Theorem 5 exact threshold, Corollaries 6 and 10, Proposition 11(c), Theorem 13 coefficients)."""
import os
import sys

import numpy as np
from scipy.optimize import brentq
from scipy.sparse.csgraph import connected_components

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import signedsync as ss  # noqa: E402


def signed_cell(m, frac, rng):
    B = ss.complete_block(m)
    up = np.triu(B, 1) > 0
    fl = up & (rng.random((m, m)) < frac)
    return B * np.where(fl | fl.T, -1, 1)


def regular_links(m, r, rng):
    Sh = np.roll(np.eye(m), 1, axis=1)
    B = sum(np.linalg.matrix_power(Sh, int(c)) for c in rng.choice(m, r, replace=False))
    return B[rng.permutation(m)][:, rng.permutation(m)]


def bisect_threshold(lam, hi=1e3):
    if lam(0.0) > 0:
        return 0.0
    if lam(hi) <= 0:
        return np.inf
    return brentq(lam, 0.0, hi, xtol=1e-13)


def test_theorem5_exact_threshold_matches_bisection():
    rng = np.random.default_rng(55)
    checked = 0
    for trial in range(40):
        k, m, r = (2, 6, 2) if trial % 2 == 0 else (3, 5, 2)
        phases = [0.0, np.pi] if k == 2 else list(2 * np.pi * np.arange(3) / 3)
        A_in, part = ss.block_network([signed_cell(m, 0.35, rng) for _ in range(k)], np.zeros((k, k)))
        A_out = np.zeros_like(A_in)
        for p in range(k):
            for q in range(p + 1, k):
                B = -regular_links(m, r, rng)
                A_out[p * m:(p + 1) * m, q * m:(q + 1) * m] = B
                A_out[q * m:(q + 1) * m, p * m:(p + 1) * m] = B.T
        o = ss.rescue_analysis(A_in, A_out, part, phases)
        assert o["M_psd"]
        wb = bisect_threshold(o["lam"])
        if not o["rescuable"]:
            assert not np.isfinite(wb) or wb > 50
            continue
        checked += 1
        assert abs(o["exact"] - wb) < 1e-8 * max(1.0, wb)
        assert o["lower"] <= o["exact"] + 1e-9 <= o["upper"] + 2e-9
    assert checked >= 10


def test_corollary6_needs_sign_condition_collinear_rescue_on_unbalanced_graph():
    tri = np.ones((3, 3)) - np.eye(3)
    tri[0, 1] = tri[1, 0] = -0.6
    sizes = [3, 3, 7]
    A_in, part = ss.block_network([tri, tri, ss.complete_block(7)], np.zeros((3, 3)))
    A_out, _ = ss.block_network([np.zeros((s, s)) for s in sizes], ss.all_to_all_inter(3, -1.0))
    ph = [0.0, 0.0, np.pi]
    # all-negative triangle of cells is unbalanced; the in-phase pair (0, 1) violates condition (iii)
    assert [(p, q) for p in range(3) for q in range(p + 1, 3) if -np.cos(ph[q] - ph[p]) < 0] == [(0, 1)]
    o = ss.rescue_analysis(A_in, A_out, part, ph)
    assert abs(o["exact"] - 0.05) < 1e-9
    assert abs(bisect_threshold(o["lam"]) - 0.05) < 1e-8
    st = ss.pattern_stability(A_in + 0.075 * A_out, part, ph)
    assert st["transverse_eigs"].min() > 0 and st["quotient_eigs"].min() > 0


def test_corollary6_balanced_gauge_gives_same_transverse_spectrum():
    rng = np.random.default_rng(3)
    m = 5
    A_in, part = ss.block_network([signed_cell(m, 0.3, rng) for _ in range(2)], np.zeros((2, 2)))
    A_out = np.zeros_like(A_in)
    B = -regular_links(m, 2, rng)
    A_out[:m, m:] = B
    A_out[m:, :m] = B.T
    A = A_in + 1.3 * A_out
    th = ss.cluster_pattern(part, [0.0, np.pi], 2 * m)
    Ag, shift = ss.pi_gauge(A, part, [1])
    L1 = ss.pattern_laplacian(A, th)
    L2 = ss.pattern_laplacian(Ag, th + shift)
    assert np.allclose(np.linalg.eigvalsh(L1), np.linalg.eigvalsh(L2))
    assert (Ag[:m, m:] >= 0).all()          # repulsion became attraction


def test_corollary10_needs_condition_iii():
    n, beta = 8, 0.5
    Aout = np.zeros((n, n))
    for i in range(4):
        for j in (4 + i, 4 + (i - 1) % 4):
            Aout[i, j] = Aout[j, i] = -1.0
        j = 4 + (i + 1) % 4
        Aout[i, j] = Aout[j, i] = beta
    part = [[0, 1, 2, 3], [4, 5, 6, 7]]
    assert ss.is_aep(ss.laplacian(Aout), part)
    assert connected_components((Aout < 0).astype(float), directed=False)[0] == 1
    o = ss.rescue_analysis(np.zeros((n, n)), Aout, part, [0.0, np.pi])
    assert not o["M_psd"]
    assert o["lam"](1.0) < -0.3


def test_prop11c_defect_at_offset_zero_does_not_displace():
    m, k = 3, 4
    part = [list(range(p * m, (p + 1) * m)) for p in range(k)]
    W = {(0, 1): -1.0, (0, 2): -1.0, (1, 2): -1.5, (3, 1): -0.5, (3, 2): -0.5, (0, 3): 1.0}
    A = np.zeros((12, 12))
    for p in range(k):
        A[np.ix_(part[p], part[p])] = ss.complete_block(m)
    for (p, q), v in W.items():
        A[np.ix_(part[p], part[q])] = v
        A[np.ix_(part[q], part[p])] = v
    ph = [0, 2 * np.pi / 3, 4 * np.pi / 3, 0]
    th = ss.cluster_pattern(part, ph, 12)
    assert ss.pattern_stability(A, part, ph)["is_equilibrium"]
    A0 = A.copy(); A0[0, part[3][0]] = A0[part[3][0], 0] = 0.0
    A1 = A.copy(); A1[0, part[1][0]] = A1[part[1][0], 0] = 0.0
    assert np.linalg.norm(ss.pattern_residual(A0, th)) < 1e-12
    assert np.linalg.norm(ss.pattern_residual(A1, th)) > 0.1


def ring_twist(seed, uniform=True):
    rng = np.random.default_rng(seed)
    k, m = 6, 6
    A_in, part = ss.block_network([signed_cell(m, 0.3, rng) for _ in range(k)], np.zeros((k, k)))
    A_out, _ = ss.block_network([np.zeros((m, m))] * k, ss.ring_inter(k, -1.0))
    if not uniform:
        A_out = A_out * (1 + 0.3 * rng.random(A_out.shape))
        A_out = np.triu(A_out, 1) + np.triu(A_out, 1).T
    return A_in + 3.0 * A_out, ss.cluster_pattern(part, ss.twist_phases(k, 2), k * m)


def test_theorem13_c2_identity_and_c3eff():
    A, th = ring_twist(1205, uniform=False)
    nf = ss.normal_form_coefficients(A, th)
    v = nf["v"]
    assert abs(nf["c2"] - v @ ss.quadratic_term(A, th, v)) < 1e-12
    # c2 = <v, Q(v)> is half the second directional derivative of the field projected on v
    h = 1e-4
    f = lambda x: ss.pattern_residual(A, x)
    d2 = (f(th + h * v) + f(th - h * v) - 2 * f(th)) / h ** 2
    assert abs(nf["c2"] - 0.5 * v @ d2) < 1e-6
    if nf["lam"] > 0:
        assert nf["c3eff"] >= nf["c3"] - 1e-12


def test_theorem13_c2_vanishes_for_collinear_and_uniform_links():
    A, th = ring_twist(1205, uniform=True)          # q = 2 twist (non-collinear), uniform links
    assert abs(ss.normal_form_coefficients(A, th)["c2"]) < 1e-10
    rng = np.random.default_rng(9)
    m = 6
    A_in, part = ss.block_network([signed_cell(m, 0.3, rng) for _ in range(2)], np.zeros((2, 2)))
    A_out = np.zeros_like(A_in)
    B = -regular_links(m, 2, rng) * (1 + rng.random((m, m)))
    A_out[:m, m:] = B
    A_out[m:, :m] = B.T
    th = ss.cluster_pattern(part, [0.0, np.pi], 2 * m)   # collinear
    assert abs(ss.normal_form_coefficients(A_in + 2 * A_out, th)["c2"]) < 1e-12
