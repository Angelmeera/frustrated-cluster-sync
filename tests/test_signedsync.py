import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import signedsync as ss  # noqa: E402


def test_paper2_n4_matches_eq5():
    u, v = 9, 20
    C = ss.paper2_C(4, u, v)
    expected = np.array([
        [-u - v, u, u + v, -u],
        [u, -3 * u - v, u, u + v],
        [u + v, u, -3 * u - v, u],
        [-u, u + v, u, -u - v],
    ])
    assert np.allclose(C, expected)


def test_paper2_theorem1_properties():
    for n in range(4, 25):
        C = ss.paper2_C(n, 1.0, 2.0)
        assert np.allclose(C, C.T)
        assert np.allclose(C.sum(axis=1), 0)
        ev = np.sort(np.linalg.eigvalsh(C))
        assert abs(ev[-1]) < 1e-9 and ev[-2] < 0


def test_paper2_scales_with_u():
    assert np.allclose(ss.paper2_C(9, 3.0, 6.0), 3.0 * ss.paper2_C(9, 1.0, 2.0))


def test_laplacian_convention():
    A = ss.paper2_adjacency(7, 1.0, 2.0)
    assert np.allclose(ss.laplacian(A), -ss.paper2_C(7, 1.0, 2.0))


def test_mirror_partition_is_aep():
    for n in (6, 7, 12):
        L = -ss.paper2_C(n, 1.0, 2.0)
        assert ss.is_aep(L, ss.mirror_partition(n))
    L = -ss.paper2_C(9, 1.0, 2.0)
    mod3 = [[i for i in range(9) if i % 3 == r] for r in range(3)]
    assert not ss.is_aep(L, mod3)


def test_split_spectrum_recovers_full_spectrum_for_aep():
    A, part = ss.block_network([ss.complete_block(4), ss.paper2_adjacency(5, 1, 2)],
                               [[0, -0.3], [-0.3, 0]])
    L = ss.laplacian(A)
    q, t = ss.split_spectrum(L, part)
    assert np.allclose(np.sort(np.r_[q, t]), np.linalg.eigvalsh(L))
    assert np.allclose(q, np.linalg.eigvals(ss.quotient(L, part)).real[np.argsort(np.linalg.eigvals(ss.quotient(L, part)).real)])


def test_two_cluster_antiphase_is_stable_equilibrium():
    A, part = ss.block_network([ss.complete_block(5), ss.complete_block(5)],
                               [[0, -0.8], [-0.8, 0]])
    res = ss.pattern_stability(A, part, [0.0, np.pi])
    assert res["is_equilibrium"] and res["stable"]
    inphase = ss.pattern_stability(A, part, [0.0, 0.0])
    assert inphase["is_equilibrium"] and not inphase["quotient_stable"]


def test_simulation_reaches_antiphase():
    rng = np.random.default_rng(0)
    A, part = ss.block_network([ss.complete_block(5), ss.complete_block(5)],
                               [[0, -0.8], [-0.8, 0]])
    _, th = ss.simulate_kuramoto(A, rng.uniform(-np.pi, np.pi, 10), t_end=60, n_eval=50)
    m = ss.cluster_metrics(th[:, -1], part)
    assert m["min_intra_order"] > 0.999
    assert abs(abs(m["offsets"][1]) - np.pi) < 1e-3


def test_wrapped_spread_handles_wraparound():
    assert ss.wrapped_spread(np.array([0.0, 2 * np.pi - 1e-3])) < 1e-2


def test_ring_helpers_and_winding():
    W = ss.ring_inter(5, -1.0)
    assert np.allclose(W, W.T) and (W != 0).sum() == 10
    assert ss.winding_number(ss.twist_phases(7, 3)) == 3
    assert ss.winding_number(ss.twist_phases(6, 5)) == -1


def test_ring_twist_stability_rule():
    # ring of k complete clusters, neighbour repulsion: stable iff cos(2 pi q / k) < 0
    for k in (3, 5, 6, 7):
        blocks = [ss.complete_block(4)] * k
        A, part = ss.block_network(blocks, ss.ring_inter(k, -0.5))
        for q in range(k):
            res = ss.pattern_stability(A, part, ss.twist_phases(k, q))
            assert res["is_equilibrium"]
            assert res["stable"] == (np.cos(2 * np.pi * q / k) < -1e-9)


def test_holds_pattern():
    part = [[0, 1], [2, 3]]
    th = np.array([0.3, 0.3, 0.3 + np.pi, 0.3 + np.pi])
    assert ss.holds_pattern(th, part, [0, np.pi])
    assert not ss.holds_pattern(th, part, [0, 0])


def test_perturb_weights_symmetric_and_sign_pattern():
    rng = np.random.default_rng(1)
    A, part = ss.block_network([ss.complete_block(4)] * 2, [[0, -0.5], [-0.5, 0]])
    B = ss.perturb_weights(A, 0.1, rng, mask=ss.inter_mask(part, 8))
    assert np.allclose(B, B.T)
    assert np.allclose(B[:4, :4], A[:4, :4])          # intra untouched
    assert ss.equitable_error(ss.laplacian(B), part) > 0
    assert ss.equitable_error(ss.laplacian(A), part) < 1e-12


def test_linear_response_predicts_shift():
    rng = np.random.default_rng(3)
    k, m = 6, 4
    A, part = ss.block_network([ss.complete_block(m)] * k, ss.ring_inter(k, -0.5))
    B = ss.perturb_weights(A, 0.02, rng, mask=ss.inter_mask(part, k * m))
    th_star = ss.cluster_pattern(part, ss.twist_phases(k, 2), k * m)
    lr = ss.linear_response(B, th_star)
    _, th = ss.simulate_kuramoto(B, th_star, t_end=300, n_eval=2)
    d_sim = np.angle(np.exp(1j * (th[:, -1] - th_star)))
    d_sim -= d_sim.mean()
    d_lin = lr["shift"] - lr["shift"].mean()
    assert np.linalg.norm(d_sim - d_lin) < 0.05 * np.linalg.norm(d_lin) + 1e-6
    assert np.linalg.norm(d_lin) <= lr["bound"] + 1e-12


def test_pi_gauge_maps_trajectories():
    rng = np.random.default_rng(5)
    k, m = 5, 3
    A, part = ss.block_network([ss.complete_block(m)] * k, ss.ring_inter(k, -0.5))
    Ag, g = ss.pi_gauge(A, part, range(1, k, 2))
    assert (Ag[ss.inter_mask(part, k * m)] < 0).sum() == 2 * m * m   # odd ring: one frustrated edge left
    th0 = rng.uniform(-np.pi, np.pi, k * m)
    _, t1 = ss.simulate_kuramoto(A, th0, t_end=20, n_eval=3)
    _, t2 = ss.simulate_kuramoto(Ag, th0 + g, t_end=20, n_eval=3)
    assert np.abs(np.angle(np.exp(1j * (t1 - (t2 - g[:, None]))))).max() < 1e-5


def test_transverse_bracket():
    m = 6
    blk = ss.paper2_adjacency(m, 1.0, -1.5)
    A, part = ss.block_network([blk, blk], [[0, -0.8], [-0.8, 0]])
    b = ss.transverse_bracket(A, part, [0, np.pi])
    assert abs(b["exact"] - b["upper"]) < 1e-9 and b["offdiag_norm"] < 1e-9
    rng = np.random.default_rng(2)
    for _ in range(20):
        B = sum(np.eye(m)[rng.permutation(m)] for _ in range(3))
        W = -0.7 * B + 0.2 * (np.eye(m) - 1 / m) @ rng.standard_normal((m, m)) @ (np.eye(m) - 1 / m)
        A = np.zeros((2 * m, 2 * m)); A[:m, :m] = blk; A[m:, m:] = blk; A[:m, m:] = W; A[m:, :m] = W.T
        b = ss.transverse_bracket(A, part, [0, np.pi])
        assert b["lower"] - 1e-9 <= b["exact"] <= b["upper"] + 1e-9


def test_fsfn_matches_published_sizes_and_thresholds():
    for g, pc in (("A", 0.6961), ("B", 0.6288)):
        A = ss.fsfn(g, 4)
        assert len(A) == 2342 and A.sum() / 2 == 4096
        assert abs(ss.fsfn_threshold(g) - pc) < 5e-5
    assert np.trace(np.linalg.matrix_power(ss.fsfn("B", 3), 3)) == 0   # triangle-free


def test_kuramoto_rhs_matches_direct_sum():
    rng = np.random.default_rng(9)
    for n, dens in ((12, 1.0), (300, 0.02)):
        A = np.triu(rng.normal(size=(n, n)) * (rng.random((n, n)) < dens), 1); A = A + A.T
        th = rng.uniform(-np.pi, np.pi, n)
        direct = (A * np.sin(th[None, :] - th[:, None])).sum(axis=1)
        assert np.allclose(ss.kuramoto_rhs(A, 0.0)(0, th), direct)


def test_quadratic_term_taylor_and_gauge():
    rng = np.random.default_rng(3)
    n = 12
    A = rng.standard_normal((n, n)); A = np.triu(A, 1); A = A + A.T
    part = [list(range(0, 4)), list(range(4, 8)), list(range(8, 12))]
    th = ss.cluster_pattern(part, ss.splay_phases(3), n)
    d = 1e-3 * rng.standard_normal(n)
    exact = ss.pattern_residual(A, th + d)
    second = ss.pattern_residual(A, th) - ss.pattern_laplacian(A, th) @ d + ss.quadratic_term(A, th, d)
    assert np.abs(exact - second).max() < 1e-7            # O(d^3)
    th_g = ss.cluster_pattern(part, [0.0, np.pi, 0.0], n)  # collinear: no quadratic term
    assert np.abs(ss.quadratic_term(A, th_g, d)).max() < 1e-12


def test_locked_state_and_second_order_response():
    rng = np.random.default_rng(4)
    k, m = 6, 5
    blocks = [ss.complete_block(m) for _ in range(k)]
    A, part = ss.block_network(blocks, ss.ring_inter(k, -0.5))
    th0 = ss.cluster_pattern(part, ss.twist_phases(k, 2), k * m)
    dom = 0.05 * rng.standard_normal(k * m); dom -= dom.mean()
    th, ok = ss.locked_state(A, th0, dom)
    assert ok and np.abs(dom + ss.pattern_residual(A, th)).max() < 1e-10
    r = ss.second_order_response(A, th0, dom)
    err1 = np.linalg.norm(th0 + r["first"] - th - np.mean(th0 + r["first"] - th))
    err2 = np.linalg.norm(th0 + r["second"] - th - np.mean(th0 + r["second"] - th))
    assert err2 < err1
