import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import pattern_rule as pr  # noqa: E402

DEG = np.pi / 180


def one_wide_gap(k, deg):
    """k phases with one gap of deg degrees and k - 1 equal gaps."""
    return np.arange(k) * (2 * np.pi - deg * DEG) / (k - 1)


@pytest.mark.parametrize("k,expected", [(2, False), (3, False), (4, False), (5, True), (6, True), (12, True)])
def test_splay_states(k, expected):
    assert pr.attraction_suffices(np.arange(k) * 2 * np.pi / k) is expected


def test_limiting_angles():
    y = 2 * np.pi - pr.largest_gap_limit()
    assert np.isclose(np.tan(y), y) and np.isclose(pr.largest_gap_limit() / DEG, 102.5466, atol=1e-4)
    assert np.isclose(pr.largest_gap_limit(5), 2 * np.pi - 4 * np.arctan(np.sqrt(5)))
    lim = [pr.largest_gap_limit(k) for k in range(5, 60)]
    assert np.all(np.diff(lim) > 0) and lim[-1] < pr.largest_gap_limit()


@pytest.mark.parametrize("k", [5, 6, 9, 30])
def test_ring_is_stable_exactly_below_the_limit(k):
    lim = pr.largest_gap_limit(k) / DEG
    for deg, ok in ((lim - 0.1, True), (lim + 0.1, False)):
        ph = one_wide_gap(k, deg)
        A = pr.ring_weights(ph)
        assert A.min() >= 0 and np.abs((A * np.sin(pr.differences(ph))).sum(1)).max() < 1e-9
        assert pr.is_stable(A, ph) is ok and pr.attraction_suffices(ph) is ok


def test_rule_matches_search_over_all_attractive_weights():
    rng = np.random.default_rng(1)
    for t in range(40):
        k = int(rng.integers(3, 9))
        if t % 2:
            ph = np.sort(rng.uniform(0, 2 * np.pi, k))
        else:
            g = rng.uniform(np.pi / 2, 1.9)
            ph = np.r_[0, np.cumsum(rng.dirichlet(np.full(k - 1, 8.0)) * (2 * np.pi - g))]
        lo, ub = pr.best_attractive(ph, sign_only=True)
        assert lo > 1e-7 or ub < -1e-7
        assert (lo > 0) == pr.attraction_suffices(ph)


def test_two_wide_gaps_fail_for_any_weights():
    rng = np.random.default_rng(2)
    ph = np.array([0, 0.3, 2.2, 2.6, 4.3])
    assert np.sum(pr.gaps(ph) >= np.pi / 2) >= 2
    for _ in range(200):
        A = np.triu(rng.exponential(size=(5, 5)), 1)
        assert np.linalg.eigvalsh(pr.laplacian((A + A.T) * np.cos(pr.differences(ph))))[1] <= 1e-9


def test_signed_construction():
    rng = np.random.default_rng(3)
    for _ in range(50):
        ph = rng.uniform(0, 2 * np.pi, int(rng.integers(3, 8)))
        A = pr.signed_weights(ph)
        A /= np.abs(A).max()
        w = np.linalg.eigvalsh(pr.laplacian(A * np.cos(pr.differences(ph))))
        assert np.abs((A * np.sin(pr.differences(ph))).sum(1)).max() < 1e-9 and w[1] > 1e-9 and w[0] > -1e-9


def test_stability_margin_is_negative_beyond_the_limit():
    ph = one_wide_gap(5, 98)
    assert pr.stability_margin(pr.ring_weights(ph), ph) < 0 < pr.stability_margin(pr.ring_weights(one_wide_gap(5, 95)), one_wide_gap(5, 95))


@pytest.mark.parametrize("ph,ok", [([0, 1.0], False), ([0, np.pi], True), ([0, np.pi, 0.7], False), ([0, 1, 2.5], True),
                                   ([0, np.pi, 0.7, 0.7 + np.pi], False), ([0, np.pi, 1, 2], True)])
def test_complete_list_of_patterns_no_signed_network_holds(ph, ok):
    assert pr.signed_network_exists(ph) is ok


def test_signed_construction_with_opposite_phases():
    rng = np.random.default_rng(4)
    for _ in range(100):
        k = int(rng.integers(4, 9))
        pairs = int(rng.integers(1, k // 2 + 1)) if k > 4 else 1
        base = rng.uniform(0, 2 * np.pi, k - pairs)
        ph = np.r_[base, base[:pairs] + np.pi]
        A = pr.signed_weights(ph)
        A /= np.abs(A).max()
        assert pr.signed_network_exists(ph) and np.abs((A * np.sin(pr.differences(ph))).sum(1)).max() < 1e-9
        assert pr.stability_margin(A, ph) > 1e-9


def random_forbidden(rng, wide=1):
    """Forbidden pattern away from the borderline cases, with one to three oscillators per phase."""
    while True:
        g = rng.dirichlet(np.ones(int(rng.integers(3, 7)))) * 2 * np.pi
        s = np.sort(g)
        if (s >= np.pi / 2).sum() == wide and not pr.attraction_suffices(np.cumsum(g)) and s[-2] < 1.5:
            return np.repeat(np.cumsum(g), rng.integers(1, 4, len(g)))


def test_price_in_repulsion_is_respected():
    rng = np.random.default_rng(5)
    held = 0
    while held < 200:
        ph = random_forbidden(rng) if held % 2 else np.repeat(np.arange(3) * 2 * np.pi / 3, rng.integers(1, 4, 3))
        n = len(ph)
        i, j = np.triu_indices(n, 1)
        d = ph[j] - ph[i]
        E = np.zeros((n, len(i)))
        E[i, np.arange(len(i))], E[j, np.arange(len(i))] = np.sin(d), -np.sin(d)
        a = rng.normal(size=len(i)) + np.sign(np.cos(d))
        a -= np.linalg.pinv(E) @ (E @ a)
        A = np.zeros((n, n))
        A[i, j] = a
        A = A + A.T
        if pr.stability_margin(A, ph) < 0:
            continue
        held += 1
        repulsion = -a[(a < 0) & (np.abs(np.sin(d / 2)) > 1e-9)].sum()
        assert repulsion >= pr.repulsion_needed(ph) * pr.algebraic_connectivity(np.clip(A, 0, None)) - 1e-9


def test_price_in_frequency_is_respected_and_exact_for_two_oscillators():
    rng = np.random.default_rng(6)
    held = 0
    while held < 200:
        ph = random_forbidden(rng)
        D = pr.differences(ph)
        A = np.triu(rng.random(D.shape) * np.where(np.cos(D) > 0, 1, 0.1), 1)
        A = A + A.T
        if pr.stability_margin(A, ph) < 0:
            continue
        held += 1
        omega = -(A * np.sin(D)).sum(1)
        assert omega @ pr.running_sum(ph)[1] >= pr.frequencies_needed(ph) * pr.algebraic_connectivity(A) - 1e-9
    d = 1.1
    assert np.isclose(2 * pr.frequencies_needed([0, d]), np.sin(d) * np.tan(d))  # one link of weight 1: connectivity 2


def test_price_is_below_the_smallest_cost_found_by_linear_programs():
    for ph in (one_wide_gap(5, 110), one_wide_gap(6, 150), one_wide_gap(4, 200)):
        assert pr.repulsion_needed(ph) < pr.least_cost(ph) < 2.5 * pr.repulsion_needed(ph)
        assert pr.frequencies_needed(ph) < pr.least_cost(ph, "frequency") < 1.4 * pr.frequencies_needed(ph)
    assert np.isclose(pr.least_cost(np.arange(3) * 2 * np.pi / 3), 1)
    ok = one_wide_gap(6, 95)
    assert pr.repulsion_needed(ok) == pr.frequencies_needed(ok) == 0 and pr.least_cost(ok) < 1e-6


def test_clusters_that_cannot_synchronize_on_their_own():
    rng = np.random.default_rng(7)
    for _ in range(50):
        ph = one_wide_gap(int(rng.integers(5, 9)), 95)
        own = []
        for m in rng.integers(1, 5, len(ph)):
            M = np.triu(rng.normal(size=(m, m)), 1)
            own.append(M + M.T)
        w = pr.cluster_threshold(ph, own)
        nodes = np.repeat(ph, [len(M) for M in own])
        for f, ok in ((1.001, True), (0.999, False)):
            if w > 0:
                A = pr.cluster_network(ph, own, f * w)
                assert np.abs((A * np.sin(pr.differences(nodes))).sum(1)).max() < 1e-9
                assert (pr.stability_margin(A, nodes) > 0) is ok


def test_second_harmonic_and_directed_links_break_the_rule():
    ph = np.arange(4) * np.pi / 2
    G, dG = (lambda x: np.sin(x) - 0.01 * np.sin(2 * x)), (lambda x: np.cos(x) - 0.02 * np.cos(2 * x))
    assert np.isclose(pr.best_attractive(ph, G=G, dG=dG)[0], 0.01, atol=1e-6)
    A, ph = pr.directed_example()
    assert A.min() >= 0 and not pr.attraction_suffices(ph)
    assert np.abs((A * np.sin(pr.differences(ph))).sum(1)).max() < 1e-12
    w = np.sort(np.linalg.eigvals(pr.laplacian(A * np.cos(pr.differences(ph)))).real)
    assert abs(w[0]) < 1e-12 and w[1] > 1e-3


@pytest.mark.parametrize("b", [-0.1, 0.1, 0.3])
def test_rule_for_two_harmonics(b):
    G, dG = (lambda x: np.sin(x) + b * np.sin(2 * x)), (lambda x: np.cos(x) + 2 * b * np.cos(2 * x))
    c = np.arccos((-1 + np.sqrt(1 + 32 * b * b)) / (8 * b))
    assert abs(dG(c)) < 1e-12
    rng = np.random.default_rng(8)
    for _ in range(15):
        k = int(rng.integers(5, 10))
        g = c + rng.uniform(0, 0.4)
        ph = np.r_[0, np.cumsum(rng.dirichlet(np.full(k - 1, 15.0)) * (2 * np.pi - g))]
        lo, ub = pr.best_attractive(ph, sign_only=True, G=G, dG=dG)
        if lo > 1e-7 or ub < -1e-7:
            assert (lo > 0) == pr.general_rule(ph, G, dG, c)


def test_pushed_states_obey_the_rule():
    r = pr.pushed_states(1, 4)
    assert np.all(r[:, 3] == 1) and np.all(r[:, 4] > 0)
