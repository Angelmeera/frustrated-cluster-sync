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
