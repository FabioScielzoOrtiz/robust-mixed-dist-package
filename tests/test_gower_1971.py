"""Gower's (1971) similarity: hand-computed example, pair vs matrix version, Euclidean
property and missing values."""
import numpy as np
import pytest
from robust_mixed_dist.mixed import simple_gower_dist, simple_gower_dist_matrix


def test_hand_example():
    # two quantitative (ranges 10 and 4), three binary, one multi-class
    X = np.array([
        [0.0, 0.0, 1, 0, 0, 1],
        [10.0, 2.0, 1, 1, 0, 1],
        [5.0, 4.0, 0, 0, 0, 2],
    ])
    D = simple_gower_dist_matrix(X, p1=2, p2=3, p3=1)
    # units 1-2: quantitative 1-10/10 + 1-2/4 = 0 + 0.5; binary: (1,1)->1, (0,1)->0, (0,0) not counted;
    # multi-class: agree -> 1. s = (0.5 + 1 + 1) / (2 + 2 + 1) = 0.5
    assert D[0, 1] == pytest.approx(np.sqrt(1 - 0.5))
    # units 1-3: quant 0.5 + 0 = 0.5; binary (1,0)->0, (0,0) and (0,0) not counted; multi: 0
    # s = 0.5 / (2 + 1 + 1) = 0.125
    assert D[0, 2] == pytest.approx(np.sqrt(1 - 0.125))


def test_pair_equals_matrix_and_euclidean():
    rng = np.random.default_rng(0)
    n = 30
    X = np.column_stack([rng.normal(size=(n, 3)), rng.integers(0, 2, (n, 4)), rng.integers(0, 3, (n, 2))]).astype(float)
    D = simple_gower_dist_matrix(X, 3, 4, 2)
    r = X[:, :3].max(0) - X[:, :3].min(0)
    for i, j in [(0, 1), (5, 17), (29, 3)]:
        assert D[i, j] == pytest.approx(simple_gower_dist(X[i], X[j], r, 3, 4, 2))
    assert np.allclose(D, D.T) and np.allclose(np.diag(D), 0)
    H = np.eye(n) - np.ones((n, n)) / n
    G = -0.5 * H @ (D ** 2) @ H
    assert np.linalg.eigvalsh(G).min() > -1e-10      # Euclidean without missing values


def test_missing_values_are_skipped():
    X = np.array([[1.0, 0, 1], [np.nan, 1, 1], [3.0, 1, 2]])
    D = simple_gower_dist_matrix(X, 1, 1, 1)
    # units 1-2: quantitative missing; binary (0,1) -> 0; multi agree -> 1: s = 1/2
    assert D[0, 1] == pytest.approx(np.sqrt(0.5))
