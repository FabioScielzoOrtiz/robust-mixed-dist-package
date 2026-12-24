"""
Distances for binary and multi-class variables: 1 - s, sqrt(1 - s) and Sokal-Michener.
Run with: python -m pytest tests
"""
import numpy as np
import pytest

from robust_mixed_dist.mixed import (
    generalized_gower_dist_matrix, get_dist_matrix_objects, get_dist_objects, related_metric_scaling_dist_matrix
)

BINARY = ['jaccard', 'sokal', 'sokal_michener', 'jaccard_sqrt', 'sokal_michener_sqrt']
MULTICLASS = ['hamming', 'hamming_sqrt']


def make_data(n=60, seed=0):
    rng = np.random.default_rng(seed)
    return np.column_stack([rng.normal(size=(n, 3)), rng.integers(0, 2, (n, 4)), rng.integers(0, 3, (n, 3))]).astype(float)


def min_eigenvalue(D):
    """Smallest eigenvalue of the Gram matrix, relative to the largest. It is >= 0 for Euclidean distances."""
    H = np.eye(len(D)) - 1 / len(D)
    eig = np.linalg.eigvalsh(-0.5 * H @ D ** 2 @ H)
    return eig[0] / eig[-1]


def test_known_values():
    xi, xr = np.array([1., 1, 0, 0]), np.array([1., 0, 0, 0])
    expected = {'jaccard': 1 / 2, 'sokal': 2 / 5, 'sokal_michener': 1 / 4, 'hamming': 1 / 4,
                'jaccard_sqrt': np.sqrt(1 / 2), 'sokal_michener_sqrt': 1 / 2, 'hamming_sqrt': 1 / 2}
    for name, value in expected.items():
        assert get_dist_objects()[name](xi, xr) == pytest.approx(value)
        assert get_dist_matrix_objects()[name](np.array([xi, xr]))[0, 1] == pytest.approx(value)


@pytest.mark.parametrize('name', BINARY + MULTICLASS)
def test_matrix_equals_point_to_point(name):
    X = make_data()[:, 3:7] if name in BINARY else make_data()[:, 7:]
    d = get_dist_objects()[name]
    np.testing.assert_allclose(get_dist_matrix_objects()[name](X), [[d(a, b) for b in X] for a in X], atol=1e-12)


@pytest.mark.parametrize('d2', ['jaccard_sqrt', 'sokal_michener_sqrt'])
def test_generalized_gower_is_euclidean_with_sqrt(d2):
    for seed in range(10):
        D = generalized_gower_dist_matrix(make_data(seed=seed), 3, 4, 3, 'robust_mahalanobis', d2, 'hamming_sqrt')
        assert min_eigenvalue(D) > -1e-10


def test_hamming_is_not_euclidean_in_general():
    X = np.array([[0., 0], [0, 1], [1, 1], [1, 0]])
    assert min_eigenvalue(get_dist_matrix_objects()['hamming'](X)) < -0.1
    assert min_eigenvalue(get_dist_matrix_objects()['hamming_sqrt'](X)) > -1e-10


@pytest.mark.parametrize('d2', ['jaccard_sqrt', 'sokal_michener', 'sokal_michener_sqrt'])
def test_related_metric_scaling_accepts_new_options(d2):
    D = related_metric_scaling_dist_matrix(make_data(), 3, 4, 3, 'robust_mahalanobis', d2, 'hamming_sqrt')
    assert np.isfinite(D).all()
