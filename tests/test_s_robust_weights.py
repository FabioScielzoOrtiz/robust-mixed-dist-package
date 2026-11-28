"""Checks for the weighted path of S_robust (centring matrix Jw = Dw^{1/2}(I - 1w'))."""
import numpy as np
from robust_mixed_dist.quantitative import S_robust


def _explicit_Xw(X, w):
    w = w / w.sum()
    n = len(X)
    Jw = np.diag(np.sqrt(w)) @ (np.eye(n) - np.outer(np.ones(n), w))
    return Jw @ X


def test_jw_matches_formula_and_gives_weighted_covariance():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(40, 3)) @ np.array([[1, .5, 0], [0, 1, .3], [0, 0, 1]])
    w = rng.uniform(0.5, 2, size=40)
    Xw = _explicit_Xw(X, w)
    wn = w / w.sum()
    xbar = X.T @ wn
    S_w = (X - xbar).T @ np.diag(wn) @ (X - xbar)
    assert np.allclose(Xw.T @ Xw, S_w)
    assert np.allclose(Xw.T @ np.sqrt(wn), 0)  # weighted-centred


def test_runs_and_is_symmetric_psd():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(200, 4))
    w = rng.uniform(0.5, 2, size=200)
    for method in ['MAD', 'trimmed', 'winsorized']:
        S = S_robust(X, method=method, alpha=0.1, weights=w)
        assert np.allclose(S, S.T)
        assert np.linalg.eigvalsh(S).min() > -1e-10


def test_scale_of_weights_irrelevant():
    rng = np.random.default_rng(2)
    X = rng.normal(size=(150, 3))
    w = rng.uniform(0.5, 2, size=150)
    S1 = S_robust(X, method='winsorized', alpha=0.1, weights=w)
    S2 = S_robust(X, method='winsorized', alpha=0.1, weights=10 * w)
    assert np.allclose(S1, S2)


def test_equal_weights_match_unweighted():
    """With equal weights, the weighted estimate must coincide with the unweighted one
    (same centring and same scale)."""
    rng = np.random.default_rng(3)
    X = rng.normal(size=(300, 3)) @ np.array([[1, .6, .2], [0, 1, .4], [0, 0, 1]])
    X[:5] += 8  # a few outlying units
    for method in ['MAD', 'trimmed', 'winsorized']:
        S0 = S_robust(X, method=method, alpha=0.1)
        S1 = S_robust(X, method=method, alpha=0.1, weights=np.ones(len(X)))
        assert np.allclose(S0, S1)
