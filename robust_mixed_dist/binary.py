import numpy as np
import polars as pl
import pandas as pd
from scipy.spatial import distance
from scipy.spatial.distance import pdist, squareform

from robust_mixed_dist.multiclass import hamming_dist, hamming_dist_matrix

################################################################################

def sokal_dist_matrix(X):
    """
    Calculates the Sokal distance matrix for a data matrix `X` using SciPy.

    Note: this is SciPy's 'sokalmichener' dissimilarity, 2R / (n + R), where R is the number of mismatches
    among the n variables. It is also known as the Rogers-Tanimoto dissimilarity. For one minus the
    Sokal-Michener (simple matching) coefficient, R / n, use `sokal_michener_dist_matrix`.

    Parameters (inputs)
    ----------
    X: a pandas/polars DataFrame or a NumPy array. It represents a data matrix.

    Returns (outputs)
    -------
    M: the Sokal distance matrix between the rows of X.
    """
        
    if isinstance(X, pl.DataFrame):
        X = X.to_numpy()
    if isinstance(X, pd.DataFrame):
        X = X.to_numpy()    

    # Compute the pairwise distances using pdist and convert to a square form.
    M = squareform(pdist(X, metric='sokalmichener'))
    
    return M

################################################################################

def sokal_dist(xi, xr) :
    """
    Calculates the Sokal distance between a pair of vectors.

    Note: this is SciPy's 'sokalmichener' dissimilarity, 2R / (n + R), where R is the number of mismatches
    among the n variables. It is also known as the Rogers-Tanimoto dissimilarity. For one minus the
    Sokal-Michener (simple matching) coefficient, R / n, use `sokal_michener_dist`.

    Parameters (inputs)
    ----------
    xi, xr: a pair of quantitative vectors. They represent a couple of statistical observations.

    Returns (outputs)
    -------
    The Sokal distance between the observations `xi` and `xr`.
    """

    if isinstance(xi, (pl.DataFrame, pd.DataFrame)) :
        xi = xi.to_numpy().flatten()
    elif isinstance(xi, (pd.Series, pl.Series)) :
        xi = xi.to_numpy() 
    if isinstance(xr, (pl.DataFrame, pd.DataFrame)) :
        xr = xr.to_numpy().flatten()
    elif isinstance(xr, (pd.Series, pl.Series)) :
        xr = xr.to_numpy() 

    return distance.sokalmichener(xi, xr)

################################################################################

def jaccard_dist_matrix(X):
    """
    Calculates the Jaccard distance matrix for a data matrix `X` using SciPy.

    Parameters (inputs)
    ----------
    X: a pandas/polars DataFrame or a NumPy array. It represents a data matrix.

    Returns (outputs)
    -------
    M: the Jaccard distance matrix between the rows of X.
    """

    if isinstance(X, pl.DataFrame):
        X = X.to_numpy()
    if isinstance(X, pd.DataFrame):
        X = X.to_numpy()    

    # Compute the pairwise distances using pdist and convert to a square form.
    M = squareform(pdist(X, metric='jaccard'))
    
    return M

################################################################################

def jaccard_dist(xi, xr) :
    """
    Calculates the Jaccard distance between a pair of vectors.

    Parameters (inputs)
    ----------
    xi, xr: a pair of quantitative vectors. They represent a couple of statistical observations.

    Returns (outputs)
    -------
    The Jaccard distance between the observations `xi` and `xr`.
    """

    if isinstance(xi, (pl.DataFrame, pd.DataFrame)) :
        xi = xi.to_numpy().flatten()
    elif isinstance(xi, (pd.Series, pl.Series)) :
        xi = xi.to_numpy() 
    if isinstance(xr, (pl.DataFrame, pd.DataFrame)) :
        xr = xr.to_numpy().flatten()
    elif isinstance(xr, (pd.Series, pl.Series)) :
        xr = xr.to_numpy() 
        
    return distance.jaccard(xi, xr)

################################################################################

def sokal_michener_dist_matrix(X):
    """
    Calculates the Sokal-Michener distance matrix for a data matrix `X`.
    It is one minus the simple matching coefficient, that is, the proportion of variables in which the units differ.

    Parameters (inputs)
    ----------
    X: a pandas/polars DataFrame or a NumPy array. It represents a data matrix.

    Returns (outputs)
    -------
    M: the Sokal-Michener distance matrix between the rows of X.
    """

    return hamming_dist_matrix(X)

################################################################################

def sokal_michener_dist(xi, xr) :
    """
    Calculates the Sokal-Michener distance between a pair of vectors.
    It is one minus the simple matching coefficient, that is, the proportion of variables in which the units differ.

    Parameters (inputs)
    ----------
    xi, xr: a pair of vectors. They represent a couple of statistical observations.

    Returns (outputs)
    -------
    The Sokal-Michener distance between the observations `xi` and `xr`.
    """

    return hamming_dist(xi, xr)

################################################################################

def sokal_michener_sqrt_dist_matrix(X):
    """
    Calculates the square root Sokal-Michener distance matrix for a data matrix `X`.
    It is the square root of one minus the similarity coefficient, which is a Euclidean distance (Gower and Legendre, 1986).

    Parameters (inputs)
    ----------
    X: a pandas/polars DataFrame or a NumPy array. It represents a data matrix.

    Returns (outputs)
    -------
    M: the square root Sokal-Michener distance matrix between the rows of X.
    """

    return np.sqrt(sokal_michener_dist_matrix(X))

################################################################################

def sokal_michener_sqrt_dist(xi, xr) :
    """
    Calculates the square root Sokal-Michener distance between a pair of vectors.
    It is the square root of one minus the similarity coefficient, which is a Euclidean distance (Gower and Legendre, 1986).

    Parameters (inputs)
    ----------
    xi, xr: a pair of vectors. They represent a couple of statistical observations.

    Returns (outputs)
    -------
    The square root Sokal-Michener distance between the observations `xi` and `xr`.
    """

    return np.sqrt(sokal_michener_dist(xi, xr))

################################################################################

def jaccard_sqrt_dist_matrix(X):
    """
    Calculates the square root Jaccard distance matrix for a data matrix `X`.
    It is the square root of one minus the similarity coefficient, which is a Euclidean distance (Gower and Legendre, 1986).

    Parameters (inputs)
    ----------
    X: a pandas/polars DataFrame or a NumPy array. It represents a data matrix.

    Returns (outputs)
    -------
    M: the square root Jaccard distance matrix between the rows of X.
    """

    return np.sqrt(jaccard_dist_matrix(X))

################################################################################

def jaccard_sqrt_dist(xi, xr) :
    """
    Calculates the square root Jaccard distance between a pair of vectors.
    It is the square root of one minus the similarity coefficient, which is a Euclidean distance (Gower and Legendre, 1986).

    Parameters (inputs)
    ----------
    xi, xr: a pair of vectors. They represent a couple of statistical observations.

    Returns (outputs)
    -------
    The square root Jaccard distance between the observations `xi` and `xr`.
    """

    return np.sqrt(jaccard_dist(xi, xr))

################################################################################
