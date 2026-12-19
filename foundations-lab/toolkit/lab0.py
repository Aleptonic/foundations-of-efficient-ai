"""Lab 0: NumPy fluency. Vectorized summary statistics and batched matrix products.

Every function is loop-free and avoids np.mean, np.var, np.std and np.cov.
X has shape (N, d): N samples, d features. Statistics divide by N, not N - 1.

    mean(X)              -> (d,)     per-feature average over samples
    variance(X)          -> (d,)     per-feature mean squared deviation from the mean
    covariance(X)        -> (d, d)   entry (i, j) is the average over samples of
                                     centered feature i times centered feature j
    batched_matmul(A, B) -> (b, n, p) for A (b, n, m), B (b, m, p); one einsum
"""
import numpy as np
def mean(X):
    return X.sum(axis=0)/X.shape[0]

def variance(X):
    N = X.shape[0]
    return ((X-mean(X))**2).sum(axis=0)/N

def covariance(X):
    N = X.shape[0]
    X_centered = X - mean(X)
    return np.einsum('ni,nj -> ij', X_centered,X_centered)/N

def batched_matmul(A,B):
    return np.einsum('bnm,bmp -> bnp', A,B)
