"""Lab 0 tests. You write toolkit/lab0.py.

Rules: no Python loops; do not call np.mean, np.var, np.std or np.cov.
X has shape (N, d): N samples, d features.

    mean(X)              -> (d,)
    variance(X)          -> (d,)     divide by N
    covariance(X)        -> (d, d)   divide by N
    batched_matmul(A, B) -> (b, n, p) for A (b, n, m), B (b, m, p); use einsum
"""
import importlib

import numpy as np
import pytest

rng = np.random.default_rng(0)
X = rng.normal(loc=3.0, scale=2.0, size=(50, 4))


@pytest.fixture
def lab0():
    return importlib.import_module("toolkit.lab0")


def check(actual, expected):
    assert actual.shape == expected.shape
    np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-12)


def test_mean(lab0):
    check(lab0.mean(X), np.mean(X, axis=0))


def test_variance(lab0):
    check(lab0.variance(X), np.var(X, axis=0))


def test_covariance(lab0):
    check(lab0.covariance(X), np.cov(X, rowvar=False, bias=True))


def test_batched_matmul(lab0):
    A = rng.normal(size=(5, 2, 3))
    B = rng.normal(size=(5, 3, 4))
    check(lab0.batched_matmul(A, B), A @ B)
