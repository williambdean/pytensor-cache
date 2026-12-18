"""Minimal pytest suite for use with pytest-xdist workers.

Each test compiles a distinct small PyTensor graph in the default
compile mode (numba objects land in ``base_compiledir``) and checks
it against a NumPy reference. With xdist, workers compile
concurrently into the same compile directory; the cache must stay
consistent under that concurrency.
"""

import numpy as np
import pytensor.tensor as pt
from pytensor import function


def test_sigmoid_matrix():
    A = pt.matrix("A")
    b = pt.vector("b")
    f = function([A, b], pt.sum(pt.sigmoid(A @ b)))
    A_val = np.arange(6.0).reshape((2, 3)) / 6.0
    b_val = np.array([1.0, 0.5, 0.25])
    np.testing.assert_allclose(
        f(A_val, b_val), np.sum(1.0 / (1.0 + np.exp(-(A_val @ b_val))))
    )


def test_tanh_norm():
    x = pt.vector("x")
    f = function([x], pt.mean(pt.tanh(x)))
    np.testing.assert_allclose(
        f(np.array([0.0, 1.0, 2.0])), np.mean(np.tanh([0.0, 1.0, 2.0]))
    )


def test_softplus():
    x = pt.vector("x")
    f = function([x], pt.sum(pt.softplus(x)))
    np.testing.assert_allclose(
        f(np.array([0.0, 1.0, 2.0])),
        np.sum(np.log1p(np.exp([0.0, 1.0, 2.0]))),
        rtol=1e-7,
    )
