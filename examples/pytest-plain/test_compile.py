"""Minimal pytest suite that exercises real PyTensor compilation.

Each test builds a small PyTensor function in the default compile
mode (which emits numba objects into ``base_compiledir``), calls it
once, and checks the result against a NumPy reference.
"""

import numpy as np
import pytensor.tensor as pt
from pytensor import function


def test_exp_sum():
    x = pt.vector("x")
    f = function([x], pt.sum(pt.exp(x)))
    np.testing.assert_allclose(f(np.array([0.0, 1.0])), 1.0 + np.exp(1.0))


def test_log_dot():
    x = pt.vector("x")
    w = pt.vector("w")
    f = function([x, w], pt.dot(pt.log(x), w))
    np.testing.assert_allclose(
        f(np.array([1.0, 2.0, 3.0]), np.array([0.5, 0.1, 0.2])),
        np.log(1.0) * 0.5 + np.log(2.0) * 0.1 + np.log(3.0) * 0.2,
    )


def test_sin_cos():
    x = pt.vector("x")
    y = pt.vector("y")
    f = function([x, y], pt.sum(pt.sin(x) * pt.cos(y)))
    np.testing.assert_allclose(
        f(np.array([0.1, 0.2]), np.array([0.3, 0.4])),
        np.sum(np.sin([0.1, 0.2]) * np.cos([0.3, 0.4])),
    )
