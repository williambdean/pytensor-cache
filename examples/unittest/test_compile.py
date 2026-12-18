"""Minimal unittest suite that exercises real PyTensor compilation.

Runs with the stdlib runner (``python -m unittest discover``), no
pytest required. Each test compiles a distinct small graph in the
default compile mode, so numba objects land in ``base_compiledir``.
"""

import unittest

import numpy as np
import pytensor.tensor as pt
from pytensor import function


class CompileTests(unittest.TestCase):
    def test_square_sum(self):
        x = pt.vector("x")
        f = function([x], pt.sum(pt.square(x)))
        np.testing.assert_allclose(f(np.array([1.5, -2.0])), 1.5**2 + 4.0)

    def test_cumsum(self):
        x = pt.vector("x")
        f = function([x], pt.sum(pt.cumsum(x)))
        np.testing.assert_allclose(
            f(np.array([1.0, 2.0, 3.0])), np.sum(np.cumsum([1.0, 2.0, 3.0]))
        )

    def test_broadcast_mean(self):
        x = pt.vector("x")
        f = function([x], pt.mean(pt.broadcast_to(x, (3, 2))))
        np.testing.assert_allclose(
            f(np.array([2.0, 4.0])), np.mean(np.tile([2.0, 4.0], (3, 1)))
        )


if __name__ == "__main__":
    unittest.main()
