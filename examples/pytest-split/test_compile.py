"""Minimal pytest suite for use with pytest-split shards.

CI splits this file into groups with ``--splits N --group M``. Every
group compiles only the graphs its tests touch, yet the compiled
objects are content-addressed, so the union over all groups covers
the whole suite. That split-invariance is what the cache actions
rely on; the sharding tool itself stays the consumer's choice.
"""

import numpy as np
import pytensor.tensor as pt
from pytensor import function


def test_fused_elemwise():
    x = pt.vector("x")
    y = pt.vector("y")
    f = function([x, y], pt.sum(pt.exp(x) * y))
    np.testing.assert_allclose(
        f(np.array([1.0, 2.0]), np.array([3.0, 4.0])),
        np.sum(np.exp([1.0, 2.0]) * [3.0, 4.0]),
    )


def test_expm1_dot():
    x = pt.vector("x")
    w = pt.vector("w")
    f = function([x, w], pt.dot(pt.expm1(x), w))
    np.testing.assert_allclose(
        f(np.array([0.5, 1.5]), np.array([1.0, 1.0])),
        np.expm1(0.5) + np.expm1(1.5),
    )


def test_self_softmax():
    x = pt.vector("x")
    f = function([x], pt.sum(pt.exp(x) / pt.sum(pt.exp(x))))
    vals = np.array([0.5, 1.0, 1.5])
    e = np.exp(vals)
    np.testing.assert_allclose(f(vals), np.sum(e / e.sum()))


def test_log_sum_exp():
    x = pt.vector("x")
    f = function([x], pt.log(pt.sum(pt.exp(x))))
    np.testing.assert_allclose(
        f(np.array([0.0, 1.0, 2.0])),
        np.log(np.sum(np.exp([0.0, 1.0, 2.0]))),
    )


def test_outer_sum():
    x = pt.vector("x")
    y = pt.vector("y")
    f = function([x, y], pt.sum(x[:, None] * y[None, :]))
    np.testing.assert_allclose(
        f(np.array([1.0, 2.0]), np.array([3.0, 4.0, 5.0])),
        np.sum(np.outer([1.0, 2.0], [3.0, 4.0, 5.0])),
    )


def test_clipped_power():
    x = pt.vector("x")
    f = function([x], pt.sum(pt.clip(x, 0.0, 1.0) ** 2))
    np.testing.assert_allclose(
        f(np.array([-1.0, 0.5, 2.0])),
        np.sum(np.clip([-1.0, 0.5, 2.0], 0.0, 1.0) ** 2),
    )
