# Copyright 2026 The DISKS authors
# SPDX-License-Identifier: Apache-2.0
"""The compact codes and the growing table of means reproduce the dense computation."""

import numpy as np
import pytest

from disks.kernel import OnlineIsolationKernel, _transform_batch
from disks.clustering import (
    DISKS, _DenseFeatures, _RegionFeatures, _estimate_tau, _initial_clusters, _tau_of_sample, _tau_rows,
)


@pytest.mark.parametrize("method", ["inne", "voronoi"])
@pytest.mark.parametrize("n_est, psi", [(100, 16), (100, 64), (37, 5), (3, 2)])
def test_region_features_equal_dense_to_the_last_bit(method, n_est, psi):
    rng = np.random.default_rng(psi)
    X = np.round(rng.random((600, 3)), 1)  # many equal points
    ik = OnlineIsolationKernel(n_est, psi, method=method, random_state=0, window_size=600)
    for x in X:
        ik.add_observation(x)
    codes = ik.transform(X)
    F, G = _RegionFeatures(ik.regions(X), n_est * psi), _DenseFeatures(codes)
    rows = rng.permutation(600)[:400]
    np.testing.assert_array_equal(F.zero_mask(), ~codes.any(axis=1))
    np.testing.assert_array_equal(F.sum(rows), G.sum(rows))
    np.testing.assert_array_equal(F.dense(rows), codes[rows])
    for v in (codes[rows].mean(axis=0), rng.random(n_est * psi)):
        np.testing.assert_array_equal(F.dot(rows, v), (codes[rows] * v).sum(axis=1))
        np.testing.assert_array_equal(G.dot(rows, v), (codes[rows] * v).sum(axis=1))
    zero = F.zero_mask()
    a, b = (_initial_clusters(z, zero, 0.05, n_est) for z in (F, codes))
    assert [c.points for c in a] == [c.points for c in b]
    for c, d in zip(a, b):
        np.testing.assert_array_equal(c.kernel_mean, d.kernel_mean)
    for rule in ("auto", 0.5):
        assert _tau_of_sample(codes[_tau_rows(600, 0)], n_est, rule) == _estimate_tau(codes, n_est, rule, 0)


def test_means_share_one_growing_table():
    rng = np.random.default_rng(1)
    m = DISKS(n_estimators=20, max_samples=8, method="inne", window_size=200, n_samples_init=200,
              tau_fraction="auto", random_state=0)
    for i, x in enumerate(rng.random((900, 4))):
        m.learn_one(x)
        if i >= 199:
            table = m._kms_cache_
            assert len(table) == len(m._clusters) == len(m._thresh_cache_)
            assert all(np.shares_memory(c.kernel_mean, table) for c in m._clusters)
            np.testing.assert_array_equal(np.vstack([c.kernel_mean for c in m._clusters]), table)
        if i % 200 == 199:
            m.maintain()
    assert len(m._clusters) > 1


class _Dense(DISKS):
    """The same method with the dense computations throughout."""

    def _transform(self, X):
        ik = self.iso_kernel_
        ik._ensure_radii()
        codes = _transform_batch(np.asarray(X, float), ik.centers_arr_, ik._radii, True)
        return codes, ~codes.any(axis=1)

    def _add(self, idx, phi_x, x):  # an own _add also selects _transform_and_find
        super()._add(idx, phi_x, x)


@pytest.mark.parametrize("dim, digits", [(2, 1), (2, 12), (5, 1), (70, 1), (70, 12)])  # one digit: many ties
@pytest.mark.parametrize("rule", ["auto", 0.5])
def test_fast_and_dense_runs_are_equal(dim, digits, rule):
    rng = np.random.default_rng(dim)
    y = rng.integers(0, 4, 1500)
    X = np.round(rng.random((4, dim))[y] + 0.1 * rng.standard_normal((1500, dim)), digits)
    runs = []
    for cls in (DISKS, _Dense):
        m = cls(n_estimators=50, max_samples=8, method="inne", window_size=300, n_samples_init=300,
                tau_fraction=rule, random_state=0)
        out = []
        for s in range(0, 1500, 300):
            for x in X[s : s + 300]:
                m.learn_one(x)
            before = [c.count for c in m._clusters]
            m.maintain()
            out.append((before, m.tau_, [c.threshold for c in m._clusters],
                        np.vstack([c.kernel_mean for c in m._clusters]), m.predict_many(X[s : s + 300])))
        runs.append(out)
    for a, b in zip(*runs):
        assert a[:3] == b[:3]
        np.testing.assert_array_equal(a[3], b[3])
        np.testing.assert_array_equal(a[4], b[4])
