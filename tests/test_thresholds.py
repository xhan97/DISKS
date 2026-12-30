# Copyright 2026 The DISKS authors
# SPDX-License-Identifier: Apache-2.0
"""Joining and merging use one threshold per cluster, h = max(BETA * cohesion, tau)."""
from types import SimpleNamespace

import numpy as np

from disks.clustering import DISKS


def _pool(rng, k, dim):
    return [SimpleNamespace(kernel_mean=rng.random((1, dim)) * rng.random(), threshold=rng.random() * 3,
                            count=int(rng.integers(1, 6))) for _ in range(k)]


def test_merge_if_either_cluster_would_accept_the_other():
    rng = np.random.default_rng(0)
    for _ in range(200):
        m = DISKS(n_estimators=4)
        m._clusters, tau = _pool(rng, 2, 40), rng.random() * 2
        a, b = m._clusters
        sim = float((a.kernel_mean @ b.kernel_mean.T)[0, 0]) / 4
        accept = any(sim > max(c.threshold, tau) for c in (a, b))
        labels = m._merge_components(tau)
        assert (labels[0] == labels[1]) == accept
