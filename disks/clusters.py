# Copyright 2026 The DISKS authors
# SPDX-License-Identifier: Apache-2.0
"""Clusters of DISKS: a kernel mean, the number of points behind it, and a sample."""

import numpy as np

SAMPLE_SIZE = 50  # B, the largest number of sampled points of a cluster
BETA = 0.6  # the threshold of a cluster is at least this fraction of its cohesion

_RNG = np.random.default_rng()


def seed_rng(seed):
    """Seed the generator of the reservoir sampling, which all clusters share."""
    global _RNG
    _RNG = np.random.default_rng(seed)


class InitialCluster:
    """Group of points found during the initialization, with its kernel mean."""

    def __init__(self):
        self.kernel_mean = None
        self.points = []

    def add(self, ids, total):
        """Add the points *ids*, given the sum of their feature vectors."""
        ids = np.atleast_1d(ids).tolist()
        n, total = len(self.points), np.asarray(total).reshape(1, -1)
        if self.kernel_mean is None:
            self.kernel_mean = total / len(ids)
        else:
            self.kernel_mean = (n * self.kernel_mean + total) / (n + len(ids))
        self.points.extend(ids)


class Cluster:
    """Description of a cluster.

    Attributes
    ----------
    kernel_mean : array of shape (1, L * psi)
        Mean of the feature vectors (not divided by the square root of L).
    count : int
        Number of points behind the kernel mean (w in the paper).
    sample : list of arrays
        At most ``SAMPLE_SIZE`` points of the cluster, kept by reservoir sampling.
    threshold : float
        ``BETA`` times the cohesion. The lower bound tau is applied by DISKS.
    """

    def __init__(self):
        self.kernel_mean = None
        self.count = 0
        self.sample = []
        self.threshold = 0.0
        self._n_read = 0  # points that the reservoir sampling has read

    @classmethod
    def from_initial(cls, group, X):
        """Cluster of the points of an ``InitialCluster`` among the rows of *X*."""
        c = cls()
        c.kernel_mean = np.array(group.kernel_mean).copy()
        for x in np.asarray(X)[group.points]:
            c.add_to_sample(x)
        c.count = len(group.points)
        return c

    @classmethod
    def from_point(cls, code, x):
        """Cluster that starts with the point *x*."""
        c = cls()
        c.kernel_mean = code.reshape(1, -1)
        c.count = 1
        c.add_to_sample(x)
        return c

    @classmethod
    def merge(cls, clusters):
        """Union of synchronized clusters."""
        c = cls()
        c.count = sum(a.count for a in clusters)
        c.kernel_mean = (sum(a.count * np.asarray(a.kernel_mean).ravel() for a in clusters) / c.count).reshape(1, -1)
        c.threshold = max(a.threshold for a in clusters)
        for a in clusters:
            for x in a.sample:
                c.add_to_sample(x)
        return c

    def add_to_sample(self, x):
        """Reservoir sampling: every point read so far is kept with equal probability."""
        self._n_read += 1
        if len(self.sample) < SAMPLE_SIZE:
            self.sample.append(x.copy())
        else:
            j = int(_RNG.integers(0, self._n_read))
            if j < SAMPLE_SIZE:
                self.sample[j] = x.copy()

    def refresh(self, codes, n_estimators):
        """Recompute mean and threshold from the current feature vectors of the sample."""
        self.kernel_mean = codes.mean(axis=0, keepdims=True)
        self.count = len(codes)
        sims = (codes @ self.kernel_mean.ravel()) / n_estimators
        self.threshold = float(np.mean(sims)) * BETA

    def refresh_regions(self, regions, dense, n_estimators):
        """``refresh`` from the regions of the sample. *dense* is an all-zero work
        array with a row per point and is all zero again afterwards."""
        i, t = np.nonzero(regions >= 0)
        c = regions[i, t]
        self.kernel_mean = (np.bincount(c, minlength=dense.shape[1]) / len(regions)).reshape(1, -1)
        self.count = len(regions)
        dense[i, c] = 1.0
        sims = (dense[: len(regions)] @ self.kernel_mean.ravel()) / n_estimators
        dense[i, c] = 0.0
        self.threshold = float(np.mean(sims)) * BETA
