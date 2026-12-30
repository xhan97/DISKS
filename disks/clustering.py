# Copyright 2026 The DISKS authors
# SPDX-License-Identifier: Apache-2.0
"""The clustering algorithm DISKS."""

import numpy as np
from scipy.sparse.csgraph import connected_components
from sklearn.base import BaseEstimator, ClusterMixin

from disks.clusters import Cluster, InitialCluster, seed_rng
from disks.kernel import (
    OnlineIsolationKernel,
    _codes_of,
    _count_points,
    _find_cluster,
    _most_similar,
    _otsu_threshold_jit,
    _region_dot,
    _region_sum,
    _sum_layout,
    _transform_and_find,
    _update_km_inplace,
    _zero_rows,
)

# Factor of the temporary threshold during the initialization.
DECAY = 0.9
# Rows encoded at once; bounds the buffer of dense codes.
PREDICT_BLOCK = 500


class _DenseFeatures:
    """Feature vectors of a set of points as a dense matrix."""

    def __init__(self, X_feat):
        self.X = X_feat

    def __len__(self):
        return len(self.X)

    def dense(self, rows):
        return self.X[rows]

    def sum(self, rows):
        return self.X[rows].sum(axis=0)

    def dot(self, rows, v):
        return np.concatenate([(self.X[rows[s : s + PREDICT_BLOCK]] * v).sum(axis=1)
                               for s in range(0, len(rows), PREDICT_BLOCK)])


class _RegionFeatures:
    """OIK codes of a set of points, stored as one region per partition.

    A code has at most L nonzero entries among L * psi, so this needs psi times
    fewer entries than the dense matrix.
    """

    def __init__(self, regions, dim):
        self.regions, self.dim = regions, dim

    def __len__(self):
        return len(self.regions)

    def zero_mask(self):
        return (self.regions < 0).all(axis=1)

    def dense(self, rows):
        """The codes of *rows* as a dense matrix."""
        return _codes_of(self.regions[rows], self.dim)

    def sum(self, rows):
        return _region_sum(self.regions, rows, self.dim)

    def dot(self, rows, v):
        return _region_dot(self.regions, rows, v, *_sum_layout(self.dim))


def _tau_rows(n, random_state=None, n_sample=300):
    """Rows of the at most ``n_sample`` points from which tau is estimated."""
    rng = np.random.default_rng(
        random_state if isinstance(random_state, (int, type(None))) else 0
    )
    return rng.choice(n, size=min(n, n_sample), replace=False)


def _estimate_tau(X_feat, n_estimators, tau_fraction, random_state=None, n_sample=300):
    """Estimate the shared threshold tau from pairwise kernel similarities.

    Up to ``n_sample`` rows are sampled and all unordered non-self pairs are
    scored. ``tau_fraction='auto'`` applies Otsu's method to these values
    (median when fewer than four); a float returns ``tau_fraction`` times
    their mean. Returns the fallback 0.1 for fewer than two rows.
    """
    if len(X_feat) <= 1:
        return 0.1
    return _tau_of_sample(X_feat[_tau_rows(len(X_feat), random_state, n_sample)],
                          n_estimators, tau_fraction)


def _tau_of_sample(sample, n_estimators, tau_fraction):
    """The threshold tau from the feature vectors of the sampled points."""
    sims = (sample @ sample.T) / n_estimators
    rows, cols = np.triu_indices(len(sample), k=1)
    vals = sims[rows, cols]
    if tau_fraction == "auto":
        if len(vals) < 4:
            return float(np.median(vals))
        return float(_otsu_threshold_jit(vals))
    return float(vals.mean() * tau_fraction)


def _initial_clusters(X_feat, zero_mask, tau, n_estimators):
    """Find the first clusters by point-set kernel clustering.

    Each cluster grows from a seed, the point most similar to the mean of the
    remaining points. All points whose similarity to the mean of the cluster
    exceeds a temporary threshold join it. This threshold is multiplied by
    ``DECAY`` after each round until it reaches ``tau``. If it would already start
    at or below ``tau``, all remaining points join their most similar clusters.
    Points that fall into no region are left out. ``X_feat`` is a dense matrix or
    a ``_RegionFeatures``. Returns a list of ``InitialCluster``.
    """
    F = X_feat if hasattr(X_feat, "dot") and hasattr(X_feat, "regions") else _DenseFeatures(X_feat)
    clusters = []
    remaining = np.where(~zero_mask)[0]

    while len(remaining) > 0:
        mean = F.sum(remaining) / len(remaining)
        center_idx = int(np.argmax(F.dot(remaining, mean)))

        cluster = InitialCluster()
        cluster.add(remaining[center_idx], F.sum(remaining[[center_idx]]))
        remaining = np.delete(remaining, center_idx)

        if len(remaining) == 0:
            clusters.append(cluster)
            break

        km = np.asarray(cluster.kernel_mean).ravel()
        nn_sims = F.dot(remaining, km) / n_estimators
        nn_index = int(np.argmax(nn_sims))
        cluster.add(remaining[nn_index], F.sum(remaining[[nn_index]]))
        remaining = np.delete(remaining, nn_index)
        r = DECAY * nn_sims[nn_index]

        if r <= tau:
            clusters.append(cluster)
            if len(remaining) > 0:
                kms = np.vstack([np.asarray(c.kernel_mean).ravel() for c in clusters])
                bests = np.concatenate([
                    np.argmax(F.dense(remaining[s : s + PREDICT_BLOCK]) @ kms.T, axis=1)
                    for s in range(0, len(remaining), PREDICT_BLOCK)
                ])
                for rid, best in zip(remaining, bests):
                    clusters[int(best)].add(rid, F.sum(np.array([rid])))
            break

        while r > tau and len(remaining) > 0:
            km = np.asarray(cluster.kernel_mean).ravel()
            sims_rem = F.dot(remaining, km) / n_estimators
            selected = np.where(sims_rem > r)[0]
            if len(selected) == 0:
                # No later r can select a point either.
                if sims_rem.max() <= max(tau, 0.0):
                    break
                r *= DECAY
                continue
            cluster.add(remaining[selected], F.sum(remaining[selected]))
            remaining = np.delete(remaining, selected)
            r *= DECAY

        clusters.append(cluster)

    return clusters


class DISKS(BaseEstimator, ClusterMixin):
    """DISKS: clustering of data streams with an Online Isolation Kernel (OIK).

    Every cluster is described by its kernel mean, the number of points behind it,
    and a small sample of its points.

    - ``learn_one`` (online phase) updates OIK with a point. The point then joins the
      most similar cluster whose threshold it exceeds, or starts a new cluster. The
      first ``n_samples_init`` points are collected and clustered together.
    - ``maintain`` (maintenance phase, after every T points) recomputes the kernel
      means and thresholds under the current kernel, merges similar clusters, and
      marks clusters with enough points as established.
    - ``predict_many`` assigns points to the established clusters.

    The features are expected in [0, 1].

    Parameters
    ----------
    n_estimators : int, default=100
        Number of partitions L of the kernel.
    max_samples : int, default=8
        Number of reference points per partition (psi).
    method : {'inne', 'voronoi'}, default='inne'
        Partitions of the kernel; the paper uses ``'inne'``.
    window_size : int or None, default=None
        Horizon H of the kernel. The reference points are close to a uniform sample of
        the latest H points; None samples from the whole stream.
    min_cluster_size : int, default=3
        Number of points m from which a cluster is established.
    n_samples_init : int, default=200
        Number of points for the initialization (H in the paper).
    tau_fraction : float or 'auto', default='auto'
        Rule for the lower bound tau of the thresholds. A float alpha gives alpha times
        the average similarity between sampled points; ``'auto'`` uses Otsu's method.
    random_state : int or None, default=None
    """

    def __init__(
        self,
        n_estimators=100,
        max_samples=8,
        method="inne",
        window_size=None,
        min_cluster_size=3,
        n_samples_init=200,
        tau_fraction="auto",
        random_state=None,
    ):
        self.n_estimators = n_estimators
        self.max_samples = max_samples
        self.method = method
        self.window_size = window_size
        self.min_cluster_size = min_cluster_size
        self.n_samples_init = n_samples_init
        self.tau_fraction = tau_fraction
        self.random_state = random_state
        seed_rng(random_state)

    # ------------------------------------------------------------------
    # State and helpers
    # ------------------------------------------------------------------
    def _init_state(self):
        if self.method not in ("voronoi", "inne"):
            raise ValueError(f"method must be 'voronoi' or 'inne', got {self.method!r}")
        self.iso_kernel_ = OnlineIsolationKernel(
            n_estimators=self.n_estimators,
            max_samples=self.max_samples,
            method=self.method,
            random_state=self.random_state,
            window_size=self.window_size,
        )
        self.n_seen_ = 0
        self.tau_ = 0.1
        self._buffer = []
        self._initialized = False
        self._clusters = []
        self._established = []

    def _transform(self, X):
        """Feature vectors of *X*, and which points fall into no region."""
        feat = self.iso_kernel_.transform(X)
        if self.method == "inne":
            zero_mask = _zero_rows(feat)
        else:
            zero_mask = np.zeros(len(X), dtype=bool)
        return feat, zero_mask

    def _regions(self, X):
        """Regions of *X* (compact feature vectors); None if a subclass has its own features."""
        ik = self.iso_kernel_
        if (type(self)._transform is DISKS._transform and isinstance(ik, OnlineIsolationKernel)
                and ik.centers_arr_ is not None):
            return ik.regions(X)
        return None

    def _rebuild_cache(self):
        """Rebuild ``_kms_cache_`` and ``_thresh_cache_`` from ``_clusters``."""
        self._sums_ = None  # see _find_cluster; counted at the next point
        if not self._clusters:
            self._kms_cache_ = np.empty((0, 0))
            self._thresh_cache_ = np.empty(0)
            return
        self._kms_cache_ = np.vstack(
            [np.asarray(c.kernel_mean).ravel() for c in self._clusters]
        )
        self._share_means()
        self._thresh_cache_ = np.array(
            [c.threshold for c in self._clusters], dtype=float
        )

    def _refresh(self, c, tau_floor=None):
        """Recompute *c* from its sample under the current kernel."""
        if c.sample:
            feat = self._transform(np.array(c.sample))[0]
            c.refresh(feat, self.n_estimators)
        elif tau_floor is not None:
            c.threshold = max(c.threshold, tau_floor)

    def _update_established(self):
        """Established clusters are those with at least m points."""
        self._established = [c for c in self._clusters if c.count >= self.min_cluster_size]

    # ------------------------------------------------------------------
    # Online phase
    # ------------------------------------------------------------------
    def learn_one(self, x):
        """Update OIK with *x*; then assign *x*, or collect it for the initialization."""
        if not hasattr(self, "iso_kernel_"):
            self._init_state()
        x = np.asarray(x, dtype=float).ravel()

        self.iso_kernel_.add_observation(x)
        self.n_seen_ += 1

        if self._initialized:
            self._assign(x)
            return
        self._buffer.append(x)
        if len(self._buffer) >= self.n_samples_init:
            X_buf = np.array(self._buffer)
            self._buffer = []
            self._initialize(X_buf)
            self._update_established()
            self._initialized = True

    def _initialize(self, X_window):
        """Find the first clusters among the collected points."""
        regions = self._regions(X_window)
        if regions is not None:
            X_feat = _RegionFeatures(regions, self.n_estimators * self.iso_kernel_.centers_arr_.shape[1])
            zero_mask = X_feat.zero_mask()
            valid = np.where(~zero_mask)[0]
            self.tau_ = 0.1 if len(valid) <= 1 else _tau_of_sample(
                X_feat.dense(valid[_tau_rows(len(valid), self.random_state)]),
                self.n_estimators, self.tau_fraction,
            )
        else:
            X_feat, zero_mask = self._transform(X_window)
            self.tau_ = _estimate_tau(
                X_feat[~zero_mask], self.n_estimators, self.tau_fraction, self.random_state
            )
        self._clusters = []
        for group in _initial_clusters(X_feat, zero_mask, self.tau_, self.n_estimators):
            c = Cluster.from_initial(group, X_window)
            self._refresh(c)
            self._clusters.append(c)
        self._rebuild_cache()

    def _assign(self, x):
        """Let *x* join the most similar cluster whose threshold it exceeds, or start a cluster."""
        if not self._clusters:
            return
        ik = self.iso_kernel_
        ik.update_radii()
        args = (ik.centers_arr_, ik.radii_or_placeholder(), self.method == "inne",
                self._kms_cache_, self._thresh_cache_, self.tau_, self.n_estimators)
        if ik._by_dim is None or type(self)._add is not DISKS._add:
            idx, phi_x = _transform_and_find(x, *args)
        else:
            if self._sums_ is None or self._sums_.shape[1] < len(self._clusters):
                n = len(self._clusters)
                self._counts_ = np.ones(n + n // 2 + 16, dtype=np.int64)
                self._counts_[:n] = [c.count for c in self._clusters]
                self._sums_ = _count_points(self._kms_cache_, self._counts_, len(self._counts_))
            idx, phi_x = _find_cluster(x, ik._by_dim, ik._norms, *args, self._sums_, self._counts_)
            if idx == -1 and len(self._clusters) < self._sums_.shape[1]:
                self._sums_[phi_x > 0, len(self._clusters)] = 1
        if idx == -2:  # x falls into no region
            return
        self._add(idx, phi_x, x)

    def _add(self, idx, phi_x, x):
        """Add *x* with feature vector *phi_x* to cluster *idx*, or start a cluster if idx < 0."""
        if idx >= 0:
            c = self._clusters[idx]
            _update_km_inplace(self._kms_cache_[idx], phi_x, c.count)
            c.kernel_mean = self._kms_cache_[idx].reshape(1, -1)
            c.count += 1
            c.add_to_sample(x)
        else:
            new = Cluster.from_point(phi_x, x)
            self._clusters.append(new)
            self._append_mean(new)
            self._thresh_cache_ = np.append(self._thresh_cache_, new.threshold)

    def _append_mean(self, c):
        """Add the mean of the new last cluster *c* to ``_kms_cache_``.

        The cache is the used part of a buffer that doubles when it is full. All
        means are views of the buffer, so a replaced buffer is freed at once.
        """
        n, buf = len(self._kms_cache_), self._kms_cache_.base
        full = buf is None or buf.ndim != 2 or len(buf) <= n
        if full:
            buf = np.empty((max(2 * n, 64), self._kms_cache_.shape[1]))
            buf[:n] = self._kms_cache_
        buf[n] = c.kernel_mean.ravel()
        self._kms_cache_ = buf[: n + 1]
        if full:
            self._share_means()
        else:
            c.kernel_mean = buf[n].reshape(1, -1)

    def _share_means(self):
        """Let every cluster refer to its row of ``_kms_cache_``."""
        for row, c in zip(self._kms_cache_, self._clusters):
            c.kernel_mean = row.reshape(1, -1)

    # ------------------------------------------------------------------
    # Maintenance phase
    # ------------------------------------------------------------------
    def maintain(self):
        """Bring all clusters up to date with the current kernel, then merge similar ones."""
        if not hasattr(self, "iso_kernel_"):
            raise RuntimeError("maintain() called before learn_one().")
        if not self._initialized:
            return

        rep_lengths = [len(c.sample) for c in self._clusters]
        if sum(rep_lengths) >= 2:
            all_reps = np.array(
                [rep for c in self._clusters for rep in c.sample]
            )
            rows = _tau_rows(len(all_reps), self.random_state)
            sample = self._recompute(all_reps, rep_lengths, rows)
            self.tau_ = _tau_of_sample(sample, self.n_estimators, self.tau_fraction)
            for c, n_rep in zip(self._clusters, rep_lengths):
                if n_rep == 0:
                    c.threshold = max(c.threshold, self.tau_)
        else:
            for c in self._clusters:
                self._refresh(c, tau_floor=self.tau_)

        self._clusters = self._merge_clusters(self.tau_)
        self._update_established()
        self._rebuild_cache()

    def _recompute(self, reps, lengths, rows):
        """Refresh every cluster from its part of *reps*; return the codes of *rows*.

        Encodes the samples of a few clusters at a time: the dense codes of all
        of them would otherwise dominate peak memory.
        """
        ends = np.cumsum(lengths)
        regions = self._regions(reps)
        if regions is not None:
            dim = self.n_estimators * self.iso_kernel_.centers_arr_.shape[1]
            dense = np.zeros((max(lengths), dim))
            for c, end, n in zip(self._clusters, ends, lengths):
                if n:
                    c.refresh_regions(regions[end - n : end], dense, self.n_estimators)
            return _codes_of(regions[rows], dim)
        sample = None
        start = first = 0
        while first < len(ends):
            last = max(first + 1, int(np.searchsorted(ends, start + PREDICT_BLOCK, side="right")))
            stop = int(ends[last - 1])
            feats = self._transform(reps[start:stop])[0]
            if sample is None:
                sample = np.empty((len(rows), feats.shape[1]))
            inside = (rows >= start) & (rows < stop)
            sample[inside] = feats[rows[inside] - start]
            for c, end, n in zip(self._clusters[first:last], ends[first:last], lengths[first:last]):
                if n:
                    c.refresh(feats[end - n - start : end - start], self.n_estimators)
            start, first = stop, last
        return sample

    def _merge_clusters(self, tau):
        """Merge each connected component of similar clusters."""
        pool = self._clusters
        if len(pool) <= 1:
            return list(pool)

        labels = self._merge_components(tau)
        merged = []
        for c in range(labels.max() + 1):
            members = np.where(labels == c)[0]
            if len(members) == 1:
                merged.append(pool[int(members[0])])
            else:
                merged.append(Cluster.merge([pool[int(i)] for i in members]))
        return merged

    def _merge_components(self, tau):
        """Connected component of every cluster in the graph of similar pairs."""
        pool = self._clusters
        kms = np.vstack([np.asarray(c.kernel_mean).ravel() for c in pool])
        sims = (kms @ kms.T) / self.n_estimators
        thresh = np.array([c.threshold for c in pool], dtype=float)

        Ti, Tj = thresh[:, None], thresh[None, :]
        # Two clusters merge if at least one of them would accept the other.
        merge_thresh = np.maximum(np.minimum(Ti, Tj), tau)
        adj = sims > merge_thresh
        np.fill_diagonal(adj, False)

        return connected_components(adj, directed=False)[1]

    # ------------------------------------------------------------------
    # Prediction
    # ------------------------------------------------------------------
    def predict_many(self, X):
        """Labels of the rows of *X*; the clusters are not changed.

        Each point gets the most similar established cluster. A point that falls
        into no region gets the established cluster with the nearest sampled
        point. Returns -1 for all points before the initialization.
        """
        X = np.asarray(X, dtype=float)
        if not getattr(self, "_initialized", False) or not self._established:
            return np.full(len(X), -1, dtype=int)
        kms = np.vstack([np.asarray(c.kernel_mean).ravel() for c in self._established])
        regions = self._regions(X)
        if regions is None:
            labels, clear = np.empty(len(X), dtype=int), np.zeros(len(X), dtype=bool)
        else:
            labels, clear = _most_similar(regions, kms.T.copy())
            clear &= (regions >= 0).any(axis=1)
        # The other labels come from the dense codes. They depend on each row alone,
        # so encode in blocks: the codes of a whole window would dominate peak memory.
        for s in range(0, len(X), PREDICT_BLOCK):
            block = slice(s, s + PREDICT_BLOCK)
            if not clear[block].all():
                labels[block] = self._predict_block(X[block], kms)
        return labels

    def _predict_block(self, X, kms):
        X_feat, zero_mask = self._transform(X)
        labels = np.argmax(X_feat @ kms.T, axis=1).astype(int)
        if zero_mask.any():
            reps = [(r, k) for k, c in enumerate(self._established)
                    for r in c.sample]
            if reps:
                R = np.asarray([r for r, _ in reps], dtype=float)
                owner = np.array([k for _, k in reps])
                Xz = X[zero_mask]
                d2 = (Xz * Xz).sum(1)[:, None] - 2 * Xz @ R.T + (R * R).sum(1)[None, :]
                labels[zero_mask] = owner[np.argmin(d2, axis=1)]
            else:
                labels[zero_mask] = -1
        return labels
