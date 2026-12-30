# Copyright 2026 The DISKS authors
# SPDX-License-Identifier: Apache-2.0
"""Online Isolation Kernel (OIK) and the compiled functions used by DISKS.

The feature vector (code) of a point has L blocks of psi entries, one per partition
and reference point, with a 1 for the region that holds the point. The factor
L^(-1/2) of the paper is applied by dividing every inner product by L. A block is
zero if the point falls into no region of the partition.
"""

from functools import lru_cache

import numpy as np
from numba import njit, prange
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils import check_array
from sklearn.utils.validation import check_random_state

MAX_INT = np.iinfo(np.int32).max
NO_RADII = np.empty((0, 0))  # placeholder radii for Voronoi partitions


# ----------------------------------------------------------------------
# Reference renewal
# ----------------------------------------------------------------------
@njit(cache=True)
def _seed_numba_rng(seed):
    np.random.seed(seed)


@njit(cache=True, fastmath=False)
def _reservoir_update(arr, n_est, m, bound, x, changed):
    """Replace a random reference of each partition with *x* w.p. m/(bound-1).

    Marks replaced partitions in *changed* (accumulating until the caller
    clears it) and returns whether any partition changed.
    """
    any_changed = False
    for k in range(n_est):
        i = np.random.randint(1, bound)
        if i <= m:
            j = np.random.randint(0, m)
            arr[k, j] = x
            changed[k] = True
            any_changed = True
    return any_changed


@njit(cache=True, fastmath=True)
def _update_inne_radii_partial(centers_arr, radii, changed):
    """Recompute iNNE radii (1-NN distance among references) of changed partitions."""
    n_est, n_c, d = centers_arr.shape
    for t in range(n_est):
        if not changed[t]:
            continue
        nearest = np.full(n_c, np.inf)
        for i in range(n_c):
            for j in range(i):
                dist2 = 0.0
                for k in range(d):
                    diff = centers_arr[t, i, k] - centers_arr[t, j, k]
                    dist2 += diff * diff
                nearest[i] = min(nearest[i], dist2)
                nearest[j] = min(nearest[j], dist2)
        for i in range(n_c):
            radii[t, i] = np.sqrt(nearest[i]) if nearest[i] < np.inf else 0.0


@njit(cache=True, fastmath=True)
def _update_partitions(centers_arr, radii, changed, by_dim, norms):
    """Bring the radii, *by_dim* and *norms* (see _regions_of) of changed partitions up to date."""
    _update_inne_radii_partial(centers_arr, radii, changed)
    n_est, n_c, d = centers_arr.shape
    for t in range(n_est):
        if not changed[t]:
            continue
        top = 0.0
        for i in range(n_c):
            norm2 = 0.0
            for k in range(d):
                by_dim[t, k, i] = centers_arr[t, i, k]
                norm2 += centers_arr[t, i, k] ** 2
            top = max(top, norm2)
        norms[t] = np.sqrt(top)


# ----------------------------------------------------------------------
# Feature map
# ----------------------------------------------------------------------
@njit(cache=True, fastmath=True)
def _encode_into(phi, x, centers_arr, radii, inne):
    """Write the code of *x* into *phi*: per partition, one-hot at the nearest
    reference (iNNE: only if within that reference's radius)."""
    n_est, n_c, d = centers_arr.shape
    for t in range(n_est):
        best_dist2 = np.inf
        best_j = 0
        for j in range(n_c):
            dist2 = 0.0
            for k in range(d):
                diff = x[k] - centers_arr[t, j, k]
                dist2 += diff * diff
            if dist2 < best_dist2:
                best_dist2 = dist2
                best_j = j
        if inne:
            r = radii[t, best_j]
            if best_dist2 > r * r:
                continue
        phi[t * n_c + best_j] = 1.0


@njit(cache=True, fastmath=True, parallel=True)
def _transform_batch(X, centers_arr, radii, inne):
    """Codes of all rows of *X*, computed in parallel; shape (n, L*psi)."""
    n_est, n_c, _ = centers_arr.shape
    embedding = np.zeros((X.shape[0], n_est * n_c))
    for s in prange(X.shape[0]):
        _encode_into(embedding[s], X[s], centers_arr, radii, inne)
    return embedding


# The functions below give the results of the dense computation (_encode_into and
# _best_cluster) from fewer operations. They compare values with a margin above
# their rounding errors; when a comparison is closer, the next more precise
# computation decides, and finally the dense one.
CLOSE = 1e-12  # relative margin in double precision
BLAS_DIM = 64  # from this dimension on, batches are encoded by matrix products
BLOCK = 32  # points whose distances are computed by one matrix product


@njit(cache=True, fastmath=True)
def _region_of(x, refs, radii, inne):
    """Region of *x* in one partition in double precision: the index of the
    reference, -1 for none, -2 if the choice is closer than rounding."""
    n_c, d = refs.shape
    dist2 = np.empty(n_c)
    for j in range(n_c):
        acc = 0.0
        for k in range(d):
            diff = x[k] - refs[j, k]
            acc += diff * diff
        dist2[j] = acc
    best_j = np.argmin(dist2)
    best = dist2[best_j]
    for j in range(n_c):
        if j != best_j and dist2[j] <= best * (1.0 + CLOSE):
            for k in range(d):  # equal references are no problem: the first one counts
                if refs[j, k] != refs[best_j, k]:
                    return -2
    if inne and best > 0.0:
        r2 = radii[best_j] ** 2
        if abs(best - r2) <= CLOSE * r2:
            return -2
        if best > r2:
            return -1
    return best_j


@njit(cache=True, fastmath=True)
def _dense_regions(x, centers_arr, radii, inne, out):
    """Regions of *x* taken from its dense code."""
    n_est, n_c, _ = centers_arr.shape
    phi = np.zeros(n_est * n_c)
    _encode_into(phi, x, centers_arr, radii, inne)
    for t in range(n_est):
        out[t] = -1
        for j in range(t * n_c, (t + 1) * n_c):
            if phi[j] != 0.0:
                out[t] = j


@njit(cache=True, fastmath=True)
def _regions_of(x, by_dim, norms, centers_arr, radii, inne, out):
    """Column of the nonzero entry of *x* in every partition, -1 for none.

    ``by_dim`` holds the references in single precision as (L, d, psi), so that
    the distances to all references of a partition are computed together;
    ``norms`` holds the largest norm of the references of every partition.
    """
    n_est, d, n_c = by_dim.shape
    dist2 = np.empty(n_c, dtype=np.float32)
    bits = dist2.view(np.int32)  # in the order of the distances, but faster to compare
    lowest = np.empty(1, dtype=np.int32)
    number = np.arange(n_c).astype(np.float32)
    zero, one = np.float32(0.0), np.float32(1.0)
    xs = np.empty(d, dtype=np.float32)
    norm = 0.0
    for k in range(d):
        xs[k] = x[k]
        norm += x[k] * x[k]
    norm = np.sqrt(norm)
    for t in range(n_est):
        dist2[:] = np.float32(0.0)
        for k in range(d):
            xk = xs[k]
            for j in range(n_c):
                diff = xk - by_dim[t, k, j]
                dist2[j] += diff * diff
        low = bits[0]
        for j in range(n_c):
            if bits[j] < low:
                low = bits[j]
        lowest[0] = low
        best = lowest.view(np.float32)[0]
        margin = 1e-6 * np.sqrt(best) * (norm + norms[t]) + 2.5e-7 * (d + 4) * best + 1e-12 * (norm + norms[t]) ** 2
        limit = np.float32(best + margin)
        near = where = zero
        for j in range(n_c):
            hit = one if dist2[j] <= limit else zero
            near += hit
            where += hit * number[j]
        best_j = int(where) if near == one else 0
        r2 = radii[t, best_j] ** 2 if inne else np.inf
        if near != one or (inne and abs(best - r2) <= margin):
            best_j = _region_of(x, centers_arr[t], radii[t] if inne else norms, inne)
            if best_j == -2:
                _dense_regions(x, centers_arr, radii, inne, out)
                return
            out[t] = -1 if best_j < 0 else t * n_c + best_j
        else:
            out[t] = -1 if inne and best > r2 else t * n_c + best_j


@njit(cache=True, parallel=True)
def _region_rows(X, by_dim, norms, centers_arr, radii, inne):
    """Regions of all rows of *X*, shape (n, L): the compact form of their codes."""
    out = np.empty((X.shape[0], by_dim.shape[0]), dtype=np.int32)
    for s in prange(X.shape[0]):
        _regions_of(X[s], by_dim, norms, centers_arr, radii, inne, out[s])
    return out


@njit(cache=True, fastmath=True, parallel=True)
def _region_batch(X, centers_arr, radii, inne):
    """``_region_rows`` for many dimensions.

    Uses |x - c|^2 = |x|^2 + |c|^2 - 2 x.c with one matrix product per block.
    """
    n_est, n_c, d = centers_arr.shape
    n = X.shape[0]
    refs = centers_arr.reshape(n_est * n_c, d)
    ref2 = np.empty(n_est * n_c)
    for c in range(n_est * n_c):
        acc = 0.0
        for k in range(d):
            acc += refs[c, k] * refs[c, k]
        ref2[c] = acc
    eps = 2e-15 * (d + 8)
    top = ref2.max()
    out = np.empty((n, n_est), dtype=np.int32)
    for b in prange((n + BLOCK - 1) // BLOCK):
        rows = X[b * BLOCK : min(n, (b + 1) * BLOCK)]
        dots = np.dot(rows, refs.T)
        for i in range(rows.shape[0]):
            s = b * BLOCK + i
            x2 = 0.0
            for k in range(d):
                x2 += rows[i, k] * rows[i, k]
            margin = eps * (x2 + top)
            for t in range(n_est):
                o = t * n_c
                best = np.inf
                for j in range(o, o + n_c):
                    best = min(best, ref2[j] - 2.0 * dots[i, j])
                near = 0
                best_j = -1
                for j in range(o, o + n_c):
                    near += ref2[j] - 2.0 * dots[i, j] <= best + margin
                for j in range(o, o + n_c):
                    if ref2[j] - 2.0 * dots[i, j] <= best + margin:
                        best_j = j - o
                        break
                r2 = radii[t, best_j] ** 2 if inne else np.inf
                if near != 1 or (inne and abs(best + x2 - r2) <= margin + CLOSE * r2):
                    best_j = _region_of(X[s], centers_arr[t], radii[t] if inne else ref2, inne)
                    if best_j == -2:
                        _dense_regions(X[s], centers_arr, radii, inne, out[s])
                        break
                    out[s, t] = -1 if best_j < 0 else o + best_j
                else:
                    out[s, t] = -1 if inne and best + x2 > r2 else o + best_j
    return out


@njit(cache=True)
def _codes_of(regions, dim):
    """The dense codes of points given by their regions."""
    out = np.zeros((regions.shape[0], dim))
    for i in range(regions.shape[0]):
        for c in regions[i]:
            if c >= 0:
                out[i, c] = 1.0
    return out


@njit(cache=True, fastmath=True)
def _most_similar(regions, kms_by_column):
    """Most similar cluster of every point, and whether each choice is clear."""
    n, n_clusters = regions.shape[0], kms_by_column.shape[1]
    labels = np.empty(n, dtype=np.int64)
    clear = np.ones(n, dtype=np.bool_)
    sims = np.empty(n_clusters)
    for i in range(n):
        sims[:] = 0.0
        for c in regions[i]:
            if c >= 0:
                row = kms_by_column[c]
                for k in range(n_clusters):
                    sims[k] += row[k]
        best = 0
        for k in range(1, n_clusters):
            if sims[k] > sims[best]:
                best = k
        labels[i] = best
        if sims[best] > 0.0:
            limit = sims[best] * (1.0 - CLOSE)
            for k in range(n_clusters):
                if k != best and sims[k] >= limit:
                    clear[i] = False
    return labels, clear


@lru_cache(maxsize=None)
def _sum_layout(dim):
    """Order in which numpy sums *dim* contiguous values (pairwise summation).

    Returns, per position, its accumulator; per leaf, the number of partial sums
    joined after it; and the number of accumulators per leaf (8 lanes, then the
    values left over).
    """
    leaves, joins = [], []

    def split(start, n):
        if n <= 128:
            leaves.append((start, n))
            joins.append(0)
            return
        half = n // 2 - (n // 2) % 8
        split(start, half)
        split(start + half, n - half)
        joins[-1] += 1

    split(0, dim)
    width = 8 + max(n % 8 for _, n in leaves)
    slot = np.empty(dim, dtype=np.int64)
    for i, (start, n) in enumerate(leaves):
        full = n - n % 8
        k = np.arange(n)
        slot[start : start + n] = i * width + np.where(k < full, k % 8, 8 + k - full)
    return slot, np.array(joins), width


@njit(cache=True)
def _region_dot(regions, rows, v, slot, joins, width):
    """Inner products of the codes of *rows* with the vector *v*.

    The values are added in the order of ``_sum_layout``, so the result equals
    ``(codes[rows] * v).sum(axis=1)`` to the last bit. Points with equal
    similarity are common, and rounding decides between them.
    """
    out = np.empty(len(rows))
    acc = np.empty(len(joins) * width)
    stack = np.empty(len(joins))
    for i in range(len(rows)):
        acc[:] = 0.0
        for c in regions[rows[i]]:
            if c >= 0:
                acc[slot[c]] += v[c]
        top = 0
        for j in range(len(joins)):
            a = acc[j * width : (j + 1) * width]
            s = ((a[0] + a[1]) + (a[2] + a[3])) + ((a[4] + a[5]) + (a[6] + a[7]))
            for k in range(8, width):
                s += a[k]
            stack[top] = s
            top += 1
            for _ in range(joins[j]):
                top -= 1
                stack[top - 1] += stack[top]
        out[i] = stack[0]
    return out


@njit(cache=True)
def _region_sum(regions, rows, dim):
    """Sum of the codes of *rows*."""
    out = np.zeros(dim)
    for i in rows:
        for c in regions[i]:
            if c >= 0:
                out[c] += 1.0
    return out


@njit(cache=True, fastmath=True, parallel=True)
def _zero_rows(feat):
    """Mask of all-zero rows (iNNE points covered by no cell)."""
    n, d = feat.shape
    zero_mask = np.zeros(n, dtype=np.bool_)
    for s in prange(n):
        norm_sq = 0.0
        for k in range(d):
            norm_sq += feat[s, k] * feat[s, k]
        if norm_sq < 1e-24:
            zero_mask[s] = True
    return zero_mask


# ----------------------------------------------------------------------
# Cluster-side kernels
# ----------------------------------------------------------------------
@njit(cache=True, fastmath=True)
def _update_km_inplace(km_row, phi_x, n):
    """Running kernel mean: km_row <- (n * km_row + phi_x) / (n + 1)."""
    inv = 1.0 / float(n + 1)
    for k in range(len(km_row)):
        km_row[k] = (n * km_row[k] + phi_x[k]) * inv


@njit(cache=True, fastmath=True)
def _best_cluster(kms_cache, phi_x, thresh_cache, floor, n_estimators):
    """Index of the most similar cluster whose similarity exceeds
    max(its threshold, floor); -1 if none qualifies."""
    n_clusters = kms_cache.shape[0]
    d = phi_x.shape[0]
    inv_n = 1.0 / float(n_estimators)
    best_idx = -1
    best_sim = -np.inf
    for i in range(n_clusters):
        s = 0.0
        for k in range(d):
            s += kms_cache[i, k] * phi_x[k]
        s *= inv_n
        t = thresh_cache[i] if thresh_cache[i] > floor else floor
        if s > t and s > best_sim:
            best_sim = s
            best_idx = i
    return best_idx


@njit(cache=True, fastmath=True)
def _transform_and_find(x, centers_arr, radii, inne, kms_cache, thresh_cache, floor, n_estimators):
    """Encode one point and find its cluster in a single JIT call.

    Returns (best_idx, phi) with best_idx = -2 for an uncovered iNNE point,
    -1 when no cluster passes its gate, otherwise the cluster index.
    """
    n_est, n_c, _ = centers_arr.shape
    phi = np.zeros(n_est * n_c)
    _encode_into(phi, x, centers_arr, radii, inne)
    if inne:
        norm_sq = 0.0
        for k in range(phi.shape[0]):
            norm_sq += phi[k] * phi[k]
        if norm_sq < 1e-24:
            return -2, phi
    return _best_cluster(kms_cache, phi, thresh_cache, floor, n_estimators), phi


@njit(cache=True, fastmath=True)
def _find_cluster(x, by_dim, norms, centers_arr, radii, inne, kms_cache, thresh_cache, floor, n_estimators,
                  sums, counts):
    """``_transform_and_find`` with one term per partition instead of L*psi terms.

    ``sums[c, i]`` counts the points of cluster i in region c, and ``counts[i]``
    its points, so that ``sums[:, i] / counts[i]`` is its mean. The point is
    counted in the cluster that it joins.
    """
    n_est, _, n_c = by_dim.shape
    regions = np.empty(n_est, dtype=np.int32)
    _regions_of(x, by_dim, norms, centers_arr, radii, inne, regions)
    phi = np.zeros(n_est * n_c)
    m = 0
    for t in range(n_est):
        if regions[t] >= 0:
            phi[regions[t]] = 1.0
            regions[m] = regions[t]
            m += 1
    if m == 0:
        return -2, phi
    inv_n = 1.0 / float(n_estimators)
    best_idx = -1
    best = second = unclear = -np.inf
    n_clusters = kms_cache.shape[0]
    total = np.zeros(n_clusters, dtype=np.int64)
    for t in range(m):
        row = sums[regions[t]]
        for i in range(n_clusters):
            total[i] += row[i]
    for i in range(n_clusters):
        s = total[i] / counts[i] * inv_n
        bound = thresh_cache[i] if thresh_cache[i] > floor else floor
        if abs(s - bound) <= CLOSE:
            unclear = max(unclear, s)
        elif s > bound:
            if s > best:
                second, best, best_idx = best, s, i
            elif s > second:
                second = s
    if max(second, unclear) >= best - CLOSE and max(second, unclear) > -np.inf:
        best_idx = _best_cluster(kms_cache, phi, thresh_cache, floor, n_estimators)
    if best_idx >= 0:
        for t in range(m):
            sums[regions[t], best_idx] += 1
        counts[best_idx] += 1
    return best_idx, phi


@njit(cache=True)
def _count_points(kms, counts, capacity):
    """The table ``sums`` of ``_find_cluster`` from the means, with free columns."""
    n_clusters, dim = kms.shape
    sums = np.zeros((dim, capacity), dtype=np.int32)
    for i in range(n_clusters):
        for c in range(dim):
            if kms[i, c] != 0.0:
                sums[c, i] = np.int32(np.rint(kms[i, c] * counts[i]))
    return sums


@njit(cache=True, fastmath=True)
def _otsu_threshold_jit(vals):
    """Otsu threshold of *vals* over 64 equal-width bins."""
    n_bins = 64
    vmin = np.inf
    vmax = -np.inf
    for v in vals:
        if v < vmin:
            vmin = v
        if v > vmax:
            vmax = v
    if vmax <= vmin:
        return (vmin + vmax) * 0.5
    n = len(vals)
    inv_n = 1.0 / float(n)
    step = (vmax - vmin) / float(n_bins - 1)
    best_t = vmin + step
    best_var = -1.0
    for b in range(1, n_bins - 1):
        t = vmin + b * step
        w0 = 0.0; m0 = 0.0; w1 = 0.0; m1 = 0.0
        for v in vals:
            if v < t:
                w0 += 1.0
                m0 += v
            else:
                w1 += 1.0
                m1 += v
        if w0 < 1e-9 or w1 < 1e-9:
            continue
        mu0 = m0 / w0
        mu1 = m1 / w1
        var = (w0 * inv_n) * (w1 * inv_n) * (mu0 - mu1) ** 2
        if var > best_var:
            best_var = var
            best_t = t
    return best_t


class OnlineIsolationKernel(TransformerMixin, BaseEstimator):
    """Online Isolation Kernel with continually renewed references.

    Each of ``n_estimators`` partitions holds ``max_samples`` (psi) references.
    The first psi observations fill every partition; afterwards each
    observation replaces a uniformly chosen reference of each partition with
    probability psi / min(n_seen, window_size).

    Parameters
    ----------
    n_estimators : int, default=100
        Number of partitions L.
    max_samples : int, default=8
        References per partition (psi).
    method : {'inne', 'voronoi'}, default='inne'
        ``'inne'`` (used in the paper): the region of a reference is the ball around
        it whose radius is the distance to the nearest other reference; a point
        belongs to its nearest reference if it lies in that ball, else to no region.
        ``'voronoi'``: every point belongs to its nearest reference.
    random_state : int, RandomState instance or None, default=None
    window_size : int or None, default=None
        Renewal horizon H; caps the denominator of the replacement probability.
    """

    def __init__(
        self,
        n_estimators=100,
        max_samples=8,
        method="inne",
        random_state=None,
        window_size=None,
    ):
        self.n_estimators = n_estimators
        self.max_samples = max_samples
        self.method = method
        self.random_state = random_state
        self.window_size = window_size
        self.n_instance = 0
        self.center_data = None  # per-partition reference lists while filling
        self.centers_arr_ = None  # (L, psi, d) once filled
        self._radii = None  # (L, psi) iNNE radii
        self._by_dim = self._norms = None  # see _regions_of; updated with the radii
        self._dirty = True  # references changed since the radii were computed
        self._changed_buf = np.zeros(n_estimators, dtype=np.bool_)
        self._rng = check_random_state(random_state)
        _seed_numba_rng(self._rng.randint(0, MAX_INT))

    @property
    def _inne(self):
        return self.method == "inne"

    def add_observation(self, x):
        """Renew the references with *x* (a flat float64 array)."""
        m = int(self.max_samples)
        if self.center_data is None:
            self.center_data = [[] for _ in range(self.n_estimators)]

        if self.n_instance < m:
            for lst in self.center_data:
                lst.append(x)
            self.n_instance += 1
            self._dirty = True
            if self.n_instance == m:
                self.centers_arr_ = np.asarray(self.center_data, dtype=np.float64)
                self.center_data = self.centers_arr_
            return self

        effective_n = self.n_instance
        if self.window_size is not None:
            effective_n = min(effective_n, self.window_size)
        if _reservoir_update(
            self.centers_arr_, self.n_estimators, m, effective_n + 1, x,
            self._changed_buf,
        ) and self._inne:
            self._dirty = True
        self.n_instance += 1
        return self

    def _ensure_radii(self):
        """(iNNE) Recompute all radii if any reference changed."""
        if not self._inne or not self._dirty:
            return
        # One partition at a time: all differences at once need L * psi^2 * d values.
        self._radii = np.empty(self.centers_arr_.shape[:2])
        for t, c in enumerate(self.centers_arr_):
            diff = c[:, None, :] - c[None, :, :]
            d2 = np.einsum("ijk,ijk->ij", diff, diff)
            np.fill_diagonal(d2, np.inf)
            self._radii[t] = np.sqrt(d2.min(axis=1))
        self._by_dim = self.centers_arr_.transpose(0, 2, 1).astype(np.float32, order="C")
        self._norms = np.sqrt((self.centers_arr_ ** 2).sum(axis=2).max(axis=1))
        self._dirty = False
        self._changed_buf[:] = False

    def update_radii(self):
        """(iNNE) Bring the radii up to date, recomputing only the partitions
        whose references changed since the last update."""
        if not self._inne or not self._dirty:
            return
        if self._radii is None:
            self._ensure_radii()
            return
        _update_partitions(self.centers_arr_, self._radii, self._changed_buf, self._by_dim, self._norms)
        self._dirty = False
        self._changed_buf[:] = False

    def radii_or_placeholder(self):
        """Radii for the JIT kernels (an empty placeholder for Voronoi)."""
        return self._radii if self._inne else NO_RADII

    def regions(self, X):
        """Compact codes of *X*: region per partition, shape (n_samples, L)."""
        self._ensure_radii()
        X = np.ascontiguousarray(X, dtype=np.float64)
        if self._inne and X.shape[1] < BLAS_DIM:
            return _region_rows(X, self._by_dim, self._norms, self.centers_arr_, self._radii, True)
        return _region_batch(X, self.centers_arr_, self.radii_or_placeholder(), self._inne)

    def transform(self, X):
        """Codes of *X*, shape (n_samples, L*psi)."""
        X = np.asarray(X, dtype=np.float64)
        if X.ndim != 2:
            X = check_array(X)
        if self.centers_arr_ is not None:
            return _codes_of(self.regions(X), self.centers_arr_.shape[0] * self.centers_arr_.shape[1])
        centers = np.array(self.center_data, dtype=float)
        self._ensure_radii()
        return _transform_batch(X, centers, self.radii_or_placeholder(), self._inne)
