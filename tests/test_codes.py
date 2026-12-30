# Copyright 2026 The DISKS authors
# SPDX-License-Identifier: Apache-2.0
"""Feature vectors of the kernel: raw 0/1 codes, and points that fall into no region."""
import numpy as np

from disks.kernel import _transform_and_find, _transform_batch, _zero_rows


def test_zero_rows_keeps_raw_codes():
    """Coverage must affect similarity instead of being row-normalized away."""
    feat = np.array(
        [
            [1.0, 0.0, 1.0, 0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        ]
    )
    original = feat.copy()

    zero_mask = _zero_rows(feat)

    np.testing.assert_array_equal(feat, original)
    np.testing.assert_array_equal(zero_mask, [False, False, True])
    assert feat[0] @ feat[1] / 3.0 == 1.0 / 3.0


def test_batch_and_fused_inne_keep_the_same_raw_code():
    centers = np.array([[[0.0], [2.0]], [[10.0], [12.0]], [[0.0], [4.0]]])
    radii = np.array([[2.0, 2.0], [2.0, 2.0], [4.0, 4.0]])
    x = np.array([0.0])

    batch_phi = _transform_batch(x[None, :], centers, radii, True)[0]
    idx, fused_phi = _transform_and_find(
        x, centers, radii, True, batch_phi[None, :], np.array([0.0]), 0.0, 3
    )

    np.testing.assert_array_equal(fused_phi, batch_phi)
    assert not _zero_rows(batch_phi[None, :])[0]
    assert np.count_nonzero(fused_phi) == 2
    assert idx == 0
    assert fused_phi @ batch_phi / 3.0 == 2.0 / 3.0


def test_uncovered_inne_point_is_flagged():
    centers = np.array([[[0.0], [2.0]]])
    radii = np.array([[0.5, 0.5]])
    idx, phi = _transform_and_find(
        np.array([1.0]), centers, radii, True, np.zeros((1, 2)), np.zeros(1), 0.0, 1
    )
    assert idx == -2 and not phi.any()
