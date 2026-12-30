# DISKS

DISKS clusters evolving data streams without the number of clusters. It describes every cluster by its kernel mean under
the **Online Isolation Kernel (OIK)**, a kernel that is updated with every point, and by a small sample of its points. This
is the implementation for the paper *Clusters as Distributions: Clustering Evolving Data Streams*.

## Installation

Python 3.11 or newer:

```bash
pip install .
```

## Usage

```python
import numpy as np
from disks import DISKS

rng = np.random.default_rng(0)
centres = np.array([[0.2, 0.2], [0.8, 0.3], [0.5, 0.8]])
X = centres[rng.integers(0, 3, 5000)] + 0.04 * rng.standard_normal((5000, 2))   # features in [0, 1]

model = DISKS(max_samples=8, tau_fraction=0.7, window_size=1000, n_samples_init=1000, random_state=0)
for window in np.split(X, 5):
    for x in window:
        model.learn_one(x)              # online phase: update the kernel, join or start a cluster
    model.maintain()                    # maintenance phase: recompute, merge, mark established clusters
    labels = model.predict_many(window)

print(np.unique(labels))                # [0 1 2]
```

Scale the features to [0, 1]. The first `n_samples_init` points are clustered together. The first call compiles the
numerical functions, which takes some seconds. A larger `max_samples` gives smaller regions of the kernel and usually more
clusters.

## Parameters

| Paper | Argument | Used in the paper |
|---|---|---|
| $L$, number of partitions | `n_estimators` | 100 (default) |
| $\psi$, reference points per partition | `max_samples` | selected from 4, 8, 16, 32, 64 |
| $H$, horizon of the kernel, also the number of points for the initialization | `window_size` and `n_samples_init` | size of a window |
| $\alpha$, or Otsu's method, for the lower bound $\tau_t$ of the thresholds | `tau_fraction` (a number or `"auto"`) | selected from 0.3, 0.5, 0.6, 0.7, 0.9, Otsu |
| $m$, points of an established cluster | `min_cluster_size` | 3 (default) |
| $T$, maintenance interval | call `maintain()` after every $T$ points | size of a window |
| $B$, sample size; $\beta$, fraction of the cohesion | `SAMPLE_SIZE`, `BETA` in `disks/clusters.py` | 50; 0.6 |

Selected settings for the long streams of the paper:

| Stream | Window | `max_samples` | `tau_fraction` |
|---|---|---|---|
| HAR | 1000 | 16 | 0.5 |
| GasDrift | 1000 | 32 | 0.7 |
| ODS | 5000 | 32 | 0.9 |
| PAMAP2 | 5000 | 16 | 0.5 |
| EDS | 5000 | 32 | 0.5 |
| EDS_ODS | 5000 | 64 | 0.3 |
| INSECTS | 5000 | 32 | 0.3 |
| Sensor | 5000 | 64 | `"auto"` |

The settings for the controlled streams are in the example below. This repository contains no data.

## Reproducing the results on the controlled streams

```bash
python examples/controlled_streams.py
```

This draws the five controlled streams of the paper with five seeds each and prints ARI, NMI and ACC of DISKS. It takes
less than a minute.

## Files

```
disks/kernel.py       Online Isolation Kernel and compiled functions
disks/clusters.py     description of a cluster: kernel mean, number of points, sample, threshold
disks/clustering.py   DISKS: initialization, online phase, maintenance phase, prediction
examples/             controlled streams of the paper
tests/                unit tests (pip install ".[test]", then pytest)
```

## License

Apache License 2.0, see [LICENSE](LICENSE).
