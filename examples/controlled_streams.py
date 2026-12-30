# Copyright 2026 The DISKS authors
# SPDX-License-Identifier: Apache-2.0
"""DISKS on the five controlled streams of the paper: ARI, NMI and ACC, mean and standard deviation over five seeds.

    python examples/controlled_streams.py

Every seed draws a new stream. Each stream is read once, in windows of 100 points; after each window, DISKS runs its
maintenance phase and labels the points of the window. The scores are averages over the windows.
"""
import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

from disks import DISKS

WINDOW = 100


def draw(rng, *groups):
    """One batch in random order; a group is (centre, number of points, label, standard deviation)."""
    X = np.vstack([rng.standard_normal((n, 2)) * sd + np.array(c, dtype=float) for c, n, _, sd in groups])
    y = np.concatenate([np.full(n, label) for _, n, label, _ in groups])
    order = rng.permutation(len(X))
    return X[order], y[order]


def stream(name, seed):
    """Points in [0, 1] and true clusters of a controlled stream, in their order of arrival."""
    rng = np.random.default_rng(seed)
    if name == "Sudden_drift":  # a third cluster appears in one step
        a, b = ((0, 0), 80, 0, .7), ((3, 3), 80, 1, .7)
        batches = [(a, b), (a, b, ((0, 5), 40, 2, .7))]
    elif name == "Multi_drift":  # two clusters appear at different times
        a, b = ((0, 0), 60, 0, .7), ((4, 0), 60, 1, .7)
        c, d = (lambda n: ((2, 4), n, 2, .7)), (lambda n: ((-3, 2), n, 3, .7))
        batches = [(a, b), (a, b, c(3)), (a, b, c(5), d(3)), (a, b, c(8), d(8)), (a, b, c(60), d(60))]
    elif name == "Disappear_drift":  # the third cluster disappears
        a, b, c = ((0, 0), 80, 0, .4), ((8, 0), 80, 1, .4), ((0, 8), 80, 2, .4)
        batches = [(a, b, c), (a, b, c), (a, b), (a, b)]
    elif name == "Gradual_drift":  # the third cluster grows from 3 to 80 points
        a, b = ((0, 0), 80, 0, .7), ((3, 3), 80, 1, .7)
        batches = [(a, b)] + [(a, b, ((6, 0), n, 2, .7)) for n in (3, 5, 10, 80)]
    elif name == "Reappear_drift":  # a cluster disappears twice and returns with 15 points
        a, b, c = (lambda n: ((0, 0), n, 0, .8)), ((4, 0), 80, 1, .8), ((0, 4), 80, 2, .8)
        batches = [(a(100), ((4, 0), 100, 1, .8), ((0, 4), 100, 2, .8))]
        batches += [(a(n), b, c) if n else (b, c) for n in (80, 0, 15, 40, 80, 0, 0, 15, 80)]
    X, y = map(np.concatenate, zip(*[draw(rng, *b) for b in batches]))
    return (X - X.min(0)) / (X.max(0) - X.min(0)), y


def accuracy(y, labels):
    """Share of correct points under the best one-to-one matching of clusters; label -1 counts as an error."""
    true, pred = np.unique(y), np.unique(labels[labels >= 0])
    table = np.array([[np.sum((y == t) & (labels == p)) for p in pred] for t in true])
    return table[linear_sum_assignment(-table)].sum() / len(y) if len(pred) else 0.0


def run(X, y, window, psi, tau, seed):
    """Mean ARI, NMI and ACC of DISKS over the windows of a stream."""
    model = DISKS(max_samples=psi, tau_fraction=tau, window_size=window, n_samples_init=window, random_state=seed)
    scores = []
    for s in range(0, len(X), window):
        Xw, yw = X[s : s + window], y[s : s + window]
        if len(Xw) < window // 2:  # a short last window is not scored
            break
        for x in Xw:
            model.learn_one(x)
        model.maintain()
        labels = model.predict_many(Xw)
        scores.append((adjusted_rand_score(yw, labels), normalized_mutual_info_score(yw, labels), accuracy(yw, labels)))
    return np.mean(scores, axis=0)


# psi and the rule for tau, selected in the paper
SETTINGS = {"Sudden_drift": (4, .9), "Multi_drift": (4, .6), "Disappear_drift": (4, "auto"),
            "Gradual_drift": (4, .6), "Reappear_drift": (4, "auto")}

if __name__ == "__main__":
    print(f"{'stream':16s} {'ARI':>11s} {'NMI':>11s} {'ACC':>11s}")
    means = []
    for name, (psi, tau) in SETTINGS.items():
        r = np.array([run(*stream(name, seed), WINDOW, psi, tau, seed) for seed in range(5)])
        means.append(r.mean(0))
        print(f"{name:16s} " + " ".join(f"{m:.2f} ± {s:.2f}" for m, s in zip(r.mean(0), r.std(0))))
    print(f"{'average':16s} " + " ".join(f"{m:<11.2f}" for m in np.mean(means, 0)))
