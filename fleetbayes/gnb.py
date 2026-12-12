"""Gaussian Naive Bayes expressed through additive sufficient statistics.

All distributed state is a (count, sum, sumsq) triple per class and feature.
Triples add exactly, so merging per-boat contributions in any order produces
the same statistics as a single centralized fit (up to floating point
associativity, which stays far below the 5e-4 console tolerance).
"""

import numpy as np

EPS = 1e-9
VAR_FLOOR = 1e-6


def empty_stats(n_classes, n_features):
    return [
        np.zeros(n_classes, dtype=np.float64),
        np.zeros((n_classes, n_features), dtype=np.float64),
        np.zeros((n_classes, n_features), dtype=np.float64),
    ]


def accumulate(stats, x, y, n_classes):
    """Add a batch (x, y) into a stats triple and return it."""
    count, sum_, sumsq = stats
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.int64)
    cls_idx = np.arange(n_classes)
    mask = y[:, None] == cls_idx[None, :]          # (n, k)
    count += mask.sum(axis=0).astype(np.float64)
    sum_ += mask.T @ x
    sumsq += mask.T @ (x * x)
    return stats


def merge(dst, src):
    """Merge stats triple ``src`` into ``dst`` and return ``dst``."""
    dst[0] += src[0]
    dst[1] += src[1]
    dst[2] += src[2]
    return dst


def stats_from_batches(batches, n_classes, n_features):
    """Centralized reference: accumulate every (x, y) batch in one pass."""
    stats = empty_stats(n_classes, n_features)
    for x, y in batches:
        if len(y) == 0:
            continue
        accumulate(stats, x, y, n_classes)
    return stats


def params(stats, n_classes, n_features, pseudo_count=1.0):
    """Return (mean, variance, prior) for GNB with a symmetric Dirichlet prior."""
    count, sum_, sumsq = stats
    eff_count = count + pseudo_count
    mean = sum_ / eff_count[:, None]
    var = sumsq / eff_count[:, None] - mean ** 2
    var = np.maximum(var, VAR_FLOOR)
    prior = eff_count / eff_count.sum()
    return mean, var, prior


def log_joint(x, mean, var, prior):
    """Unnormalized log posterior log p(c) + log p(x|c), shape (n, k)."""
    x = np.asarray(x, dtype=np.float64)
    log_prior = np.log(prior + EPS)
    log_lik = (
        -0.5 * np.log(2.0 * np.pi * var)[None, :, :]
        - 0.5 * ((x[:, None, :] - mean[None, :, :]) ** 2) / var[None, :, :]
    ).sum(axis=2)
    return log_prior[None, :] + log_lik


def predict_proba(x, mean, var, prior):
    logp = log_joint(x, mean, var, prior)
    logp -= logp.max(axis=1, keepdims=True)
    p = np.exp(logp)
    return p / p.sum(axis=1, keepdims=True)
