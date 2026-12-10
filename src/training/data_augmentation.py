"""Reusable class-proportional sampling and Gaussian signal augmentation."""
import numpy as np


def sample_source_indices(y, ratio, seed, rng=None):
    """Class-proportional source sampling shared by eager and streaming loaders."""
    if not np.isfinite(ratio) or ratio < 0:
        raise ValueError('Ratio must be finite and nonnegative')
    rng = np.random.default_rng(seed) if rng is None else rng
    n = round(len(y) * ratio)
    classes, counts = np.unique(y, return_counts=True)
    quotas = counts * n / len(y)
    allocated = np.floor(quotas).astype(int)
    allocated[np.argsort(-(quotas - allocated), kind='stable')[:n-allocated.sum()]] += 1
    indices = np.concatenate([rng.choice(np.flatnonzero(y == c), size=k, replace=True)
                              for c, k in zip(classes, allocated)]).astype(int)
    rng.shuffle(indices)
    return indices


def augment_gaussian(X, y, ratio=0.1, noise_strength=0.01, seed=42):
    """Append class-proportional noisy copies; scale from original training channels.

    Inputs are normalized [trial, channel, time] signals. No input is mutated.
    Returns signals, labels, and provenance including source row indices.
    """
    if X.ndim != 3 or len(X) != len(y) or not len(X):
        raise ValueError('Expected nonempty aligned [N,C,T] signals and labels')
    if not np.isfinite(ratio) or ratio < 0 or not np.isfinite(noise_strength) or noise_strength < 0:
        raise ValueError('Ratio and noise strength must be finite and nonnegative')
    rng = np.random.default_rng(seed)
    indices = sample_source_indices(y, ratio, seed, rng=rng)
    n = len(indices)
    scale = X.std(axis=(0, 2), keepdims=True)
    copies = (X[indices] + rng.normal(size=X[indices].shape) * scale * noise_strength).astype(X.dtype)
    record = dict(ratio=ratio, noise_strength=noise_strength, seed=seed,
                  original_count=len(y), synthetic_count=n, source_indices=indices.tolist(),
                  channel_noise_std=(scale.ravel()*noise_strength).tolist())
    return np.concatenate([X, copies]), np.concatenate([y, y[indices]]), record

