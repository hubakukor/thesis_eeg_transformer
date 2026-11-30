"""Align cached EEG arrays in memory for a transfer experiment."""

from fractions import Fraction
import numpy as np
from scipy.signal import resample_poly


# Original GDF header order, mapped using the BNCI 001-2014 montage order.
BCI_GDF = (
    "Fz", "0", "1", "2", "3", "4", "5", "C3", "6", "Cz", "7", "C4", "8",
    "9", "10", "11", "12", "13", "14", "Pz", "15", "16",
)
BCI_MONTAGE = (
    "Fz", "FC3", "FC1", "FCz", "FC2", "FC4", "C5", "C3", "C1", "Cz", "C2",
    "C4", "C6", "CP3", "CP1", "CPz", "CP2", "CP4", "P1", "Pz", "P2", "POz",
)


def electrode_names(dataset, names):
    cleaned = [name.strip().lower().replace(".", "").removeprefix("eeg-") for name in names]
    if dataset == "bci" and any(name.isdecimal() for name in cleaned):
        mapping = dict(zip(map(str.lower, BCI_GDF), map(str.lower, BCI_MONTAGE)))
        if set(cleaned) != mapping.keys() or len(cleaned) != len(mapping):
            raise ValueError("Unrecognized BCI GDF channel layout")
        cleaned = [mapping[name] for name in cleaned]
    if len(set(cleaned)) != len(cleaned):
        raise ValueError("Duplicate electrode names after standardization")
    return cleaned


def align_trials(X, names, rate, plan):
    indices = [names.index(name) for name in plan["channels"]]
    ratio = Fraction(str(plan["sampling_rate"])) / Fraction(str(rate))
    count = plan["samples"]
    aligned = np.empty((len(X), len(indices), count), dtype=np.float32)
    for start in range(0, len(X), 128):
        batch = X[start:start + 128, indices, :]
        if ratio != 1:
            batch = resample_poly(batch, ratio.numerator, ratio.denominator, axis=-1)
        if batch.shape[-1] < count:
            raise ValueError("The common trial window exceeds the resampled trial length")
        aligned[start:start + len(batch)] = batch[..., :count]
    return aligned
