"""Fixed BCI development protocol, independent of model initialization seed."""
import numpy as np

TRAIN = ('A04', 'A05', 'A06', 'A07', 'A09')
VALIDATION = ('A01', 'A03')
TEST = ('A02', 'A08')


def fixed_partitions(metadata, validation_only):
    groups = (TRAIN, VALIDATION, () if validation_only else TEST)
    indices = tuple(np.array([i for i, row in enumerate(metadata) if row['subject'] in group], dtype=int)
                    for group in groups)
    if not len(indices[0]) or not len(indices[1]) or (not validation_only and not len(indices[2])):
        raise ValueError('Selected trials do not cover the fixed BCI partitions')
    return indices
