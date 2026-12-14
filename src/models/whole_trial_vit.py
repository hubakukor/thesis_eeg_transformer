"""Whole-trial Para2024 band-power chessboards and spatial attention."""
import numpy as np
import torch
from torch import nn
from scipy.signal import butter, sosfiltfilt
from src.training.transfer_alignment import electrode_names

# Approximate anterior-to-posterior, subject-left-to-right layout. One blank.
_ROWS = (
    'fp1 af7 af3 afz af4 af8 fp2 -',
    'f7 f5 f3 f1 fz f2 f4 f6',
    'ft9 ft7 fc5 fc3 fc1 fcz fc2 f8',
    't7 c5 c3 c1 cz fc4 fc6 ft8',
    'tp9 tp7 cp5 cp3 c2 c4 c6 t8',
    'p7 p5 p3 cp1 cpz cp2 cp4 ft10',
    'po7 po3 p1 pz p2 p4 cp6 tp10',
    'o1 oz o2 po4 po8 p6 p8 tp8',
)
PARA_GRID = {name: (r, c) for r, row in enumerate(_ROWS)
             for c, name in enumerate(row.split()) if name != '-'}
MASK = np.zeros((8, 8), dtype=bool)
for r, c in PARA_GRID.values():
    MASK[r, c] = True
MASK = MASK.repeat(4, 0).repeat(4, 1)


def whole_trial_images(X, channels, sampling_rate):
    """Return [trial, band, 32, 32], using every sample of each trial."""
    names = electrode_names('par2024', channels)
    if len(names) != 63 or set(names) != set(PARA_GRID):
        raise ValueError('Expected the 63 Para2024 EEG electrodes')
    if X.ndim != 3 or X.shape[1] != len(names) or not np.isfinite(X).all():
        raise ValueError('Expected finite EEG [trials, channels, samples]')
    if sampling_rate <= 60 or X.shape[-1] < 32:
        raise ValueError('Need sampling rate >60 Hz and at least 32 samples')
    grid = np.zeros((len(X), 2, 8, 8), dtype=np.float32)
    for band, limits in enumerate(((8, 13), (13, 30))):
        sos = butter(4, limits, btype='bandpass', fs=sampling_rate, output='sos')
        for trial, signal in enumerate(X):
            filtered = sosfiltfilt(sos, signal, axis=-1)
            power = np.log(np.maximum(np.mean(filtered**2, axis=-1), 1e-20))
            for i, name in enumerate(names):
                r, c = PARA_GRID[name]
                grid[trial, band, r, c] = power[i]
    return grid.repeat(4, -2).repeat(4, -1)


def normalize_images(train, *others):
    values = train[..., MASK]
    mean = values.mean(axis=(0, 2), dtype=np.float64).astype(np.float32).reshape(1, 2, 1, 1)
    std = np.maximum(values.std(axis=(0, 2), dtype=np.float64).astype(np.float32), 1e-6).reshape(1, 2, 1, 1)
    for array in (train, *others):
        array -= mean
        array /= std
        array[..., ~MASK] = 0
    return mean, std


class WholeTrialViT(nn.Module):
    def __init__(self, num_classes, d_model=32, nhead=4, num_encoder_layers=1, dropout=.1, occupied=None):
        super().__init__()
        self.patch = nn.Conv2d(2, d_model, 4, stride=4)
        occupied = [r*8+c for r,c in PARA_GRID.values()] if occupied is None else list(occupied)
        if not occupied or len(set(occupied)) != len(occupied) or any(i < 0 or i >= 64 for i in occupied):
            raise ValueError('Occupied cells must be unique indices in an 8x8 grid')
        self.register_buffer('occupied', torch.tensor(occupied, dtype=torch.long))
        self.position = nn.Parameter(torch.randn(1, len(occupied), d_model)*.02)
        layer = nn.TransformerEncoderLayer(d_model, nhead, 4*d_model, dropout,
            activation='gelu', batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, num_encoder_layers)
        self.head = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, num_classes))

    def forward(self, x):
        tokens = self.patch(x).flatten(2).transpose(1, 2)[:, self.occupied]
        return self.head(self.encoder(tokens + self.position).mean(1))


class WholeTrialSpatialViT(WholeTrialViT):
    """This is the best performing model on the b global database"""
    def __init__(self, num_classes, d_model=32, nhead=4, num_encoder_layers=1, dropout=.1, occupied=None, head_activation='gelu'):
        super().__init__(num_classes, d_model, nhead, num_encoder_layers, dropout, occupied)
        if head_activation not in ('gelu', 'leaky_relu'):
            raise ValueError('Unknown head activation')
        activation = nn.GELU() if head_activation == 'gelu' else nn.LeakyReLU(.1)
        self.patch = nn.Sequential(nn.AvgPool2d(4), nn.Conv2d(2, d_model, 1))
        self.head = nn.Sequential(nn.LayerNorm(d_model), nn.Flatten(),
            nn.Linear(len(self.occupied)*d_model, d_model), activation, nn.Dropout(dropout),
            nn.Linear(d_model, num_classes))

    def forward(self, x):
        tokens = self.patch(x).flatten(2).transpose(1, 2)[:, self.occupied]
        return self.head(self.encoder(tokens + self.position))
