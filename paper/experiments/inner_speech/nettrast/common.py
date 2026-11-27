"""
NetTraST (Gallo & Corchs, IJCNN 2024, reported 40.8%), as in the authors' released
notebook (github.com/ignaziogallo/gallo-IJCNN2024 @025805c9): inner-speech trials at
1024 Hz, unfiltered (all trials, EMG-flagged ones kept, as the notebook), scaled by
1000; per subject an unstratified 80/20 train/test split (random_state=1); every
training trial cropped to a 1 s window starting uniformly in [1.5, 2.5] s, redrawn
every epoch; test window [2.5, 3.5) s; times counted from the first sample of the
epoch (-0.5 s), as the notebook indexes them. Adam (lr 1e-3), batch 128,
cross-entropy, up to 1000 epochs, stop when the selection accuracy has not improved
for more than 300 epochs (as the notebook). The notebook sets no seed; --seed here. Network: the engine's NetTraSTArchitecture, a reimplementation
from the paper's text with the notebook's sizes (no positional encoding). It is not
the notebook's class, which attends across the trials of a minibatch (its
TransformerEncoderLayers are not batch_first), embeds T2 over the 1024 time samples
and has an RReLU in its head (about 17.8M parameters against 4.0M here).
Subject 3 has 180 inner-speech trials here: the derivative applies the dataset
authors' relabelling of 40 session-1 trials as visualised; the notebook's has 220.

Data: the unfiltered derivative at 1024 Hz built by the engine's
scripts/build_inner_speech_raw_derivative.py --decim 1.
"""
from __future__ import annotations

import pickle
import time
from pathlib import Path
from typing import Dict, List, Tuple

import os

import mne
import numpy as np
import torch
import torch.nn as nn

from notebook_model import NotebookNetTraST
from src.models.nn.architectures.nettrast_architecture import NetTraSTArchitecture

DATA_PATH: Path = Path(os.environ['DATASET_INNER_SPEECH_PATH'] + '_raw_1024')   # the engine's 'unfiltered_1024' derivative
SUBJECTS: Tuple[int, ...] = tuple(range(1, 11))
SESSIONS: Tuple[int, ...] = (1, 2, 3)
INNER_SPEECH: int = 1
FS: float = 1024.0
EPOCH_TMIN: float = -0.5
N_SAMPLES: int = 4609
SEED: int = 1
BATCH_SIZE: int = 128
PATIENCE: int = 300
MAX_EPOCHS: int = 1000
SCALE: float = 1000.0
T_START, T_END, T_WIN = 1.5, 3.5, 1.0
WINDOW: int = int(round(T_WIN * FS))
TEST_START: int = int(round((T_START + T_WIN) * FS))
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def load_subject(subject: int) -> Tuple[np.ndarray, np.ndarray]:
    """All inner-speech trials of a subject, whole epochs (-0.5 to 4.0 s), labels 0-3."""
    X_all: List[np.ndarray] = []
    y_all: List[np.ndarray] = []
    for session in SESSIONS:
        base = DATA_PATH / f'sub-{subject:02d}' / f'ses-0{session}' / f'sub-{subject:02d}_ses-0{session}'
        epochs = mne.read_epochs(f'{base}_eeg-epo.fif', preload=True, verbose=False)
        with open(f'{base}_events.dat', 'rb') as f:
            events: np.ndarray = pickle.load(f)
        mask = events[:, 2] == INNER_SPEECH
        assert epochs.info['sfreq'] == FS and np.isclose(epochs.tmin, EPOCH_TMIN)
        X_all.append(epochs.get_data(picks='eeg')[mask].astype(np.float32))
        y_all.append(events[mask, 1].astype(np.int64))
    X = np.concatenate(X_all)
    assert X.shape[2] == N_SAMPLES, X.shape
    return np.ascontiguousarray(X * SCALE), np.concatenate(y_all)


class RandomCrops(torch.utils.data.Dataset):
    def __init__(self, X: np.ndarray, y: np.ndarray) -> None:
        self.X, self.y = X, y

    def __len__(self) -> int:
        return len(self.X)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        start = int(round(np.random.uniform(T_START, T_END - T_WIN) * FS))
        return torch.from_numpy(self.X[idx, :, start:start + WINDOW]), int(self.y[idx])


def fixed_window(X: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(np.ascontiguousarray(X[:, :, TEST_START:TEST_START + WINDOW]))


def accuracy(model: nn.Module, X: torch.Tensor, y: np.ndarray) -> float:
    model.eval()
    with torch.no_grad():
        preds = torch.cat([model(X[i:i + BATCH_SIZE].to(DEVICE)).argmax(dim=1).cpu() for i in range(0, len(X), BATCH_SIZE)])
    return float((preds.numpy() == y).mean())


NETWORKS: Tuple[str, ...] = ('engine', 'notebook')


def network(name: str, n_channels: int) -> nn.Module:
    """'engine': NetTraSTArchitecture (a reimplementation from the paper's text); 'notebook': the authors' class."""
    if name == 'notebook':
        return NotebookNetTraST()
    return NetTraSTArchitecture(
        n_channels=n_channels, n_times=WINDOW, n_classes=4, n_kernels=128, kernel_size=3, n_heads=4, ff_scale=2,
        branch_layers=3, fusion_layers=5, linear_dim=128, dropout=0.1, positional_encoding=False,
    )


def train(X_train: np.ndarray, y_train: np.ndarray, X_select: np.ndarray, y_select: np.ndarray,
          X_test: np.ndarray, y_test: np.ndarray, network_name: str = 'engine', seed: int = SEED) -> Dict[str, float]:
    """
    Trains on X_train; after every epoch scores the fixed window of X_select (which
    chooses the epoch and stops training) and of X_test. Returns the test accuracy at
    the epoch of best selection accuracy (the first one, on ties).
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    loader = torch.utils.data.DataLoader(RandomCrops(X_train, y_train), batch_size=BATCH_SIZE, shuffle=True)
    select, test = fixed_window(X_select), fixed_window(X_test)
    model = network(network_name, X_train.shape[1]).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters())
    criterion = nn.CrossEntropyLoss()
    best: Dict[str, float] = {'select': -1.0, 'test': 0.0, 'epoch': 0}
    since_best, started = 0, time.time()
    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        for xb, yb in loader:
            optimizer.zero_grad()
            criterion(model(xb.to(DEVICE)), yb.to(DEVICE)).backward()
            optimizer.step()
        select_acc, test_acc = accuracy(model, select, y_select), accuracy(model, test, y_test)
        if select_acc > best['select']:
            best, since_best = {'select': select_acc, 'test': test_acc, 'epoch': epoch}, 0
        else:
            since_best += 1
            if since_best > PATIENCE:
                break
    return {**best, 'epochs': epoch, 'seconds': time.time() - started}
