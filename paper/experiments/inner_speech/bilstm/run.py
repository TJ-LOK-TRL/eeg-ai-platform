"""
BiLSTM (Gasparini, Cazzaniga & Saibene 2022, reported 36.1%). No code is public and
the network's sizes were tuned "by a trial and error process" and are not reported.
This runs the paper's protocol as far as it is given, over a grid of 8 plausible
sizes (hidden 64/128 x layers 1/2 x dense 32/64), for two tasks:

  inner   : inner-speech trials only, as the paper's text says;
  pooled  : the four words over all three conditions (pronounced, inner, visualised),
            which the paper's per-subject accuracies imply (each is k/N with N the
            subject's trial count over the three conditions).

Data: the dataset authors' derivative (0.5-100 Hz, 256 Hz), the 2.5 s action interval
(0.5-3.0 s after the cue), all trials kept (the paper's counts include the EMG-flagged
ones). Normalisation (the paper states none): 'trial' z-scores each trial per channel
and clips to [-5, 5]; 'train' standardises each channel with the mean and std of the
training trials of the fold, which keeps the differences in amplitude between trials
(e.g. the muscle activity of pronounced speech). Network: a (stacked)
bidirectional LSTM whose output is the last layer's final forward state joined with
its final backward state, then two dense ReLU layers with dropout 0.3 and a linear
output (softmax in the loss). Training: SGD (lr 0.01, momentum 0.9, weight decay
1e-4), batch 64, up to 400 epochs, early stopping (patience 50) on the validation
loss of 10% of the training folds, best weights kept. Evaluation: per subject,
stratified 4-fold CV (seed 42); a subject's accuracy is the mean over its folds.
The seed draws the folds, the validation trials, the initial weights and the order of the
batches. --seed repeats the grid with another (default 42; another seed writes its own
file, e.g. grid_seed43.json).

The network is written here in PyTorch, not taken from the engine (whose RNNBlock
is not bidirectional at the output; see run_engine_rnnblock.py).

    python paper/experiments/inner_speech/bilstm/run.py [--normalisation trial|train] [--tasks inner pooled] [--seed N]
"""
from __future__ import annotations

import argparse
import copy
import json
import time
from itertools import product
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
from joblib import Parallel, delayed
from sklearn.model_selection import StratifiedKFold, train_test_split

from inner_speech.trials import subject_trials
from provenance import engine_commit

RESULTS: Path = Path(__file__).parent / 'results'
SUBJECTS: Tuple[int, ...] = tuple(range(1, 11))
TASKS: Dict[str, Tuple[int, ...]] = {'inner': (1,), 'pooled': (0, 1, 2)}
SIZES: List[Dict[str, int]] = [{'hidden_size': h, 'num_layers': n, 'dense_size': d} for h, n, d in product((64, 128), (1, 2), (32, 64))]
TMIN, TMAX = 0.5, 3.0
SEED: int = 42
N_FOLDS: int = 4
VALIDATION: float = 0.1
EPOCHS, PATIENCE, BATCH = 400, 50, 64
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

Json = Dict[str, Any]


class BiLSTM(nn.Module):
    def __init__(self, n_channels: int, hidden_size: int, num_layers: int, dense_size: int, n_classes: int = 4) -> None:
        super().__init__()
        self.lstm = nn.LSTM(n_channels, hidden_size, num_layers=num_layers, batch_first=True, bidirectional=True,
                            dropout=0.3 if num_layers > 1 else 0.0)
        self.head = nn.Sequential(
            nn.Linear(2 * hidden_size, dense_size), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(dense_size, dense_size), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(dense_size, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, (h_n, _) = self.lstm(x.transpose(1, 2))            # (batch, channels, times) -> (batch, times, channels)
        return self.head(torch.cat([h_n[-2], h_n[-1]], dim=1))  # last layer: final forward and backward states


def subject_data(subject: int, conditions: Tuple[int, ...], normalisation: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(X, word labels, condition of each trial)."""
    X_all, y_all, c_all = [], [], []
    for condition in conditions:
        X, y, _ = subject_trials(subject, TMIN, TMAX, condition=condition, remove_emg_trials=False)
        X_all.append(X.astype(np.float32))
        y_all.append(y)
        c_all.append(np.full(len(y), condition))
    X, y, c = np.concatenate(X_all), np.concatenate(y_all), np.concatenate(c_all)
    if normalisation == 'trial':
        X = np.clip((X - X.mean(axis=-1, keepdims=True)) / (X.std(axis=-1, keepdims=True) + 1e-8), -5.0, 5.0)
    return X, y, c


def standardise_with(X_train: np.ndarray, *others: np.ndarray) -> List[np.ndarray]:
    """Per-channel standardisation with the training trials' statistics."""
    mean = X_train.mean(axis=(0, 2), keepdims=True)
    std = X_train.std(axis=(0, 2), keepdims=True) + 1e-12
    return [(X - mean) / std for X in (X_train, *others)]


def fit_and_predict(X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray, sizes: Dict[str, int], normalisation: str,
                    seed: int = SEED) -> np.ndarray:
    torch.manual_seed(seed)
    X_fit, X_val, y_fit, y_val = train_test_split(X_train, y_train, test_size=VALIDATION, stratify=y_train, random_state=seed)
    if normalisation == 'train':
        X_fit, X_val, X_test = standardise_with(X_fit, X_val, X_test)
    to = lambda a, dtype: torch.as_tensor(a, dtype=dtype, device=DEVICE)
    Xf, yf, Xv, yv = to(X_fit, torch.float32), to(y_fit, torch.long), to(X_val, torch.float32), to(y_val, torch.long)
    model = BiLSTM(X_train.shape[1], **sizes).to(DEVICE)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9, weight_decay=1e-4)
    loss_fn = nn.CrossEntropyLoss()
    best_loss, best_state, since_best = float('inf'), None, 0
    generator = torch.Generator(device='cpu').manual_seed(seed)
    for _ in range(EPOCHS):
        model.train()
        for idx in torch.randperm(len(Xf), generator=generator).split(BATCH):
            optimizer.zero_grad()
            loss_fn(model(Xf[idx]), yf[idx]).backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            val_loss = float(loss_fn(model(Xv), yv))
        if val_loss < best_loss - 1e-4:
            best_loss, best_state, since_best = val_loss, copy.deepcopy(model.state_dict()), 0
        else:
            since_best += 1
            if since_best >= PATIENCE:
                break
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        preds = torch.cat([model(to(X_test[i:i + 256], torch.float32)).argmax(1).cpu() for i in range(0, len(X_test), 256)])
    return preds.numpy()


CONDITION_NAMES: Dict[int, str] = {0: 'pronounced', 1: 'inner', 2: 'visualised'}


def run(task: str, sizes: Dict[str, int], normalisation: str, seed: int = SEED) -> Json:
    """A subject's accuracy is the mean over its folds; per condition, pooled over its trials."""
    started = time.perf_counter()
    per_subject: Dict[str, float] = {}
    correct: Dict[str, List[bool]] = {CONDITION_NAMES[c]: [] for c in TASKS[task]}
    for subject in SUBJECTS:
        X, y, c = subject_data(subject, TASKS[task], normalisation)
        fold_accs: List[float] = []
        for tr, te in StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=seed).split(X, y):
            hits = fit_and_predict(X[tr], y[tr], X[te], sizes, normalisation, seed) == y[te]
            fold_accs.append(float(hits.mean()))
            for condition in TASKS[task]:
                correct[CONDITION_NAMES[condition]].extend(hits[c[te] == condition].tolist())
        per_subject[str(subject)] = float(np.mean(fold_accs))
    accs = np.array(list(per_subject.values()))
    by_condition = {name: float(np.mean(hits)) for name, hits in correct.items()}
    print(f'{task} {normalisation} {sizes}: {accs.mean():.4f} +- {accs.std():.4f}  {by_condition}', flush=True)
    return {'task': task, 'normalisation': normalisation, 'sizes': sizes, 'mean': float(accs.mean()), 'std': float(accs.std()),
            'per_subject': per_subject, 'accuracy_by_condition': by_condition, 'seconds': time.perf_counter() - started}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--normalisation', choices=('trial', 'train'), default='trial')
    parser.add_argument('--tasks', nargs='+', choices=list(TASKS), default=list(TASKS))
    parser.add_argument('--jobs', type=int, default=4)
    parser.add_argument('--seed', type=int, default=SEED, help='folds, validation trials, initial weights, batches (default 42)')
    args = parser.parse_args()
    seed_suffix: str = '' if args.seed == SEED else f'_seed{args.seed}'
    out: Path = RESULTS / (('grid' if args.normalisation == 'trial' else f'grid_{args.normalisation}_norm') + seed_suffix + '.json')
    rows: List[Json] = Parallel(n_jobs=args.jobs)(delayed(run)(task, sizes, args.normalisation, args.seed)
                                                  for task in args.tasks for sizes in SIZES)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({'engine_commit': engine_commit(), 'grid': rows}, indent=2))
    for task in args.tasks:
        best = max((r for r in rows if r['task'] == task), key=lambda r: r['mean'])
        print(f"{task}: best {best['sizes']} {best['mean']:.4f} +- {best['std']:.4f}")


if __name__ == '__main__':
    main()
