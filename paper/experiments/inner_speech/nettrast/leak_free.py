"""
NetTraST without the leak: the epoch is chosen (and training stopped) on a
validation split of the training trials (20%, unstratified, drawn like the notebook's
own split); the test split is scored at that epoch only. The validation split is ours,
not the notebook's, so --seed draws it with the training (random_state=--seed; the
default, 1, is the notebook's random_state); the train/test split stays the notebook's.
The site's run (site/inner_speech_experiments.py) draws its validation split with
random_state 1, its evaluator's one random_state for both splits.

    python paper/experiments/inner_speech/nettrast/leak_free.py [--network engine|notebook] [--seed N]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict

import numpy as np
from sklearn.model_selection import train_test_split

from common import NETWORKS, SEED, SUBJECTS, load_subject, train
from provenance import engine_commit



def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--network', choices=NETWORKS, default='engine')
    parser.add_argument('--seed', type=int, default=SEED)
    args = parser.parse_args()
    out: Path = Path(__file__).parent / 'results' / f'leak_free_{args.network}_seed{args.seed}.json'
    rows: Dict[str, Dict[str, float]] = {}
    for subject in SUBJECTS:
        X, y = load_subject(subject)
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=SEED)
        X_fit, X_val, y_fit, y_val = train_test_split(X_train, y_train, test_size=0.2, random_state=args.seed)
        rows[str(subject)] = train(X_fit, y_fit, X_val, y_val, X_test, y_test, args.network, args.seed)
        print(f"S{subject:02d}: test {rows[str(subject)]['test']:.4f}  val {rows[str(subject)]['select']:.4f}  "
              f"epoch {rows[str(subject)]['epoch']}", flush=True)
    accs = np.array([row['test'] for row in rows.values()])
    val = np.array([row['select'] for row in rows.values()])
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({'engine_commit': engine_commit(), 'summary': {'mean': float(accs.mean()), 'std': float(accs.std()), 'val_mean': float(val.mean())},
                               'per_subject': rows}, indent=2))
    print(f'test {accs.mean():.4f} +- {accs.std():.4f}   val {val.mean():.4f}')


if __name__ == '__main__':
    main()
