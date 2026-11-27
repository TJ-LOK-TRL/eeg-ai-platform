"""
NetTraST with the notebook's protocol: the test split chooses the epoch, and the
test accuracy at that epoch (the best over training) is the reported one.

    python paper/experiments/inner_speech/nettrast/leaky.py [--network engine|notebook] [--seed N]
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
    out: Path = Path(__file__).parent / 'results' / f'leaky_{args.network}_seed{args.seed}.json'
    rows: Dict[str, Dict[str, float]] = {}
    for subject in SUBJECTS:
        X, y = load_subject(subject)
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=SEED)
        rows[str(subject)] = train(X_train, y_train, X_test, y_test, X_test, y_test, args.network, args.seed)
        print(f"S{subject:02d}: {rows[str(subject)]['test']:.4f}  epoch {rows[str(subject)]['epoch']}", flush=True)
    accs = np.array([row['test'] for row in rows.values()])
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({'engine_commit': engine_commit(), 'summary': {'mean': float(accs.mean()), 'std': float(accs.std())}, 'per_subject': rows}, indent=2))
    print(f'mean {accs.mean():.4f} +- {accs.std():.4f}')


if __name__ == '__main__':
    main()
