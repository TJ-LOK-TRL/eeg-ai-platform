"""
Writes the canvas BiLSTM of each grid size as a raw {FragmentModel} spec: the engine's
BiLSTMGaspariniModel block by block - the engine's RNNBlock (its output is the last
layer's final forward and backward states, dropout 0.3 between layers and on that
output), then two dense ReLU layers with dropout 0.3 and a linear output.

    python paper/experiments/inner_speech/bilstm/canvas/make_fragments.py
"""
from __future__ import annotations

from itertools import product
from pathlib import Path

import yaml

HERE: Path = Path(__file__).parent


def fragment(hidden_size: int, num_layers: int, dense_size: int) -> dict:
    return {'FragmentModel': {'specs': '$specs', 'hparams': {'FragmentHParams': {}}, 'blocks': [
        {'EinopsRearrange': {'pattern': 'b c t -> b t c'}},
        {'LayerBlock': {'layer_cls': '<RNNBlock>', 'input_size': '$n_channels', 'hidden_size': hidden_size,
                        'num_layers': num_layers, 'dropout': 0.3, 'bidirectional': True, 'rnn_type': 'lstm'}},
        {'LayerBlock': {'layer_cls': '<Linear>', 'out_features': dense_size}},
        {'LayerBlock': {'layer_cls': '<ReLU>'}},
        {'LayerBlock': {'layer_cls': '<Dropout>', 'p': 0.3}},
        {'LayerBlock': {'layer_cls': '<Linear>', 'out_features': dense_size}},
        {'LayerBlock': {'layer_cls': '<ReLU>'}},
        {'LayerBlock': {'layer_cls': '<Dropout>', 'p': 0.3}},
        {'LayerBlock': {'layer_cls': '<Linear>', 'out_features': '$n_classes'}},
    ]}}


def main() -> None:
    for h, n, d in product((64, 128), (1, 2), (32, 64)):
        (HERE / f'bilstm_h{h}_l{n}_d{d}.yaml').write_text(yaml.safe_dump(fragment(h, n, d), sort_keys=False))


if __name__ == '__main__':
    main()
