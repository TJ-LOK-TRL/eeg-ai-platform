"""
NetTraST as defined in the authors' released notebook (github.com/ignaziogallo/
gallo-IJCNN2024 @025805c9, innerspeach-raw-data-classification.ipynb, cell 9),
copied unchanged except for the wrapper: the notebook feeds trials as
(batch, time, channels); our loaders give (batch, channels, time).

Its transformer layers are not batch_first, so T1 and T2 attend across the trials
of a minibatch, not within a trial: a trial's output depends on the other trials
in its batch. Settings: the notebook's get_default_args().
"""
from __future__ import annotations

from typing import Any, Dict

import torch
import torch.nn as nn

NOTEBOOK_ARGS: Dict[str, Any] = {
    'class_num': 4, 'dropout': 0.1, 'nhead': 4, 'dim_feedforward': 256, 'num_layers': 5,
    'embed_dim': 128, 'vocab_size': 1024, 'kernel_num': 128, 'kernel_size': 3,
}


class NetTraST(nn.Module):
    def __init__(self, args):
        super(NetTraST, self).__init__()
        self.batch_norm1 = nn.BatchNorm1d(args['vocab_size'])
        p = args['kernel_size'] // 2
        self.conv1 = nn.Conv1d(in_channels=args['vocab_size'], out_channels=args['kernel_num'], kernel_size=args['kernel_size'], stride=1, padding=p)

        self.conv2 = nn.Conv1d(in_channels=args['embed_dim'], out_channels=args['kernel_num'], kernel_size=args['kernel_size'], stride=1, padding=p)
        self.upsamp = nn.Upsample((args['embed_dim']))

        self.rrelu = nn.RReLU(0.1, 0.3)
        nl = 3
        self.spatial_tra = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(d_model=args['embed_dim'], nhead=args['nhead'], dim_feedforward=args['dim_feedforward']),
            num_layers=nl,
        )
        self.temporal_tra = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(d_model=args['vocab_size'], nhead=args['nhead'], dim_feedforward=args['dim_feedforward']),
            num_layers=nl,
        )
        self.transformer = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(d_model=args['kernel_num'], nhead=args['nhead'], dim_feedforward=args['dim_feedforward']),
            num_layers=args['num_layers'],
        )
        self.batch_norm3 = nn.BatchNorm1d(args['kernel_num'])
        self.fl = nn.Flatten()
        self.fc1 = nn.Linear(args['kernel_num'] * args['embed_dim'], args['kernel_num'])
        self.dropout = nn.Dropout(args['dropout'])
        self.fc2 = nn.Linear(args['kernel_num'], args['class_num'])

    def forward(self, x):
        x = self.batch_norm1(x)

        x1 = self.conv1(x)
        x1 = self.spatial_tra(x1)

        x2 = x.permute(0, 2, 1)
        x2 = self.conv2(x2)
        x2 = self.temporal_tra(x2)
        x2 = self.upsamp(x2)

        x = x1 + x2

        x = x.permute(2, 0, 1)
        x = self.transformer(x)
        x = x.permute(1, 2, 0)
        x = self.batch_norm3(x)
        x = self.fl(x)
        x = self.rrelu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)

        return x


class NotebookNetTraST(nn.Module):
    """The notebook's network on (batch, channels, time) input."""

    def __init__(self) -> None:
        super().__init__()
        self.net = NetTraST(NOTEBOOK_ARGS)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x.transpose(1, 2))
