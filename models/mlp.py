# ============================================================
# models/mlp.py
# ============================================================

import torch
import torch.nn as nn


class MLPIDS(nn.Module):

    def __init__(
            self,
            input_dim,
            num_classes):

        super().__init__()

        self.network = nn.Sequential(

            nn.Linear(input_dim, 256),
            nn.ReLU(),
            nn.BatchNorm1d(256),
            nn.Dropout(0.3),

            nn.Linear(256, 128),
            nn.ReLU(),
            nn.BatchNorm1d(128),
            nn.Dropout(0.3),

            nn.Linear(128, 64),
            nn.ReLU(),

            nn.Linear(64, num_classes)
        )

    def forward(self, x):

        x = x[:, -1, :]

        return self.network(x)