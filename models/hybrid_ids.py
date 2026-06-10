# ============================================================
# models/hybrid_ids.py
# ============================================================

import torch
import torch.nn as nn


class HybridIDS(nn.Module):

    def __init__(
            self,
            input_dim,
            num_classes):

        super().__init__()

        self.instant_branch = nn.Sequential(

            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Dropout(0.3),

            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.2)
        )

        self.temporal_branch = nn.LSTM(
            input_size=input_dim,
            hidden_size=64,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=0.3
        )

        self.classifier = nn.Sequential(

            nn.Linear(
                64 + 128,
                128
            ),

            nn.ReLU(),
            nn.Dropout(0.3),

            nn.Linear(
                128,
                num_classes
            )
        )

    def forward(self, x):

        instant_features = self.instant_branch(
            x[:, -1, :]
        )

        temporal_features, _ = self.temporal_branch(x)

        temporal_features = temporal_features[:, -1, :]

        fused = torch.cat(
            [
                instant_features,
                temporal_features
            ],
            dim=1
        )

        return self.classifier(fused)