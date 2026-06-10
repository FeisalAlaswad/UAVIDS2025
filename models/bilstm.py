# ============================================================
# models/bilstm.py
# ============================================================

import torch
import torch.nn as nn


class BiLSTMIDS(nn.Module):

    def __init__(
            self,
            input_dim,
            num_classes):

        super().__init__()

        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=128,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=0.3
        )

        self.classifier = nn.Sequential(

            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.3),

            nn.Linear(128, num_classes)
        )

    def forward(self, x):

        output, _ = self.lstm(x)

        output = output[:, -1, :]

        return self.classifier(output)