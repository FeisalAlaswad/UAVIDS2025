# ============================================================
# models/cnn_bilstm_attention.py
# ============================================================

import torch
import torch.nn as nn


class Attention(nn.Module):

    def __init__(self, hidden_dim):

        super().__init__()

        self.attention = nn.Linear(hidden_dim, 1)

    def forward(self, x):

        weights = torch.softmax(
            self.attention(x),
            dim=1
        )

        context = torch.sum(
            weights * x,
            dim=1
        )

        return context


class CNNBiLSTMAttention(nn.Module):

    def __init__(
            self,
            input_dim,
            num_classes):

        super().__init__()

        self.conv = nn.Sequential(

            nn.Conv1d(
                input_dim,
                64,
                kernel_size=3,
                padding=1
            ),

            nn.BatchNorm1d(64),
            nn.ReLU(),

            nn.Conv1d(
                64,
                128,
                kernel_size=3,
                padding=1
            ),

            nn.BatchNorm1d(128),
            nn.ReLU()
        )

        self.lstm = nn.LSTM(
            input_size=128,
            hidden_size=128,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=0.3
        )

        self.attention = Attention(256)

        self.classifier = nn.Sequential(

            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.3),

            nn.Linear(128, num_classes)
        )

    def forward(self, x):

        x = x.transpose(1, 2)

        x = self.conv(x)

        x = x.transpose(1, 2)

        x, _ = self.lstm(x)

        x = self.attention(x)

        return self.classifier(x)