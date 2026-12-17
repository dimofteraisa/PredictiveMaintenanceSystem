"""
nn_model.py
-----------
definitii pytorch pentru lstm si bilstm folosite in lstm_train.py si bilstm_train.py
arhitectura: stiva de straturi lstm (sau bilstm) urmata de un cap de regresie fully connected
"""

import torch
import torch.nn as nn


class LSTMRegressor(nn.Module):
    """
    lstm unidirectional pentru regresia rul.

    parametri:
        input_size  : numarul de trasaturi per pas de timp
        hidden_size : dimensiunea starii ascunse
        num_layers  : numarul de straturi lstm stivuite
        dropout     : dropout aplicat intre straturi (ignorat daca num_layers=1)
        bidirectional: daca True, devine bilstm
    """

    def __init__(self, input_size, hidden_size=128, num_layers=2, dropout=0.2, bidirectional=False):
        super().__init__()
        self.bidirectional = bidirectional
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=bidirectional
        )
        fc_input = hidden_size * 2 if bidirectional else hidden_size
        self.head = nn.Sequential(
            nn.Linear(fc_input, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1)
        )

    def forward(self, x):
        # x: (batch, window, features)
        out, _ = self.lstm(x)
        # luam doar ultimul pas de timp
        last = out[:, -1, :]
        return self.head(last).squeeze(-1)
