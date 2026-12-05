
import torch.nn as nn

from config.config import (
    STOCK_HORIZON,
    STOCK_HIDDEN_SIZE,
    STOCK_NUM_LAYERS,
    STOCK_DROPOUT
)


class BiLSTMForecaster(nn.Module):
    """
    LSTM bidirectionnel pour la prévision du cours sur 20 jours.

    Entrée  : (batch, 60, 1)  variations relatives des 60 derniers jours
    Sortie  : (batch, 20)     variations relatives prévues (prévision directe)
    """

    def __init__(
        self,
        hidden_size=STOCK_HIDDEN_SIZE,
        num_layers=STOCK_NUM_LAYERS,
        dropout=STOCK_DROPOUT,
        horizon=STOCK_HORIZON
    ):
        super(BiLSTMForecaster, self).__init__()

        self.lstm = nn.LSTM(
            input_size=1,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0
        )

        self.head = nn.Sequential(
            nn.Linear(2 * hidden_size, 64),
            nn.ReLU(),
            nn.Dropout(p=dropout),
            nn.Linear(64, horizon)
        )

    def forward(self, x):

        output, _ = self.lstm(x)

        # Dernier pas de temps : concaténation des deux directions
        last_step = output[:, -1, :]

        return self.head(last_step)
