"""Small feed-forward network for failure / no failure."""
from torch import nn

from src import config


class FailureNet(nn.Module):
    def __init__(self, hidden1=64, hidden2=32, dropout=0.2, n_inputs=len(config.FEATURES)):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(n_inputs, hidden1),  # (batch, 10) -> (batch, hidden1)
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden1, hidden2),   # -> (batch, hidden2)
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden2, 1),         # -> (batch, 1)
        )

    def forward(self, x):
        return self.layers(x).squeeze(1)   # (batch,) raw scores (logits)
