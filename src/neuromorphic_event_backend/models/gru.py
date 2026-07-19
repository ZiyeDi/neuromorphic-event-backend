"""Optional GRU baseline for future measured sequential datasets."""

from __future__ import annotations

try:
    from torch import nn
except ImportError:  # pragma: no cover
    nn = None


if nn is not None:

    class GRUClassifier(nn.Module):
        """Compact GRU classifier."""

        def __init__(self, input_size: int, hidden_size: int = 32) -> None:
            super().__init__()
            self.gru = nn.GRU(input_size=input_size, hidden_size=hidden_size, batch_first=True)
            self.output = nn.Linear(hidden_size, 1)

        def forward(self, values):
            encoded, _ = self.gru(values)
            return self.output(encoded[:, -1]).squeeze(-1)

else:

    class GRUClassifier:  # pragma: no cover
        """Import guard for environments without Torch."""

        def __init__(self, *_: object, **__: object) -> None:
            raise ImportError("Install the 'sequence' extra to use GRUClassifier")
