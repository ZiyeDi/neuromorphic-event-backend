"""Optional lightweight temporal convolutional network."""

from __future__ import annotations

try:
    import torch
    from torch import nn
except ImportError:  # pragma: no cover - optional dependency
    torch = None
    nn = None


if nn is not None:

    class TemporalConvNet(nn.Module):
        """Small CPU-compatible 1D-TCN for window sequences."""

        def __init__(
            self,
            input_channels: int,
            channels: tuple[int, ...] = (16, 16),
            kernel_size: int = 3,
            dropout: float = 0.1,
        ) -> None:
            super().__init__()
            layers: list[nn.Module] = []
            previous = input_channels
            for width in channels:
                layers.extend(
                    [
                        nn.Conv1d(previous, width, kernel_size, padding=kernel_size // 2),
                        nn.ReLU(),
                        nn.Dropout(dropout),
                    ]
                )
                previous = width
            self.encoder = nn.Sequential(*layers)
            self.classifier = nn.Linear(previous, 1)

        def forward(self, values: torch.Tensor) -> torch.Tensor:
            encoded = self.encoder(values).mean(dim=-1)
            return self.classifier(encoded).squeeze(-1)

        @property
        def parameter_count(self) -> int:
            """Return trainable scalar parameter count."""
            return sum(
                parameter.numel() for parameter in self.parameters() if parameter.requires_grad
            )

else:

    class TemporalConvNet:  # pragma: no cover - optional dependency
        """Import guard for environments without Torch."""

        def __init__(self, *_: object, **__: object) -> None:
            raise ImportError("Install the 'sequence' extra to use TemporalConvNet")
