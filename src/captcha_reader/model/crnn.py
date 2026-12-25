"""A convolutional CTC reader. It has no recurrent layers."""

import torch.nn.functional as F
from torch import nn


def _conv(inputs: int, outputs: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(inputs, outputs, 3, padding=1, bias=False),
        nn.BatchNorm2d(outputs),
        nn.ReLU(inplace=True),
    )


class Dilated(nn.Module):
    """A residual 1-D convolution over time."""

    def __init__(self, channels: int, dilation: int):
        super().__init__()
        self.conv = nn.Conv1d(
            channels, channels, 5, padding=2 * dilation, dilation=dilation, bias=False
        )
        self.bn = nn.BatchNorm1d(channels)

    def forward(self, x):
        return x + F.relu(self.bn(self.conv(x)))


class Reader(nn.Module):
    """Nx3xHxW -> Nx(W/4)xclasses logits."""

    def __init__(self, classes: int, height: int = 64, width_mult: float = 1.0, hidden: int = 128):
        super().__init__()

        def c(n: int) -> int:
            return int(n * width_mult)

        self.cnn = nn.Sequential(
            _conv(3, c(32)),
            nn.MaxPool2d(2),
            _conv(c(32), c(64)),
            nn.MaxPool2d(2),
            _conv(c(64), c(96)),
            _conv(c(96), c(96)),
            nn.MaxPool2d((2, 1)),
            _conv(c(96), c(128)),
            _conv(c(128), c(128)),
            nn.MaxPool2d((2, 1)),
        )
        self.proj = nn.Linear(c(128) * (height // 16), hidden)
        self.seq = nn.Sequential(*(Dilated(hidden, d) for d in (1, 2, 4, 1)))
        self.out = nn.Linear(hidden, classes)

    def forward(self, x):
        features = self.cnn(x)
        batch, channels, rows, steps = features.shape
        columns = features.permute(0, 3, 1, 2).contiguous().reshape(batch, steps, channels * rows)
        sequence = F.relu(self.proj(columns))
        sequence = self.seq(sequence.transpose(1, 2).contiguous()).transpose(1, 2).contiguous()
        return self.out(sequence)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
