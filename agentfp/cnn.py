"""A small 1D CNN on raw packet sequences, in the style of Deep Fingerprinting.

The input is the first `SEQ_LEN` packets of a trace as two channels: signed
size (scaled by the MTU) and the log of the gap since the previous packet.
The network is much smaller than DF because the dataset is hundreds of traces
per class at most, not thousands.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

from .trace import Trace

SEQ_LEN = 2000
MTU = 1500.0
# Apple's GPU backend trains this network about 30x faster than the CPU.
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"


def to_sequence(trace: Trace, length: int = SEQ_LEN) -> np.ndarray:
    n = min(len(trace), length)
    x = np.zeros((2, length), dtype=np.float32)
    x[0, :n] = trace.size[:n] / MTU
    gaps = np.diff(trace.t[:n], prepend=trace.t[0] if n else 0.0)
    x[1, :n] = np.log1p(gaps * 1000.0) / 5.0  # milliseconds, squashed to roughly 0..2
    return x


def _block(channels_in: int, channels_out: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv1d(channels_in, channels_out, kernel_size=8, padding=4),
        nn.BatchNorm1d(channels_out),
        nn.ReLU(),
        nn.MaxPool1d(4),
        nn.Dropout(0.1),
    )


class SequenceNet(nn.Module):
    def __init__(self, classes: int):
        super().__init__()
        self.features = nn.Sequential(_block(2, 32), _block(32, 64), _block(64, 128))
        self.head = nn.Sequential(nn.Linear(256, 128), nn.ReLU(), nn.Dropout(0.3), nn.Linear(128, classes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.features(x)
        # mean and max over time: how much of a pattern there is, and whether it appears at all
        pooled = torch.cat([h.mean(dim=2), h.amax(dim=2)], dim=1)
        return self.head(pooled)


class CNNClassifier:
    """fit / predict wrapper so the CNN drops into the same evaluation loop."""

    def __init__(self, epochs: int = 40, batch_size: int = 32, lr: float = 2e-3, seed: int = 0):
        self.epochs, self.batch_size, self.lr, self.seed = epochs, batch_size, lr, seed

    def fit(self, X: np.ndarray, y: np.ndarray) -> "CNNClassifier":
        torch.manual_seed(self.seed)
        self.classes_ = np.array(sorted(set(y)))
        index = {c: i for i, c in enumerate(self.classes_)}
        inputs = torch.from_numpy(X).to(DEVICE)
        targets = torch.tensor([index[label] for label in y], device=DEVICE)

        self.net = SequenceNet(len(self.classes_)).to(DEVICE)
        optimiser = torch.optim.AdamW(self.net.parameters(), lr=self.lr, weight_decay=1e-3)
        schedule = torch.optim.lr_scheduler.OneCycleLR(
            optimiser, max_lr=self.lr, total_steps=self.epochs * -(-len(inputs) // self.batch_size))
        loss_fn = nn.CrossEntropyLoss()

        self.net.train()
        for _ in range(self.epochs):
            for batch in torch.randperm(len(inputs), device=DEVICE).split(self.batch_size):
                if len(batch) < 2:
                    schedule.step()
                    continue  # batch norm cannot train on a single sample
                optimiser.zero_grad()
                loss_fn(self.net(inputs[batch]), targets[batch]).backward()
                optimiser.step()
                schedule.step()
        return self

    @torch.no_grad()
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        self.net.eval()
        logits = torch.cat([self.net(chunk.to(DEVICE)) for chunk in torch.from_numpy(X).split(256)])
        return torch.softmax(logits, dim=1).cpu().numpy()

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.classes_[self.predict_proba(X).argmax(axis=1)]


class CNNAttack:
    name = "1D CNN"

    def __init__(self, epochs: int = 40):
        self.epochs = epochs

    def transform(self, traces: list[Trace]) -> np.ndarray:
        return np.stack([to_sequence(trace) for trace in traces])

    def new_model(self, seed: int) -> CNNClassifier:
        return CNNClassifier(epochs=self.epochs, seed=seed)
