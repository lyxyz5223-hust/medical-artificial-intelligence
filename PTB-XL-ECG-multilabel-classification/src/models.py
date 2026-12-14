"""Models for PTB-XL five-label classification.

All models take ``(B, 12, 1000)`` input and emit ``(B, 5)`` **logits**; the
sigmoid lives inside the loss / metric code so numerics stay stable.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from .labels import NUM_LABELS

IN_LEADS = 12
IN_LENGTH = 1000


class BasicBlock1D(nn.Module):
    """Two 3-tap convolutions with batch-norm and a projected shortcut."""

    def __init__(self, in_ch: int, out_ch: int, kernel: int = 3, stride: int = 1,
                 dropout: float = 0.1) -> None:
        super().__init__()
        pad = kernel // 2
        self.conv1 = nn.Conv1d(in_ch, out_ch, kernel, stride=stride, padding=pad, bias=False)
        self.bn1 = nn.BatchNorm1d(out_ch)
        self.conv2 = nn.Conv1d(out_ch, out_ch, kernel, stride=1, padding=pad, bias=False)
        self.bn2 = nn.BatchNorm1d(out_ch)
        self.act = nn.ReLU(inplace=True)
        self.drop = nn.Dropout(dropout)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_ch != out_ch:
            self.shortcut = nn.Sequential(
                nn.Conv1d(in_ch, out_ch, 1, stride=stride, bias=False),
                nn.BatchNorm1d(out_ch),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.act(self.bn1(self.conv1(x)))
        out = self.drop(out)
        out = self.bn2(self.conv2(out))
        out = out + self.shortcut(x)
        return self.act(out)


class ResNet1D(nn.Module):
    """1D residual network following the PTB-XL benchmark family (wang-style).

    Architecture (input ``(B,12,1000)``)::

        stem  Conv1d(12->64,k7,s2) + BN + ReLU + MaxPool(3,2)   -> (B,64,250)
        stage1 Block(64->64)  x2  + MaxPool(3,2)                -> (B, 64,125)
        stage2 Block(64->128) x2  + MaxPool(3,2)                -> (B,128, 62)
        stage3 Block(128->196)x2  + MaxPool(3,2)                -> (B,196, 31)
        stage4 Block(196->256)x2  + MaxPool(3,2)                -> (B,256, 15)
        head  AdaptiveAvgPool1d(1) + Dropout + Linear(256->5)
    """

    def __init__(
        self,
        in_leads: int = IN_LEADS,
        num_classes: int = NUM_LABELS,
        widths: tuple[int, int, int, int] = (64, 128, 196, 256),
        blocks_per_stage: int = 2,
        dropout: float = 0.3,
        block_dropout: float = 0.1,
    ) -> None:
        super().__init__()
        w0, w1, w2, w3 = widths

        self.stem = nn.Sequential(
            nn.Conv1d(in_leads, w0, kernel_size=7, stride=2, padding=3, bias=False),
            nn.BatchNorm1d(w0),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=3, stride=2, padding=1),
        )

        self.stage1 = self._make_stage(w0, w0, blocks_per_stage, block_dropout)
        self.pool1 = nn.MaxPool1d(3, 2, 1)
        self.stage2 = self._make_stage(w0, w1, blocks_per_stage, block_dropout)
        self.pool2 = nn.MaxPool1d(3, 2, 1)
        self.stage3 = self._make_stage(w1, w2, blocks_per_stage, block_dropout)
        self.pool3 = nn.MaxPool1d(3, 2, 1)
        self.stage4 = self._make_stage(w2, w3, blocks_per_stage, block_dropout)
        self.pool4 = nn.MaxPool1d(3, 2, 1)

        self.head = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(w3, num_classes),
        )

        for m in self.modules():
            if isinstance(m, nn.Conv1d):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    @staticmethod
    def _make_stage(in_ch: int, out_ch: int, n: int, dropout: float) -> nn.Sequential:
        layers = [BasicBlock1D(in_ch, out_ch, stride=1, dropout=dropout)]
        for _ in range(n - 1):
            layers.append(BasicBlock1D(out_ch, out_ch, stride=1, dropout=dropout))
        return nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.pool1(self.stage1(x))
        x = self.pool2(self.stage2(x))
        x = self.pool3(self.stage3(x))
        x = self.pool4(self.stage4(x))
        return self.head(x)


class CNNLSTM(nn.Module):
    """Convolutional feature extractor + bidirectional LSTM + attention pooling."""

    def __init__(
        self,
        in_leads: int = IN_LEADS,
        num_classes: int = NUM_LABELS,
        conv_channels: tuple[int, ...] = (32, 64, 128, 128),
        lstm_hidden: int = 128,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        convs = []
        ch_in = in_leads
        for ch in conv_channels:
            convs += [
                nn.Conv1d(ch_in, ch, kernel_size=5, padding=2, bias=False),
                nn.BatchNorm1d(ch),
                nn.ReLU(inplace=True),
                nn.MaxPool1d(2),
            ]
            ch_in = ch
        self.conv = nn.Sequential(*convs)          # -> (B,128,62)
        self.lstm = nn.LSTM(
            ch_in, lstm_hidden, num_layers=2, batch_first=True,
            bidirectional=True, dropout=dropout,
        )
        self.attn = nn.Linear(lstm_hidden * 2, 1)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(lstm_hidden * 2, num_classes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv(x).transpose(1, 2)           # (B, T, C)
        h, _ = self.lstm(h)
        w = torch.softmax(self.attn(h).squeeze(-1), dim=1)      # (B, T)
        pooled = torch.einsum("bt,btc->bc", w, h)
        return self.head(pooled)


class MLPFlat(nn.Module):
    """Non-convolutional baseline on the flattened 12x1000 signal."""

    def __init__(self, in_leads: int = IN_LEADS, in_length: int = IN_LENGTH,
                 num_classes: int = NUM_LABELS, hidden: int = 512,
                 dropout: float = 0.5) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(in_leads * in_length, hidden),
            nn.BatchNorm1d(hidden),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden // 2),
            nn.BatchNorm1d(hidden // 2),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden // 2, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class TinyCNN(nn.Module):
    """Small 1D CNN used as a fast smoke-test model."""

    def __init__(self, in_leads: int = IN_LEADS, num_classes: int = NUM_LABELS) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(in_leads, 32, 7, stride=2, padding=3, bias=False),
            nn.BatchNorm1d(32), nn.ReLU(inplace=True), nn.MaxPool1d(2),
            nn.Conv1d(32, 64, 5, stride=2, padding=2, bias=False),
            nn.BatchNorm1d(64), nn.ReLU(inplace=True), nn.MaxPool1d(2),
            nn.Conv1d(64, 128, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm1d(128), nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool1d(1), nn.Flatten(),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


MODEL_REGISTRY: dict[str, type[nn.Module]] = {
    "resnet1d": ResNet1D,
    "cnn_lstm": CNNLSTM,
    "mlp_flat": MLPFlat,
    "tiny_cnn": TinyCNN,
}


def build_model(name: str, **kwargs) -> nn.Module:
    """Instantiate a model from the registry."""
    if name not in MODEL_REGISTRY:
        raise KeyError(f"unknown model '{name}'; available: {sorted(MODEL_REGISTRY)}")
    return MODEL_REGISTRY[name](**kwargs)


def count_parameters(model: nn.Module) -> int:
    """Trainable parameter count."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
