"""Paylasilan model builder'lari."""

from __future__ import annotations

from pipeline.training.common import ensure_dependency


def build_crnn(num_classes: int, hidden_size: int):
    ensure_dependency("torch")
    import torch.nn as nn

    class CRNN(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.features = nn.Sequential(
                nn.Conv2d(3, 64, kernel_size=3, padding=1),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
                nn.Conv2d(64, 128, kernel_size=3, padding=1),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
                nn.Conv2d(128, hidden_size, kernel_size=3, padding=1),
                nn.ReLU(inplace=True),
            )
            self.rnn = nn.LSTM(hidden_size * 12, hidden_size, bidirectional=True, batch_first=True)
            self.classifier = nn.Linear(hidden_size * 2, num_classes)

        def forward(self, x):  # noqa: ANN001
            features = self.features(x)
            batch, channels, height, width = features.shape
            sequence = features.permute(0, 3, 1, 2).reshape(batch, width, channels * height)
            sequence, _ = self.rnn(sequence)
            return self.classifier(sequence)

    return CRNN()


def build_tsm_model(num_classes: int, num_segments: int = 8, pretrained: bool = False):
    ensure_dependency("torch")
    ensure_dependency("torchvision")

    import torch
    import torch.nn as nn
    from torchvision import models

    class TemporalShift(nn.Module):
        def __init__(self, num_segments: int, fold_div: int = 8) -> None:
            super().__init__()
            self.num_segments = num_segments
            self.fold_div = fold_div

        def forward(self, x):  # noqa: ANN001
            nt, channels, height, width = x.size()
            batch_size = nt // self.num_segments
            x = x.view(batch_size, self.num_segments, channels, height, width)
            fold = channels // self.fold_div
            if fold == 0:
                return x.view(nt, channels, height, width)
            shifted = torch.zeros_like(x)
            shifted[:, :-1, :fold] = x[:, 1:, :fold]
            shifted[:, 1:, fold : 2 * fold] = x[:, :-1, fold : 2 * fold]
            shifted[:, :, 2 * fold :] = x[:, :, 2 * fold :]
            return shifted.view(nt, channels, height, width)

    class TSMResNet18(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            weights = models.ResNet18_Weights.DEFAULT if pretrained else None
            backbone = models.resnet18(weights=weights)
            self.num_segments = num_segments
            self.temporal_shift = TemporalShift(num_segments=num_segments)
            self.stem = nn.Sequential(
                backbone.conv1,
                backbone.bn1,
                backbone.relu,
                backbone.maxpool,
            )
            self.layer1 = backbone.layer1
            self.layer2 = backbone.layer2
            self.layer3 = backbone.layer3
            self.layer4 = backbone.layer4
            self.pool = backbone.avgpool
            self.dropout = nn.Dropout(p=0.2)
            self.classifier = nn.Linear(backbone.fc.in_features, num_classes)

        def forward(self, x):  # noqa: ANN001
            if x.dim() != 5:
                msg = "TSM modeli girdi olarak [B,T,C,H,W] bekler."
                raise ValueError(msg)
            batch_size, segments, channels, height, width = x.shape
            if segments != self.num_segments:
                msg = f"TSM segment sayisi beklenenden farkli: {segments} != {self.num_segments}"
                raise ValueError(msg)
            x = x.reshape(batch_size * segments, channels, height, width)
            x = self.temporal_shift(x)
            x = self.stem(x)
            x = self.layer1(x)
            x = self.layer2(x)
            x = self.layer3(x)
            x = self.layer4(x)
            x = self.pool(x).flatten(1)
            x = x.view(batch_size, segments, -1).mean(dim=1)
            x = self.dropout(x)
            return self.classifier(x)

    return TSMResNet18()
