"""Small three-block CNN for grayscale PneumoniaMNIST images."""
import torch
from torch import nn


class PneumoniaCNN(nn.Module):
    def __init__(self, dropout: float = 0.35):
        super().__init__()
        def block(in_channels, out_channels):
            return nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
                nn.BatchNorm2d(out_channels), nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
            )
        self.features = nn.Sequential(block(1, 32), block(32, 64), block(64, 128))
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(nn.Flatten(), nn.Dropout(dropout), nn.Linear(128, 2))

    def forward(self, x):
        return self.classifier(self.pool(self.features(x)))
