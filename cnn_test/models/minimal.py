import torch
import torch.nn as nn
import torch.nn.functional as F


class Minimal(nn.Module):
    def __init__(self, in_channels=10, hidden=64, input_shape=(9,9), target_shape=(9,9)):
        super().__init__()
        self.target_shape = target_shape

        self.net = nn.Sequential(
            nn.Conv2d(in_channels, hidden, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(hidden, hidden, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(hidden, in_channels, 1)
        )

    def forward(self, x):
        H, W = x.size(2), x.size(3)
        TH, TW = self.target_shape

        if (H, W) != (TH, TW):
            pad_right = TW - W
            pad_bottom = TH - H
            x = F.pad(x, (0, pad_right, 0, pad_bottom), value=0)

        return self.net(x)
