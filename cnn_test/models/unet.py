import torch
import torch.nn as nn
import torch.nn.functional as F

class CoordConv2d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, padding=1):
        super().__init__()
        self.conv = nn.Conv2d(in_channels + 2, out_channels, kernel_size=kernel_size, padding=padding)

    def forward(self, x):
        B, C, H, W = x.shape
        device = x.device
        xx = torch.linspace(-1, 1, W, device=device).repeat(H, 1)
        yy = torch.linspace(-1, 1, H, device=device).unsqueeze(1).repeat(1, W)
        xx = xx.unsqueeze(0).unsqueeze(0).expand(B, 1, H, W)
        yy = yy.unsqueeze(0).unsqueeze(0).expand(B, 1, H, W)
        x = torch.cat([x, xx, yy], dim=1)
        return self.conv(x)

class UNet(nn.Module):
    def __init__(self, in_channels=10, hidden_channels=[32,64,128], input_shape=(9,9), target_shape=(9,9)):
        print("UNet")
        super().__init__()
        self.target_shape = target_shape
        self.enc1 = CoordConv2d(in_channels, hidden_channels[0])
        self.enc2 = CoordConv2d(hidden_channels[0], hidden_channels[1])
        self.enc3 = CoordConv2d(hidden_channels[1], hidden_channels[2])
        self.dec3 = CoordConv2d(hidden_channels[2], hidden_channels[1])
        self.dec2 = CoordConv2d(hidden_channels[1], hidden_channels[0])
        self.dec1 = CoordConv2d(hidden_channels[0], in_channels)

    def forward(self, x):
        if x.size(2) != self.target_shape[0] or x.size(3) != self.target_shape[1]:
            x = F.interpolate(x, size=self.target_shape, mode='nearest')
        e1 = F.relu(self.enc1(x))
        e2 = F.relu(self.enc2(e1))
        e3 = F.relu(self.enc3(e2))
        d3 = F.relu(self.dec3(e3) + e2)
        d2 = F.relu(self.dec2(d3) + e1)
        d1 = self.dec1(d2)
        return d1
