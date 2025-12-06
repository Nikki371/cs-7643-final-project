import torch
import torch.nn as nn
import torch.nn.functional as F

class ResidualBlock(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.conv1 = nn.Conv2d(c, c, 3, padding=1)
        self.conv2 = nn.Conv2d(c, c, 3, padding=1)
        self.norm1 = nn.GroupNorm(4, c)
        self.norm2 = nn.GroupNorm(4, c)
    def forward(self, x):
        h = F.gelu(self.norm1(self.conv1(x)))
        h = F.gelu(self.norm2(self.conv2(h)))
        return x + h

class SelfAttention2D(nn.Module):
    def __init__(self, c, num_heads=4):
        super().__init__()
        self.num_heads = num_heads
        self.qkv = nn.Conv2d(c, c*3, 1)
        self.proj = nn.Conv2d(c, c, 1)
        self.norm = nn.GroupNorm(4, c)
    def forward(self, x):
        B,C,H,W = x.shape
        qkv = self.qkv(x).reshape(B,3,self.num_heads,C//self.num_heads,H*W)
        q,k,v = qkv[:,0], qkv[:,1], qkv[:,2]
        attn = torch.einsum('bhnm,bhpm->bhnp', q, k) / (C//self.num_heads)**0.5
        attn = attn.softmax(-1)
        out = torch.einsum('bhnp,bhpm->bhnm', attn, v).reshape(B,C,H,W)
        return self.proj(out) + self.norm(x)

class Uber(nn.Module):
    def __init__(self, in_channels=10, hidden_dim=128, input_shape=(9,9), target_shape=(9,9)):
        super().__init__()
        self.target_shape = target_shape

        self.enc1 = nn.Conv2d(in_channels, hidden_dim, 3, padding=1)
        self.res1 = ResidualBlock(hidden_dim)
        self.attn1 = SelfAttention2D(hidden_dim)

        self.res2 = ResidualBlock(hidden_dim)
        self.attn2 = SelfAttention2D(hidden_dim)

        self.up1 = nn.ConvTranspose2d(hidden_dim, hidden_dim, kernel_size=3, stride=3)
        self.res3 = ResidualBlock(hidden_dim)
        self.up2 = nn.ConvTranspose2d(hidden_dim, hidden_dim, kernel_size=1)

        self.head = nn.Conv2d(hidden_dim, in_channels, 1)

    def forward(self, x):
        h = F.gelu(self.enc1(x))
        h = self.res1(h)
        h = self.attn1(h)
        h = self.res2(h)
        h = self.attn2(h)
        h = F.gelu(self.up1(h))
        h = self.res3(h)
        h = F.gelu(self.up2(h))
        out = self.head(h)
        tH, tW = self.target_shape
        if out.shape[-2:] != (tH, tW):
            out = F.interpolate(out, size=(tH, tW), mode='nearest')
        return out
