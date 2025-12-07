import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=100):
        super().__init__()
        self.pe = nn.Parameter(torch.zeros(max_len, d_model))

    def forward(self, x):
        seq_len = x.size(0)
        return x + self.pe[:seq_len, :].unsqueeze(1)

class Transformer(nn.Module):
    def __init__(self, in_channels=10, patch_size=3, hidden_dim=256, nhead=4, num_layers=4, input_shape=(3,3), target_shape=(9,9)):
        super().__init__()
        self.in_channels = in_channels
        self.patch_size = patch_size
        self.target_shape = target_shape

        self.input_emb = nn.Linear(in_channels, hidden_dim)
        encoder_layer = nn.TransformerEncoderLayer(d_model=hidden_dim, nhead=nhead)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.patch_decoder = nn.Linear(hidden_dim, in_channels * patch_size * patch_size)

        seq_len = input_shape[0] * input_shape[1]
        self.pos_encoding = PositionalEncoding(hidden_dim, max_len=seq_len)

    def forward(self, x):
        B, C, H, W = x.shape
        seq_len = H * W

        x_flat = x.permute(0,2,3,1).reshape(B, seq_len, C)
        x_emb = self.input_emb(x_flat)
        x_emb = x_emb.permute(1,0,2)
        x_emb = self.pos_encoding(x_emb)
        x_trans = self.transformer(x_emb)
        x_trans = x_trans.permute(1,0,2)

        patches = self.patch_decoder(x_trans)
        patches = patches.reshape(B, H, W, C, self.patch_size, self.patch_size)

        out_H, out_W = self.target_shape
        out = torch.zeros(B, C, out_H, out_W, device=x.device)
        count = torch.zeros(B, C, out_H, out_W, device=x.device)

        for i in range(H):
            for j in range(W):
                h_start, w_start = i*self.patch_size, j*self.patch_size
                h_end, w_end = min(h_start+self.patch_size, out_H), min(w_start+self.patch_size, out_W)
                patch_h = h_end - h_start
                patch_w = w_end - w_start
                out[:, :, h_start:h_end, w_start:w_end] += patches[:, i, j, :, :patch_h, :patch_w]
                count[:, :, h_start:h_end, w_start:w_end] += 1.0

        out = out / count.clamp(min=1.0)
        return out
