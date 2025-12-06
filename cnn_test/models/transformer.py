import torch
import torch.nn as nn
import torch.nn.functional as F

class Transformer(nn.Module):
    def __init__(self, in_channels=10, patch_size=3, hidden_dim=128, nhead=4, num_layers=4, input_shape=(3,3), target_shape=(9,9)):
        super().__init__()
        self.in_channels = in_channels
        self.patch_size = patch_size
        self.target_shape = target_shape

        self.input_emb = nn.Linear(in_channels, hidden_dim)
        encoder_layer = nn.TransformerEncoderLayer(d_model=hidden_dim, nhead=nhead)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.patch_decoder = nn.Linear(hidden_dim, in_channels * patch_size * patch_size)

    def forward(self, x):
        B, C, H, W = x.shape
        # flatten input grid into tokens
        x_flat = x.permute(0,2,3,1).reshape(B, H*W, C)
        x_emb = self.input_emb(x_flat)
        x_emb = x_emb.permute(1,0,2)   # seq_len x batch x embed
        x_trans = self.transformer(x_emb)
        x_trans = x_trans.permute(1,0,2)  # B x seq_len x hidden_dim
        # decode each token to a patch
        patches = self.patch_decoder(x_trans)  # B x seq_len x (C*patch*patch)
        patches = patches.reshape(B, H, W, C, self.patch_size, self.patch_size)
        # reconstruct output grid
        out_H, out_W = self.target_shape
        out = torch.zeros(B, C, out_H, out_W, device=x.device)
        for i in range(H):
            for j in range(W):
                h_start, w_start = i*self.patch_size, j*self.patch_size
                h_end, w_end = h_start+self.patch_size, w_start+self.patch_size
                out[:, :, h_start:h_end, w_start:w_end] = patches[:, i, j]
        return out
