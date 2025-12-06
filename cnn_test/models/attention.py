import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import LayerNorm

class SlotAttention(nn.Module):
    def __init__(self, num_slots=5, in_dim=128, slot_dim=64, iters=3):
        super().__init__()
        self.num_slots = num_slots
        self.slot_dim = slot_dim
        self.iters = iters
        self.slots_mu = nn.Parameter(torch.randn(1, num_slots, slot_dim))
        self.slots_sigma = nn.Parameter(torch.ones(1, num_slots, slot_dim))
        self.project_q = nn.Linear(slot_dim, slot_dim)
        self.project_k = nn.Linear(in_dim, slot_dim)
        self.project_v = nn.Linear(in_dim, slot_dim)
        self.gru = nn.GRUCell(slot_dim, slot_dim)
        self.mlp = nn.Sequential(nn.Linear(slot_dim, slot_dim), nn.ReLU(), nn.Linear(slot_dim, slot_dim))
        self.norm_input = LayerNorm(in_dim)
        self.norm_slots = LayerNorm(slot_dim)
        self.norm_pre_ff = LayerNorm(slot_dim)

    def forward(self, x):
        B, N, D = x.shape
        x = self.norm_input(x)
        slots = self.slots_mu + torch.exp(self.slots_sigma) * torch.randn(B, self.num_slots, self.slot_dim, device=x.device)
        for _ in range(self.iters):
            slots_prev = slots
            q = self.project_q(self.norm_slots(slots))
            k = self.project_k(x)
            v = self.project_v(x)
            attn_logits = torch.einsum('bid,bjd->bij', q, k) / self.slot_dim**0.5
            attn = torch.softmax(attn_logits, dim=-1)
            updates = torch.einsum('bij,bjd->bid', attn, v)
            slots = self.gru(updates.reshape(-1, self.slot_dim), slots_prev.reshape(-1, self.slot_dim))
            slots = slots.reshape(B, self.num_slots, self.slot_dim)
            slots = slots + self.mlp(self.norm_pre_ff(slots))
        return slots

class SlotDecoder(nn.Module):
    def __init__(self, slot_dim=64, num_colors=10, input_shape=(3,3), target_shape=(9,9)):
        super().__init__()
        self.target_shape = target_shape
        self.mlp = nn.Sequential(nn.Linear(slot_dim, 128), nn.ReLU(), nn.Linear(128, num_colors))

    def forward(self, slots):
        B, num_slots, slot_dim = slots.shape
        H, W = self.target_shape
        grid = slots.unsqueeze(2).unsqueeze(3).expand(B, num_slots, H, W, slot_dim)
        grid = self.mlp(grid)
        grid = grid.sum(dim=1)
        grid = grid.permute(0, 3, 1, 2)
        return grid

class Attention(nn.Module):
    def __init__(self, in_channels=10, slot_dim=64, num_slots=5, input_shape=(3,3), target_shape=(9,9)):
        print("Attention")
        super().__init__()
        self.num_colors = in_channels
        self.target_shape = target_shape
        self.input_emb = nn.Linear(in_channels, 128)
        self.slot_attention = SlotAttention(num_slots=num_slots, in_dim=128, slot_dim=slot_dim)
        self.slot_decoder = SlotDecoder(slot_dim=slot_dim, num_colors=in_channels, target_shape=target_shape)

    def forward(self, x):
        B, C, H, W = x.shape
        x_flat = x.permute(0,2,3,1).reshape(B, H*W, C)
        x_emb = self.input_emb(x_flat)
        slots = self.slot_attention(x_emb)
        out_grid = self.slot_decoder(slots)
        return out_grid
