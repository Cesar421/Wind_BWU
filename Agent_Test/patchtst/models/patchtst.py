"""
PatchTST — Time-series Transformer with patch tokenisation.

Reference:
  Nie, Nguyen, Sinthong, Kalagnanam (ICLR 2023)
  "A Time Series is Worth 64 Words: Long-term Forecasting with Transformers"

Adapted for the wind-Cp pipeline:
  - Input  : (B, seq_len=100, 4 channels)  channel-mixed (windward + 3 sides)
  - Output : (B, horizon)                   direct multi-step head
  - Patching with overlap (patch_len, stride)
  - Standard pre-norm Transformer encoder
"""
import math
import torch
import torch.nn as nn


class PatchEmbedding(nn.Module):
    """Slice (B, L, C) into overlapping patches and project to d_model."""

    def __init__(self, n_features, seq_len, patch_len=16, stride=8, d_model=128,
                 align_end=False):
        super().__init__()
        self.patch_len = patch_len
        self.stride = stride
        self.n_patches = (seq_len - patch_len) // stride + 1
        # Patches start at index 0, so (seq_len - patch_len) % stride samples
        # stay uncovered — by default the MOST RECENT ones (4 at seq 100,
        # 16/8). align_end drops them from the oldest end instead; the default
        # keeps the original behaviour for existing checkpoints.
        self.skip = (seq_len - patch_len) % stride if align_end else 0
        self.proj = nn.Linear(patch_len * n_features, d_model)
        # Learnable positional embedding
        self.pos = nn.Parameter(torch.zeros(1, self.n_patches, d_model))
        nn.init.trunc_normal_(self.pos, std=0.02)

    def forward(self, x):                        # x: (B, L, C)
        x = x[:, self.skip:]
        # unfold: (B, n_patches, patch_len, C)
        x = x.unfold(dimension=1, size=self.patch_len, step=self.stride)
        x = x.permute(0, 1, 3, 2).contiguous()   # (B, n_patches, patch_len, C)
        x = x.flatten(2)                          # (B, n_patches, patch_len*C)
        x = self.proj(x) + self.pos              # (B, n_patches, d_model)
        return x


class TransformerEncoderLayer(nn.Module):
    """Pre-norm Transformer encoder block."""

    def __init__(self, d_model, n_heads, d_ff, dropout=0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
        )
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        h = self.norm1(x)
        a, _ = self.attn(h, h, h, need_weights=False)
        x = x + self.drop(a)
        x = x + self.drop(self.ffn(self.norm2(x)))
        return x


class PatchTST(nn.Module):
    """
    Channel-mixed PatchTST with direct multi-step head.

    Parameters
    ----------
    n_features : int
        Number of input channels (4 for windward + 3 side faces).
    seq_len : int
        Length of the input window (100 for wind-Cp pipeline).
    horizon : int
        Number of future steps to predict in one shot.
    patch_len, stride : int
        Patching geometry.
    d_model, n_heads, d_ff, n_layers, dropout : transformer hyper-params.
    align_end : bool
        Align the patches to the end of the window so the most recent samples
        are always seen (see PatchEmbedding). Default False = original model.
    n_static, static_table : int, (n_series, n_static) tensor
        Per-series static descriptors (experiment 8). With n_static > 0 the
        input carries the global series_id in channel n_features; its row of
        static_table (a buffer, so it is stored in the checkpoint) enters as one
        extra token before the patch tokens. 0 = original model: the checkpoints
        trained before experiment 8 load unchanged.
    """

    def __init__(
        self,
        n_features=4,
        seq_len=100,
        horizon=1,
        patch_len=16,
        stride=8,
        d_model=128,
        n_heads=4,
        d_ff=256,
        n_layers=3,
        dropout=0.1,
        align_end=False,
        n_static=0,
        static_table=None,
    ):
        super().__init__()
        self.embed = PatchEmbedding(n_features, seq_len, patch_len, stride, d_model,
                                    align_end)
        self.layers = nn.ModuleList([
            TransformerEncoderLayer(d_model, n_heads, d_ff, dropout)
            for _ in range(n_layers)
        ])
        self.norm = nn.LayerNorm(d_model)
        self.n_features, self.n_static = n_features, n_static
        n_tokens = self.embed.n_patches
        if n_static:
            table = torch.as_tensor(static_table, dtype=torch.float32)
            if table.ndim != 2 or table.shape[1] != n_static:
                raise ValueError(f"static_table must be (n_series, {n_static}), "
                                 f"got {tuple(table.shape)}")
            self.register_buffer("static_table", table)
            self.static_proj = nn.Linear(n_static, d_model)
            self.static_pos = nn.Parameter(torch.zeros(1, 1, d_model))
            nn.init.trunc_normal_(self.static_pos, std=0.02)
            n_tokens += 1
        # Flatten all tokens and project to the full horizon
        self.head = nn.Sequential(
            nn.Flatten(start_dim=1),
            nn.Dropout(dropout),
            nn.Linear(n_tokens * d_model, horizon),
        )

    def forward(self, x):                        # x: (B, L, C) [+ series_id channel]
        if self.n_static:
            ids = x[:, -1, self.n_features].round().long()
            s = self.static_proj(self.static_table[ids])[:, None] + self.static_pos
            x = torch.cat([s, self.embed(x[..., :self.n_features])], dim=1)   # (B, 1+P, D)
        else:
            x = self.embed(x)                    # (B, P, D)
        for layer in self.layers:
            x = layer(x)
        x = self.norm(x)
        out = self.head(x)                       # (B, horizon)
        if out.shape[1] == 1:
            out = out.squeeze(-1)                # match single-step convention
        return out


if __name__ == "__main__":
    # Sanity check
    m = PatchTST(n_features=4, seq_len=100, horizon=500)
    x = torch.randn(8, 100, 4)
    y = m(x)
    n = sum(p.numel() for p in m.parameters())
    print(f"out shape  : {tuple(y.shape)}")
    print(f"params     : {n:,}")
