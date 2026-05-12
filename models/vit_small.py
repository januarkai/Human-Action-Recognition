"""
ViT-S (Video Transformer) — Auxiliary model in ActNetFormer.

Follows:
  - DeiT-S architecture (Touvron et al., 2021): dim=384, heads=6, depth=12
  - Divided space-time attention from TimeSformer (Bertasius et al., 2021)

Input: (B, C, T, H, W)  where T=8, H=W=224
Output: class logits (B, num_classes)
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

class PatchEmbed(nn.Module):
    """Spatial patch embedding — same patch is used per frame."""

    def __init__(self, img_size=224, patch_size=16, in_channels=3, embed_dim=384):
        super().__init__()
        self.num_patches_per_frame = (img_size // patch_size) ** 2
        self.proj = nn.Conv2d(in_channels, embed_dim,
                              kernel_size=patch_size, stride=patch_size)

    def forward(self, x):
        """x: (B, C, T, H, W) → (B, T*N, D)"""
        B, C, T, H, W = x.shape
        # Fold T into batch for 2-D conv
        x = x.permute(0, 2, 1, 3, 4).contiguous().view(B * T, C, H, W)
        x = self.proj(x)                    # (B*T, D, h, w)
        x = x.flatten(2).transpose(1, 2)    # (B*T, N, D)
        N = x.shape[1]
        x = x.reshape(B, T * N, -1)         # (B, T*N, D)
        return x, T, N


class DividedAttention(nn.Module):
    """Divided Space-Time Self-Attention (TimeSformer).

    Temporal attention is computed across frames for each spatial position,
    spatial attention across patches within each frame.
    """

    def __init__(self, dim, num_heads, attn_drop=0.0, proj_drop=0.0):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim  = dim // num_heads
        self.scale     = self.head_dim ** -0.5

        self.norm_temporal = nn.LayerNorm(dim)
        self.norm_spatial  = nn.LayerNorm(dim)

        self.q_t = nn.Linear(dim, dim)
        self.kv_t = nn.Linear(dim, 2 * dim)
        self.proj_t = nn.Linear(dim, dim)

        self.q_s  = nn.Linear(dim, dim)
        self.kv_s = nn.Linear(dim, 2 * dim)
        self.proj_s = nn.Linear(dim, dim)

        self.attn_drop = nn.Dropout(attn_drop)
        self.proj_drop = nn.Dropout(proj_drop)

    def _attn(self, q, kv_module, x, proj):
        B, L, D = x.shape
        H = self.num_heads
        q_  = q(x).reshape(B, L, H, self.head_dim).transpose(1, 2)
        k_, v_ = kv_module(x).chunk(2, dim=-1)
        k_ = k_.reshape(B, L, H, self.head_dim).transpose(1, 2)
        v_ = v_.reshape(B, L, H, self.head_dim).transpose(1, 2)
        attn = (q_ @ k_.transpose(-2, -1)) * self.scale
        attn = self.attn_drop(attn.softmax(dim=-1))
        out  = (attn @ v_).transpose(1, 2).reshape(B, L, D)
        return self.proj_drop(proj(out))

    def forward(self, x, T, N):
        """x: (B, T*N, D)"""
        B, TN, D = x.shape
        # --- temporal attention ---
        xt = x.reshape(B, T, N, D)
        xt = xt.permute(0, 2, 1, 3).contiguous().reshape(B * N, T, D)
        xt = xt + self._attn(self.q_t, self.kv_t,
                             self.norm_temporal(xt), self.proj_t)
        xt = xt.reshape(B, N, T, D).permute(0, 2, 1, 3).contiguous().reshape(B, TN, D)
        x = x + xt

        # --- spatial attention ---
        xs = x.reshape(B, T, N, D).reshape(B * T, N, D)
        xs = xs + self._attn(self.q_s, self.kv_s,
                             self.norm_spatial(xs), self.proj_s)
        x = xs.reshape(B, T, N, D).reshape(B, TN, D)
        return x


class TransformerBlock(nn.Module):
    def __init__(self, dim, num_heads, mlp_ratio=4.0,
                 drop=0.0, attn_drop=0.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn  = DividedAttention(dim, num_heads,
                                      attn_drop=attn_drop, proj_drop=drop)
        self.norm2 = nn.LayerNorm(dim)
        mlp_hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, mlp_hidden),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(mlp_hidden, dim),
            nn.Dropout(drop),
        )

    def forward(self, x, T, N):
        x = x + self.attn(self.norm1(x), T, N)
        x = x + self.mlp(self.norm2(x))
        return x


# ---------------------------------------------------------------------------
# ViT-S (DeiT-S + divided space-time attention)
# ---------------------------------------------------------------------------

class ViTSmall(nn.Module):
    """Video ViT-S: dim=384, heads=6, depth=12  (auxiliary model).

    Args:
        num_classes (int): Output classes.
        num_frames (int): Number of input frames T.
        img_size (int): Spatial resolution H=W.
        patch_size (int): Patch size (16 → 14×14 patches per frame).
        embed_dim (int): Token dimension (384 for ViT-S / DeiT-S).
        depth (int): Number of transformer blocks.
        num_heads (int): Number of attention heads.
        dropout (float): Classifier dropout.
    """

    def __init__(
        self,
        num_classes: int = 101,
        num_frames:  int = 8,
        img_size:    int = 224,
        patch_size:  int = 16,
        embed_dim:   int = 384,
        depth:       int = 12,
        num_heads:   int = 6,
        mlp_ratio:   float = 4.0,
        dropout:     float = 0.0,
        attn_drop:   float = 0.0,
    ):
        super().__init__()
        self.patch_embed = PatchEmbed(img_size, patch_size, 3, embed_dim)
        num_patches = self.patch_embed.num_patches_per_frame

        # Class token + positional embeddings
        self.cls_token  = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed  = nn.Parameter(
            torch.zeros(1, num_patches + 1, embed_dim))      # spatial pos
        self.time_embed = nn.Parameter(
            torch.zeros(1, num_frames, embed_dim))            # temporal pos
        self.pos_drop   = nn.Dropout(dropout)

        self.blocks = nn.ModuleList([
            TransformerBlock(embed_dim, num_heads, mlp_ratio,
                             drop=dropout, attn_drop=attn_drop)
            for _ in range(depth)
        ])

        self.norm = nn.LayerNorm(embed_dim)
        self.head = nn.Linear(embed_dim, num_classes)

        self._init_weights()

    def _init_weights(self):
        nn.init.trunc_normal_(self.cls_token,  std=0.02)
        nn.init.trunc_normal_(self.pos_embed,  std=0.02)
        nn.init.trunc_normal_(self.time_embed, std=0.02)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LayerNorm):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def _tokens_to_grid(
        self,
        tokens: torch.Tensor,
        batch_size: int,
        num_frames: int,
        num_patches_per_frame: int,
    ) -> torch.Tensor:
        grid_size = int(math.sqrt(num_patches_per_frame))
        if grid_size * grid_size != num_patches_per_frame:
            raise ValueError(
                "Patch tokens do not form a square spatial grid: "
                f"got {num_patches_per_frame} patches per frame"
            )

        return (
            tokens.reshape(batch_size, num_frames, grid_size, grid_size, -1)
            .permute(0, 4, 1, 2, 3)
            .contiguous()
        )

    def forward(
        self,
        x,
        return_features: bool = False,
        return_endpoints: bool = False,
        endpoint_blocks=(5, 11),
    ):
        """
        Args:
            x: (B, C, T, H, W)
            return_features: also return the pooled feature (for contrastive loss).
            return_endpoints: if True return a dictionary with logits, pooled
                              features, and selected token/grid endpoints.
            endpoint_blocks: zero-based transformer block indices to expose when
                             return_endpoints=True.
        Returns:
            logits (B, num_classes)  [, features (B, embed_dim)]
        """
        B = x.shape[0]

        tokens, T, N = self.patch_embed(x)   # (B, T*N, D)

        # Add spatial positional embedding (broadcast over T)
        spatial_pos = self.pos_embed[:, 1:, :]          # (1, N, D)
        cls_pos     = self.pos_embed[:, :1, :]           # (1, 1, D)
        # Broadcast spatial pos across frames
        spatial_pos = spatial_pos.unsqueeze(1).expand(-1, T, -1, -1)  # (1,T,N,D)
        spatial_pos = spatial_pos.reshape(1, T * N, -1)
        tokens = tokens + spatial_pos

        # Add temporal positional embedding (broadcast over N spatial patches)
        time_pos = self.time_embed[:, :T, :].unsqueeze(2)   # (1, T, 1, D)
        time_pos = time_pos.expand(-1, -1, N, -1).reshape(1, T * N, -1)
        tokens = tokens + time_pos

        # Prepend class token
        cls = self.cls_token.expand(B, -1, -1)
        tokens = torch.cat([cls, tokens], dim=1)    # (B, 1+T*N, D)
        tokens = self.pos_drop(tokens)

        # Strip cls once; divided attention operates on patch tokens only.
        tokens  = tokens[:, 1:, :]      # (B, T*N, D)

        endpoint_indices = {
            int(index) for index in endpoint_blocks
            if 0 <= int(index) < len(self.blocks)
        } if return_endpoints else set()
        endpoint_tokens = {} if return_endpoints else None

        for block_index, blk in enumerate(self.blocks):
            tokens = blk(tokens, T, N)  # (B, T*N, D) → (B, T*N, D)
            if return_endpoints and block_index in endpoint_indices:
                endpoint_tokens[block_index + 1] = tokens

        feat   = self.norm(tokens.mean(dim=1))   # (B, D)
        logits = self.head(feat)

        if return_endpoints:
            endpoints = {
                "logits": logits,
                "pooled": feat,
            }
            for block_number, block_tokens in sorted(endpoint_tokens.items()):
                endpoints[f"tokens_block{block_number}"] = block_tokens
                endpoints[f"grid_block{block_number}"] = self._tokens_to_grid(
                    block_tokens,
                    B,
                    T,
                    N,
                )
            return endpoints

        if return_features:
            return logits, feat
        return logits
