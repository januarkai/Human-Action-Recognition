"""Feature bridge modules for ActNetFormer.

This module contains both the low-risk pooled bridge used for C1 and the
single-scale asymmetric bridge used for C2.

- C1: pooled feature bridge on top of backbone pooled features,
- C2: layer4 <- final ViT grid asymmetric attention bridge.

It is intentionally standalone so training integration can happen incrementally.
"""

from typing import Dict, Mapping, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


def _group_count(channels: int) -> int:
    groups = min(32, channels)
    while channels % groups != 0:
        groups //= 2
    return groups


class PooledFeatureProjector(nn.Module):
    """Project pooled features into a common bridge space."""

    def __init__(self, in_dim: int, out_dim: int, dropout: float = 0.0):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, out_dim),
            nn.LayerNorm(out_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class BridgeGate(nn.Module):
    """Learn how much auxiliary signal should influence each bridge dimension."""

    def __init__(self, dim: int, hidden_dim: Optional[int] = None):
        super().__init__()
        hidden_dim = dim if hidden_dim is None else hidden_dim
        self.net = nn.Sequential(
            nn.Linear(dim * 2, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, dim),
            nn.Sigmoid(),
        )

    def forward(
        self,
        primary_projected: torch.Tensor,
        auxiliary_projected: torch.Tensor,
    ) -> torch.Tensor:
        return self.net(torch.cat([primary_projected, auxiliary_projected], dim=-1))


class ConvEndpointAdapter(nn.Module):
    """Project a CNN endpoint into the shared bridge dimension."""

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv3d(in_channels, out_channels, kernel_size=1, bias=False),
            nn.GroupNorm(_group_count(out_channels), out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class TokenEndpointAdapter(nn.Module):
    """Project a ViT grid endpoint into the shared bridge dimension."""

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv3d(in_channels, out_channels, kernel_size=1, bias=False),
            nn.GroupNorm(_group_count(out_channels), out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class PrimaryQueriesAuxBridge(nn.Module):
    """Primary features query auxiliary features via single-scale attention."""

    def __init__(self, dim: int, num_heads: int = 4, dropout: float = 0.1):
        super().__init__()
        self.query_norm = nn.LayerNorm(dim)
        self.key_value_norm = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(
            embed_dim=dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.out = nn.Sequential(
            nn.Linear(dim, dim),
            nn.Dropout(dropout),
        )
        self.out_norm = nn.LayerNorm(dim)

    def forward(
        self,
        primary_map: torch.Tensor,
        auxiliary_map: torch.Tensor,
    ) -> torch.Tensor:
        batch_size, channels, frames, height, width = primary_map.shape
        primary_tokens = primary_map.flatten(2).transpose(1, 2)
        auxiliary_tokens = auxiliary_map.flatten(2).transpose(1, 2)

        attended, _ = self.attn(
            self.query_norm(primary_tokens),
            self.key_value_norm(auxiliary_tokens),
            self.key_value_norm(auxiliary_tokens),
            need_weights=False,
        )
        refined_tokens = self.out_norm(primary_tokens + self.out(attended))
        return refined_tokens.transpose(1, 2).reshape(batch_size, channels, frames, height, width)


class PooledDistillationBridge(nn.Module):
    """Fuse pooled primary and auxiliary features with a lightweight bridge.

    The bridge keeps the primary feature in its original dimensionality so it can
    be attached to the current training code without changing the primary head
    contract.
    """

    def __init__(
        self,
        primary_dim: int = 2048,
        auxiliary_dim: int = 384,
        bridge_dim: int = 256,
        num_classes: Optional[int] = None,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.primary_projector = PooledFeatureProjector(primary_dim, bridge_dim, dropout)
        self.auxiliary_projector = PooledFeatureProjector(auxiliary_dim, bridge_dim, dropout)
        self.gate = BridgeGate(bridge_dim)

        self.bridge_to_primary = nn.Sequential(
            nn.Linear(bridge_dim, primary_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.output_norm = nn.LayerNorm(primary_dim)
        self.head = nn.Linear(primary_dim, num_classes) if num_classes is not None else None

    def _resolve_inputs(
        self,
        primary_inputs,
        auxiliary_inputs,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        primary_features = (
            primary_inputs["pooled"]
            if isinstance(primary_inputs, Mapping)
            else primary_inputs
        )
        auxiliary_features = (
            auxiliary_inputs["pooled"]
            if isinstance(auxiliary_inputs, Mapping)
            else auxiliary_inputs
        )
        return primary_features, auxiliary_features

    def forward(
        self,
        primary_inputs,
        auxiliary_inputs,
    ) -> Dict[str, torch.Tensor]:
        primary_features, auxiliary_features = self._resolve_inputs(
            primary_inputs,
            auxiliary_inputs,
        )
        primary_projected = self.primary_projector(primary_features)
        auxiliary_projected = self.auxiliary_projector(auxiliary_features)

        gate = self.gate(primary_projected, auxiliary_projected)
        bridged = gate * auxiliary_projected + (1.0 - gate) * primary_projected
        bridge_residual = self.bridge_to_primary(bridged)
        fused_primary = self.output_norm(primary_features + bridge_residual)

        outputs = {
            "primary_projected": primary_projected,
            "auxiliary_projected": auxiliary_projected,
            "gate": gate,
            "bridged": bridged,
            "bridge_residual": bridge_residual,
            "fused_primary": fused_primary,
            "alignment": F.cosine_similarity(primary_projected, auxiliary_projected, dim=-1),
        }

        if self.head is not None:
            outputs["bridge_logits"] = self.head(fused_primary)

        return outputs

    def forward_from_endpoints(
        self,
        primary_outputs: Mapping[str, torch.Tensor],
        auxiliary_outputs: Mapping[str, torch.Tensor],
    ) -> Dict[str, torch.Tensor]:
        return self(primary_outputs, auxiliary_outputs)


class SingleScaleAsymmetricBridge(nn.Module):
    """C2 bridge: layer4 queries the final ViT grid at a shared bridge scale."""

    def __init__(
        self,
        primary_dim: int = 2048,
        auxiliary_dim: int = 384,
        primary_endpoint_channels: int = 2048,
        auxiliary_endpoint_channels: int = 384,
        bridge_dim: int = 256,
        num_heads: int = 4,
        num_classes: Optional[int] = None,
        dropout: float = 0.1,
        primary_endpoint_key: str = "layer4",
        auxiliary_endpoint_key: str = "grid_block12",
    ):
        super().__init__()
        self.primary_endpoint_key = primary_endpoint_key
        self.auxiliary_endpoint_key = auxiliary_endpoint_key

        self.primary_adapter = ConvEndpointAdapter(primary_endpoint_channels, bridge_dim)
        self.auxiliary_adapter = TokenEndpointAdapter(auxiliary_endpoint_channels, bridge_dim)
        self.cross_bridge = PrimaryQueriesAuxBridge(
            dim=bridge_dim,
            num_heads=num_heads,
            dropout=dropout,
        )
        self.pool = nn.AdaptiveAvgPool3d((1, 1, 1))
        self.primary_pool_norm = nn.LayerNorm(bridge_dim)
        self.auxiliary_pool_norm = nn.LayerNorm(bridge_dim)
        self.bridged_pool_norm = nn.LayerNorm(bridge_dim)
        self.gate = BridgeGate(bridge_dim)
        self.bridge_to_primary = nn.Sequential(
            nn.Linear(bridge_dim, primary_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.output_norm = nn.LayerNorm(primary_dim)
        self.head = nn.Linear(primary_dim, num_classes) if num_classes is not None else None

    def _pool_map(self, x: torch.Tensor) -> torch.Tensor:
        return self.pool(x).flatten(1)

    def forward(
        self,
        primary_inputs: Mapping[str, torch.Tensor],
        auxiliary_inputs: Mapping[str, torch.Tensor],
    ) -> Dict[str, torch.Tensor]:
        if not isinstance(primary_inputs, Mapping) or not isinstance(auxiliary_inputs, Mapping):
            raise TypeError("SingleScaleAsymmetricBridge expects endpoint dictionaries")

        primary_map = self.primary_adapter(primary_inputs[self.primary_endpoint_key])
        auxiliary_map = self.auxiliary_adapter(auxiliary_inputs[self.auxiliary_endpoint_key])
        bridged_map = self.cross_bridge(primary_map, auxiliary_map)

        primary_projected = self.primary_pool_norm(self._pool_map(primary_map))
        auxiliary_projected = self.auxiliary_pool_norm(self._pool_map(auxiliary_map))
        bridged = self.bridged_pool_norm(self._pool_map(bridged_map))

        gate = self.gate(primary_projected, bridged)
        gated_bridge = gate * bridged + (1.0 - gate) * primary_projected
        bridge_residual = self.bridge_to_primary(gated_bridge)
        fused_primary = self.output_norm(primary_inputs["pooled"] + bridge_residual)

        outputs = {
            "primary_projected": primary_projected,
            "auxiliary_projected": auxiliary_projected,
            "gate": gate,
            "bridged": bridged,
            "bridge_map": bridged_map,
            "bridge_residual": bridge_residual,
            "fused_primary": fused_primary,
            "alignment": F.cosine_similarity(primary_projected, auxiliary_projected, dim=-1),
        }
        if self.head is not None:
            outputs["bridge_logits"] = self.head(fused_primary)
        return outputs

    def forward_from_endpoints(
        self,
        primary_outputs: Mapping[str, torch.Tensor],
        auxiliary_outputs: Mapping[str, torch.Tensor],
    ) -> Dict[str, torch.Tensor]:
        return self(primary_outputs, auxiliary_outputs)


class DualScaleAsymmetricBridge(nn.Module):
    """C3 bridge: two parallel cross-attention paths at layer3+layer4 scales.

    Shallow path: layer3 (1024, 8, 14, 14) queries grid_block6 (384, 8, 14, 14).
    Deep    path: layer4 (2048, 8,  7,  7) queries grid_block12 (384, 8, 14, 14).
    Both bridge maps are pooled, concatenated, projected into a combined residual
    that is added back to the primary pooled feature.
    """

    def __init__(
        self,
        primary_dim: int = 2048,
        auxiliary_dim: int = 384,
        shallow_primary_channels: int = 1024,
        deep_primary_channels: int = 2048,
        shallow_auxiliary_channels: int = 384,
        deep_auxiliary_channels: int = 384,
        bridge_dim: int = 256,
        num_heads: int = 4,
        num_classes: Optional[int] = None,
        dropout: float = 0.1,
        shallow_primary_key: str = "layer3",
        deep_primary_key: str = "layer4",
        shallow_auxiliary_key: str = "grid_block6",
        deep_auxiliary_key: str = "grid_block12",
    ):
        super().__init__()
        self.shallow_primary_key = shallow_primary_key
        self.deep_primary_key = deep_primary_key
        self.shallow_auxiliary_key = shallow_auxiliary_key
        self.deep_auxiliary_key = deep_auxiliary_key

        # Shallow path adapters (layer3 and grid_block6, both 14×14 spatial)
        self.shallow_primary_adapter = ConvEndpointAdapter(shallow_primary_channels, bridge_dim)
        self.shallow_auxiliary_adapter = TokenEndpointAdapter(shallow_auxiliary_channels, bridge_dim)
        self.shallow_bridge = PrimaryQueriesAuxBridge(
            dim=bridge_dim, num_heads=num_heads, dropout=dropout
        )

        # Deep path adapters (layer4 at 7×7 queries grid_block12 at 14×14)
        self.deep_primary_adapter = ConvEndpointAdapter(deep_primary_channels, bridge_dim)
        self.deep_auxiliary_adapter = TokenEndpointAdapter(deep_auxiliary_channels, bridge_dim)
        self.deep_bridge = PrimaryQueriesAuxBridge(
            dim=bridge_dim, num_heads=num_heads, dropout=dropout
        )

        # Pooling and scale fusion
        self.pool = nn.AdaptiveAvgPool3d((1, 1, 1))
        self.shallow_pool_norm = nn.LayerNorm(bridge_dim)
        self.deep_pool_norm = nn.LayerNorm(bridge_dim)
        self.combine = nn.Sequential(
            nn.Linear(bridge_dim * 2, bridge_dim),
            nn.LayerNorm(bridge_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.primary_pool_norm = nn.LayerNorm(bridge_dim)
        self.auxiliary_pool_norm = nn.LayerNorm(bridge_dim)

        # Project primary pooled feature to bridge_dim for gate computation
        self.primary_bridge_proj = nn.Linear(primary_dim, bridge_dim)

        self.gate = BridgeGate(bridge_dim)
        self.bridge_to_primary = nn.Sequential(
            nn.Linear(bridge_dim, primary_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.output_norm = nn.LayerNorm(primary_dim)
        self.head = nn.Linear(primary_dim, num_classes) if num_classes is not None else None

    def _pool_map(self, x: torch.Tensor) -> torch.Tensor:
        return self.pool(x).flatten(1)

    def forward(
        self,
        primary_inputs: Mapping[str, torch.Tensor],
        auxiliary_inputs: Mapping[str, torch.Tensor],
    ) -> Dict[str, torch.Tensor]:
        if not isinstance(primary_inputs, Mapping) or not isinstance(auxiliary_inputs, Mapping):
            raise TypeError("DualScaleAsymmetricBridge expects endpoint dictionaries")

        # --- Shallow path (layer3 ↔ grid_block6) ---
        shallow_primary_map = self.shallow_primary_adapter(
            primary_inputs[self.shallow_primary_key]
        )
        shallow_auxiliary_map = self.shallow_auxiliary_adapter(
            auxiliary_inputs[self.shallow_auxiliary_key]
        )
        shallow_bridged_map = self.shallow_bridge(shallow_primary_map, shallow_auxiliary_map)
        shallow_pooled = self.shallow_pool_norm(self._pool_map(shallow_bridged_map))

        # --- Deep path (layer4 ↔ grid_block12) ---
        deep_primary_map = self.deep_primary_adapter(
            primary_inputs[self.deep_primary_key]
        )
        deep_auxiliary_map = self.deep_auxiliary_adapter(
            auxiliary_inputs[self.deep_auxiliary_key]
        )
        deep_bridged_map = self.deep_bridge(deep_primary_map, deep_auxiliary_map)
        deep_pooled = self.deep_pool_norm(self._pool_map(deep_bridged_map))

        # --- Fuse scales ---
        combined = self.combine(torch.cat([shallow_pooled, deep_pooled], dim=-1))

        # Diagnostic projections using deep adapters as representative scale
        primary_projected = self.primary_pool_norm(self._pool_map(deep_primary_map))
        auxiliary_projected = self.auxiliary_pool_norm(self._pool_map(deep_auxiliary_map))

        # Gate: blend combined bridge signal with primary-in-bridge-space
        primary_in_bridge = self.primary_bridge_proj(primary_inputs["pooled"])
        gate = self.gate(primary_in_bridge, combined)
        gated_bridge = gate * combined + (1.0 - gate) * primary_in_bridge

        bridge_residual = self.bridge_to_primary(gated_bridge)
        fused_primary = self.output_norm(primary_inputs["pooled"] + bridge_residual)

        outputs = {
            "primary_projected": primary_projected,
            "auxiliary_projected": auxiliary_projected,
            "gate": gate,
            "shallow_pooled": shallow_pooled,
            "deep_pooled": deep_pooled,
            "combined": combined,
            "bridge_residual": bridge_residual,
            "fused_primary": fused_primary,
            "alignment": F.cosine_similarity(primary_projected, auxiliary_projected, dim=-1),
        }
        if self.head is not None:
            outputs["bridge_logits"] = self.head(fused_primary)
        return outputs

    def forward_from_endpoints(
        self,
        primary_outputs: Mapping[str, torch.Tensor],
        auxiliary_outputs: Mapping[str, torch.Tensor],
    ) -> Dict[str, torch.Tensor]:
        return self(primary_outputs, auxiliary_outputs)