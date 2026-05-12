"""
ActNetFormer — combined primary + auxiliary model wrapper.

Exposes the full cross-architecture framework described in:
  "ActNetFormer: Transformer-ResNet Hybrid Method for
   Semi-Supervised Action Recognition in Videos", ICPR 2024.
"""

from .resnet3d  import ResNet3D50
from .vit_small import ViTSmall
from .feature_bridge import (
  BridgeGate,
  ConvEndpointAdapter,
  DualScaleAsymmetricBridge,
  PooledDistillationBridge,
  PooledFeatureProjector,
  PrimaryQueriesAuxBridge,
  SingleScaleAsymmetricBridge,
  TokenEndpointAdapter,
)

__all__ = [
  "BridgeGate",
  "ConvEndpointAdapter",
  "DualScaleAsymmetricBridge",
  "PooledDistillationBridge",
  "PooledFeatureProjector",
  "PrimaryQueriesAuxBridge",
  "ResNet3D50",
  "SingleScaleAsymmetricBridge",
  "TokenEndpointAdapter",
  "ViTSmall",
]
