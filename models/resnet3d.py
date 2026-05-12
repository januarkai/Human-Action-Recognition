"""
3D-ResNet50 — Primary model in ActNetFormer.

Architecture follows:
  Feichtenhofer et al., "SlowFast Networks for Video Recognition", ICCV 2019.
Input: (B, C, T, H, W)  where T=8, H=W=224
Output: class logits (B, num_classes)
"""

import torch
import torch.nn as nn


# GroupNorm helper — works correctly with batch_size=1
def _norm(channels: int) -> nn.Module:
    """GroupNorm with 32 groups (or fewer if channels < 32)."""
    groups = min(32, channels)
    # channels must be divisible by groups
    while channels % groups != 0:
        groups //= 2
    return nn.GroupNorm(groups, channels)


# ---------------------------------------------------------------------------
# Basic building blocks
# ---------------------------------------------------------------------------

class Bottleneck3D(nn.Module):
    expansion = 4

    def __init__(self, in_channels, mid_channels, stride=1,
                 temporal_stride=1, downsample=None):
        super().__init__()
        self.conv1 = nn.Conv3d(in_channels, mid_channels, kernel_size=1, bias=False)
        self.bn1   = _norm(mid_channels)

        self.conv2 = nn.Conv3d(
            mid_channels, mid_channels,
            kernel_size=(3, 3, 3),
            stride=(temporal_stride, stride, stride),
            padding=(1, 1, 1), bias=False
        )
        self.bn2 = _norm(mid_channels)

        self.conv3 = nn.Conv3d(mid_channels, mid_channels * self.expansion,
                               kernel_size=1, bias=False)
        self.bn3   = _norm(mid_channels * self.expansion)
        self.relu  = nn.ReLU(inplace=True)
        self.downsample = downsample

    def forward(self, x):
        identity = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.relu(self.bn2(self.conv2(out)))
        out = self.bn3(self.conv3(out))
        if self.downsample is not None:
            identity = self.downsample(x)
        out = self.relu(out + identity)
        return out


# ---------------------------------------------------------------------------
# ResNet3D-50
# ---------------------------------------------------------------------------

class ResNet3D50(nn.Module):
    """3D-ResNet50 for video classification (primary model in ActNetFormer).

    Args:
        num_classes (int): Number of output classes.
        dropout (float): Dropout probability before the classifier head.
    """

    def __init__(self, num_classes: int = 101, dropout: float = 0.5):
        super().__init__()

        self.stem = nn.Sequential(
            nn.Conv3d(3, 64, kernel_size=(1, 7, 7), stride=(1, 2, 2),
                      padding=(0, 3, 3), bias=False),
            _norm(64),
            nn.ReLU(inplace=True),
            nn.MaxPool3d(kernel_size=(1, 3, 3), stride=(1, 2, 2), padding=(0, 1, 1)),
        )

        self.layer1 = self._make_layer(64,  64,  blocks=3, stride=1)
        self.layer2 = self._make_layer(256, 128, blocks=4, stride=2)
        self.layer3 = self._make_layer(512, 256, blocks=6, stride=2)
        self.layer4 = self._make_layer(1024, 512, blocks=3, stride=2)

        self.avgpool = nn.AdaptiveAvgPool3d((1, 1, 1))
        self.dropout = nn.Dropout(p=dropout)
        self.fc = nn.Linear(2048, num_classes)

        self._init_weights()

    def _make_layer(self, in_channels, mid_channels, blocks, stride):
        out_channels = mid_channels * Bottleneck3D.expansion
        downsample = None
        if stride != 1 or in_channels != out_channels:
            downsample = nn.Sequential(
                nn.Conv3d(in_channels, out_channels,
                          kernel_size=1,
                          stride=(1, stride, stride), bias=False),
                _norm(out_channels),
            )
        layers = [Bottleneck3D(in_channels, mid_channels,
                               stride=stride, downsample=downsample)]
        for _ in range(1, blocks):
            layers.append(Bottleneck3D(out_channels, mid_channels))
        return nn.Sequential(*layers)

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv3d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out',
                                        nonlinearity='relu')
            elif isinstance(m, nn.GroupNorm):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def load_imagenet_weights(self, verbose: bool = True) -> None:
        """Inflate ImageNet-pretrained 2D ResNet-50 weights into this 3D model.

        Inflation strategy (Carreira & Zisserman, I3D, CVPR 2017):
          - 1×1 convs and the stem 1×7×7 (T=1): unsqueeze temporal dim, no rescaling.
          - 3×3 conv → 3×3×3 conv: repeat weight T times along temporal axis and
            divide by T so the temporal average preserves the original 2D response.
          - BatchNorm weight/bias → GroupNorm weight/bias (same shape, copied directly).
          - BN running stats and num_batches_tracked are skipped (GN has none).
          - FC weights are skipped (different num_classes than ImageNet-1k).
        """
        try:
            import torchvision
        except ImportError:
            raise ImportError("torchvision is required for load_imagenet_weights()")

        src_sd = torchvision.models.resnet50(weights="IMAGENET1K_V1").state_dict()
        dst_sd = self.state_dict()

        # Stem rename: 2D conv1/bn1 → 3D stem.0 / stem.1
        key_map = {
            "conv1.weight": "stem.0.weight",
            "bn1.weight":   "stem.1.weight",
            "bn1.bias":     "stem.1.bias",
        }
        # All layer* keys keep the same name (BN→GN weight/bias shapes match)
        for k in src_sd:
            if k.startswith("layer") and k not in key_map:
                key_map[k] = k

        new_sd   = {k: v.clone() for k, v in dst_sd.items()}
        loaded   = 0
        skipped  = []

        for src_key, dst_key in key_map.items():
            if src_key not in src_sd or dst_key not in dst_sd:
                skipped.append(src_key)
                continue

            src_w = src_sd[src_key]
            dst_w = dst_sd[dst_key]

            if src_w.shape == dst_w.shape:
                # BN weight/bias, 1-D tensors — direct copy
                new_sd[dst_key] = src_w.clone()
                loaded += 1

            elif src_w.dim() == 4 and dst_w.dim() == 5:
                # Conv weight: (Co, Ci, H, W) → (Co, Ci, T, H, W)
                T = dst_w.shape[2]
                inflated = src_w.unsqueeze(2).repeat(1, 1, T, 1, 1) / T
                if inflated.shape == dst_w.shape:
                    new_sd[dst_key] = inflated
                    loaded += 1
                else:
                    skipped.append(src_key)
            else:
                # BN running_mean/var, num_batches_tracked, fc — skip
                skipped.append(src_key)

        self.load_state_dict(new_sd)
        if verbose:
            print(f"[ResNet3D] Inflated {loaded} tensors from ImageNet ResNet-50  "
                  f"({len(skipped)} skipped: BN running stats, FC, shape mismatches)")

    def forward(
        self,
        x,
        return_features: bool = False,
        return_endpoints: bool = False,
    ):
        """
        Args:
            x: (B, C, T, H, W)
            return_features: if True also return the pooled feature vector
                             (used for contrastive learning).
            return_endpoints: if True return a dictionary with logits, pooled
                              features, and selected intermediate feature maps.
        Returns:
            logits (B, num_classes)  [, features (B, 2048)]
        """
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x3 = self.layer3(x)
        x4 = self.layer4(x3)
        x = self.avgpool(x4)
        feat = torch.flatten(x, 1)          # (B, 2048)
        logits = self.fc(self.dropout(feat))

        if return_endpoints:
            return {
                "logits": logits,
                "pooled": feat,
                "layer3": x3,
                "layer4": x4,
            }

        if return_features:
            return logits, feat
        return logits
