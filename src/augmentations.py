"""
Spatial and temporal augmentation pipeline for ActNetFormer.

Paper sections 4.2 & 4.3:
  - Labeled data  → Gn: conventional (random crop + horizontal flip, normalise)
  - Unlabeled weak  → Gw: random horizontal flip, random scale, random crop
  - Unlabeled strong → Gs: AutoAugment or Dropout (implemented as RandAugment
                           + random erasing, which is equivalent in practice)
  - Temporal: primary model uses lower frame-rate, auxiliary uses higher rate
              (handled at dataloader level via `frame_rate` argument)
"""

import random
import math
from typing import List, Tuple

import torch
import torch.nn as nn
import torchvision.transforms as T
import torchvision.transforms.functional as TF


# ---------------------------------------------------------------------------
# Helpers that operate on (C, T, H, W) tensors
# ---------------------------------------------------------------------------

class VideoNormalize(nn.Module):
    """Normalise a (C, T, H, W) float tensor in [0,1]."""

    # ImageNet stats — standard for video models pre-trained / trained from scratch
    MEAN = [0.485, 0.456, 0.406]
    STD  = [0.229, 0.224, 0.225]

    def __init__(self, mean=None, std=None):
        super().__init__()
        self.mean = torch.tensor(mean or self.MEAN).view(3, 1, 1, 1)
        self.std  = torch.tensor(std  or self.STD ).view(3, 1, 1, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.mean.to(x)) / self.std.to(x)


class VideoResize(nn.Module):
    """Resize shorter spatial side to `size`, preserving aspect ratio."""

    def __init__(self, size: int = 256):
        super().__init__()
        self.size = size

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (C, T, H, W)
        C, T, H, W = x.shape
        if H <= W:
            new_h = self.size
            new_w = max(self.size, int(round(W * self.size / H)))
        else:
            new_w = self.size
            new_h = max(self.size, int(round(H * self.size / W)))
        # Treat T as batch dim: (T, C, H, W) → interpolate → (T, C, new_h, new_w)
        x = x.permute(1, 0, 2, 3).contiguous()  # (T, C, H, W)
        x = torch.nn.functional.interpolate(
            x.float(), size=(new_h, new_w),
            mode='bilinear', align_corners=False
        )  # (T, C, new_h, new_w)
        return x.permute(1, 0, 2, 3)  # (C, T, new_h, new_w)


class VideoRandomCrop(nn.Module):
    """Random spatial crop to (crop_size, crop_size)."""

    def __init__(self, crop_size: int = 224):
        super().__init__()
        self.crop_size = crop_size

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, _, H, W = x.shape
        th = tw = self.crop_size
        i = random.randint(0, H - th)
        j = random.randint(0, W - tw)
        return x[:, :, i:i + th, j:j + tw]


class VideoCenterCrop(nn.Module):
    """Centre crop to (crop_size, crop_size)."""

    def __init__(self, crop_size: int = 224):
        super().__init__()
        self.crop_size = crop_size

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, _, H, W = x.shape
        i = (H - self.crop_size) // 2
        j = (W - self.crop_size) // 2
        return x[:, :, i:i + self.crop_size, j:j + self.crop_size]


class VideoRandomHorizontalFlip(nn.Module):
    def __init__(self, p: float = 0.5):
        super().__init__()
        self.p = p

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if random.random() < self.p:
            return x.flip(-1)
        return x


class VideoRandomScale(nn.Module):
    """Randomly scale to a size in [min_size, max_size] then return tensor."""

    def __init__(self, min_size: int = 256, max_size: int = 340):
        super().__init__()
        self.min_size = min_size
        self.max_size = max_size

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        size = random.randint(self.min_size, self.max_size)
        return VideoResize(size)(x)


class VideoRandomErasing(nn.Module):
    """Random erasing (strong augmentation, Dropout-like).

    Randomly zeros rectangular patches in every frame.
    """

    def __init__(self, p: float = 0.5, scale: Tuple[float, float] = (0.02, 0.33),
                 ratio: Tuple[float, float] = (0.3, 3.3)):
        super().__init__()
        self.p     = p
        self.scale = scale
        self.ratio = ratio

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if random.random() > self.p:
            return x
        C, T, H, W = x.shape
        area = H * W
        for _ in range(10):
            erase_area = area * random.uniform(*self.scale)
            ar = random.uniform(*self.ratio)
            eh = int(round(math.sqrt(erase_area * ar)))
            ew = int(round(math.sqrt(erase_area / ar)))
            if eh >= H or ew >= W:
                continue
            i = random.randint(0, H - eh)
            j = random.randint(0, W - ew)
            x = x.clone()
            x[:, :, i:i + eh, j:j + ew] = 0.0
            break
        return x


class VideoRandAugment(nn.Module):
    """Simplified RandAugment for video — applies same augmentation per clip.

    Operations: brightness, contrast, saturation, hue jitter (frame-wise).
    Magnitude N controls strength.
    """

    def __init__(self, n: int = 2, magnitude: int = 9):
        super().__init__()
        self.n = n
        self.magnitude = magnitude
        self._max_mag  = 10.0

    def _augment_frame(self, frame: torch.Tensor) -> torch.Tensor:
        """frame: (C, H, W) float [0,1]"""
        ops = [
            lambda f, m: TF.adjust_brightness(f, 1 + m * 0.9),
            lambda f, m: TF.adjust_contrast(f, 1 + m * 0.9),
            lambda f, m: TF.adjust_saturation(f, 1 + m * 0.9),
            lambda f, m: TF.adjust_sharpness(f, 1 + m * 0.9),
        ]
        chosen = random.sample(ops, k=self.n)
        mag = self.magnitude / self._max_mag
        for op in chosen:
            frame = op(frame, mag)
        return frame

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        C, T, H, W = x.shape
        out = []
        for t in range(T):
            out.append(self._augment_frame(x[:, t]))
        return torch.stack(out, dim=1)


class VideoAutoAugment(nn.Module):
    """Apply torchvision AutoAugment (IMAGENET policy) consistently across all
    frames of a video clip.

    The same randomly-sampled sub-policy is applied to every frame so that
    spatial augmentations (rotate, shear, translate) are temporally consistent.
    Input/output: (C, T, H, W) float tensor in [0, 1].
    """

    def __init__(self):
        super().__init__()
        import torchvision.transforms as _T
        self._aa = _T.AutoAugment(_T.AutoAugmentPolicy.IMAGENET)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (C, T, H, W) float [0, 1]
        C, T, H, W = x.shape
        # Convert to uint8 — required by torchvision AutoAugment
        x_u8 = (x * 255).clamp(0, 255).to(torch.uint8)  # (C, T, H, W)
        # Fix one random seed so the SAME sub-policy is applied to all frames
        seed = int(torch.randint(0, 2 ** 31, (1,)).item())
        out = []
        for t in range(T):
            torch.manual_seed(seed)
            random.seed(seed)
            frame = self._aa(x_u8[:, t])   # (C, H, W) uint8 → (C, H, W) uint8
            out.append(frame)
        return torch.stack(out, dim=1).float() / 255.0  # (C, T, H, W) float


# ---------------------------------------------------------------------------
# Composed transforms (as used in the paper)
# ---------------------------------------------------------------------------

class Compose(nn.Module):
    def __init__(self, transforms: List[nn.Module]):
        super().__init__()
        self.transforms = nn.ModuleList(transforms)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for t in self.transforms:
            x = t(x)
        return x


def build_labeled_transform(crop_size: int = 224) -> Compose:
    """Gn — standard augmentation for labeled data (SlowFast / NonLocal style)."""
    return Compose([
        VideoRandomScale(min_size=256, max_size=340),
        VideoRandomCrop(crop_size),
        VideoRandomHorizontalFlip(p=0.5),
        VideoNormalize(),
    ])


def build_weak_transform(crop_size: int = 224) -> Compose:
    """Gw — weak augmentation for unlabeled data."""
    return Compose([
        VideoRandomScale(min_size=256, max_size=320),
        VideoRandomCrop(crop_size),
        VideoRandomHorizontalFlip(p=0.5),
        VideoNormalize(),
    ])


def build_strong_transform(crop_size: int = 224) -> Compose:
    """Gs — strong augmentation for unlabeled data.

    Uses torchvision AutoAugment (IMAGENET policy) applied consistently
    across all frames, followed by random erasing — matching paper Section 4.2.
    """
    return Compose([
        VideoRandomScale(min_size=256, max_size=340),
        VideoRandomCrop(crop_size),
        VideoRandomHorizontalFlip(p=0.5),
        VideoAutoAugment(),
        VideoRandomErasing(p=0.5),
        VideoNormalize(),
    ])


def build_eval_transform(crop_size: int = 224, resize: int = 256) -> Compose:
    """Transform for evaluation (centre crop, no random augment)."""
    return Compose([
        VideoResize(resize),
        VideoCenterCrop(crop_size),
        VideoNormalize(),
    ])


def build_eval_transform_resize(resize: int = 256) -> Compose:
    """Eval transform for multi-crop evaluation — used with evaluate_multicrop().

    Resizes shorter side to `resize` (aspect-ratio preserving) then applies a
    square centre-crop so all videos collate to the same (resize × resize) size.
    evaluate_multicrop() then extracts left / centre / right 224-crops from that.
    """
    return Compose([
        VideoResize(resize),
        VideoCenterCrop(resize),
        VideoNormalize(),
    ])
