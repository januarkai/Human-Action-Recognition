"""
Training and evaluation engine for ActNetFormer.

One epoch of semi-supervised training:
  For each batch:
    1. Forward labeled data through both models → supervised losses
    2. Forward unlabeled (weak) through both models (no grad for pseudo-label teacher)
    3. Forward unlabeled (strong) through both models → pseudo-label losses
    4. Compute contrastive loss from weak-aug features
    5. Backprop total loss

Evaluation:
  5 clips × 3 crops → average softmax → top-1 / top-5 accuracy
"""

import time
from typing import Dict, Optional

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.amp import autocast, GradScaler

from src.losses import (
    ActNetFormerLoss,
    bridge_alignment_loss,
    bridge_supervised_loss,
    pseudo_label_loss,
    supervised_loss,
)


# ---------------------------------------------------------------------------
# Meters
# ---------------------------------------------------------------------------

class AverageMeter:
    def __init__(self):
        self.reset()

    def reset(self):
        self.val = self.avg = self.sum = self.count = 0.0

    def update(self, val: float, n: int = 1):
        self.val    = val
        self.sum   += val * n
        self.count += n
        self.avg    = self.sum / max(self.count, 1)


def accuracy(output: torch.Tensor, target: torch.Tensor,
             topk=(1, 5)):
    """Compute top-k accuracies."""
    maxk = max(topk)
    batch_size = target.size(0)
    _, pred = output.topk(maxk, dim=1, largest=True, sorted=True)
    pred = pred.t()
    correct = pred.eq(target.view(1, -1).expand_as(pred))
    res = []
    for k in topk:
        n_correct = correct[:k].reshape(-1).float().sum()
        res.append((n_correct * 100.0 / batch_size).item())
    return res


def _unwrap_module(module: nn.Module) -> nn.Module:
    return module.module if isinstance(module, nn.DataParallel) else module


@torch.no_grad()
def update_ema_model(
    teacher: nn.Module,
    student: nn.Module,
    momentum: float,
) -> None:
    """Update teacher weights as an exponential moving average of student."""
    teacher_state = _unwrap_module(teacher).state_dict()
    student_state = _unwrap_module(student).state_dict()
    for key, teacher_tensor in teacher_state.items():
        student_tensor = student_state[key]
        if torch.is_floating_point(teacher_tensor):
            teacher_tensor.mul_(momentum).add_(student_tensor, alpha=1.0 - momentum)
        else:
            teacher_tensor.copy_(student_tensor)


# ---------------------------------------------------------------------------
# Training epoch
# ---------------------------------------------------------------------------

def train_one_epoch(
    primary:    nn.Module,
    auxiliary:  nn.Module,
    criterion:  ActNetFormerLoss,
    optimizer:  torch.optim.Optimizer,
    loader:     DataLoader,
    device:     torch.device,
    epoch:      int,
    scaler:     GradScaler,
    primary_teacher: Optional[nn.Module] = None,
    auxiliary_teacher: Optional[nn.Module] = None,
    feature_bridge: Optional[nn.Module] = None,
    bridge_start_epoch: int = 1,
    pseudo_loss_weight: float = 1.0,
    ema_momentum: float = 0.996,
    log_freq:   int = 20,
    logger=None,
) -> Dict[str, float]:
    """Run one training epoch.

    Loader must yield:
        Either the legacy 4-tuple:
            l_frames  (Bl, C, T, H, W)
            labels    (Bl,)
            u_weak    (Bu, C, T, H, W)
            u_strong  (Bu, C, T, H, W)

        Or the Phase A 7-tuple with differential frame rates:
            l_frames_primary
            l_frames_aux
            labels
            u_weak_primary
            u_weak_aux
            u_strong_primary
            u_strong_aux
    """
    primary.train()
    auxiliary.train()
    use_feature_bridge = feature_bridge is not None and epoch >= bridge_start_epoch
    if feature_bridge is not None:
        feature_bridge.train()
    if primary_teacher is not None:
        primary_teacher.eval()
    if auxiliary_teacher is not None:
        auxiliary_teacher.eval()

    meters = {k: AverageMeter() for k in
              [
                  "total",
                  "ls_z",
                  "ls_a",
                  "lu_z",
                  "lu_a",
                  "lca",
                  "ls_bridge",
                  "l_align",
                  "bridge_gate",
                  "top1_z",
              ]}
    t0 = time.time()

    for step, batch in enumerate(loader):
        if len(batch) == 7:
            (
                l_frames_primary,
                l_frames_aux,
                labels,
                u_weak_primary,
                u_weak_aux,
                u_strong_primary,
                u_strong_aux,
            ) = batch
        else:
            l_frames_primary, labels, u_weak_primary, u_strong_primary = batch
            l_frames_aux = l_frames_primary
            u_weak_aux = u_weak_primary
            u_strong_aux = u_strong_primary

        l_frames_primary = l_frames_primary.to(device, non_blocking=True)
        l_frames_aux     = l_frames_aux.to(device, non_blocking=True)
        labels           = labels.to(device, non_blocking=True)
        u_weak_primary   = u_weak_primary.to(device, non_blocking=True)
        u_weak_aux       = u_weak_aux.to(device, non_blocking=True)
        u_strong_primary = u_strong_primary.to(device, non_blocking=True)
        u_strong_aux     = u_strong_aux.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        with autocast(device_type=device.type):
            # --- Labeled forward ---
            if use_feature_bridge:
                primary_l = primary(l_frames_primary, return_endpoints=True)
                auxiliary_l = auxiliary(l_frames_aux, return_endpoints=True)
                log_p_l = primary_l["logits"]
                log_a_l = auxiliary_l["logits"]
            else:
                log_p_l, _ = primary(l_frames_primary, return_features=True)
                log_a_l, _ = auxiliary(l_frames_aux,   return_features=True)

            # --- Weak teacher logits only (no graph needed for pseudo-labeling) ---
            with torch.no_grad():
                teacher_primary = primary_teacher if primary_teacher is not None else primary
                teacher_auxiliary = auxiliary_teacher if auxiliary_teacher is not None else auxiliary
                log_p_w = teacher_primary(u_weak_primary)
                log_a_w = teacher_auxiliary(u_weak_aux)

            # --- Strong student forward ---
            if use_feature_bridge:
                primary_s = primary(u_strong_primary, return_endpoints=True)
                auxiliary_s = auxiliary(u_strong_aux, return_endpoints=True)
                log_p_s = primary_s["logits"]
                log_a_s = auxiliary_s["logits"]
            else:
                log_p_s, _ = primary(u_strong_primary, return_features=True)
                log_a_s, _ = auxiliary(u_strong_aux,   return_features=True)

            ls_z = supervised_loss(log_p_l, labels)
            ls_a = supervised_loss(log_a_l, labels)
            lu_z = pseudo_label_loss(
                log_p_s,
                log_a_w,
                getattr(criterion, "threshold_lu_z", criterion.threshold),
            )
            lu_a = pseudo_label_loss(
                log_a_s,
                log_p_w,
                getattr(criterion, "threshold_lu_a", criterion.threshold),
            )
            supervised_total = (ls_z + ls_a) + (
                criterion.gamma * pseudo_loss_weight * (lu_z + lu_a)
            )

            zero = supervised_total.detach().new_zeros(())
            ls_bridge = zero
            l_align = zero
            bridge_gate = zero

            if use_feature_bridge:
                bridge_l = feature_bridge(primary_l, auxiliary_l)
                bridge_s = feature_bridge(primary_s, auxiliary_s)

                ls_bridge = bridge_supervised_loss(bridge_l["bridge_logits"], labels)
                l_align_l = bridge_alignment_loss(
                    bridge_l["primary_projected"],
                    bridge_l["auxiliary_projected"],
                )
                l_align_s = bridge_alignment_loss(
                    bridge_s["primary_projected"],
                    bridge_s["auxiliary_projected"],
                )
                l_align = 0.5 * (l_align_l + l_align_s)
                bridge_gate = 0.5 * (
                    bridge_l["gate"].mean() + bridge_s["gate"].mean()
                )

                supervised_total = supervised_total + (
                    criterion.bridge_sup_weight * ls_bridge
                    + criterion.bridge_align_weight * l_align
                )

        scaler.scale(supervised_total).backward()

        with autocast(device_type=device.type):
            # Run the weak clip again with gradients enabled, but only after the
            # supervised/pseudo graph has been backpropagated and can be freed.
            _, feat_p = primary(u_weak_primary, return_features=True)
            _, feat_a = auxiliary(u_weak_aux,   return_features=True)
            lca = criterion.contrastive(feat_p, feat_a)
            contrastive_total = criterion.beta * lca

        scaler.scale(contrastive_total).backward()
        scaler.unscale_(optimizer)
        grad_params = (
            list(primary.parameters())
            + list(auxiliary.parameters())
            + list(criterion.contrastive.parameters())
        )
        if use_feature_bridge:
            grad_params += list(feature_bridge.parameters())
        nn.utils.clip_grad_norm_(grad_params, max_norm=1.0)
        scaler.step(optimizer)
        scaler.update()

        if primary_teacher is not None:
            update_ema_model(primary_teacher, primary, ema_momentum)
        if auxiliary_teacher is not None:
            update_ema_model(auxiliary_teacher, auxiliary, ema_momentum)

        losses = {
            "total": supervised_total.detach() + contrastive_total.detach(),
            "ls_z": ls_z.detach(),
            "ls_a": ls_a.detach(),
            "lu_z": lu_z.detach(),
            "lu_a": lu_a.detach(),
            "lca":  lca.detach(),
            "ls_bridge": ls_bridge.detach(),
            "l_align": l_align.detach(),
            "bridge_gate": bridge_gate.detach(),
        }

        # --- Meters ---
        bs = labels.size(0)
        for k, v in losses.items():
            meters[k].update(v.item(), bs)
        top1 = accuracy(log_p_l.detach(), labels)[0]
        meters["top1_z"].update(top1, bs)

        if (step + 1) % log_freq == 0:
            elapsed = time.time() - t0
            current = {k: m.avg for k, m in meters.items()}
            if logger is not None:
                logger.step(epoch, step + 1, len(loader), current, elapsed)
            else:
                print(
                    f"Epoch [{epoch}] Step [{step+1}/{len(loader)}]  "
                    f"Loss {current['total']:.4f}  "
                    f"Ls(Z/A) {current['ls_z']:.3f}/{current['ls_a']:.3f}  "
                    f"Lu(Z/A) {current['lu_z']:.3f}/{current['lu_a']:.3f}  "
                    f"Lca {current['lca']:.3f}  "
                    f"Top1-Z {current['top1_z']:.2f}%  "
                    f"({elapsed:.1f}s)"
                )

    elapsed_epoch = time.time() - t0
    result = {k: m.avg for k, m in meters.items()}
    result["elapsed"] = elapsed_epoch
    return result


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

@torch.no_grad()
def evaluate(
    model:   nn.Module,
    loader:  DataLoader,
    device:  torch.device,
) -> Dict[str, float]:
    """Standard evaluation.

    Loader must yield (frames, labels).
    Multi-crop is handled by the dataset/transforms; here we just average
    over crops if the loader stacks them.
    """
    model.eval()
    top1_m = AverageMeter()
    top5_m = AverageMeter()

    for frames, labels in loader:
        frames = frames.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        with autocast(device_type=device.type):
            logits = model(frames)

        t1, t5 = accuracy(logits, labels, topk=(1, 5))
        top1_m.update(t1, frames.size(0))
        top5_m.update(t5, frames.size(0))

    return {"top1": top1_m.avg, "top5": top5_m.avg}


def _multicrop_positions(H: int, W: int, crop_size: int):
    """Return 3 (top, left) corner positions for left / centre / right crops.

    The crop axis is the longer spatial dimension (or width if equal).
    The perpendicular axis is always centre-aligned.
    """
    c_i = (H - crop_size) // 2
    c_j = (W - crop_size) // 2
    if W >= H:
        # slide along width
        return [(c_i, 0), (c_i, c_j), (c_i, W - crop_size)]
    else:
        # slide along height
        return [(0, c_j), (c_i, c_j), (H - crop_size, c_j)]


@torch.no_grad()
def evaluate_multicrop(
    model:      nn.Module,
    loader:     DataLoader,
    device:     torch.device,
    crop_size:  int = 224,
) -> Dict[str, float]:
    """Multi-clip 3-crop evaluation.

    The loader should use ``build_eval_transform_resize`` (resize shorter side
    to 256, no crop) so this function can extract the three spatial crops
    and average their softmax probabilities across all temporal clips.

    Loader must yield (frames, labels) where frames is either:
      - (B, C, T, H, W) for single-clip evaluation, or
      - (B, K, C, T, H, W) for K-clip evaluation.
    """
    model.eval()
    top1_m = AverageMeter()
    top5_m = AverageMeter()

    for frames, labels in loader:
        frames = frames.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        if frames.dim() == 5:
            frames = frames.unsqueeze(1)  # (B, 1, C, T, H, W)

        B, num_clips, C, T, H, W = frames.shape
        positions = _multicrop_positions(H, W, crop_size)

        all_probs = []
        with autocast(device_type=device.type):
            for clip_index in range(num_clips):
                clip_frames = frames[:, clip_index]  # (B, C, T, H, W)
                for (i, j) in positions:
                    crop = clip_frames[:, :, :, i:i + crop_size, j:j + crop_size]
                    logits = model(crop)
                    all_probs.append(torch.softmax(logits, dim=-1))

        # Average probabilities across all temporal clips and spatial crops.
        avg_prob = torch.stack(all_probs, dim=0).mean(dim=0)  # (B, num_classes)
        t1, t5 = accuracy(avg_prob, labels, topk=(1, 5))
        top1_m.update(t1, B)
        top5_m.update(t5, B)

    return {"top1": top1_m.avg, "top5": top5_m.avg}
