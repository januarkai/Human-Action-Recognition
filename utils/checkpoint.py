"""
Checkpoint save / load utilities.
"""

import torch
import torch.nn as nn
from typing import Tuple


def _unwrap(m: nn.Module) -> nn.Module:
    """Return the underlying module if wrapped in DataParallel."""
    return m.module if isinstance(m, nn.DataParallel) else m


def save_checkpoint(
    path:      str,
    epoch:     int,
    primary:   nn.Module,
    auxiliary: nn.Module,
    bridge:    nn.Module,
    optimizer,
    scheduler,
    scaler,
    best_top1: float,
    primary_teacher: nn.Module = None,
    auxiliary_teacher: nn.Module = None,
):
    payload = {
        "epoch":           epoch,
        "primary":         _unwrap(primary).state_dict(),
        "auxiliary":       _unwrap(auxiliary).state_dict(),
        "optimizer":       optimizer.state_dict(),
        "scheduler":       scheduler.state_dict(),
        "scaler":          scaler.state_dict(),
        "best_top1":       best_top1,
    }
    if bridge is not None:
        payload["bridge"] = _unwrap(bridge).state_dict()
    if primary_teacher is not None:
        payload["primary_teacher"] = _unwrap(primary_teacher).state_dict()
    if auxiliary_teacher is not None:
        payload["auxiliary_teacher"] = _unwrap(auxiliary_teacher).state_dict()
    torch.save(payload, path)


def load_checkpoint(
    path:      str,
    primary:   nn.Module,
    auxiliary: nn.Module,
    bridge:    nn.Module,
    optimizer,
    scheduler,
    scaler,
    primary_teacher: nn.Module = None,
    auxiliary_teacher: nn.Module = None,
) -> Tuple[int, float, bool]:
    """Returns (start_epoch, best_top1, optimizer_restored)."""
    ckpt = torch.load(path, map_location="cpu")
    _unwrap(primary).load_state_dict(ckpt["primary"])
    _unwrap(auxiliary).load_state_dict(ckpt["auxiliary"])
    if bridge is not None and "bridge" in ckpt:
        _unwrap(bridge).load_state_dict(ckpt["bridge"])
    if primary_teacher is not None:
        teacher_state = ckpt.get("primary_teacher", ckpt["primary"])
        _unwrap(primary_teacher).load_state_dict(teacher_state)
    if auxiliary_teacher is not None:
        teacher_state = ckpt.get("auxiliary_teacher", ckpt["auxiliary"])
        _unwrap(auxiliary_teacher).load_state_dict(teacher_state)
    optimizer_restored = True
    try:
        optimizer.load_state_dict(ckpt["optimizer"])
        if "scheduler" in ckpt:
            scheduler.load_state_dict(ckpt["scheduler"])
        if "scaler" in ckpt:
            scaler.load_state_dict(ckpt["scaler"])
    except ValueError as exc:
        optimizer_restored = False
        print(
            "[checkpoint] optimizer state not restored; continuing with loaded model weights only: "
            f"{exc}"
        )
    start_epoch = ckpt.get("epoch", 0) if optimizer_restored else 0
    return start_epoch, ckpt.get("best_top1", 0.0), optimizer_restored
