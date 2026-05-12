"""
Learning rate scheduler utilities.
"""

import math
import torch


def build_cosine_scheduler(
    optimizer,
    epochs:        int,
    warmup_epochs: int = 5,
    min_lr:        float = 1e-6,
) -> torch.optim.lr_scheduler.LambdaLR:
    """Cosine annealing with linear warmup.

    Matches common practice for semi-supervised video models.
    """
    base_lr = optimizer.param_groups[0]["lr"]

    def lr_lambda(epoch: int) -> float:
        if epoch < warmup_epochs:
            return float(epoch + 1) / float(max(1, warmup_epochs))
        progress = (epoch - warmup_epochs) / float(
            max(1, epochs - warmup_epochs)
        )
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        # Scale so the minimum lr fraction is min_lr / base_lr
        factor = min_lr / base_lr
        return factor + (1.0 - factor) * cosine

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)
