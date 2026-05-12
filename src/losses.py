"""
Loss functions for ActNetFormer.

Implements:
  1. Supervised cross-entropy losses  Ls^Z and Ls^A  (Eq. 2 & 3)
  2. Cross-architecture pseudo-label losses  Lu^Z and Lu^A  (Eq. 4 & 5)
  3. Cross-architecture contrastive loss  Lca  (Eq. 6)
  4. Total objective  L  (Eq. 7)

Reference:
  "ActNetFormer: Transformer-ResNet Hybrid Method for
   Semi-Supervised Action Recognition in Videos", ICPR 2024.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


# ---------------------------------------------------------------------------
# 1 & 2 — Supervised + pseudo-label cross-entropy
# ---------------------------------------------------------------------------

def supervised_loss(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """Standard cross-entropy loss for labeled data (Eq. 2 / 3).

    Args:
        logits: (B, num_classes)
        labels: (B,) long
    Returns:
        Scalar loss.
    """
    return F.cross_entropy(logits, labels)


def pseudo_label_loss(
    logits_strong: torch.Tensor,
    logits_weak:   torch.Tensor,
    threshold:     float = 0.8,
) -> torch.Tensor:
    """Cross-architecture pseudo-label loss (Eq. 4 / 5).

    Given:
      - logits_weak:   predictions of the *teacher* model on weakly-aug data
      - logits_strong: predictions of the *student* model on strongly-aug data

    The teacher model is whichever architecture is NOT being updated for this term.
    The threshold τ gates which unlabeled samples are used.

    Args:
        logits_strong: (Bu, C) — student logits on strongly augmented clip
        logits_weak:   (Bu, C) — teacher logits on weakly augmented clip
        threshold:     τ, only keep pseudo-labels whose confidence ≥ τ
    Returns:
        Scalar mean loss (0 if no sample exceeds threshold).
    """
    with torch.no_grad():
        probs   = F.softmax(logits_weak, dim=1)          # (Bu, C)
        max_p, pseudo_labels = probs.max(dim=1)          # (Bu,)
        mask    = (max_p >= threshold).float()           # (Bu,)

    if mask.sum() == 0:
        return logits_strong.sum() * 0.0   # differentiable zero

    loss = F.cross_entropy(logits_strong, pseudo_labels, reduction='none')  # (Bu,)
    return (loss * mask).sum() / mask.sum()


def bridge_supervised_loss(
    bridge_logits: torch.Tensor,
    labels: torch.Tensor,
) -> torch.Tensor:
    """Cross-entropy on the fused primary bridge head."""
    return F.cross_entropy(bridge_logits, labels)


def bridge_alignment_loss(
    primary_projected: torch.Tensor,
    auxiliary_projected: torch.Tensor,
) -> torch.Tensor:
    """Cosine alignment loss for pooled bridge projections.

    Returns 0 when both branches are perfectly aligned and approaches 2 when
    they point in opposite directions.
    """
    cosine = F.cosine_similarity(primary_projected, auxiliary_projected, dim=-1)
    return 1.0 - cosine.mean()


# ---------------------------------------------------------------------------
# 3 — Cross-architecture contrastive loss (Eq. 6)
# ---------------------------------------------------------------------------

class ContrastiveLoss(nn.Module):
    """Cross-architecture contrastive loss (InfoNCE / SimCLR style).

    For a mini-batch of Bu videos, the positive pair is formed by the
    feature representation of the same video from both models.
    Negatives come from all other videos processed by either model.

    Args:
        temperature: τ in Eq. 6.
        projector_dim: if > 0 a 2-layer MLP projector head is applied to
                       features before computing the loss (common practice).
    """

    def __init__(self, temperature: float = 0.07, embed_dim: int = 2048,
                 projector_dim: int = 128):
        super().__init__()
        self.temperature = temperature

        if projector_dim > 0:
            self.proj_primary = nn.Sequential(
                nn.Linear(embed_dim, embed_dim),
                nn.ReLU(inplace=True),
                nn.Linear(embed_dim, projector_dim),
            )
            # Auxiliary model (ViT-S) has embed_dim 384
            self.proj_aux = nn.Sequential(
                nn.Linear(384, 384),
                nn.ReLU(inplace=True),
                nn.Linear(384, projector_dim),
            )
        else:
            self.proj_primary = nn.Identity()
            self.proj_aux     = nn.Identity()

    def forward(
        self,
        feat_primary: torch.Tensor,   # (Bu, D_primary)
        feat_aux:     torch.Tensor,   # (Bu, D_aux)
    ) -> torch.Tensor:
        """Compute Lca.

        Each sample i in the batch has:
          - positive pair: (feat_primary[i], feat_aux[i])
          - negatives: all other (feat_primary[k], feat_aux[k]) for k ≠ i
        """
        z_p = F.normalize(self.proj_primary(feat_primary), dim=1)  # (Bu, D)
        z_a = F.normalize(self.proj_aux(feat_aux),         dim=1)  # (Bu, D)

        Bu = z_p.shape[0]
        # Concatenate both views: shape (2*Bu, D)
        z  = torch.cat([z_p, z_a], dim=0)

        # Similarity matrix (2*Bu, 2*Bu)
        sim = torch.mm(z, z.t()) / self.temperature

        # Mask out diagonal (self-similarity)
        mask_self = torch.eye(2 * Bu, device=z.device).bool()
        sim.masked_fill_(mask_self, float('-inf'))

        # Positive indices: for sample i (from primary) → positive is i + Bu (from aux)
        labels_p = torch.arange(Bu, 2 * Bu, device=z.device)  # positives for rows 0..Bu-1
        labels_a = torch.arange(0,  Bu,     device=z.device)  # positives for rows Bu..2Bu-1
        labels   = torch.cat([labels_p, labels_a])

        loss = F.cross_entropy(sim, labels)
        return loss


# ---------------------------------------------------------------------------
# 4 — Combined ActNetFormer objective (Eq. 7)
# ---------------------------------------------------------------------------

class ActNetFormerLoss(nn.Module):
    """Full training objective:
        L = (Ls^Z + Ls^A) + γ·(Lu^Z + Lu^A) + β·Lca

    Args:
        gamma: weight for cross-architecture pseudo-label losses.
        beta:  weight for contrastive loss.
        threshold: pseudo-label confidence threshold τ.
        temperature: contrastive loss temperature.
        primary_embed_dim: feature dim of primary model (2048 for ResNet50).
        projector_dim: projection head output dim (0 = no projector).
    """

    def __init__(
        self,
        gamma:             float = 2.0,
        beta:              float = 2.0,
        threshold:         float = 0.8,
        threshold_lu_z:    Optional[float] = None,
        threshold_lu_a:    Optional[float] = None,
        temperature:       float = 0.07,
        primary_embed_dim: int   = 2048,
        projector_dim:     int   = 128,
        bridge_sup_weight: float = 1.0,
        bridge_align_weight: float = 0.25,
    ):
        super().__init__()
        self.gamma     = gamma
        self.beta      = beta
        self.threshold = threshold
        self.threshold_lu_z = threshold if threshold_lu_z is None else threshold_lu_z
        self.threshold_lu_a = threshold if threshold_lu_a is None else threshold_lu_a
        self.bridge_sup_weight = bridge_sup_weight
        self.bridge_align_weight = bridge_align_weight

        self.contrastive = ContrastiveLoss(
            temperature   = temperature,
            embed_dim     = primary_embed_dim,
            projector_dim = projector_dim,
        )

    def forward(
        self,
        # Labeled inputs
        logits_primary_labeled:   torch.Tensor,   # (Bl, C)
        logits_aux_labeled:       torch.Tensor,   # (Bl, C)
        labels:                   torch.Tensor,   # (Bl,)
        # Unlabeled — weak augmentation (teacher signals)
        logits_primary_weak:      torch.Tensor,   # (Bu, C)
        logits_aux_weak:          torch.Tensor,   # (Bu, C)
        # Unlabeled — strong augmentation (student predictions)
        logits_primary_strong:    torch.Tensor,   # (Bu, C)
        logits_aux_strong:        torch.Tensor,   # (Bu, C)
        # Feature vectors for contrastive loss (from weak-aug pass)
        feat_primary:             torch.Tensor,   # (Bu, D_p)
        feat_aux:                 torch.Tensor,   # (Bu, D_a)
    ):
        # Supervised losses
        ls_z = supervised_loss(logits_primary_labeled, labels)
        ls_a = supervised_loss(logits_aux_labeled,     labels)

        # Cross-architecture pseudo-label losses
        # Primary is the student, aux is the teacher → Lu^Z
        lu_z = pseudo_label_loss(logits_primary_strong,
                                 logits_aux_weak, self.threshold_lu_z)
        # Aux is the student, primary is the teacher → Lu^A
        lu_a = pseudo_label_loss(logits_aux_strong,
                                 logits_primary_weak, self.threshold_lu_a)

        # Contrastive loss
        lca = self.contrastive(feat_primary, feat_aux)

        total = (ls_z + ls_a) + self.gamma * (lu_z + lu_a) + self.beta * lca

        return {
            "total": total,
            "ls_z":  ls_z,
            "ls_a":  ls_a,
            "lu_z":  lu_z,
            "lu_a":  lu_a,
            "lca":   lca,
        }
