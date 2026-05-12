# Opinion: Pre-training ResNet3D on Full UCF-101

---

## The Idea

Train ResNet3D-50 on **all 9,537 UCF-101 training videos** (100% labels, supervised CE only) before entering the SSL loop. Use the resulting weights as the primary backbone initialization instead of inflated ImageNet weights.

---

## Will It Help Performance? Yes — but with a catch.

### Why it would improve absolute numbers

| Mechanism | Effect |
|-----------|--------|
| UCF-101-specific feature learning | ResNet learns action-relevant motion/appearance directly, not via ImageNet proxy |
| Stronger teacher from epoch 1 | Lu-Z / Lu-A pseudo-labels are more confident early → less starvation |
| **Breaks the Lu-Z = 0 deadlock** | A 60%-accurate ResNet generates ~30% of predictions above τ_Z = 0.45, unlocking the ResNet→ViT knowledge direction |
| Better bridge cross-attention | Meaningful spatial features from ep 1 → bridge convergence faster |

A rough estimate: supervised ResNet on 9,537 clips reaches ~75–80% top-1 in 50 epochs. Starting the SSL run from there, pseudo-labels are immediately useful on a large fraction of unlabeled data. The paper's 80.0% target becomes much more reachable.

### The fundamental catch: methodological validity

The SSL setting assumes **you only have 10% labels**. Pre-training on 100% of labels before SSL training violates that assumption — you've seen every label. The result is no longer comparable to the paper's 80.0% or any other SSL baseline.

```
Strict SSL comparison:
    Paper (80.0%)  ← 10% labels, no pre-training
    Our B3         ← 10% labels, ImageNet init
    Our C2         ← 10% labels, ImageNet init + bridge
    ...all fair to compare against each other...

Warm-start experiment:
    Pre-train (100% labels) → SSL (10% labels)
    ← NOT comparable to above; different information budget
```

This does not mean the experiment is *useless* — it means it must be **reported separately** with an honest label.

---

## My Recommendation: Run Both Tracks

### Track A — Continue SSL (fair comparison, ongoing)
- Current `phase_c2_fixed_tau06_300ep` run
- Next: lower τ_Z to 0.30 to unblock Lu-Z direction
- Honest comparison with paper's 80.0%

### Track B — Warm-start experiment (separate, clearly labelled)
Pre-train ResNet on full UCF-101, then re-run C2 SSL with 10% labels. Report as:
> *"C2 with domain-pretrained backbone (non-SSL baseline; 100% labels used for init)"*

This is interesting because it answers: *"How much of our gap is due to backbone quality vs SSL method quality?"*

---

## How to Implement (Supervised Pre-training Script)

The existing `train.py` cannot run supervised-only: `label_ratio=1.0` leaves an empty unlabeled list, causing `random.randint(0, -1)` to crash in `video_dataset.py:250`.

A minimal standalone script is needed:

```python
# train_supervised.py
import torch, torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from models.resnet3d import ResNet3D50
from src.augmentations import build_labeled_transform
# ... simple Dataset reading all UCF-101 train videos ...

model = ResNet3D50(num_classes=101, pretrained=True).cuda()
optimizer = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9,
                             weight_decay=0.001, nesterov=True)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=50)
criterion = nn.CrossEntropyLoss()

for epoch in range(50):
    for frames, labels in loader:
        logits = model(frames)["logits"]
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()
        ...
    scheduler.step()

torch.save(model.state_dict(), "checkpoints/resnet3d_ucf101_supervised.pth")
```

Then in the C2 SSL config:
```yaml
# Load this instead of ImageNet-inflated weights
pretrained_video: checkpoints/resnet3d_ucf101_supervised.pth
```
(Requires adding a `--pretrained_video` argument to `train.py`.)

Expected training time for 50 supervised epochs on 9,537 clips:  
~9 min/epoch × 50 = **~7.5 hours** on 2× RTX 5000.

---

## Expected Outcome

| Run | Init | SSL labels | Expected top-1 @ ep65 |
|-----|------|-----------|----------------------|
| C2 current | ImageNet | 10% | 23.26% |
| C2 + warm-start | UCF-101 supervised | 10% | ~40–55% (estimate) |
| Full supervised | — | 100% | ~75–80% (no SSL) |

The warm-start experiment likely closes a large fraction of the gap to 80.0%, but the remaining gap would isolate the contribution of the SSL method itself.

---

## Bottom Line

**Run it, but label it honestly.** It is the fastest path to a higher absolute number for the class project demo, and it generates a genuinely interesting data point about where the performance gap lives (backbone quality vs SSL method). Do not present it as an improvement to the SSL comparison.
