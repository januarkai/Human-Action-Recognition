# ActNetFormer Project Evaluation and Surpass Plan

Updated on 2026-04-29.

Verified against the current code in `train.py`, `src/engine.py`, `src/losses.py`, `dataset/video_dataset.py`, `models/vit_small.py`, `models/resnet3d.py`, `utils/checkpoint.py`, and `utils/scheduler.py`, plus the latest histories under `output/`.

Target reference: `references/ActNetFormer.pdf` reports **80.6% top-1** on UCF-101 with 10% labels.

---

## Executive Summary

The project is now **directionally correct**, but it is still **far from the paper target**. The main reason is no longer the old Phase A fidelity bugs. Those have been fixed. The current blocker is that the auxiliary transformer branch is still too weak to act as a useful teacher for the primary branch.

Key facts from the current repo state:

| Track | Best result | Interpretation |
|---|---:|---|
| Historical best in repo | **18.74 / 46.07** at epoch 140 (`train_20260426_194959.log`) | useful historical ceiling, but not fully apples-to-apples with the current faithful Phase A/Phase B path |
| Best current 30-epoch Phase B run | **14.54 / 34.66** at epoch 30 (`phase_b3_ema_30ep_20260429_055125`) | strongest current short-horizon result |
| Latest asymmetrical-threshold run | **14.49 / 34.58** at epoch 30 (`phase_b3_asymtau_ema_30ep_20260429_114506`) | effectively no gain over the previous best |
| Paper target | **80.6 top-1** | the present recipe is still very far away |

Main conclusions:

1. **The repo is no longer blocked by the old implementation bugs.** Differential frame-rate sampling, random clip sampling, split contrastive backward, 5-clip x 3-crop evaluation, EMA teachers, optimizer LR groups, directional thresholds, and safer checkpoint resume are all in place.
2. **EMA plus optimizer LR groups helped.** The current best 30-epoch curve is meaningfully better than the older `train_20260427_131823` trajectory.
3. **Asymmetrical threshold relaxation did not solve the real problem.** `Lu_z` still stays at 0.0 in real training, which means the auxiliary branch still does not generate pseudo-labels strong enough to teach the primary branch.
4. **The remaining gap is mostly model-quality gap, not threshold-tuning gap.** Modern video SOTA is dominated by strong video pretraining and stronger backbones, not by scratch transformer training on the target split alone.
5. **The best architecture-level novelty path is not more scalar threshold heuristics.** The strongest next move is a pretrained video transformer teacher plus feature-level cross-architecture fusion or distillation.

---

## 1. Current Empirical Status

### 1.1 What actually improved

The current code path is clearly stronger than the older pre-EMA/pre-B3 trajectory.

| Run | Epoch 20 | Epoch 25 | Epoch 30 | Read |
|---|---:|---:|---:|---|
| `train_20260427_131823` | 9.65 / 27.57 | 9.49 / 32.54 | 12.71 / 36.21 | older baseline trajectory |
| `phase_b3_ema_30ep_20260429_055125` | **12.42 / 32.86** | **14.06 / 33.86** | **14.54 / 34.66** | best current 30-epoch result |
| `phase_b3_asymtau_ema_30ep_20260429_114506` | 12.50 / 32.80 | 14.09 / 33.84 | 14.49 / 34.58 | same level as B3, no real extra gain |

Values are shown as `top-1 / top-5`.

Practical reading:

1. Phase B3 gave a real top-1 gain over the older trajectory.
2. The asymmetrical threshold change produced only noise-level differences.
3. The project is improving, but it is still nowhere near the paper target.

### 1.2 What did not improve

The most important negative result is consistent across the latest 30-epoch runs:

- `Lu_z` stays at **0.0** throughout training.
- `Lu_a` becomes positive, but only on the auxiliary side.
- Relaxing `tau` only for `Lu_z` did **not** activate `Lu_z` in real training.

This means the training is still effectively one-sided:

- the primary branch can teach the auxiliary branch,
- but the auxiliary branch still cannot teach the primary branch.

That is the clearest evidence that the current bottleneck is **auxiliary teacher quality**, not threshold schedule design.

### 1.3 Realistic expectation under the current recipe

Based on the current code and run evidence, the present recipe is unlikely to reach the paper's 80.6% by tuning the existing scratch dual-branch setup harder. Even if the current line is extended and improved, the likely ceiling is still much closer to the historical repo range than to the paper target.

The current evidence supports this estimate:

- the best historical repo result is only 18.74%,
- the best current 30-epoch Phase B run is 14.54%,
- the pseudo-label transfer from auxiliary to primary is still dead,
- the auxiliary transformer is still randomly initialized.

So the correct interpretation is:

> the codebase is now in the right direction, but the remaining gap is too large to close with threshold tuning or small training heuristics alone.

---

## 2. Practical Code Audit

### 2.1 What is already fixed

The older document is outdated because it still describes several already-fixed issues as if they were still open.

| Area | Current state | Evidence in code | Status |
|---|---|---|---|
| Contrastive gradient flow | weak clips are re-forwarded with grad after supervised backward | `src/engine.py` | Fixed |
| OOM-safe Phase A training | supervised/pseudo and contrastive backward passes are split | `src/engine.py` | Fixed |
| 5-clip x 3-crop evaluation | supported via `evaluate_multicrop()` and `eval_num_clips` | `src/engine.py`, `train.py` | Fixed |
| Differential temporal views | primary and auxiliary use separate frame rates | `dataset/video_dataset.py`, `train.py` | Fixed |
| Random temporal clip sampling | enabled in training dataset path | `dataset/video_dataset.py` | Fixed |
| EMA teachers | teacher models updated every step and used for weak pseudo-labels | `src/engine.py`, `train.py` | Fixed |
| Resume after optimizer-group changes | old checkpoints can warm-start even when optimizer groups differ | `utils/checkpoint.py` | Fixed |
| Directional pseudo-label thresholds | `tau_z` and `tau_a` are supported separately | `train.py`, `src/losses.py` | Implemented |

This is the most important practical update:

> The project is no longer stuck because of the earlier Phase A implementation bugs. The next bottleneck is model quality and teacher quality.

### 2.2 Remaining code-level limitations

| Area | Current limitation | Why it matters | Severity |
|---|---|---|---|
| Auxiliary backbone | `ViTSmall` is still scratch-initialized | weak pseudo-label teacher, dead `Lu_z` | Critical |
| Auxiliary token readout | class token is prepended, then stripped, and final feature is mean-pooled patch tokens | acceptable, but weaker than a deliberate pretrained video-token head | Medium |
| Primary backbone | `ResNet3D50` is only 2D ImageNet-inflated, not video-pretrained | weaker temporal prior than modern video backbones | High |
| Cross-branch interaction | coupling is still mostly at loss level | limits mutual benefit between branches | High |
| Scheduler floor semantics | cosine scheduler derives `min_lr` from param group 0 only | auxiliary/contrastive groups decay to scaled floors, not an independently specified floor | Low |
| Dataset wiring | parser advertises `hmdb51`, but main training loop only wires `ucf101` and `kinetics400` | inconsistent CLI surface | Low |

### 2.3 Bottom line of the code audit

There is no single remaining critical bug comparable to the old detached-contrastive or missing-eval-protocol issues.

The current practical diagnosis is:

- **the code is mostly aligned with the intended direction**,
- **the recent improvements are real**,
- **the main remaining failure is that the auxiliary branch is too weak to function as a teacher**.

---

## 3. Theoretical Diagnosis from SOTA Video Research

The post-ActNetFormer landscape makes the current gap easier to explain. Modern video accuracy is dominated by stronger representation learning and stronger backbones, not by target-dataset-only scratch co-training.

### 3.1 Selected research signals

| Reference | Main message | Why it matters here |
|---|---|---|
| **VideoMAE** (NeurIPS 2022, https://arxiv.org/abs/2203.12602) | masked video autoencoding is highly data-efficient and can reach **91.3% on UCF101** without extra data | strong video pretraining matters much more than scratch transformer training |
| **VideoMAE V2** (CVPR 2023, https://arxiv.org/abs/2303.16727) | scaling video masked autoencoders and data leads to **90.0% on Kinetics-400** | stronger video foundation models create a new performance regime |
| **InternVideo** (2022, https://arxiv.org/abs/2212.03191) | combines generative and discriminative video pretraining, reaching **91.1% on Kinetics-400** | modern video SOTA uses pretrained foundation-style encoders, not scratch small transformers |
| **Video Swin Transformer** (2021, https://arxiv.org/abs/2106.13230) | locality-aware hierarchical video transformers improve speed/accuracy trade-off, reaching **84.9% on Kinetics-400** | a stronger video transformer branch is available than a scratch ViT-S |
| **MViTv2** (2022, https://arxiv.org/abs/2112.01526) | multiscale video transformers improve accuracy/compute and reach **86.1% on Kinetics-400** | multiscale temporal modeling is stronger than the current plain dual-branch setup |
| **ConvNeXt** (2022, https://arxiv.org/abs/2201.03545) | a modernized ConvNet can match transformer-era accuracy | if staying convolutional, stronger conv backbones are available than plain ResNet3D50 |
| **FixMatch** (2020, https://arxiv.org/abs/2001.07685) | pseudo-labeling works when weak-to-strong consistency is paired with high-confidence labels | thresholding only helps when the teacher is already good enough |
| **Meta Pseudo Labels** (2021, https://arxiv.org/abs/2003.10580) | teacher quality and teacher adaptation matter more than fixed pseudo-label pipelines | confirms that teacher quality is the main missing ingredient |

### 3.2 What these papers imply for this repo

The research signal is consistent:

1. **Representation quality is the first-order factor.**
2. **Teacher quality matters more than threshold micro-tuning.**
3. **Backbone quality matters more than trying to rescue a weak scratch auxiliary branch with heuristics.**
4. **Modern novelty comes from better pretrained video priors and better feature-level interaction, not from only changing scalar loss thresholds.**

This is why the recent asymmetrical-threshold experiment failed in practice: it attacked the decision boundary, not the teacher quality.

---

## 4. Why the Current Project Still Falls Short

The central problem can be summarized as a causal chain:

```mermaid
flowchart LR
    A[Scratch ViT-S auxiliary branch] --> B[Weak EMA auxiliary teacher]
    B --> C[Lu_z stays 0 on real data]
    C --> D[Primary branch learns mostly from labels and contrastive signal]
    D --> E[Accuracy improves, but plateaus far below the paper target]
```

That chain is more important than any single hyperparameter.

### 4.1 Current architecture mismatch with modern SOTA

The present design still assumes that a small scratch transformer and a moderately pretrained 3D CNN can bootstrap each other strongly from a 10% labeled split. That assumption was more plausible around the original ActNetFormer era. It is much less plausible after VideoMAE, VideoMAE V2, InternVideo, Video Swin, and MViTv2.

In 2026 terms, the current architecture is weak in two ways:

1. the auxiliary transformer does not start with a strong video prior,
2. the two branches still interact mostly through losses, not through learned feature exchange.

### 4.2 Current training-strategy mismatch

The current B3 defaults make sense for a **scratch** auxiliary branch:

- primary LR multiplier = 0.5
- auxiliary LR multiplier = 1.5
- contrastive LR multiplier = 1.0

That was a sensible corrective step for the existing repo. But once the auxiliary branch becomes pretrained, this logic should reverse. A pretrained transformer teacher should usually receive a **smaller**, not larger, fine-tuning LR.

So the next stage is not just "load a better backbone". It is also:

- load a pretrained auxiliary video backbone,
- lower the auxiliary fine-tuning LR,
- keep the primary branch learning more aggressively,
- monitor whether `Lu_z` becomes non-zero in real training.

---

## 5. Ranked Plan to Surpass `references/ActNetFormer.pdf`

### Priority 0: Stop spending time on threshold-only tuning

Evidence from the latest run pair:

- `phase_b3_ema_30ep_20260429_055125`: 14.54 top-1 at epoch 30
- `phase_b3_asymtau_ema_30ep_20260429_114506`: 14.49 top-1 at epoch 30
- `Lu_z` remained 0.0 in both

Conclusion:

> Threshold asymmetry is not the bottleneck. Do not spend another phase only on `tau` tuning unless teacher quality changes first.

### Priority 1: Strengthen the auxiliary branch with video pretraining

This is the highest-ROI change.

Recommended options, in order of practical value:

1. Initialize the auxiliary branch from a **VideoMAE / VideoMAE V2 style pretrained video transformer**.
2. If that is too heavy, use a smaller **Video Swin Tiny** or **MViTv2-S** style pretrained video backbone.
3. If full video pretraining is unavailable, at least replace scratch init with a strong image-pretrained transformer and convert it carefully to video.

Expected effect:

- stronger pseudo-labels from auxiliary to primary,
- `Lu_z` activates earlier,
- EMA teacher becomes materially useful,
- the model stops wasting epochs trying to teach a scratch transformer from almost nothing.

### Priority 2: Keep the current Phase B machinery, but change its role

Once the auxiliary branch is pretrained:

- keep EMA teachers,
- keep multi-clip evaluation,
- keep differential frame-rate sampling,
- keep the safer checkpoint path,
- **change LR policy** so the auxiliary fine-tunes more conservatively.

The current B3 setting is good for scratch auxiliary training. It is not the recommended setting for a pretrained transformer teacher.

### Priority 3: Add feature-level cross-architecture fusion as the main novelty

This is the best architecture-level research contribution path.

Recommended novelty:

> **Foundation-initialized asymmetric cross-architecture fusion**

Core idea:

- primary branch: CNN or conv-like video backbone for local motion bias,
- auxiliary branch: pretrained video transformer for global temporal semantics,
- bridge them not only with logits and pooled contrastive loss, but also with **intermediate feature exchange**.

Minimal defensible version:

1. expose `ResNet3D` layer3/layer4 features,
2. expose auxiliary transformer mid/late token features,
3. project both to a common dimension,
4. add cross-attention or gated fusion blocks,
5. distill temporal relation maps or fused features in addition to current losses.

Why this is the best novelty path:

- it directly addresses the current weakest point: weak cross-branch transfer,
- it preserves the ActNetFormer idea instead of discarding it,
- it is easier to defend academically than another threshold schedule.

### Priority 4: Upgrade the primary backbone only after the auxiliary teacher is fixed

If the pretrained auxiliary plus feature bridge still underperforms, then upgrade the primary backbone.

Most sensible candidates:

1. **Video Swin Tiny / Small**
2. **MViTv2-S**
3. **ConvNeXt-style video backbone** or a stronger conv-temporal primary

This is a meaningful upgrade, but it should come **after** the auxiliary teacher is fixed, because the current empirical evidence says the dead `Lu_z` path is the most immediate bottleneck.

---

## 6. Recommended Architecture Direction

If the goal is both accuracy and publishable novelty, the strongest proposal is:

```mermaid
flowchart TD
    V[Input video] --> P[Primary branch: ResNet3D50 or upgraded Conv/Video backbone]
    V --> A[Auxiliary branch: pretrained video transformer]
    P --> PF[Primary mid/late features]
    A --> AF[Auxiliary mid/late token features]
    PF --> B[Cross-architecture bridge]
    AF --> B
    P --> HZ[Primary classifier]
    A --> HA[Auxiliary classifier]
    HA --> T[EMA auxiliary teacher]
    T --> U[Primary pseudo-label supervision]
    B --> D[Feature distillation and multi-level contrastive alignment]
```

### Why this direction is better than more threshold tuning

Threshold tuning only decides **when** to trust the teacher.

This proposed architecture improves **how good the teacher is** and **how much information is exchanged between branches**.

That aligns with both:

- the repo's current empirical bottleneck,
- and the direction of modern video SOTA.

### Safer variant if implementation time is limited

If feature-level cross-attention is too much for the next step, the safer version is:

1. pretrained auxiliary video transformer,
2. current EMA teacher path,
3. current ActNetFormer losses,
4. one extra feature distillation loss between primary pooled feature and auxiliary pooled feature.

This is weaker as novelty, but still much better grounded than more threshold experimentation.

---

## 7. What To Implement Next

### Phase C1: Pretrained auxiliary teacher

Implement first:

1. replace scratch `ViTSmall` initialization with a pretrained video backbone,
2. keep EMA teachers,
3. reverse B3 optimizer logic for the pretrained auxiliary branch,
4. run a 30-epoch gate.

Success criteria for this phase:

1. `Lu_z` becomes non-zero in real training by roughly epoch 10 to 15,
2. epoch-30 top-1 clearly beats the current 14.54 benchmark,
3. the faithful current path beats the historical 18.74 ceiling before long-run claims are made.

### Phase C2: Feature-level cross-architecture bridge

Only after C1:

1. tap primary layer3/layer4,
2. tap auxiliary mid/late transformer blocks,
3. add common-dimension projections,
4. add gated cross-attention or lightweight fusion,
5. add feature distillation or relation distillation.

### Phase C3: Longer run and final benchmark

Once C1 or C2 shows a real gain at 30 epochs:

1. run 100 to 150 epochs,
2. compare against the historical 18.74 benchmark,
3. only then discuss whether the method is on a plausible path toward surpassing the paper.

---

## 8. What Is Not Recommended Right Now

These are low-ROI directions given the current evidence:

1. another phase that only changes `tau`, `gamma`, or `beta` while keeping the auxiliary branch scratch-initialized,
2. adding more complexity to the current scratch `ViTSmall` before fixing pretraining,
3. judging architecture novelty before the auxiliary teacher quality problem is addressed,
4. claiming the project is "close" to the paper based only on current trajectory gains.

---

## 9. Bottom Line

The repo is now in the **right technical direction**. The major old reproduction bugs have been addressed, and the latest Phase B changes produced real gains.

But the current evidence is also clear:

- the project is still very far from `references/ActNetFormer.pdf`,
- the latest asymmetrical-threshold experiment did not change the real bottleneck,
- the remaining bottleneck is the weak scratch auxiliary branch,
- modern video SOTA strongly suggests that **better video pretraining and stronger feature-level coupling** are the next necessary steps.

So the correct strategy to surpass the paper is:

1. stop threshold-only tuning,
2. introduce a pretrained video transformer teacher,
3. keep the current Phase B machinery,
4. add feature-level cross-architecture fusion or distillation,
5. only then consider a heavier primary-backbone replacement.

That is the best path both practically and theoretically.

---

## References

1. `references/ActNetFormer.pdf`
2. VideoMAE: https://arxiv.org/abs/2203.12602
3. VideoMAE V2: https://arxiv.org/abs/2303.16727
4. InternVideo: https://arxiv.org/abs/2212.03191
5. Video Swin Transformer: https://arxiv.org/abs/2106.13230
6. MViTv2: https://arxiv.org/abs/2112.01526
7. ConvNeXt: https://arxiv.org/abs/2201.03545
8. FixMatch: https://arxiv.org/abs/2001.07685
9. Meta Pseudo Labels: https://arxiv.org/abs/2003.10580