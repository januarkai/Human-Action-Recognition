# ActNetFormer Feature Bridge Implementation Plan

Updated on 2026-04-29.

This document translates the architecture recommendation from `docs/actnetformer_project_evaluation.md` into a concrete, module-by-module implementation plan that fits the current codebase.

The goal is to define the next architecture step before writing code.

---

## 1. Objective

The next architecture change should solve the problem that is still visible in the current runs:

- the auxiliary branch can learn from the primary branch,
- but the auxiliary branch still does not produce pseudo-labels strong enough to activate `Lu_z`,
- so the primary branch is not receiving meaningful semi-supervised transfer from the auxiliary side.

The design target is therefore:

> turn the auxiliary branch into a stronger teacher and give it a feature-level path to refine the primary branch, instead of relying only on logits and pooled contrastive loss.

This plan proposes an **asymmetric cross-architecture feature bridge**.

Asymmetric means:

- the bridge mainly helps the **primary** branch,
- the auxiliary branch acts as the stronger semantic source,
- the first implementation is one-way to keep memory and complexity under control.

---

## 2. Current Constraints in the Codebase

The design has to fit the current repo, not an imaginary clean-room rewrite.

### 2.1 Current model contracts

`models/resnet3d.py`

- `ResNet3D50.forward(x, return_features=False)` returns only:
  - `logits`, or
  - `(logits, pooled_feature)`
- intermediate feature maps are not exposed.

`models/vit_small.py`

- `ViTSmall.forward(x, return_features=False)` returns only:
  - `logits`, or
  - `(logits, pooled_feature)`
- per-block token states are not exposed.
- the class token is prepended, then stripped, and the final feature is mean-pooled patch tokens.

### 2.2 Current training contract

`src/engine.py`

- supervised and pseudo-label losses are backpropagated first,
- weak clips are re-forwarded with gradients only for contrastive learning,
- this split is already required to avoid OOM on 2x RTX 5000.

The bridge design must therefore preserve this property:

> do not require labeled, strong, weak, and multi-scale bridge graphs to stay alive at the same time.

### 2.3 Current loss contract

`src/losses.py`

- existing losses are:
  - supervised CE for primary and auxiliary,
  - cross-architecture pseudo-label CE,
  - pooled-feature contrastive loss.

The bridge should extend this, not replace everything at once.

### 2.4 Current optimizer and checkpoint contract

`train.py`

- optimizer already supports separate LR groups for primary, auxiliary, and contrastive modules.

`utils/checkpoint.py`

- checkpoint loading already tolerates older optimizer-group mismatches.

This makes it safe to add a fourth param group for a bridge module, as long as checkpoint loading stays permissive.

---

## 3. Proposed Architecture

### 3.1 High-level idea

Use the auxiliary branch as the stronger semantic source and inject its intermediate representation into the primary branch through one or two feature bridges.

The first version should be **one-way**:

- primary queries,
- auxiliary provides keys and values,
- the fused result refines the primary feature before classification.

That is more aligned with the actual bottleneck than a symmetric bridge.

### 3.2 Why one-way first

One-way is better than bidirectional for the first implementation because it:

1. directly targets the dead `Lu_z` problem,
2. requires fewer extra tensors and less memory,
3. is easier to ablate,
4. is easier to explain as a targeted architectural novelty.

### 3.3 Proposed bridge topology

Stage pairing:

- `ResNet layer3` <-> `ViT mid tokens`
- `ResNet layer4` <-> `ViT late tokens`

Recommended first implementation order:

1. single-scale bridge on `layer4` + final ViT tokens,
2. dual-scale bridge once the single-scale path is stable.

### 3.4 Diagram

```mermaid
flowchart TD
    X[Input video] --> P[Primary backbone: ResNet3D50]
    X --> A[Auxiliary backbone: pretrained video transformer]

    P --> P3[Primary layer3 feature map]
    P --> P4[Primary layer4 feature map]
    A --> T6[Auxiliary mid token grid]
    A --> T12[Auxiliary late token grid]

    P4 --> B4[Asymmetric bridge L4]
    T12 --> B4
    P3 --> B3[Optional asymmetric bridge L3]
    T6 --> B3

    B4 --> FP[Fused primary feature]
    B3 --> FP
    FP --> HP[Fused primary head]
    A --> HA[Auxiliary head]
    HA --> EMA[EMA auxiliary teacher]
    EMA --> PL[Pseudo-label path to primary]
```

---

## 4. Module-by-Module Implementation Plan

## 4.1 `models/resnet3d.py`

### Required change

Expose intermediate endpoints without breaking the current interface.

### Proposed API

Add a second optional flag:

```python
def forward(self, x, return_features=False, return_endpoints=False):
```

### Proposed return contract

If `return_endpoints=False`, behavior stays exactly as it is now.

If `return_endpoints=True`, return:

```python
{
    "logits": logits,
    "pooled": feat,
    "layer3": x3,
    "layer4": x4,
}
```

### Expected shapes for current input `(B, 3, 8, 224, 224)`

- `layer3`: `(B, 1024, 8, 14, 14)`
- `layer4`: `(B, 2048, 8, 7, 7)`
- `pooled`: `(B, 2048)`

### Design rule

Do not embed bridge logic inside `ResNet3D50`. Only expose endpoints.

Reason:

- keeps the primary backbone reusable,
- keeps old checkpoints easier to warm-start,
- makes the bridge optional.

---

## 4.2 `models/vit_small.py`

### Required change

Expose selected token states from intermediate and final transformer blocks.

### Proposed API

Add:

```python
def forward(
    self,
    x,
    return_features=False,
    return_endpoints=False,
    endpoint_blocks=(5, 11),
):
```

### Proposed return contract

If `return_endpoints=True`, return:

```python
{
    "logits": logits,
    "pooled": feat,
    "tokens_block6": t6,
    "tokens_block12": t12,
    "grid_block6": g6,
    "grid_block12": g12,
}
```

Where:

- `t6`, `t12` are token tensors of shape `(B, T*N, D)`
- `g6`, `g12` are reshaped grids of shape `(B, D, T, 14, 14)`

### Why expose both tokens and grids

Tokens are convenient for attention.

Grid tensors are convenient for:

- spatial-temporal pooling,
- conv-based adapters,
- relation distillation,
- debugging shape compatibility with the CNN branch.

### Design rule

Do not hard-wire the current scratch `ViTSmall` into the bridge API.

The endpoint contract should be generic enough that a future pretrained auxiliary backbone can implement the same output keys.

---

## 4.3 New file: `models/feature_bridge.py`

This should contain the new architecture logic.

### Proposed classes

`ConvEndpointAdapter`

- input: CNN feature map `(B, C, T, H, W)`
- output: projected map `(B, D, T, H, W)`
- implementation: `1x1x1 Conv3d + GroupNorm + ReLU`

`TokenEndpointAdapter`

- input: ViT grid `(B, C, T, H, W)`
- output: projected map `(B, D, T, H, W)`
- implementation: either `1x1x1 Conv3d` on reshaped grid or `Linear` before reshape

`PrimaryQueriesAuxBridge`

- primary feature map provides queries,
- auxiliary adapted grid provides keys and values,
- returns a refined primary map.

Implementation detail:

- flatten `(T, H, W)` into one sequence,
- use `nn.MultiheadAttention` with `batch_first=True`,
- reshape back to `(B, D, T, H, W)`.

`BridgeGate`

- input: pooled primary feature and pooled bridged feature,
- output: scalar or vector gate,
- combines original and bridged primary features:

```python
fused = gate * bridged + (1 - gate) * primary
```

`BridgeClassifierHead`

- input: fused primary pooled feature,
- output: logits.

`FeatureBridgeModel` or `AsymmetricBridge`

- wraps adapters, bridge blocks, gate, and classifier head,
- takes endpoint dictionaries from both backbones,
- returns fused outputs and auxiliary diagnostics.

### Recommended default hyperparameters

- `bridge_dim = 256`
- `bridge_heads = 4`
- `bridge_dropout = 0.1`
- `bridge_scales = ["layer4"]` for the first implementation

### Why a separate file

This keeps the bridge modular and makes it easier to ablate:

- no bridge,
- single-scale bridge,
- dual-scale bridge,
- pooled distillation only.

---

## 4.4 Optional new wrapper: `models/actnetformer_bridge.py`

This wrapper is recommended if the bridge becomes more than a small add-on.

### Responsibility

- own the primary backbone,
- own the auxiliary backbone,
- own the bridge module,
- expose a single forward contract to `train.py` and `src/engine.py`.

### Proposed output contract

```python
{
    "primary_logits": ...,
    "aux_logits": ...,
    "bridge_logits": ...,
    "primary_feat": ...,
    "aux_feat": ...,
    "fused_primary_feat": ...,
    "primary_endpoints": ...,
    "aux_endpoints": ...,
}
```

### When to use this file

If the bridge stays small, `train.py` can assemble the backbones and bridge manually.

If the bridge grows into the main novelty, a wrapper becomes cleaner and easier to test.

---

## 4.5 `src/losses.py`

The first bridge version should add only a small number of new losses.

### New losses to add

`bridge_supervised_loss`

- cross-entropy on fused primary logits for labeled data.

`feature_alignment_loss`

- align adapted primary and auxiliary features at the bridge scale,
- recommended first version: cosine loss or normalized L2 loss.

`relation_distillation_loss`

- optional second-stage loss,
- match pairwise similarity matrices of fused primary features and auxiliary features across the batch.

### Recommended first total objective

Keep the current objective and add only two terms:

```text
L_total = L_current
        + lambda_bridge_sup * Ls_bridge
        + lambda_align * Lalign
```

Do not add relation distillation in the first code pass.

### Recommended default weights

- `lambda_bridge_sup = 1.0`
- `lambda_align = 0.25`

Only introduce `lambda_relation` after the first bridge run is stable.

---

## 4.6 `src/engine.py`

This file is the main execution risk because of memory pressure.

### Design rule

Do not rewrite the whole training loop in the first pass.

Extend the current split-backward pattern.

### Proposed training path for the first bridge version

#### Pass A: supervised + pseudo-label pass

For labeled and strong clips:

- forward primary with `return_endpoints=True`
- forward auxiliary with `return_endpoints=True` for student passes only
- compute:
  - `Ls_z`
  - `Ls_a`
  - `Lu_z`
  - `Lu_a`
  - `Ls_bridge`
  - `Lalign` on one selected bridge scale

Backprop these first.

#### Pass B: contrastive pass

Re-forward weak clips exactly as the current code already does.

For the first bridge implementation:

- keep this pass close to the existing one,
- do not require bridge endpoints on the weak pass unless profiling shows enough memory headroom.

This avoids reopening the OOM problem that Phase A just solved.

### Teacher path rule

For EMA teacher weak logits:

- teacher forward should stay lightweight,
- use `return_endpoints=False` on the teacher path initially.

That means the bridge affects the student path first, not the EMA teacher path.

This is intentional.

The first bridge implementation should answer one question clearly:

> does feature-level auxiliary guidance improve the primary branch before we complicate teacher fusion?

---

## 4.7 `train.py`

This file should expose the bridge as a controlled experiment, not a hard switch.

### New CLI flags

Recommended additions:

- `--use_feature_bridge`
- `--bridge_dim`
- `--bridge_heads`
- `--bridge_dropout`
- `--bridge_scales`
- `--bridge_lr_mult`
- `--bridge_sup_weight`
- `--bridge_align_weight`
- `--bridge_start_epoch`
- `--bridge_teacher_mode`
- `--aux_pretrained_path`
- `--aux_freeze_epochs`

### New optimizer param group

Add a fourth group:

- `bridge`

Recommended default when the auxiliary branch is pretrained:

- primary: medium LR
- auxiliary: lowest LR
- bridge: highest LR among new modules
- contrastive: unchanged or slightly reduced

Example default multipliers after auxiliary pretraining:

- `primary_lr_mult = 1.0`
- `aux_lr_mult = 0.25`
- `bridge_lr_mult = 1.5`
- `contrastive_lr_mult = 1.0`

That is different from the current scratch-auxiliary B3 defaults on purpose.

### Logging additions

Add epoch logging for:

- `ls_bridge`
- `l_align`
- bridge gate mean
- bridge scale usage
- whether auxiliary blocks are frozen or unfrozen

---

## 4.8 `utils/checkpoint.py`

### Required change

Save and load the bridge state when present.

### Compatibility rule

Older checkpoints without bridge weights must still warm-start correctly.

### Recommended behavior

- if bridge weights are missing, initialize bridge randomly and continue,
- if optimizer groups mismatch, keep the current tolerant behavior.

This matters because the bridge will almost certainly be added after loading a checkpoint trained without it.

---

## 4.9 `utils/scheduler.py`

No bridge-specific rewrite is required immediately.

However, once there are four optimizer groups and a pretrained auxiliary branch, it becomes more important to support explicit per-group floor semantics.

This should be treated as a cleanup task, not as a blocker for the first bridge experiment.

---

## 5. Tensor Contracts and Scale Pairing

The bridge should operate on matched spatial-temporal grids.

### Recommended first pairing

`ResNet layer4` with `ViT final token grid`

Reason:

- both are late semantic features,
- this is the cheapest single-scale bridge,
- it is the easiest place to test whether the idea is valuable.

### Recommended second pairing

`ResNet layer3` with `ViT mid token grid`

Reason:

- adds mid-level motion and structure alignment,
- improves supervision depth without immediately increasing complexity too much.

### Shape normalization strategy

Before attention, project both branches to the same `bridge_dim`.

For example:

- CNN: `(B, 2048, 8, 7, 7) -> (B, 256, 8, 7, 7)`
- ViT: `(B, 384, 8, 14, 14) -> pool or downsample -> (B, 256, 8, 7, 7)`

For the first implementation, it is recommended to downsample the ViT grid to the CNN spatial size rather than upsample the CNN feature map.

Reason:

- lower memory,
- easier attention sequence length,
- more stable first implementation.

---

## 6. Training Strategy for the Bridge

## 6.1 Stage C1: pooled distillation only

Before writing a full bridge, the cleanest sanity phase is:

- expose endpoints,
- add a fused primary head on top of pooled primary and auxiliary features,
- add `Ls_bridge` and `Lalign`,
- do not run token-level attention yet.

This phase answers a simple question:

> does feature-level auxiliary supervision help at all when implemented in the current training loop?

### Success gate

- one training step without OOM,
- checkpoint compatibility preserved,
- losses finite,
- epoch-5 and epoch-10 metrics not worse than the existing Phase B3 line.

## 6.2 Stage C2: single-scale asymmetric bridge

After pooled distillation is stable:

- add the `layer4 <- final ViT grid` bridge,
- keep pseudo-label teacher logic unchanged,
- keep contrastive path unchanged if possible.

### Success gate

- no OOM at existing `Bl=2`, `Bu=5`,
- epoch-15 to epoch-30 top-1 beats the current `14.54` benchmark,
- `Lu_z` shows some real activation or the fused primary validation clearly improves.

## 6.3 Stage C3: dual-scale bridge

Only after C2 is positive:

- add `layer3 <- mid ViT grid`,
- sum or concatenate both bridged primary features before the fused head.

### Success gate

- beat the historical `18.74` repo ceiling in a longer run,
- training stays stable without needing major new heuristics.

## 6.4 Stage C4: bridge-enhanced teacher

This is optional and should not be first.

Only after the student-side bridge is proven useful:

- allow the EMA auxiliary teacher or fused teacher head to influence pseudo-label generation,
- compare `teacher_mode=aux_only` vs `teacher_mode=bridge_enhanced`.

This prevents mixing two changes before the first one is validated.

---

## 7. Recommended Minimal File Order

This is the safest implementation sequence.

1. `models/resnet3d.py`
   - add endpoint return path only
2. `models/vit_small.py`
   - add endpoint return path only
3. `models/feature_bridge.py`
   - add adapters, bridge gate, fused head
4. `src/losses.py`
   - add `Ls_bridge` and `Lalign`
5. `train.py`
   - add flags, instantiate bridge, add optimizer group
6. `utils/checkpoint.py`
   - save/load bridge state
7. `src/engine.py`
   - integrate bridge into the split-backward training loop

Reason for this order:

- endpoint APIs can be tested first,
- bridge module can be unit-checked with synthetic tensors,
- the riskiest file, `src/engine.py`, is touched last.

---

## 8. Validation Plan

## 8.1 Structural checks

Before full training:

1. one forward pass with `return_endpoints=True` on both backbones,
2. one synthetic bridge forward using real endpoint shapes,
3. one real training step on GPUs with AMP and current batch sizes,
4. checkpoint save/load with and without bridge state.

## 8.2 Benchmark order

Run order should be:

1. pooled distillation smoke test, 5 epochs
2. single-scale bridge, 5 epochs
3. single-scale bridge, 30 epochs
4. dual-scale bridge, 30 epochs only if single-scale is positive

Do not jump directly to a long dual-scale run.

## 8.3 Decision rules

Advance only if at least one of these is true:

1. validation top-1 improves by epoch 15 to 30,
2. `Lu_z` becomes non-zero in real training,
3. the fused primary head clearly outperforms the unfused primary head.

If none of these happen, the next move should be stronger auxiliary pretraining, not a more complicated bridge.

---

## 9. What Not to Do in the First Pass

Avoid these in the initial implementation:

1. do not make the bridge bidirectional immediately,
2. do not replace the whole current loss stack,
3. do not require bridge endpoints on the EMA teacher weak pass immediately,
4. do not combine bridge introduction and primary-backbone replacement in the same experiment,
5. do not reopen the OOM problem by keeping every multi-scale graph alive at once.

---

## 10. Recommended Next Coding Step

When moving from design to code, the first coding task should be:

> add endpoint-return support to `ResNet3D50` and `ViTSmall`, then build a minimal pooled-distillation bridge module before any token-level attention.

That is the smallest implementation that tests the central hypothesis without taking on all the memory and integration risk at once.

---

## Bottom Line

The bridge should be implemented as a **modular, asymmetric, primary-refining feature bridge**, not as a symmetric all-at-once fusion rewrite.

The safest path is:

1. expose endpoints,
2. add pooled distillation,
3. add a single-scale late bridge,
4. validate against the current `14.54` benchmark,
5. only then expand to dual-scale fusion or teacher-side bridge logic.

This plan matches the current codebase, the current memory limits, and the actual empirical bottleneck in the latest runs.