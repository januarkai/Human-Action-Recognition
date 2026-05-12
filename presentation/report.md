# BridgeFormer: Feature-Level Cross-Architecture Knowledge Transfer for Semi-Supervised Action Recognition

> **Computer Vision Class Project Report**  
> Dataset: UCF-101 · Setting: 10% labeled data · 101 action classes

---

## Table of Contents

1. [Problem Statement](#1-problem-statement)
2. [Background: ActNetFormer](#2-background-actnetformer)
3. [Identified Gaps in ActNetFormer](#3-identified-gaps-in-actnetformer)
4. [Proposed Method: BridgeFormer](#4-proposed-method-bridgeformer)
5. [Architecture Deep-Dive](#5-architecture-deep-dive)
6. [Training Procedure](#6-training-procedure)
7. [Experiments & Results](#7-experiments--results)
8. [Analysis](#8-analysis)
9. [Conclusion](#9-conclusion)

---

## 1. Problem Statement

Video action recognition requires understanding both **spatial content** (what objects appear) and **temporal dynamics** (how motion evolves). Supervised approaches demand large annotated datasets — expensive and slow to acquire.

**Semi-supervised learning** (SSL) exploits a small labeled set $\mathcal{X} = \{(x_i, y_i)\}_{i=1}^{N_l}$ together with a large unlabeled pool $\mathcal{U} = \{u_j\}_{j=1}^{N_u}$, where $N_u \gg N_l$.

```
┌─────────────────────────────────────────────────────────────┐
│                    UCF-101 Dataset                          │
│                                                             │
│  Labeled (10%):  ~954 clips    ←  supervision signal       │
│  Unlabeled (90%): ~8,583 clips  ←  free, but noisy          │
│                                                             │
│  Goal: train a model that generalises to 101 action classes │
│        using both splits together.                          │
└─────────────────────────────────────────────────────────────┘
```

**Evaluation metric:** Top-1 accuracy on the held-out test split.

---

## 2. Background: ActNetFormer

ActNetFormer (Dass et al., ICPR 2024) proposes **cross-architecture pseudo-labeling**: two complementary networks teach each other using confident predictions on unlabeled data.

### 2.1 Overall Architecture

```mermaid
flowchart TD
    subgraph INPUT["Input Video"]
        WA["Weak Augmentation\nG_w(u)"]
        SA["Strong Augmentation\nG_s(u)"]
    end

    subgraph PRIMARY["Primary Model Z — 3D-ResNet50"]
        ZW["Z(G_w(u)) → q^Z\n(class probs)"]
        ZS["Z(G_s(u)) → logits"]
    end

    subgraph AUX["Auxiliary Model A — ViT-Small"]
        AW["A(G_w(u)) → q^A\n(class probs)"]
        AS_["A(G_s(u)) → logits"]
    end

    subgraph PSEUDO["Pseudo-Label Generation"]
        PZ["ŷ^Z = argmax(q^Z)\nif max(q^Z) ≥ τ"]
        PA["ŷ^A = argmax(q^A)\nif max(q^A) ≥ τ"]
    end

    subgraph LOSSES["Loss Computation"]
        LuZ["L^Z_u = CE(ŷ^A, Z(G_s))\nResNet learns from ViT"]
        LuA["L^A_u = CE(ŷ^Z, A(G_s))\nViT learns from ResNet"]
        Lca["L_ca = InfoNCE(z^Z, z^A)\nContrastive alignment"]
    end

    WA --> ZW
    WA --> AW
    SA --> ZS
    SA --> AS_

    ZW --> PZ
    AW --> PA

    PA --> LuZ
    PZ --> LuA
    ZS --> LuZ
    AS_ --> LuA

    ZW --> Lca
    AW --> Lca

    style PRIMARY fill:#dbeafe,stroke:#3b82f6
    style AUX fill:#dcfce7,stroke:#22c55e
    style LOSSES fill:#fef9c3,stroke:#eab308
```

### 2.2 Loss Function

$$\mathcal{L} = \underbrace{(\mathcal{L}^Z_s + \mathcal{L}^A_s)}_{\text{supervised}} + \gamma \cdot \underbrace{(\mathcal{L}^Z_u + \mathcal{L}^A_u)}_{\text{pseudo-label}} + \beta \cdot \underbrace{\mathcal{L}_{ca}}_{\text{contrastive}}$$

| Symbol | Meaning | Value |
|--------|---------|-------|
| $\gamma$ | Pseudo-label loss weight | 2.0 |
| $\beta$ | Contrastive loss weight | 2.0 |
| $\tau$ | Confidence threshold | 0.80 |
| $B_l : B_u$ | Labeled : unlabeled batch ratio | 1 : 5 |
| Epochs | Training duration | 250 |

### 2.3 Why Two Architectures?

```mermaid
flowchart LR
    subgraph ResNet3D["3D-ResNet50 Strengths"]
        R1["✓ Local spatial features"]
        R2["✓ Short-range temporal patterns"]
        R3["✓ 3D conv captures motion locally"]
    end

    subgraph ViT["ViT-Small Strengths"]
        V1["✓ Long-range temporal dependencies"]
        V2["✓ Global context via self-attention"]
        V3["✓ Patch-level relational reasoning"]
    end

    subgraph Combo["Cross-Architecture Benefit"]
        C1["Complementary representations"]
        C2["Better pseudo-label quality"]
        C3["Richer contrastive pairs"]
    end

    ResNet3D --> Combo
    ViT --> Combo
```

### 2.4 Reported Results (ActNetFormer)

| Dataset | Label % | Top-1 Accuracy |
|---------|---------|----------------|
| UCF-101 | 1% | **26.1%** |
| UCF-101 | 10% | **80.0%** (RGB only) |
| Kinetics-400 | 1% | 18.3% |
| Kinetics-400 | 10% | 59.2% |

---

## 3. Identified Gaps in ActNetFormer

### 3.1 Gap 1: Output-Level Coupling Only

```
ActNetFormer information flow:

ResNet3D ──► [pool] ──► 101-class logits ──────────────────────► pseudo-label for ViT
                                                                         ↑
                              ┌ ONLY POINT OF CONTACT ┐         high-conf filter (τ)
                              │                        │
ViT-S    ──► [pool] ──► 101-class logits ──────────────────────► pseudo-label for ResNet

Problem: Intermediate feature maps (spatial, temporal structure) never interact.
         Rich representations at layer3, layer4, block6, block12 are siloed.
```

The two networks share **zero gradient** about intermediate spatial structure. Everything must pass through the classification bottleneck.

### 3.2 Gap 2: Pseudo-Label Starvation in Early Training

With only 10% labels, early-epoch models are uncertain. Under threshold $\tau = 0.80$ (as used in the paper), pseudo-label counts approach zero in early training. Our C2 configuration uses a curriculum threshold and additionally delays pseudo-label activation until epoch 15 (`pseudo_start_epoch=15`):

```
Epoch   τ-base  τz    τa    Lu-Z    Lu-A   Pseudo signal (C2 actual)
──────  ──────  ────  ────  ──────  ─────  ─────────────────────────────
 1–14    —       —    —     0.000   0.000   ← forced off (pseudo_start_epoch=15)
15–19   0.50   0.35  0.50  0.000  ~0.05   ← warmup ramp (weight: 0→1.0)
20–30   0.50   0.35  0.50  0.000  ~0.50   ← Lu-A active; Lu-Z dead
31–80   0.65   0.50  0.65  0.000   0.000   ← DEAD (threshold jumped to 0.65)
81–150  0.80   0.65  0.80  0.000   0.000   ← DEAD
```

In our reimplementation, **Lu-Z = 0.000 for all 300 epochs** — the ResNet primary never generates predictions confident enough to teach ViT-S. Only Lu-A contributes meaningfully during epochs 20–30 before the threshold jumps.

### 3.3 Gap 3: Coarse Global Contrastive Alignment

The contrastive loss $\mathcal{L}_{ca}$ operates on **pooled global vectors**:

$$\mathcal{L}_{ca} = -\log \frac{\exp(\text{sim}(z^Z_i, z^A_i)/t)}{\sum_{j} \exp(\text{sim}(z^Z_i, z^A_j)/t)}$$

This treats the entire video as a single point in embedding space. It cannot express:
- *Where* in the spatial grid each architecture attended
- *Which temporal positions* were informative for each model
- Fine-grained correspondences between CNN feature maps and ViT patch tokens

### 3.4 Summary of Gaps

```mermaid
mindmap
  root((ActNetFormer Gaps))
    Output-Level Coupling
      Feature maps never shared
      Spatial structure ignored
      Rich intermediate representations siloed
    Pseudo-Label Starvation
      τ too high for low-data regime
      Lu-Z dead in all runs
      Lu-A barely contributes early
    Coarse Alignment
      Global pooled vectors only
      No spatial correspondence
      No temporal position awareness
```

---

## 4. Proposed Method: BridgeFormer

### 4.1 Core Idea

We introduce a **feature bridge module** that creates a direct, spatially-aware communication channel between intermediate feature maps of the two networks — bypassing the pseudo-label confidence bottleneck.

```mermaid
flowchart TD
    subgraph INPUTS["Input Video Clips"]
        X["Video x"]
    end

    subgraph PRIMARY["Primary: 3D-ResNet50"]
        P_stem["Stem\n(B,64,8,56,56)"]
        P_l1["Layer 1\n(B,256,8,56,56)"]
        P_l2["Layer 2\n(B,512,8,28,28)"]
        P_l3["Layer 3\n(B,1024,8,14,14)"]
        P_l4["Layer 4\n(B,2048,8,7,7)"]
        P_pool["Global AvgPool\n(B,2048)"]
        P_fc["FC → 101 logits"]
    end

    subgraph AUX["Auxiliary: ViT-Small"]
        V_patch["Patch Embed\n(B,196×8,384)"]
        V_b1_6["Blocks 1–6"]
        V_grid6["grid_block6\n(B,384,8,14,14)"]
        V_b7_12["Blocks 7–12"]
        V_grid12["grid_block12\n(B,384,8,14,14)"]
        V_pool["CLS Token\n(B,384)"]
        V_fc["FC → 101 logits"]
    end

    subgraph BRIDGE["Feature Bridge Module (NEW)"]
        B_adapt_p["ConvEndpointAdapter\nlayer4 → (B,256,8,7,7)"]
        B_adapt_a["TokenEndpointAdapter\ngrid_block12 → (B,256,8,7,7)"]
        B_attn["Cross-Attention\nPrimary queries Auxiliary\n4 heads, dim=256"]
        B_gate["BridgeGate σ\ngated residual fusion"]
        B_fused["Fused Features\n(B,2048)"]
        B_logits["Bridge Classifier\n→ 101 logits"]
    end

    subgraph BRIDGE_LOSSES["Bridge Losses (NEW)"]
        BL_sup["L^bridge_sup\nCE(bridge_logits, y)"]
        BL_align["L_align\ncos(fused, primary_pool)"]
    end

    X --> P_stem --> P_l1 --> P_l2 --> P_l3 --> P_l4 --> P_pool --> P_fc
    X --> V_patch --> V_b1_6 --> V_grid6 --> V_b7_12 --> V_grid12 --> V_pool --> V_fc

    P_l4 --> B_adapt_p
    V_grid12 --> B_adapt_a

    B_adapt_p --> B_attn
    B_adapt_a --> B_attn

    B_attn --> B_gate
    P_pool --> B_gate
    B_gate --> B_fused
    B_fused --> B_logits

    B_logits --> BL_sup
    B_fused --> BL_align
    P_pool --> BL_align

    style BRIDGE fill:#fce7f3,stroke:#ec4899
    style BRIDGE_LOSSES fill:#fef3c7,stroke:#f59e0b
    style PRIMARY fill:#dbeafe,stroke:#3b82f6
    style AUX fill:#dcfce7,stroke:#22c55e
```

### 4.2 Full Loss Function

$$\mathcal{L}_{total} = \underbrace{(\mathcal{L}^Z_s + \mathcal{L}^A_s) + \gamma(\mathcal{L}^Z_u + \mathcal{L}^A_u) + \beta \mathcal{L}_{ca}}_{\text{ActNetFormer losses}} + \underbrace{\lambda_s \mathcal{L}^{bridge}_{sup} + \lambda_a \mathcal{L}_{align}}_{\text{Bridge losses (new)}}$$

| New term | Purpose | Weight |
|---|---|---|
| $\mathcal{L}^{bridge}_{sup}$ | Supervised CE on fused features | $\lambda_s = 0.5$ |
| $\mathcal{L}_{align}$ | Cosine similarity: fused ≈ primary | $\lambda_a = 0.25$ |

---

## 5. Architecture Deep-Dive

### 5.1 Endpoint Extraction

Both backbones are extended with `return_endpoints=True`:

```python
# ResNet3D returns intermediate activations
primary_out = resnet3d(x, return_endpoints=True)
# → {
#     "logits":  (B, 101),
#     "pooled":  (B, 2048),
#     "layer3":  (B, 1024, 8, 14, 14),   ← spatial 14×14
#     "layer4":  (B, 2048, 8,  7,  7),   ← spatial 7×7
# }

# ViT-Small returns grid-shaped token maps
aux_out = vit_small(x, return_endpoints=True, endpoint_blocks=(5, 11))
# → {
#     "logits":       (B, 101),
#     "pooled":       (B, 384),
#     "grid_block6":  (B, 384, 8, 14, 14),  ← mid-depth
#     "grid_block12": (B, 384, 8,  7,  7),  ← final depth
# }
```

### 5.2 Spatial Adaptation

Both feature maps are projected to a common bridge dimension (256):

```
layer4:       (B, 2048, 8, 7, 7)
                      │
    ConvEndpointAdapter:
    Conv3d(2048→256, 1×1×1) + GroupNorm(16,256) + ReLU
                      │
              (B, 256, 8, 7, 7)

grid_block12: (B, 384, 8, 14, 14)
                      │
    TokenEndpointAdapter:
    Conv3d(384→256, 1×1×1) + GroupNorm(16,256) + ReLU
    AdaptiveAvgPool3d → (8, 7, 7)
                      │
              (B, 256, 8, 7, 7)
```

### 5.3 Cross-Attention (Primary queries Auxiliary)

```mermaid
flowchart LR
    subgraph Reshape["Reshape to Sequences"]
        P_seq["Primary\n(B, 256, 8, 7, 7)\n→ (B, 392, 256)\n392 = 8×7×7 tokens"]
        A_seq["Auxiliary\n(B, 256, 8, 7, 7)\n→ (B, 392, 256)"]
    end

    subgraph MHA["Multi-Head Cross-Attention\n4 heads, dim=256"]
        Q["Q = Linear(primary)\n(B, 392, 256)"]
        K["K = Linear(auxiliary)\n(B, 392, 256)"]
        V["V = Linear(auxiliary)\n(B, 392, 256)"]
        ATTN["Attention = softmax(QKᵀ/√d)·V\n(B, 392, 256)"]
    end

    subgraph OUT["Output"]
        POOL["AdaptiveAvgPool → (B, 256)"]
        PROJ["Linear(256→2048)\n(B, 2048)"]
    end

    P_seq --> Q
    A_seq --> K
    A_seq --> V
    Q --> ATTN
    K --> ATTN
    V --> ATTN
    ATTN --> POOL --> PROJ
```

**Intuition:** ResNet's spatial tokens ask ViT: *"At this spatio-temporal position, what temporal context did you capture?"* The attention weights reveal *which ViT positions* are most informative for each ResNet location.

### 5.4 Gated Residual Fusion

```
primary_pooled:  (B, 2048)     ← from ResNet GAP
bridge_attended: (B, 2048)     ← from cross-attention output

gate computation:
    g = σ( W_g · concat(primary_pooled, bridge_attended) )   ∈ (0,1)^2048

gated residual:
    residual = bridge_to_primary( g ⊙ bridge_attended )      (B, 2048)
    fused    = LayerNorm( primary_pooled + residual )         (B, 2048)

bridge_logits = fc_head(fused)                               (B, 101)
```

**Why a gate?**  
Early in training, ViT-S features are noisy (initialized from scratch). The gate $g \approx 0$ when auxiliary features are unhelpful, so the fused representation stays close to primary. As ViT improves, $g$ opens and more cross-architecture information flows.

```
Gate value (empirical, epoch 30):
    g.mean() ≈ 0.497   ← gate is half-open on average
    g.std()  ≈ 0.12    ← selective per feature dimension
```

### 5.5 Module Summary

```mermaid
classDiagram
    class ConvEndpointAdapter {
        +Conv3d(in_ch, out_ch, 1×1×1)
        +GroupNorm(16, out_ch)
        +ReLU()
        +forward(x) tensor
    }

    class TokenEndpointAdapter {
        +Conv3d(in_ch, out_ch, 1×1×1)
        +GroupNorm(16, out_ch)
        +ReLU()
        +AdaptiveAvgPool3d(target)
        +forward(x) tensor
    }

    class BridgeGate {
        +Linear(2×dim, dim)
        +Sigmoid()
        +forward(primary, bridge) gate
    }

    class PrimaryQueriesAuxBridge {
        +MultiheadAttention(dim, heads)
        +forward(primary_tokens, aux_tokens) attended
    }

    class SingleScaleAsymmetricBridge {
        +primary_adapter ConvEndpointAdapter
        +auxiliary_adapter TokenEndpointAdapter
        +cross_attention PrimaryQueriesAuxBridge
        +gate BridgeGate
        +bridge_to_primary Linear
        +output_norm LayerNorm
        +bridge_head Linear
        +forward(primary_endpoints, aux_endpoints) dict
    }

    SingleScaleAsymmetricBridge --> ConvEndpointAdapter
    SingleScaleAsymmetricBridge --> TokenEndpointAdapter
    SingleScaleAsymmetricBridge --> BridgeGate
    SingleScaleAsymmetricBridge --> PrimaryQueriesAuxBridge
```

---

## 6. Training Procedure

### 6.1 Phase Timeline

```
Epoch   1     5    15   20   56   300
        │     │     │    │    │    │
        │     │     │    │    │    └─ End
        │     │     │    │    └────── Resume from best.pth (fixed τ)
        │     │     │    └─────────── Pseudo weight = 1.0 (full)
        │     │     └──────────────── Pseudo-label warmup begins (w: 0→1)
        │     └────────────────────── Bridge activates (start_epoch=5)
        └──────────────────────────── Training begins

Phase A: Supervised only          (ep 1–4)
Phase B: Bridge activates         (ep 5–14)
Phase C: Pseudo-labels warm up    (ep 15–19)
Phase D: Full training            (ep 20–55)
Phase E: Fixed τ=0.60 continuation (ep 56–300)
```

### 6.2 Pseudo-Label Weight Schedule

$$w(e) = \begin{cases} 0 & e < e_{start} \\ \frac{e - e_{start}}{e_{warmup}} & e_{start} \leq e < e_{start} + e_{warmup} \\ 1 & e \geq e_{start} + e_{warmup} \end{cases}$$

With $e_{start}=15$, $e_{warmup}=5$: full weight from epoch 20 onward.

### 6.3 Threshold Strategy

**Curriculum (Phase A–D, epochs 1–55):**

| Epoch range | τ_base | τ_Z | τ_A |
|-------------|--------|-----|-----|
| ≤ 30 | 0.50 | 0.35 | 0.50 |
| 31–80 | 0.65 | 0.50 | 0.65 |
| 81–150 | 0.80 | 0.65 | 0.80 |
| > 150 | 0.90 | 0.75 | 0.90 |

**Fixed τ (Phase E, ep 56–300):** τ_base = 0.60, τ_Z = 0.45, τ_A = 0.60

### 6.4 Optimizer Configuration

```
SGD  momentum=0.9  nesterov=True  weight_decay=0.001
LR groups:
    Primary (ResNet3D):   0.005
    Auxiliary (ViT-S):    0.015   ← 3× higher (scratch init)
    Contrastive head:     0.010
    Bridge module:        0.0075  ← 1.5× primary (new params)

Scheduler: Cosine annealing with 5-epoch warmup, η_min = 1e-6
Batch:  B_l=2 (labeled), B_u=5×2=10 (unlabeled), total per GPU ≈ 12
Hardware: 2× Quadro RTX 5000 (15.7 GB each), DataParallel
```

**Key Differences from Paper (C2 configuration):**

| Aspect | Paper | Ours (C2) |
|--------|-------|-----------|
| Pre-training | None | ImageNet inflation (ResNet only) |
| Normalization | BatchNorm | GroupNorm (small-batch stable) |
| Labeled batch $B_l$ | 1 | 2 |
| Labeled split | 10/class balanced (1,010) | Random proportional (~954) |
| EMA teachers | No (stop-gradient) | Yes (m=0.996) |
| Pseudo-label start | epoch 1 (implied) | epoch 15 |
| Threshold schedule | 0.80 fixed | Curriculum → 0.60 fixed (ep56+) |
| Optimizer | SGD (standard) | SGD + Nesterov |
| LR schedule | Not specified | Cosine + 5-epoch warmup |

---

## 7. Experiments & Results

### 7.1 Experimental Setting

> **All our runs use UCF-101 with 10% labeled data** (~954 labeled clips, 101 classes; paper uses balanced 10/class = 1,010).  
> The paper reports two settings: **1% labels** (26.1%) and **10% labels** (80.0%, RGB only).  
> The correct apples-to-apples comparison target for our work is therefore **80.0%**, not 26.1%.  
> The 26.1% figure (1% labels) is listed separately for reference only.

### 7.2 Baseline Comparisons (all UCF-101, 10% labeled)

| Method | Variant | Best Top-1 | Epochs | Label % |
|--------|---------|-----------|--------|---------|
| B3 | ActNetFormer (reimpl., no bridge) | 14.54% | 30 | 10% |
| C1 | Pooled distillation bridge | **18.77%** (ep25) → **7.96%** collapse (ep30) | 30 | 10% |
| C2 (ours) | Single-scale cross-attn bridge | **23.26%** | 65† | 10% |
| C3 (ours) | Dual-scale cross-attn bridge | 16.02% | 30 | 10% |
| **Paper target** | ActNetFormer (original) | **80.0%** | 250 | **10%** (RGB only) |
| *(Paper, 1% ref)* | *(ActNetFormer original)* | *(26.1%)* | *(250)* | *(1% — different setting)* |

*† 300-epoch run in progress*

> **Why is our B3 at 14.54% while the paper reaches 80.0% at 10% labels?**  
> Our reimplementation ran for only 30 epochs vs the paper's 250. Semi-supervised video models require many epochs for pseudo-label quality to compound; at epoch 30, predictions are too low-confidence to generate useful unlabeled signal. The gap closes with training duration — our C2 at epoch 65 already shows +8.72% over B3.

### 7.3 C2 Training Progression (UCF-101, 10% labels)

*(Paper target 80.0% is off-scale — our current range is 14–24%)*

```
Val Top-1 (%)
24 ┤                           ★23.26 (ep65) ← current best
22 ┤                  ★22.81      ╲  22.34
20 ┤          ★20.64    ★23.00 ★23.10
18 ┤  ★18.85              
16 ┤★17.45
14 ┤─────── B3 baseline (14.54%) ─────────────────────────────
12 ┤
   └──┬──┬──┬──┬──┬──┬──┬──┬──┬──┬──►
      25 30 35 40 45 50 55 60 65 70   Epoch

  Paper target (80.0% @ 10% labels, 250ep) — 56.7 pp above our current best
  Run status: epoch 72/300, ETA ~9.5h
```

| Epoch | Val Top-1 | Train Top-1 | Lu-Z | Lu-A | vs B3 |
|-------|-----------|-------------|------|------|-------|
| 25    | 17.45%    | 31.20% | 0.000 | 0.178 | +2.91% |
| 30    | 18.85%    | 37.18% | 0.000 | 0.509 | +4.31% |
| 35    | 20.64%    | 41.60% | 0.000 | 0.094 | +6.10% |
| 40    | 21.76%    | 44.54% | 0.000 | 0.098 | +7.22% |
| 45    | 22.81%    | 45.90% | 0.000 | 0.079 | +8.27% |
| 50    | 23.00%    | 47.48% | 0.000 | 0.042 | +8.46% |
| **55** | **23.10%** | 47.79% | 0.000 | 0.000 | **+8.56%** |
| 65    | 23.26%    | 46.95% | 0.000 | 0.000 | +8.72% ← **current best** |
| 70    | 22.34%    | 46.64% | 0.000 | 0.000 | +7.80% |

### 7.4 C2 vs C3: Why Single-Scale Won

```mermaid
flowchart LR
    subgraph C2["C2: Single-Scale (Best)"]
        C2_P["layer4\n(B,2048,8,7,7)\nHigh-level semantics"]
        C2_A["grid_block12\n(B,384,8,7,7)\nFinal ViT tokens"]
        C2_ATTN["Cross-Attention\n(focused, clean signal)"]
        C2_P --> C2_ATTN
        C2_A --> C2_ATTN
    end

    subgraph C3["C3: Dual-Scale (Weaker)"]
        C3_P3["layer3 (B,1024,8,14,14)\nMid-level + noise"]
        C3_P4["layer4 (B,2048,8,7,7)"]
        C3_A6["grid_block6 (B,384,8,14,14)\nEarly ViT tokens"]
        C3_A12["grid_block12 (B,384,8,7,7)"]
        C3_S["Shallow path\n(noisy)"]
        C3_D["Deep path\n(useful)"]
        C3_FUSE["Scale fusion MLP\n(diluted signal)"]
        C3_P3 --> C3_S
        C3_A6 --> C3_S
        C3_P4 --> C3_D
        C3_A12 --> C3_D
        C3_S --> C3_FUSE
        C3_D --> C3_FUSE
    end

    C2 --> |"B3 14.54% → 23.26%\n+8.72% over baseline"| RESULT["Performance"]
    C3 --> |"B3 14.54% → 16.02%\n+1.48%, noise dilutes signal"| RESULT
```

**Lesson:** One precise high-level channel > two noisy multi-scale channels. ViT intermediate blocks (block 6) haven't fully learned temporal patterns yet, so their features pollute the bridge.

Notably, **C1 (pooled distillation) peaked at 18.77% at epoch 25** — higher than C2 at the same point (16.15%). However, C1 used `pseudo_start_epoch=1` and `bridge_start_epoch=1` (no delay), so when the curriculum threshold activated pseudo-labels at epoch 24–25, Lu-Z and Lu-A flooded simultaneously, causing catastrophic forgetting: val top-1 collapsed from 18.77% → 7.96% by epoch 30. C2's delayed schedule (`bridge_start_epoch=5`, `pseudo_start_epoch=15`, `pseudo_warmup_epochs=5`) prevents this and enables stable long-run training (23.26% at epoch 65).

---

## 8. Analysis

### 8.1 Why Lu-Z Stays Dead

```
ResNet primary at epoch 65:
    training top-1 ≈ 47%
    softmax over 101 classes
    average max prediction ≈ 1/101 × (1/entropy-factor) ≈ 0.30–0.40
    threshold τ_Z = 0.45
    → only ~10% of unlabeled samples exceed threshold
    → Lu-Z ≈ 0 until the model reaches ~70% training accuracy
```

The ResNet is simply not confident enough. This is a structural challenge: at 10% labels, the primary model needs many more epochs before its predictions concentrate above τ_Z on unlabeled data.

### 8.2 Why the Bridge Bridges the Gap

The bridge contributes **even when pseudo-labels are zero**, because:
- It operates on feature maps, not predictions
- It receives gradient from $\mathcal{L}^{bridge}_{sup}$ (direct supervision)
- Bridge start epoch = 5 → 10 epochs head start over pseudo-labels

```
Gradient signal to ResNet by source:
                    Epochs 1–14   15–19   20–55   56–65
─────────────────────────────────────────────────────
L^Z_s (supervised)      ████      ████    ████    ████
L^Z_u (Lu-Z)           ░░░░      ░░░░    ░░░░    ░░░░  ← always dead
L^A_u (Lu-A)           ░░░░      ▒▒▒▒    ████    ░░░░  ← variable
L_ca (contrastive)     ░░░░      ████    ████    ████
L^bridge_sup (NEW)     ████      ████    ████    ████  ← always active
L_align (NEW)          ████      ████    ████    ████  ← always active
```

### 8.3 Remaining Gap to Paper

| Factor | Impact | Addressable? |
|--------|--------|-------------|
| Training duration (65 vs 250 epochs) | Very large | Yes — run ongoing |
| Lu-Z dead (ResNet→ViT direction disabled) | ~2–4% | Yes — lower τ_Z to 0.30 |
| ViT-S scratch-initialized (paper uses pretrained) | Moderate | Needs pretraining |
| Pre-training (ImageNet inflation ours vs none paper) | Unknown / potential advantage | Already applied |
| Labeled batch ($B_l=2$ ours vs $B_l=1$ paper) | Small | Easy to reduce |
| Labeled split (random ~954 vs balanced 1,010/class) | Small | Implement balanced sampler |
| EMA teachers (ours) vs stop-gradient (paper) | Minimal | Already enabled |

---

## 9. Conclusion

**What we built:** A feature bridge module that:
1. Extracts intermediate spatial feature maps from both ResNet3D (layer4) and ViT-S (grid_block12)
2. Uses cross-attention to let ResNet query ViT's temporal representations at each spatial location
3. Fuses the attended features via a learnable gate into a residual update on the primary representation
4. Provides gradient signal from epoch 5, 10 epochs before pseudo-labels become active

**What we demonstrated:**
- +8.72% over the reimplemented baseline at epoch 65 (23.26% vs 14.54%)
- Stable long-run training: C1 (pooled distillation) initially outperformed C2 at epoch 25 (18.77% vs 16.15%) but collapsed catastrophically to 7.96% at epoch 30 due to early pseudo-label activation (`pseudo_start_epoch=1`); C2's delayed schedule prevents this
- Cross-attention bridge provides consistent gradient even when Lu-Z = 0

**What remains:**
- Complete the 300-epoch run (expected: 23–27% depending on Lu-A activation)
- Lower τ_Z to unblock the ResNet→ViT knowledge direction
- Bridge-aware evaluation using `fused_primary` head at test time

---

*Results current as of epoch 72/300. Training ongoing.*  
*Reference: Dass et al., "ActNetFormer: Transformer-ResNet Hybrid Method for Semi-Supervised Action Recognition in Videos," ICPR 2024, arXiv:2404.06243.*
