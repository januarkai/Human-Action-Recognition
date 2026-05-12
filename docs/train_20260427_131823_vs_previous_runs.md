# Latest Run Comparison: `train_20260427_131823.log`

Snapshot generated on 2026-04-27 from the logs in `output/`.

This report compares the current active run `output/train_20260427_131823.log` against all previous training logs.

---

## Executive Summary

The latest run is the **second-best pretrained trajectory so far**, but it is **not the best overall run yet**.

- **Current live run**: `train_20260427_131823.log`
- **Current best validation**: **12.82% top-1 / 35.74% top-5** at **epoch 35**
- **Latest live position**: currently partway through **epoch 42**
- **Best previous run overall**: `train_20260426_194959.log` with **18.74% top-1 / 46.07% top-5** at **epoch 140**

Overall conclusion:

- The latest run is **clearly better than all scratch runs** at the same early checkpoints.
- The latest run is **worse than the previous best pretrained run** from epoch 15 onward, except for a tie at epoch 20.
- The latest run peaked early at epoch 35 and then **regressed by epoch 40**.

---

## 1. Meaningful Run Summary

Only runs that progressed beyond startup are included in the main table.

| Log file | Pretrained ResNet inflate | Last completed epoch | Best val top-1 | Best val top-5 | Best epoch | Status |
|---|---|---:|---:|---:|---:|---|
| `train_20260424_170919.log` | No | 250 | 1.67% | 7.90% | 25 | completed |
| `train_20260425_091306.log` | No | 57 | 1.72% | 7.32% | 10 | interrupted |
| `train_20260425_171708.log` | No | 250 | 12.90% | 35.21% | 205 | completed |
| `train_20260426_194959.log` | Yes | 152 | **18.74%** | **46.07%** | 140 | interrupted |
| `train_20260427_113602.log` | Yes | 4 | no validation yet | no validation yet | - | aborted early |
| `train_20260427_131823.log` | Yes | 41 | 12.82% | 35.74% | 35 | **active** |

### Ranking by best validation top-1

| Rank | Log file | Best val top-1 | Note |
|---:|---|---:|---|
| 1 | `train_20260426_194959.log` | 18.74% | strongest run so far |
| 2 | `train_20260425_171708.log` | 12.90% | best completed scratch run |
| 3 | `train_20260427_131823.log` | 12.82% | current active run |
| 4 | `train_20260425_091306.log` | 1.72% | interrupted low-quality run |
| 5 | `train_20260424_170919.log` | 1.67% | earliest completed baseline |

The current run is therefore **0.08 points below** the best scratch run and **5.92 points below** the best pretrained run.

---

## 2. Same-Epoch Comparison

The most useful comparison is against:

- `train_20260425_171708.log`: best completed scratch run
- `train_20260426_194959.log`: best overall pretrained run

Validation metrics at shared evaluation epochs:

| Epoch | Scratch best `20260425_171708` | Best pretrained `20260426_194959` | Current `20260427_131823` |
|---:|---:|---:|---:|
| 5 | 1.16 / 5.68 | 1.96 / 10.44 | **2.51 / 10.68** |
| 10 | 1.40 / 7.19 | **3.09 / 14.75** | 2.51 / 14.25 |
| 15 | 2.51 / 11.08 | **7.90 / 27.09** | 5.74 / 21.99 |
| 20 | 3.73 / 15.12 | **9.65 / 31.64** | **9.65 / 27.57** |
| 25 | 3.25 / 15.70 | **10.42 / 31.83** | 9.49 / **32.54** |
| 30 | 3.62 / 14.88 | **14.14 / 39.70** | 12.71 / 36.21 |
| 35 | 3.54 / 16.07 | **15.12 / 40.84** | 12.82 / 35.74 |
| 40 | 5.45 / 19.32 | **15.38 / 42.00** | 7.16 / 24.21 |

Values are shown as `top-1 / top-5`.

### What this shows

1. The current run is **consistently ahead of the scratch run** at every shared checkpoint.
2. The current run started slightly stronger than the previous best pretrained run at epoch 5.
3. From epoch 15 onward, the previous best pretrained run is stronger on top-1 at every shared checkpoint except the epoch-20 tie.
4. The current run had a decent climb through epoch 35, then a **sharp validation drop at epoch 40**.

---

## 3. Current Run Status

From `train_20260427_131823.log`:

- Best completed validation checkpoint so far: **epoch 35**, **12.82% top-1**, **35.74% top-5**
- Latest completed epoch row: **epoch 41**
- Current live progress: **epoch 42**, at least through step **420/476**

Latest live training snapshot during epoch 42:

- `loss=10.7335`
- `Ls=3.268 / 4.007`
- `Lu=0.000 / 0.000`
- `Lca=1.730`
- training `top1=16.9%`

Interpretation:

- The run is still active and can recover.
- But as of the latest validated checkpoint, it is **not on pace to beat** the best pretrained run unless validation rebounds strongly after epoch 40.
- `Lu` is still effectively zero in the live snapshot, which suggests the semi-supervised signal is still weak.

---

## 4. Comparison Against Each Previous Run

### Versus `train_20260424_170919.log`

- Latest run is much stronger.
- That early baseline finished 250 epochs but only reached **1.67%**.
- The current run exceeded that by epoch 5.

### Versus `train_20260425_091306.log`

- Latest run is much stronger.
- That run stalled early and only reached **1.72%** before interruption.

### Versus `train_20260425_171708.log`

- Latest run is better in the **early and middle stages**.
- However, the scratch run eventually edged it out by a tiny margin on best top-1: **12.90%** versus **12.82%**.
- This means the current run has not yet surpassed the best completed scratch result, although it is close.

### Versus `train_20260426_194959.log`

- This is the most important comparison.
- Both runs use pretrained ResNet inflation.
- The current run is weaker than that run from epoch 15 onward on top-1.
- The gap at epoch 40 is large: **7.16%** versus **15.38%**.
- The best historical pretrained run remains clearly ahead overall: **18.74%** versus current best **12.82%**.

### Versus `train_20260427_113602.log`

- The latest run is clearly stronger.
- The earlier same-day run aborted before any validation checkpoint was recorded.

---

## 5. Short Failed Launches

These logs do not represent meaningful training runs:

- `train_20260425_170746.log`
- `train_20260425_170818.log`
- `train_20260425_171039.log`
- `train_20260425_171155.log`
- `train_20260425_171202.log`

Reason:

- They never reached a completed epoch row.
- Most stopped at startup or during epoch 1.

They should be treated as failed launches or smoke attempts, not part of the real model comparison.

---

## 6. Bottom Line

As of this snapshot, `train_20260427_131823.log` is:

- **better than every scratch run at the same early checkpoints**,
- **better than the early failed pretrained attempt**,
- but **still behind the best pretrained run overall**,
- and **slightly behind the best completed scratch run on absolute best top-1**.

The current run is therefore best described as:

> a promising but currently underperforming pretrained run that started reasonably well, peaked at epoch 35, then weakened by epoch 40, and has not yet overtaken the strongest prior pretrained result.
