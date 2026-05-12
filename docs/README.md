# ActNetFormer — Replication

Replication of **ActNetFormer: Transformer-ResNet Hybrid Method for Semi-Supervised Action Recognition in Videos** (ICPR 2024).

> Dass et al., "ActNetFormer: Transformer-ResNet Hybrid Method for Semi-Supervised Action Recognition in Videos", ICPR 2024.  
> Paper: [references/ActNetFormer.pdf](../references/ActNetFormer.pdf)  
> arXiv: https://arxiv.org/abs/2404.06243  
> Official repo: https://github.com/rana2149/ActNetFormer

---

## Environment

| Component | Version |
|-----------|---------|
| Python | 3.10.12 (system `/usr/bin/python3`) |
| PyTorch | 2.6.0+cu124 |
| torchvision | 0.21.0+cu124 |
| CUDA wheels | 12.4 |
| decord | 0.6.0 |
| av (PyAV) | 17.0.1 |
| matplotlib | ≥ 3.7 |
| Target GPU | NVIDIA Quadro RTX 5000 (16 GB) |

> **Note:** PyTorch 2.6.0+cu124 is required. The driver on this machine is version
> 520.40 which is compatible with CUDA 12.x wheels but not CUDA 13.x.

---

## Project layout

```
.
├── .venv/                ← virtual environment (Python 3.10)
├── checkpoints/          ← saved model checkpoints (last.pth, best.pth)
├── dataset/
│   ├── __init__.py
│   └── video_dataset.py  ← UCF-101 / Kinetics-400 dataset loaders
├── docs/
│   └── README.md         ← this file
├── models/
│   ├── __init__.py
│   ├── resnet3d.py       ← 3D-ResNet50 with GroupNorm (primary model)
│   └── vit_small.py      ← ViT-S with divided space-time attention (auxiliary)
├── output/               ← training history JSON + training_curves.png
├── references/           ← paper PDFs
├── sources/
│   ├── download_ucf101.py  ← UCF-101 downloader / extractor
│   └── plot_training.py    ← training curve visualiser
├── src/
│   ├── __init__.py
│   ├── augmentations.py  ← Gn / Gw / Gs transforms
│   ├── engine.py         ← train_one_epoch + evaluate
│   ├── logger.py         ← structured console + file logger
│   └── losses.py         ← supervised + pseudo-label + contrastive losses
├── utils/
│   ├── __init__.py
│   ├── checkpoint.py     ← save / load checkpoints
│   └── scheduler.py      ← cosine LR scheduler with warmup
├── train.py              ← main training entry point
└── requirements.txt
```

---

## Setup

### 1. Create and activate the virtual environment

```bash
# Use system Python 3.10 — Anaconda's python3 has a broken _posixsubprocess module
/usr/bin/python3 -m venv .venv
source .venv/bin/activate
```

### 2. Install dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt

# Install PyTorch with CUDA 12.4 wheels (required for driver ≤ 520.x)
pip install --force-reinstall torch==2.6.0+cu124 torchvision==0.21.0+cu124 \
    --index-url https://download.pytorch.org/whl/cu124
```

---

## Dataset preparation

### UCF-101 (automated)

```bash
source .venv/bin/activate
python sources/download_ucf101.py
```

This downloads (~6.5 GB), extracts, and organises the dataset automatically:

```
dataset/ucf101/
  videos/
    <ClassName>/
      v_<ClassName>_g<XX>_c<XX>.avi
  annotations/
    classInd.txt
    trainlist01.txt   ← "<ClassName>/<file>.avi <label>"
    testlist01.txt    ← labels added automatically from classInd.txt
    trainlist02.txt, testlist02.txt, trainlist03.txt, testlist03.txt
```

Options:
```bash
python sources/download_ucf101.py --out dataset/ucf101   # custom output dir
python sources/download_ucf101.py --skip-download         # skip if already cached
```

### UCF-101 (manual)

Download from https://www.crcv.ucf.edu/data/UCF101.php and mirror the
directory structure above.

### Kinetics-400

```
dataset/kinetics400/
  train/<class_name>/<youtube_id>.mp4
  val/<class_name>/<youtube_id>.mp4
  annotations/train.csv, val.csv
```

Download: https://github.com/cvdfoundation/kinetics-dataset

---

## Training

```bash
source .venv/bin/activate

# UCF-101 — 10% labels (recommended first run on RTX 5000)
CUDA_VISIBLE_DEVICES=0 python train.py \
  --dataset ucf101 \
  --data_root dataset/ucf101 \
  --label_ratio 0.1 \
  --num_classes 101 \
  --epochs 250 \
  --batch_labeled 1 \
  --batch_unlabeled 5 \
  --lr 0.03 \
  --threshold 0.8 \
  --gamma 2.0 \
  --beta 2.0
```

```bash
# UCF-101 — 1% labels
CUDA_VISIBLE_DEVICES=0 python train.py \
  --dataset ucf101 --data_root dataset/ucf101 \
  --label_ratio 0.01 --num_classes 101 --epochs 250
```

```bash
# Resume from checkpoint
python train.py --dataset ucf101 --data_root dataset/ucf101 \
  --resume checkpoints/last.pth
```

### All CLI arguments

| Argument | Default | Description |
|----------|---------|-------------|
| `--dataset` | `ucf101` | `ucf101` or `kinetics400` |
| `--data_root` | `dataset/ucf101` | Path to dataset root |
| `--fold` | `1` | Annotation fold (UCF-101: 1–3) |
| `--label_ratio` | `0.1` | Fraction of training data used as labeled |
| `--num_classes` | `101` | Number of output classes |
| `--num_frames` | `8` | Frames per clip |
| `--epochs` | `250` | Total training epochs |
| `--batch_labeled` | `1` | Labeled samples per step (Bl) |
| `--batch_unlabeled` | `5` | Unlabeled samples per step (Bu) |
| `--lr` | `0.03` | Initial learning rate |
| `--momentum` | `0.9` | SGD momentum |
| `--weight_decay` | `0.001` | SGD weight decay |
| `--threshold` | `0.8` | Pseudo-label confidence gate τ |
| `--gamma` | `2.0` | Cross-arch pseudo-label loss weight γ |
| `--beta` | `2.0` | Contrastive loss weight β |
| `--temperature` | `0.07` | Contrastive loss temperature |
| `--eval_freq` | `5` | Evaluate every N epochs |
| `--log_freq` | `20` | Print step log every N steps |
| `--resume` | `""` | Path to checkpoint to resume from |
| `--output_dir` | `output/` | Directory for history JSON and PNG |
| `--checkpoint_dir` | `checkpoints/` | Directory for .pth files |

---

## Key hyperparameters (from paper)

| Parameter | Value | Description |
|-----------|-------|-------------|
| Optimizer | SGD | momentum=0.9, weight_decay=0.001, nesterov=True |
| LR schedule | Cosine | 5-epoch linear warmup, min_lr=1e-6 |
| Epochs | 250 | — |
| Batch ratio | 1:5 | labeled : unlabeled (Bl=1, Bu=5) |
| Threshold τ | 0.8 | pseudo-label confidence gate |
| γ | 2.0 | cross-arch pseudo-label loss weight |
| β | 2.0 | contrastive loss weight |
| Input size | 224×224 | 8 frames per clip |
| Primary model | 3D-ResNet50 | GroupNorm(32), feature dim: 2048 |
| Auxiliary model | ViT-S | dim=384, heads=6, depth=12, divided space-time attn |

---

## Architecture summary

```
ActNetFormer
├── Primary:   3D-ResNet50   (spatial + local temporal features)
│              GroupNorm(32) replaces BatchNorm3d for stable batch-size-1 training
└── Auxiliary: ViT-S / TimeSformer  (long-range temporal dependencies)
               embed_dim=384, num_heads=6, depth=12
               Divided space-time attention: temporal attn → spatial attn per block

Training signal:
  Labeled   → supervised cross-entropy on both models  (Ls^Z + Ls^A)
  Unlabeled → cross-architecture pseudo-labels          (Lu^Z + Lu^A)
            → cross-architecture contrastive loss        (Lca)

Total loss (Eq. 7):
  L = (Ls^Z + Ls^A) + γ·(Lu^Z + Lu^A) + β·Lca
```

### Loss terms

| Term | Description |
|------|-------------|
| $L_s^Z$ | Supervised CE — primary model on labeled data |
| $L_s^A$ | Supervised CE — auxiliary model on labeled data |
| $L_u^Z$ | Pseudo-label CE — primary (student) vs aux_weak (teacher), masked by τ |
| $L_u^A$ | Pseudo-label CE — aux (student) vs primary_weak (teacher), masked by τ |
| $L_{ca}$ | InfoNCE contrastive loss between primary and aux features (2-layer MLP projector → 128-dim) |

---

## Logging and visualisation

Each training run creates a timestamped log file:

```
output/train_YYYYMMDD_HHMMSS.log
```

Training curves are saved to `output/training_curves.png` after every eval
epoch (default: every 5 epochs). The PNG is updated in-place so you can open
it while training is running.

To generate plots manually at any time:

```bash
source .venv/bin/activate
python sources/plot_training.py                            # reads output/history.json
python sources/plot_training.py --history output/history.json --show   # open window
python sources/plot_training.py --out output/my_curves.png
```

The figure contains 6 panels: total loss, supervised losses, unsupervised losses,
accuracy (train + val top-1/top-5), learning rate schedule, and all loss components
overlaid.

---

## Outputs

| Path | Contents |
|------|----------|
| `checkpoints/last.pth` | Latest checkpoint (saved every eval epoch) |
| `checkpoints/best.pth` | Best val top-1 checkpoint |
| `output/history.json` | Per-epoch metrics (updated after every epoch) |
| `output/training_curves.png` | Training curve plot (updated every eval epoch) |
| `output/train_<timestamp>.log` | Full structured training log |

---

## Known issues / implementation notes

- **BatchNorm → GroupNorm**: The paper trains with Bl=1 labeled sample per step. `BatchNorm3d` computes degenerate per-sample statistics at batch size 1. The primary model (`resnet3d.py`) uses `GroupNorm(32)` instead, which is batch-size-invariant.
- **Unlabeled batch size**: The `--batch_unlabeled` argument sets how many unlabeled clips are sampled per labeled item. Each item in the DataLoader returns `Bu` unlabeled clips stacked as `(Bu, C, T, H, W)`, which the collate function flattens to `(Bl·Bu, C, T, H, W)`.
- **Video decoding**: Uses `decord` (fast) with `PyAV` fallback. `torchvision.io.read_video` was removed in torchvision ≥ 0.21.

---

## Citation

```bibtex
@inproceedings{dass2025actnetformer,
  title={ActNetFormer: Transformer-ResNet Hybrid Method for Semi-Supervised Action Recognition in Videos},
  author={Dass, Sharana Dharshikgan Suresh and Barua, Hrishav Bakul and
          Krishnasamy, Ganesh and Paramesran, Raveendran and Phan, Rapha{\"e}l C-W},
  booktitle={International Conference on Pattern Recognition},
  pages={343--359},
  year={2025},
  organization={Springer}
}
```

