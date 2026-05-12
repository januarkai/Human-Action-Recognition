"""
ActNetFormer — Main training script.

Usage examples:
    # UCF-101 from a config file
    python train.py --config configs/ucf101_phase_c1_pooled_bridge.yaml

  # UCF-101, 10% labels
  python train.py --dataset ucf101 --data_root dataset/ucf101 \
                  --label_ratio 0.1 --epochs 250

  # Kinetics-400, 1% labels
  python train.py --dataset kinetics400 --data_root dataset/kinetics400 \
                  --label_ratio 0.01 --epochs 250 --num_classes 400

  # Resume from checkpoint
  python train.py --dataset ucf101 --data_root dataset/ucf101 \
                  --resume checkpoints/last.pth
"""

import argparse
import copy
import os
import sys
import random
import json
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.amp import GradScaler

# Visualisation (optional — gracefully skipped if matplotlib missing)
sys.path.insert(0, str(Path(__file__).parent / "sources"))
try:
    from plot_training import plot_history as _plot_history
except ImportError:
    _plot_history = None

# ---------------------------------------------------------------------------
# Project-local imports
# ---------------------------------------------------------------------------
sys.path.insert(0, str(Path(__file__).parent))

from models import (
    DualScaleAsymmetricBridge,
    PooledDistillationBridge,
    ResNet3D50,
    SingleScaleAsymmetricBridge,
    ViTSmall,
)
from src import (
    build_labeled_transform,
    build_weak_transform,
    build_strong_transform,
    build_eval_transform,
    build_eval_transform_resize,
    ActNetFormerLoss,
    train_one_epoch,
    evaluate,
    evaluate_multicrop,
    Logger,
)
from dataset import (
    build_ucf101_semisup,
    build_kinetics400_semisup,
    build_eval_dataset,
)
from utils.checkpoint import save_checkpoint, load_checkpoint
from utils.scheduler  import build_cosine_scheduler


# ---------------------------------------------------------------------------
# Argument parser
# ---------------------------------------------------------------------------

def _load_config_file(config_path: str) -> dict:
    path = Path(config_path)
    if not path.is_file():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    suffix = path.suffix.lower()
    with open(path, "r") as f:
        if suffix in {".yaml", ".yml"}:
            try:
                import yaml
            except ImportError as exc:
                raise ImportError(
                    "YAML config support requires PyYAML. "
                    "Install it or use a JSON config file instead."
                ) from exc
            data = yaml.safe_load(f) or {}
        elif suffix == ".json":
            data = json.load(f)
        else:
            raise ValueError(
                "Unsupported config file format. "
                "Use .json, .yaml, or .yml"
            )

    if not isinstance(data, dict):
        raise ValueError("Config file root must be a mapping of argument names to values")

    return data


def _build_parser(defaults: dict | None = None) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="ActNetFormer Training")
    p.add_argument("--config", default="",
                   help="Path to a JSON/YAML config file. CLI flags override config values.")

    # Data
    p.add_argument("--dataset",    default="ucf101",
                   choices=["ucf101", "kinetics400", "hmdb51"])
    p.add_argument("--data_root",  default="dataset/ucf101",
                   help="Path to the dataset root directory")
    p.add_argument("--fold",       type=int, default=1,
                   help="UCF-101 / HMDB-51 annotation fold (1-3)")
    p.add_argument("--label_ratio", type=float, default=0.1,
                   help="Fraction of training data to use as labeled (0.01 or 0.1)")
    p.add_argument("--num_classes", type=int, default=101)
    p.add_argument("--num_frames",  type=int, default=8,
                   help="Number of frames per clip")
    p.add_argument("--primary_frame_rate", type=int, default=4,
                   help="Temporal stride for the primary model clip sampling")
    p.add_argument("--aux_frame_rate", type=int, default=2,
                   help="Temporal stride for the auxiliary model clip sampling")
    p.add_argument("--num_workers", type=int, default=4)

    # Model
    p.add_argument("--primary_dropout", type=float, default=0.5)
    p.add_argument("--aux_dropout",     type=float, default=0.0)

    # Training
    p.add_argument("--epochs",     type=int,   default=250)
    p.add_argument("--batch_labeled",  type=int, default=1,
                   help="Labeled samples per step (Bl).  Paper: 1")
    p.add_argument("--batch_unlabeled", type=int, default=5,
                   help="Unlabeled samples per step (Bu).  Paper: 5")
    p.add_argument("--lr",         type=float, default=0.03)
    p.add_argument("--primary_lr_mult", type=float, default=0.5,
                   help="Learning-rate multiplier for the pretrained primary branch")
    p.add_argument("--aux_lr_mult", type=float, default=1.5,
                   help="Learning-rate multiplier for the auxiliary branch")
    p.add_argument("--contrastive_lr_mult", type=float, default=1.0,
                   help="Learning-rate multiplier for the contrastive projector heads")
    p.add_argument("--bridge_lr_mult", type=float, default=1.5,
                   help="Learning-rate multiplier for the pooled feature bridge")
    p.add_argument("--momentum",   type=float, default=0.9)
    p.add_argument("--weight_decay", type=float, default=0.001)

    # Loss
    p.add_argument("--threshold",    type=float, default=0.8,
                   help="Pseudo-label confidence threshold τ")
    p.add_argument("--lu_z_threshold_relax", type=float, default=0.15,
                   help="Amount to lower the Lu-Z threshold relative to the base schedule")
    p.add_argument("--lu_a_threshold_relax", type=float, default=0.0,
                   help="Amount to lower the Lu-A threshold relative to the base schedule")
    p.add_argument("--gamma",        type=float, default=2.0,
                   help="Cross-architecture pseudo-label loss weight γ")
    p.add_argument("--pseudo_start_epoch", type=int, default=1,
                   help="Epoch at which pseudo-label losses start contributing")
    p.add_argument("--pseudo_warmup_epochs", type=int, default=0,
                   help="Number of epochs to linearly ramp pseudo-label loss weight")
    p.add_argument("--beta",         type=float, default=2.0,
                   help="Contrastive loss weight β")
    p.add_argument("--temperature",  type=float, default=0.07,
                   help="Contrastive loss temperature")
    p.add_argument("--projector_dim", type=int,  default=128)
    p.add_argument("--use_feature_bridge", action="store_true",
                   help="Enable the pooled feature bridge training phase")
    p.add_argument("--bridge_type", default="pooled",
                   choices=["pooled", "single_scale", "dual_scale"],
                   help="Feature bridge variant to train")
    p.add_argument("--bridge_dim", type=int, default=256,
                   help="Shared embedding dimension for the pooled feature bridge")
    p.add_argument("--bridge_heads", type=int, default=4,
                   help="Attention heads used by the single-scale bridge")
    p.add_argument("--bridge_dropout", type=float, default=0.1,
                   help="Dropout used inside the pooled feature bridge")
    p.add_argument("--bridge_sup_weight", type=float, default=1.0,
                   help="Weight for supervised bridge-head loss")
    p.add_argument("--bridge_align_weight", type=float, default=0.25,
                   help="Weight for pooled bridge alignment loss")
    p.add_argument("--bridge_start_epoch", type=int, default=1,
                   help="Epoch at which to start applying bridge losses")

    # I/O
    p.add_argument("--output_dir",  default="output")
    p.add_argument("--checkpoint_dir", default="checkpoints")
    p.add_argument("--resume",      default="",
                   help="Path to checkpoint to resume from")
    p.add_argument("--eval_freq",   type=int, default=5,
                   help="Evaluate every N epochs")
    p.add_argument("--eval_num_clips", type=int, default=5,
                   help="Number of temporal clips per video during evaluation")
    p.add_argument("--log_freq",    type=int, default=20,
                   help="Print log every N steps")
    p.add_argument("--seed",        type=int, default=42)
    p.add_argument("--gpus",        type=int, default=-1,
                   help="Number of GPUs to use (-1 = all visible via CUDA_VISIBLE_DEVICES)")
    p.add_argument("--pretrained",  action="store_true",
                   help="Inflate ImageNet-pretrained ResNet-50 weights into the primary model")
    p.add_argument("--threshold_schedule", default="curriculum",
                   choices=["fixed", "curriculum"],
                   help="Pseudo-label threshold schedule")
    p.add_argument("--use_ema_teachers", action="store_true",
                   help="Use EMA teacher copies for weak pseudo-label generation")
    p.add_argument("--ema_momentum", type=float, default=0.996,
                   help="EMA momentum for teacher model updates")

    if defaults:
        valid_dests = {
            action.dest for action in p._actions
            if action.dest not in {"help"}
        }
        unknown_keys = sorted(set(defaults) - valid_dests)
        if unknown_keys:
            raise ValueError(
                "Unknown config keys: " + ", ".join(unknown_keys)
            )
        p.set_defaults(**defaults)

    return p


def get_args(argv=None):
    config_parser = argparse.ArgumentParser(add_help=False)
    config_parser.add_argument("--config", default="")
    config_args, _ = config_parser.parse_known_args(argv)

    defaults = {}
    if config_args.config:
        defaults = _load_config_file(config_args.config)

    parser = _build_parser(defaults)
    return parser.parse_args(argv)


def get_threshold_for_epoch(epoch: int, args) -> float:
    if args.threshold_schedule == "fixed":
        return args.threshold
    if epoch <= 30:
        return 0.50
    if epoch <= 80:
        return 0.65
    if epoch <= 150:
        return 0.80
    return 0.90


def get_directional_thresholds_for_epoch(epoch: int, args):
    base_threshold = get_threshold_for_epoch(epoch, args)
    threshold_lu_z = max(0.0, min(1.0, base_threshold - args.lu_z_threshold_relax))
    threshold_lu_a = max(0.0, min(1.0, base_threshold - args.lu_a_threshold_relax))
    return base_threshold, threshold_lu_z, threshold_lu_a


def get_pseudo_loss_weight_for_epoch(epoch: int, args) -> float:
    if epoch < args.pseudo_start_epoch:
        return 0.0
    if args.pseudo_warmup_epochs <= 0:
        return 1.0

    ramp_progress = (epoch - args.pseudo_start_epoch + 1) / float(args.pseudo_warmup_epochs)
    return max(0.0, min(1.0, ramp_progress))


def _freeze_model(model: nn.Module) -> nn.Module:
    for param in model.parameters():
        param.requires_grad_(False)
    return model


def build_optimizer(
    primary: nn.Module,
    auxiliary: nn.Module,
    contrastive: nn.Module,
    bridge: nn.Module,
    args,
) -> torch.optim.Optimizer:
    param_groups = [
        {
            "params": list(primary.parameters()),
            "lr": args.lr * args.primary_lr_mult,
            "name": "primary",
        },
        {
            "params": list(auxiliary.parameters()),
            "lr": args.lr * args.aux_lr_mult,
            "name": "auxiliary",
        },
        {
            "params": list(contrastive.parameters()),
            "lr": args.lr * args.contrastive_lr_mult,
            "name": "contrastive",
        },
    ]
    if bridge is not None:
        param_groups.append(
            {
                "params": list(bridge.parameters()),
                "lr": args.lr * args.bridge_lr_mult,
                "name": "bridge",
            }
        )

    return torch.optim.SGD(
        param_groups,
        momentum=args.momentum,
        weight_decay=args.weight_decay,
        nesterov=True,
    )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    args = get_args()

    # Reproducibility
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        gpu_name = torch.cuda.get_device_name(device)
        gpu_mem  = torch.cuda.get_device_properties(device).total_memory / 1024**3
        print(f"Using device: {device} — {gpu_name} ({gpu_mem:.1f} GB VRAM)")
    else:
        print(f"Using device: {device} (no CUDA GPU available)")

    os.makedirs(args.output_dir,     exist_ok=True)
    os.makedirs(args.checkpoint_dir, exist_ok=True)

    # ------------------------------------------------------------------
    # Logger
    # ------------------------------------------------------------------
    import datetime
    ts       = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = os.path.join(args.output_dir, f"train_{ts}.log")
    logger   = Logger(log_path)

    if device.type == "cuda":
        logger.info(f"GPU: {gpu_name}  ({gpu_mem:.1f} GB VRAM)")
    logger.info(f"Dataset: {args.dataset}  label_ratio={args.label_ratio}"
                f"  num_classes={args.num_classes}  fold={args.fold}")
    logger.info(f"Epochs: {args.epochs}  Bl={args.batch_labeled}"
                f"  Bu={args.batch_unlabeled}  lr={args.lr}"
                f"  τ={args.threshold}  γ={args.gamma}  β={args.beta}")
    lr_groups = [
        f"primary={args.lr * args.primary_lr_mult:.6f}",
        f"aux={args.lr * args.aux_lr_mult:.6f}",
        f"contrastive={args.lr * args.contrastive_lr_mult:.6f}",
    ]
    if args.use_feature_bridge:
        lr_groups.append(f"bridge={args.lr * args.bridge_lr_mult:.6f}")
    logger.info("LR groups: " + " ".join(lr_groups))
    logger.info(f"Frame rates: primary={args.primary_frame_rate}  aux={args.aux_frame_rate}")
    logger.info(f"Eval: {args.eval_num_clips} clips x 3 crops")
    logger.info(f"Threshold schedule: {args.threshold_schedule}")
    logger.info(
        "Pseudo-label relax: "
        f"Lu-Z={args.lu_z_threshold_relax:.2f} "
        f"Lu-A={args.lu_a_threshold_relax:.2f}"
    )
    logger.info(
        "Pseudo-label schedule: "
        f"start_epoch={args.pseudo_start_epoch} "
        f"warmup_epochs={args.pseudo_warmup_epochs}"
    )
    logger.info(f"EMA teachers: {'enabled' if args.use_ema_teachers else 'disabled'}")
    if args.use_ema_teachers:
        logger.info(f"EMA momentum: {args.ema_momentum}")
    logger.info(f"Feature bridge: {'enabled' if args.use_feature_bridge else 'disabled'}")
    if args.use_feature_bridge:
        logger.info(
            "Bridge config: "
            f"type={args.bridge_type} "
            f"dim={args.bridge_dim} "
            f"heads={args.bridge_heads} "
            f"dropout={args.bridge_dropout:.2f} "
            f"sup_w={args.bridge_sup_weight:.2f} "
            f"align_w={args.bridge_align_weight:.2f} "
            f"start_epoch={args.bridge_start_epoch}"
        )
        logger.info("Bridge acts as a training-time regularizer; evaluation still uses the primary classifier path.")
    logger.info(f"Log file: {log_path}")
    if args.config:
        logger.info(f"Config file: {args.config}")

    resolved_config_path = os.path.join(args.output_dir, "resolved_config.json")
    with open(resolved_config_path, "w") as f:
        json.dump(vars(args), f, indent=2)
    logger.info(f"Resolved config saved to {resolved_config_path}")

    # ------------------------------------------------------------------
    # Transforms
    # ------------------------------------------------------------------
    labeled_t = build_labeled_transform(crop_size=224)
    weak_t    = build_weak_transform(crop_size=224)
    strong_t  = build_strong_transform(crop_size=224)
    eval_t    = build_eval_transform_resize(resize=256)  # 3-crop: no pre-crop

    # ------------------------------------------------------------------
    # Datasets
    # ------------------------------------------------------------------
    if args.dataset == "ucf101":
        train_ds = build_ucf101_semisup(
            root            = args.data_root,
            fold             = args.fold,
            label_ratio      = args.label_ratio,
            num_frames       = args.num_frames,
            num_unlabeled    = args.batch_unlabeled,
            weak_transform   = weak_t,
            strong_transform = strong_t,
            labeled_transform= labeled_t,
            primary_frame_rate = args.primary_frame_rate,
            auxiliary_frame_rate = args.aux_frame_rate,
        )
        val_ds = build_eval_dataset(
            root      = args.data_root,
            dataset   = "ucf101",
            fold      = args.fold,
            num_frames= args.num_frames,
            transform = eval_t,
            frame_rate = args.primary_frame_rate,
            num_clips = args.eval_num_clips,
        )
    elif args.dataset == "kinetics400":
        train_ds = build_kinetics400_semisup(
            root             = args.data_root,
            label_ratio      = args.label_ratio,
            num_frames       = args.num_frames,
            num_unlabeled    = args.batch_unlabeled,
            weak_transform   = weak_t,
            strong_transform = strong_t,
            labeled_transform= labeled_t,
            primary_frame_rate = args.primary_frame_rate,
            auxiliary_frame_rate = args.aux_frame_rate,
        )
        val_ds = build_eval_dataset(
            root      = args.data_root,
            dataset   = "kinetics400",
            num_frames= args.num_frames,
            transform = eval_t,
            frame_rate = args.primary_frame_rate,
            num_clips = args.eval_num_clips,
        )
    else:
        raise NotImplementedError(f"Dataset {args.dataset!r} not yet wired up.")

    # Each item contains separate primary / auxiliary clips so both branches can
    # see different temporal rates while preserving the 1:Bu semi-supervised ratio.
    def semisup_collate(batch):
        l_primary = torch.stack([b[0] for b in batch])
        l_aux     = torch.stack([b[1] for b in batch])
        labels    = torch.tensor([b[2] for b in batch], dtype=torch.long)
        u_weak_primary   = torch.cat([b[3] for b in batch], dim=0)
        u_weak_aux       = torch.cat([b[4] for b in batch], dim=0)
        u_strong_primary = torch.cat([b[5] for b in batch], dim=0)
        u_strong_aux     = torch.cat([b[6] for b in batch], dim=0)
        return (
            l_primary,
            l_aux,
            labels,
            u_weak_primary,
            u_weak_aux,
            u_strong_primary,
            u_strong_aux,
        )

    train_loader = DataLoader(
        train_ds,
        batch_size  = args.batch_labeled,
        shuffle     = True,
        num_workers = args.num_workers,
        pin_memory  = True,
        drop_last   = True,
        collate_fn  = semisup_collate,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size  = 8,
        shuffle     = False,
        num_workers = args.num_workers,
        pin_memory  = True,
    )

    # ------------------------------------------------------------------
    # Models
    # ------------------------------------------------------------------
    primary = ResNet3D50(
        num_classes = args.num_classes,
        dropout     = args.primary_dropout,
    ).to(device)

    if args.pretrained:
        primary.load_imagenet_weights(verbose=True)
        logger.info("ResNet3D: loaded inflated ImageNet weights")
    else:
        logger.info("ResNet3D: training from scratch")

    auxiliary = ViTSmall(
        num_classes = args.num_classes,
        num_frames  = args.num_frames,
        dropout     = args.aux_dropout,
    ).to(device)

    feature_bridge = None
    if args.use_feature_bridge:
        if args.bridge_type == "pooled":
            feature_bridge = PooledDistillationBridge(
                primary_dim=2048,
                auxiliary_dim=384,
                bridge_dim=args.bridge_dim,
                num_classes=args.num_classes,
                dropout=args.bridge_dropout,
            ).to(device)
        elif args.bridge_type == "single_scale":
            feature_bridge = SingleScaleAsymmetricBridge(
                primary_dim=2048,
                auxiliary_dim=384,
                primary_endpoint_channels=2048,
                auxiliary_endpoint_channels=384,
                bridge_dim=args.bridge_dim,
                num_heads=args.bridge_heads,
                num_classes=args.num_classes,
                dropout=args.bridge_dropout,
            ).to(device)
        elif args.bridge_type == "dual_scale":
            feature_bridge = DualScaleAsymmetricBridge(
                primary_dim=2048,
                auxiliary_dim=384,
                shallow_primary_channels=1024,
                deep_primary_channels=2048,
                shallow_auxiliary_channels=384,
                deep_auxiliary_channels=384,
                bridge_dim=args.bridge_dim,
                num_heads=args.bridge_heads,
                num_classes=args.num_classes,
                dropout=args.bridge_dropout,
            ).to(device)
        else:
            raise ValueError(f"Unsupported bridge type: {args.bridge_type}")

    primary_teacher = None
    auxiliary_teacher = None
    if args.use_ema_teachers:
        primary_teacher = _freeze_model(copy.deepcopy(primary)).to(device)
        auxiliary_teacher = _freeze_model(copy.deepcopy(auxiliary)).to(device)

    # ------------------------------------------------------------------
    # Multi-GPU — DataParallel (set CUDA_VISIBLE_DEVICES before launching)
    # ------------------------------------------------------------------
    n_gpus_available = torch.cuda.device_count()
    n_gpus = n_gpus_available if args.gpus == -1 else min(args.gpus, n_gpus_available)
    if n_gpus > 1:
        gpu_ids   = list(range(n_gpus))
        primary   = nn.DataParallel(primary,   device_ids=gpu_ids)
        auxiliary = nn.DataParallel(auxiliary, device_ids=gpu_ids)
        if feature_bridge is not None:
            feature_bridge = nn.DataParallel(feature_bridge, device_ids=gpu_ids)
        if primary_teacher is not None:
            primary_teacher = nn.DataParallel(primary_teacher, device_ids=gpu_ids)
            auxiliary_teacher = nn.DataParallel(auxiliary_teacher, device_ids=gpu_ids)
        logger.info(f"DataParallel across {n_gpus} GPUs: {gpu_ids}")
    else:
        logger.info("Single-GPU training")

    # ------------------------------------------------------------------
    # Loss
    # ------------------------------------------------------------------
    criterion = ActNetFormerLoss(
        gamma             = args.gamma,
        beta              = args.beta,
        threshold         = args.threshold,
        temperature       = args.temperature,
        primary_embed_dim = 2048,
        projector_dim     = args.projector_dim,
        bridge_sup_weight = args.bridge_sup_weight,
        bridge_align_weight = args.bridge_align_weight,
    ).to(device)

    # ------------------------------------------------------------------
    # Optimizer — SGD with momentum (paper Section 5.3)
    # ------------------------------------------------------------------
    optimizer = build_optimizer(primary, auxiliary, criterion.contrastive, feature_bridge, args)

    # Cosine annealing LR scheduler
    scheduler = build_cosine_scheduler(optimizer, args.epochs,
                                       warmup_epochs=5, min_lr=1e-6)

    scaler = GradScaler(device.type)

    # ------------------------------------------------------------------
    # Resume
    # ------------------------------------------------------------------
    start_epoch = 0
    best_top1   = 0.0
    if args.resume:
        start_epoch, best_top1, optimizer_restored = load_checkpoint(
            args.resume,
            primary,
            auxiliary,
            feature_bridge,
            optimizer,
            scheduler,
            scaler,
            primary_teacher=primary_teacher,
            auxiliary_teacher=auxiliary_teacher,
        )
        if optimizer_restored:
            logger.info(f"Resumed from epoch {start_epoch}, best top-1: {best_top1:.2f}%")
        else:
            logger.info(
                "Loaded model weights from checkpoint, but optimizer state was incompatible; "
                f"restarting schedule from epoch 0 with best top-1 preserved at {best_top1:.2f}%"
            )

    # ------------------------------------------------------------------
    # Training loop
    # ------------------------------------------------------------------
    if device.type == "cuda":
        gpu_info = torch.cuda.get_device_name(device)
    else:
        gpu_info = "CPU"

    logger.separator("=")
    logger.info(f" ActNetFormer — {args.dataset.upper()}")
    logger.info(f" Labels: {args.label_ratio*100:.0f}%   "
                f"Epochs: {args.epochs}   "
                f"Device: {device} ({gpu_info})")
    logger.separator("=")

    history = []

    for epoch in range(start_epoch, args.epochs):
        logger.separator()
        logger.info(f"Epoch {epoch+1}/{args.epochs}")
        base_threshold, threshold_lu_z, threshold_lu_a = get_directional_thresholds_for_epoch(
            epoch + 1,
            args,
        )
        pseudo_loss_weight = get_pseudo_loss_weight_for_epoch(epoch + 1, args)
        criterion.threshold = base_threshold
        criterion.threshold_lu_z = threshold_lu_z
        criterion.threshold_lu_a = threshold_lu_a
        logger.info(
            "Pseudo-label thresholds "
            f"τbase={criterion.threshold:.2f} "
            f"τz={criterion.threshold_lu_z:.2f} "
            f"τa={criterion.threshold_lu_a:.2f}"
        )
        logger.info(
            "Pseudo-label weight "
            f"w={pseudo_loss_weight:.2f} "
            f"γeff={args.gamma * pseudo_loss_weight:.2f}"
        )

        import time as _time
        t_epoch = _time.time()

        train_metrics = train_one_epoch(
            primary   = primary,
            auxiliary = auxiliary,
            criterion = criterion,
            optimizer = optimizer,
            loader    = train_loader,
            device    = device,
            epoch     = epoch + 1,
            scaler    = scaler,
            primary_teacher = primary_teacher,
            auxiliary_teacher = auxiliary_teacher,
            feature_bridge = feature_bridge,
            bridge_start_epoch = args.bridge_start_epoch,
            pseudo_loss_weight = pseudo_loss_weight,
            ema_momentum = args.ema_momentum,
            log_freq  = args.log_freq,
            logger    = logger,
        )

        scheduler.step()
        current_lr = optimizer.param_groups[0]["lr"]
        epoch_time = _time.time() - t_epoch
        param_group_lrs = {
            group.get("name", f"group{index}"): group["lr"]
            for index, group in enumerate(optimizer.param_groups)
        }

        row = {
            "epoch": epoch + 1,
            "lr": current_lr,
            "lr_primary": param_group_lrs.get("primary"),
            "lr_auxiliary": param_group_lrs.get("auxiliary"),
            "lr_contrastive": param_group_lrs.get("contrastive"),
            "lr_bridge": param_group_lrs.get("bridge"),
            "threshold": criterion.threshold,
            "threshold_lu_z": criterion.threshold_lu_z,
            "threshold_lu_a": criterion.threshold_lu_a,
            "pseudo_loss_weight": pseudo_loss_weight,
            "gamma_effective": args.gamma * pseudo_loss_weight,
            **train_metrics,
        }

        # Evaluation
        val_metrics = None
        if (epoch + 1) % args.eval_freq == 0 or epoch == args.epochs - 1:
            eval_model = primary_teacher if primary_teacher is not None else primary
            val_metrics = evaluate_multicrop(eval_model, val_loader, device, crop_size=224)
            row.update({f"val_{k}": v for k, v in val_metrics.items()})
            top1 = val_metrics["top1"]

            is_best = top1 > best_top1
            if is_best:
                best_top1 = top1

            save_checkpoint(
                path          = os.path.join(args.checkpoint_dir, "last.pth"),
                epoch         = epoch + 1,
                primary       = primary,
                auxiliary     = auxiliary,
                bridge        = feature_bridge,
                optimizer     = optimizer,
                scheduler     = scheduler,
                scaler        = scaler,
                best_top1     = best_top1,
                primary_teacher = primary_teacher,
                auxiliary_teacher = auxiliary_teacher,
            )
            if is_best:
                save_checkpoint(
                    path      = os.path.join(args.checkpoint_dir, "best.pth"),
                    epoch     = epoch + 1,
                    primary   = primary,
                    auxiliary = auxiliary,
                    bridge    = feature_bridge,
                    optimizer = optimizer,
                    scheduler = scheduler,
                    scaler    = scaler,
                    best_top1 = best_top1,
                    primary_teacher = primary_teacher,
                    auxiliary_teacher = auxiliary_teacher,
                )
                logger.best(epoch + 1, best_top1)

        # Epoch summary row in the table
        logger.epoch(
            epoch        = epoch + 1,
            total_epochs = args.epochs,
            train_metrics= train_metrics,
            val_metrics  = val_metrics,
            lr           = current_lr,
            elapsed      = epoch_time,
        )

        history.append(row)

        # Save history JSON after every epoch (so plot can read it mid-run)
        history_path = os.path.join(args.output_dir, "history.json")
        with open(history_path, "w") as f:
            json.dump(history, f, indent=2)

        # Auto-plot after each eval epoch
        if val_metrics is not None and _plot_history is not None:
            try:
                _plot_history(
                    history_path = history_path,
                    out_path     = os.path.join(args.output_dir, "training_curves.png"),
                    show         = False,
                )
            except Exception as _e:
                logger.info(f"  [plot] skipped: {_e}")

    logger.separator("=")
    logger.info(f"Training complete.  Best Top-1: {best_top1:.2f}%")
    logger.close()



if __name__ == "__main__":
    main()
