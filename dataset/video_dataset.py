"""
Video dataset loaders for ActNetFormer.

Supports:
  - UCF-101
  - Kinetics-400
  - HMDB-51

Expected on-disk layout
-----------------------
dataset/
  ucf101/
    videos/              ← .avi / .mp4 files (flat or class sub-dirs)
    annotations/
      trainlist01.txt    ← "<path> <label>" per line
      testlist01.txt
  kinetics400/
    train/               ← class-named sub-dirs, each containing .mp4 files
    val/
    annotations/
      train.csv          ← "youtube_id,time_start,time_end,label,split"
      val.csv
  hmdb51/
    videos/
    annotations/
      split1_train.txt
      split1_test.txt
"""

import os
import csv
import random
from pathlib import Path
from typing import Callable, List, Optional, Tuple

import torch
from torch.utils.data import Dataset


# ---------------------------------------------------------------------------
# Low-level frame sampler (works without decord/cv2 if torchvision available)
# ---------------------------------------------------------------------------

def _load_video_frames(
    video_path: str,
    num_frames: int,
    frame_rate: Optional[int] = None,
    clip_index: int = 0,
    num_clips: int = 1,
    random_clip: bool = False,
) -> torch.Tensor:
    """Return a tensor of shape (C, T, H, W) sampled from *video_path*.

    Tries decord first, then PyAV as fallback.
    """
    if not os.path.isfile(video_path):
        raise FileNotFoundError(f"Video not found: '{video_path}'")

    def _sample_frame_indices(total_frames: int) -> torch.Tensor:
        stride = max(1, int(frame_rate or 1))
        clip_span = (num_frames - 1) * stride + 1

        if total_frames >= clip_span:
            max_start = total_frames - clip_span
            if random_clip:
                start = random.randint(0, max_start)
            elif num_clips > 1 and max_start > 0:
                start = int(round(max_start * clip_index / max(num_clips - 1, 1)))
            else:
                start = max_start // 2
            indices = start + torch.arange(num_frames) * stride
            return indices.clamp_(0, total_frames - 1).long()

        if random_clip and total_frames > num_frames:
            max_start = total_frames - num_frames
            start = random.randint(0, max_start)
            indices = start + torch.arange(num_frames)
            return indices.clamp_(0, total_frames - 1).long()

        return torch.linspace(0, total_frames - 1, num_frames).long()

    # ---- decord (fast, preferred) ----------------------------------------
    try:
        import decord
        decord.bridge.set_bridge("torch")
        vr = decord.VideoReader(video_path, ctx=decord.cpu(0))
        T  = len(vr)
        if T == 0:
            raise RuntimeError("0 frames")
        indices = _sample_frame_indices(T).tolist()
        frames  = vr.get_batch(indices)        # (T, H, W, C) torch tensor
        frames  = frames.permute(0, 3, 1, 2)  # (T, C, H, W)
        frames  = frames.float() / 255.0
        return frames.permute(1, 0, 2, 3)     # (C, T, H, W)
    except Exception:
        pass

    # ---- PyAV fallback ---------------------------------------------------
    try:
        import av
        container = av.open(video_path)
        stream    = container.streams.video[0]
        all_frames = []
        for frame in container.decode(stream):
            img = frame.to_ndarray(format="rgb24")   # (H, W, 3) uint8
            all_frames.append(img)
        container.close()
        if not all_frames:
            raise RuntimeError("0 frames decoded by PyAV")
        T       = len(all_frames)
        indices = _sample_frame_indices(T).tolist()
        sampled = [all_frames[i] for i in indices]
        # stack → (T, H, W, C) → (T, C, H, W)
        arr    = torch.from_numpy(
            __import__("numpy").stack(sampled, axis=0)
        ).permute(0, 3, 1, 2).float() / 255.0
        return arr.permute(1, 0, 2, 3)         # (C, T, H, W)
    except Exception as exc:
        raise RuntimeError(
            f"Failed to read video '{video_path}': {exc}"
        ) from exc


# ---------------------------------------------------------------------------
# Base dataset
# ---------------------------------------------------------------------------

class VideoDataset(Dataset):
    """Base class shared by all splits / datasets."""

    def __init__(
        self,
        samples:    List[Tuple[str, int]],
        num_frames: int,
        transform:  Optional[Callable] = None,
        frame_rate: Optional[int] = None,
        num_clips:  int = 1,
        random_clip: bool = False,
    ):
        self.samples    = samples
        self.num_frames = num_frames
        self.transform  = transform
        self.frame_rate = frame_rate
        self.num_clips  = num_clips
        self.random_clip = random_clip

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        path, label = self.samples[idx]
        if self.num_clips > 1:
            clips = []
            for clip_index in range(self.num_clips):
                frames = _load_video_frames(
                    path,
                    self.num_frames,
                    self.frame_rate,
                    clip_index=clip_index,
                    num_clips=self.num_clips,
                    random_clip=False,
                )
                if self.transform is not None:
                    frames = self.transform(frames)
                clips.append(frames)
            return torch.stack(clips, dim=0), label

        frames = _load_video_frames(
            path,
            self.num_frames,
            self.frame_rate,
            clip_index=0,
            num_clips=1,
            random_clip=self.random_clip,
        )
        if self.transform is not None:
            frames = self.transform(frames)
        return frames, label


# ---------------------------------------------------------------------------
# Semi-supervised dataset: returns (labeled_sample, unlabeled_sample) pairs
# ---------------------------------------------------------------------------

class SemiSupervisedVideoDataset(Dataset):
    """Wraps labeled + unlabeled splits.

    Each __getitem__ returns:
        labeled_frames  (C, T, H, W)
        label           int
        u_weak          (Bu, C, T, H, W)   — Bu = num_unlabeled
        u_strong        (Bu, C, T, H, W)

    The unlabeled indices are sampled randomly so the loader is driven
    by the smaller labeled set while still cycling over unlabeled data.
    """

    def __init__(
        self,
        labeled_samples:   List[Tuple[str, int]],
        unlabeled_samples: List[Tuple[str, int]],
        num_frames:        int,
        num_unlabeled:     int = 5,
        weak_transform:    Optional[Callable] = None,
        strong_transform:  Optional[Callable] = None,
        labeled_transform: Optional[Callable] = None,
        primary_frame_rate: int = 4,
        auxiliary_frame_rate: int = 2,
        random_clip: bool = True,
    ):
        self.labeled        = labeled_samples
        self.unlabeled      = unlabeled_samples
        self.num_frames     = num_frames
        self.num_unlabeled  = num_unlabeled
        self.weak_t         = weak_transform
        self.strong_t       = strong_transform
        self.labeled_t      = labeled_transform
        self.primary_frame_rate = primary_frame_rate
        self.auxiliary_frame_rate = auxiliary_frame_rate
        self.random_clip = random_clip

    def __len__(self) -> int:
        return len(self.labeled)

    def _load_branch_frames(self, path: str, frame_rate: int) -> torch.Tensor:
        return _load_video_frames(
            path,
            self.num_frames,
            frame_rate=frame_rate,
            clip_index=0,
            num_clips=1,
            random_clip=self.random_clip,
        )

    def __getitem__(self, idx: int):
        # --- labeled ---
        l_path, label = self.labeled[idx]
        l_frames_primary = self._load_branch_frames(l_path, self.primary_frame_rate)
        l_frames_aux     = self._load_branch_frames(l_path, self.auxiliary_frame_rate)
        if self.labeled_t is not None:
            l_frames_primary = self.labeled_t(l_frames_primary.clone())
            l_frames_aux     = self.labeled_t(l_frames_aux.clone())

        # --- unlabeled (num_unlabeled random picks) ---
        u_weak_primary_list   = []
        u_weak_aux_list       = []
        u_strong_primary_list = []
        u_strong_aux_list     = []
        for _ in range(self.num_unlabeled):
            u_idx    = random.randint(0, len(self.unlabeled) - 1)
            u_path, _ = self.unlabeled[u_idx]
            u_frames_primary = self._load_branch_frames(u_path, self.primary_frame_rate)
            u_frames_aux     = self._load_branch_frames(u_path, self.auxiliary_frame_rate)

            u_weak_primary_list.append(
                self.weak_t(u_frames_primary.clone())
                if self.weak_t is not None else u_frames_primary
            )
            u_weak_aux_list.append(
                self.weak_t(u_frames_aux.clone())
                if self.weak_t is not None else u_frames_aux
            )
            u_strong_primary_list.append(
                self.strong_t(u_frames_primary.clone())
                if self.strong_t is not None else u_frames_primary
            )
            u_strong_aux_list.append(
                self.strong_t(u_frames_aux.clone())
                if self.strong_t is not None else u_frames_aux
            )

        u_weak_primary   = torch.stack(u_weak_primary_list,   dim=0)
        u_weak_aux       = torch.stack(u_weak_aux_list,       dim=0)
        u_strong_primary = torch.stack(u_strong_primary_list, dim=0)
        u_strong_aux     = torch.stack(u_strong_aux_list,     dim=0)

        return (
            l_frames_primary,
            l_frames_aux,
            label,
            u_weak_primary,
            u_weak_aux,
            u_strong_primary,
            u_strong_aux,
        )


# ---------------------------------------------------------------------------
# Dataset builders
# ---------------------------------------------------------------------------

def _read_annotation_txt(ann_path: str, video_root: str,
                          label_offset: int = 0) -> List[Tuple[str, int]]:
    """Parse '<relative_path> <label>' annotation files (UCF-101 style)."""
    samples = []
    with open(ann_path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            rel_path = parts[0]
            label    = int(parts[1]) - label_offset if len(parts) > 1 else 0
            full_path = os.path.join(video_root, rel_path)
            samples.append((full_path, label))
    return samples


def build_ucf101(
    root:        str,
    split:       str = "train",
    fold:        int = 1,
    label_ratio: float = 1.0,
    num_frames:  int = 8,
    transform:   Optional[Callable] = None,
    frame_rate:  Optional[int] = None,
    num_clips:   int = 1,
) -> VideoDataset:
    """Build UCF-101 dataset for supervised or fully labeled evaluation."""
    ann_dir   = os.path.join(root, "annotations")
    video_root = os.path.join(root, "videos")
    split_file = os.path.join(
        ann_dir,
        f"{'train' if split == 'train' else 'test'}list{fold:02d}.txt"
    )
    samples = _read_annotation_txt(split_file, video_root, label_offset=1)

    if split == "train" and label_ratio < 1.0:
        n = max(1, int(len(samples) * label_ratio))
        random.shuffle(samples)
        samples = samples[:n]

    return VideoDataset(
        samples,
        num_frames,
        transform,
        frame_rate=frame_rate,
        num_clips=num_clips,
        random_clip=(split == "train"),
    )


def build_ucf101_semisup(
    root:        str,
    fold:        int = 1,
    label_ratio: float = 0.1,
    num_frames:  int = 8,
    num_unlabeled: int = 5,
    weak_transform:    Optional[Callable] = None,
    strong_transform:  Optional[Callable] = None,
    labeled_transform: Optional[Callable] = None,
    primary_frame_rate: int = 4,
    auxiliary_frame_rate: int = 2,
) -> SemiSupervisedVideoDataset:
    """Build UCF-101 semi-supervised dataset."""
    ann_dir    = os.path.join(root, "annotations")
    video_root = os.path.join(root, "videos")
    train_file = os.path.join(ann_dir, f"trainlist{fold:02d}.txt")
    all_train  = _read_annotation_txt(train_file, video_root, label_offset=1)

    random.shuffle(all_train)
    n_labeled   = max(1, int(len(all_train) * label_ratio))
    labeled     = all_train[:n_labeled]
    unlabeled   = all_train[n_labeled:]

    return SemiSupervisedVideoDataset(
        labeled, unlabeled, num_frames, num_unlabeled,
        weak_transform, strong_transform, labeled_transform,
        primary_frame_rate=primary_frame_rate,
        auxiliary_frame_rate=auxiliary_frame_rate,
        random_clip=True,
    )


def build_kinetics400_semisup(
    root:        str,
    label_ratio: float = 0.1,
    num_frames:  int = 8,
    num_unlabeled: int = 5,
    weak_transform:    Optional[Callable] = None,
    strong_transform:  Optional[Callable] = None,
    labeled_transform: Optional[Callable] = None,
    primary_frame_rate: int = 4,
    auxiliary_frame_rate: int = 2,
) -> SemiSupervisedVideoDataset:
    """Build Kinetics-400 semi-supervised dataset from CSV annotations."""
    train_csv  = os.path.join(root, "annotations", "train.csv")
    video_root = os.path.join(root, "train")

    # Build label map from class name → int
    label_map: dict = {}
    samples: List[Tuple[str, int]] = []
    with open(train_csv) as f:
        reader = csv.DictReader(f)
        for row in reader:
            cls   = row.get("label", row.get("class", "")).strip()
            ytid  = row.get("youtube_id", row.get("id", "")).strip()
            if not cls or not ytid:
                continue
            if cls not in label_map:
                label_map[cls] = len(label_map)
            # Try both underscore and original class name as sub-dir
            cls_dir = cls.replace(" ", "_")
            video_path = os.path.join(video_root, cls_dir, f"{ytid}.mp4")
            if not os.path.isfile(video_path):
                video_path = os.path.join(video_root, cls_dir, f"{ytid}.avi")
            samples.append((video_path, label_map[cls]))

    random.shuffle(samples)
    n_labeled = max(1, int(len(samples) * label_ratio))
    labeled   = samples[:n_labeled]
    unlabeled = samples[n_labeled:]

    return SemiSupervisedVideoDataset(
        labeled, unlabeled, num_frames, num_unlabeled,
        weak_transform, strong_transform, labeled_transform,
        primary_frame_rate=primary_frame_rate,
        auxiliary_frame_rate=auxiliary_frame_rate,
        random_clip=True,
    )


def build_eval_dataset(
    root:       str,
    dataset:    str = "ucf101",
    fold:       int = 1,
    num_frames: int = 8,
    transform:  Optional[Callable] = None,
    frame_rate: Optional[int] = None,
    num_clips:  int = 1,
) -> VideoDataset:
    """Build evaluation (test) dataset."""
    if dataset == "ucf101":
        ann_dir    = os.path.join(root, "annotations")
        video_root = os.path.join(root, "videos")
        test_file  = os.path.join(ann_dir, f"testlist{fold:02d}.txt")
        samples = _read_annotation_txt(test_file, video_root, label_offset=1)
        return VideoDataset(
            samples,
            num_frames,
            transform,
            frame_rate=frame_rate,
            num_clips=num_clips,
            random_clip=False,
        )

    if dataset == "kinetics400":
        val_csv    = os.path.join(root, "annotations", "val.csv")
        video_root = os.path.join(root, "val")
        label_map: dict = {}
        samples: List[Tuple[str, int]] = []
        with open(val_csv) as f:
            reader = csv.DictReader(f)
            for row in reader:
                cls  = row.get("label", row.get("class", "")).strip()
                ytid = row.get("youtube_id", row.get("id", "")).strip()
                if not cls or not ytid:
                    continue
                if cls not in label_map:
                    label_map[cls] = len(label_map)
                cls_dir    = cls.replace(" ", "_")
                video_path = os.path.join(video_root, cls_dir, f"{ytid}.mp4")
                samples.append((video_path, label_map[cls]))
        return VideoDataset(
            samples,
            num_frames,
            transform,
            frame_rate=frame_rate,
            num_clips=num_clips,
            random_clip=False,
        )

    raise ValueError(f"Unknown dataset: {dataset!r}")
