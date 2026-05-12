#!/usr/bin/env python3
"""
UCF-101 Dataset Downloader and Extractor
=========================================
Downloads UCF-101 videos and annotations, then organises them into
the layout expected by this project:

  dataset/ucf101/
    videos/
      <ClassName>/
        v_<ClassName>_g<XX>_c<XX>.avi
        ...
    annotations/
      classInd.txt
      trainlist01.txt   ← "<ClassName>/<file>.avi <label>"
      trainlist02.txt
      trainlist03.txt
      testlist01.txt    ← "<ClassName>/<file>.avi <label>"  (labels added)
      testlist02.txt
      testlist03.txt

Usage
-----
  # From project root, with the venv active:
  source .venv/bin/activate
  python sources/download_ucf101.py

  # Custom output directory:
  python sources/download_ucf101.py --out dataset/ucf101

  # Skip download if files already exist:
  python sources/download_ucf101.py --skip-download
"""

import argparse
import os
import shutil
import ssl
import subprocess
import sys
import tempfile
import urllib.request
from pathlib import Path

# ---------------------------------------------------------------------------
# URLs
# ---------------------------------------------------------------------------
UCF101_RAR_URL  = "https://www.crcv.ucf.edu/data/UCF101/UCF101.rar"
UCF101_ANN_URL  = ("https://www.crcv.ucf.edu/data/UCF101/"
                   "UCF101TrainTestSplits-RecognitionTask.zip")

UCF101_RAR_FILE = "UCF101.rar"
UCF101_ANN_FILE = "UCF101TrainTestSplits-RecognitionTask.zip"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _progress_hook(count, block_size, total_size):
    """Simple download progress indicator."""
    if total_size <= 0:
        print(f"\r  Downloaded {count * block_size / 1_048_576:.1f} MB", end="")
        return
    pct  = min(count * block_size / total_size * 100, 100)
    done = int(pct / 2)
    bar  = "█" * done + "░" * (50 - done)
    mb   = count * block_size / 1_048_576
    tot  = total_size / 1_048_576
    print(f"\r  [{bar}] {pct:5.1f}%  {mb:.1f}/{tot:.1f} MB", end="", flush=True)


def download_file(url: str, dest: Path, label: str) -> None:
    """Download *url* to *dest*, skipping if already present.

    Tries wget → curl → urllib (with SSL verification disabled as last resort).
    """
    if dest.exists():
        print(f"  [skip] {dest.name} already exists.")
        return
    print(f"Downloading {label} …")
    print(f"  → {url}")

    # 1. Try wget (handles SSL trust issues, supports resume)
    if shutil.which("wget"):
        result = subprocess.run(
            ["wget", "--no-check-certificate", "-c",
             "--progress=dot:giga", "-O", str(dest), url],
            check=False,
        )
        if result.returncode == 0:
            print(f"  Saved to {dest}")
            return
        dest.unlink(missing_ok=True)  # remove partial file on failure

    # 2. Try curl
    if shutil.which("curl"):
        result = subprocess.run(
            ["curl", "-k", "-L", "-C", "-", "--progress-bar",
             "-o", str(dest), url],
            check=False,
        )
        if result.returncode == 0:
            print(f"  Saved to {dest}")
            return
        dest.unlink(missing_ok=True)

    # 3. urllib with SSL verification disabled (last resort)
    ctx = ssl.create_default_context()
    ctx.check_hostname = False
    ctx.verify_mode    = ssl.CERT_NONE
    opener = urllib.request.build_opener(
        urllib.request.HTTPSHandler(context=ctx)
    )
    with opener.open(url) as resp, open(dest, "wb") as f:
        total = int(resp.headers.get("Content-Length", 0))
        count = 0
        block = 1 << 16  # 64 KB
        while True:
            chunk = resp.read(block)
            if not chunk:
                break
            f.write(chunk)
            count += len(chunk)
            _progress_hook(count // block, block, total)
    print()
    print(f"  Saved to {dest}")


def _check_command(*cmds: str) -> str:
    """Return the first available command from *cmds*, or raise."""
    for cmd in cmds:
        if shutil.which(cmd):
            return cmd
    raise RuntimeError(
        f"None of {cmds} found. Install one of them:\n"
        f"  sudo apt-get install unrar   (or: p7zip-full)"
    )


def extract_rar(rar_path: Path, dest_dir: Path) -> None:
    """Extract a RAR archive using unrar or 7z."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    cmd = _check_command("unrar", "7z")
    if cmd == "unrar":
        args = ["unrar", "x", "-y", str(rar_path), str(dest_dir) + "/"]
    else:
        args = ["7z", "x", str(rar_path), f"-o{dest_dir}", "-y"]
    print(f"Extracting {rar_path.name} with `{cmd}` …")
    result = subprocess.run(args, capture_output=True, text=True)
    if result.returncode != 0:
        print(result.stderr[-2000:])
        raise RuntimeError(f"Extraction failed (exit {result.returncode})")
    print("  Done.")


def extract_zip(zip_path: Path, dest_dir: Path) -> None:
    """Extract a ZIP archive using Python's zipfile module."""
    import zipfile
    dest_dir.mkdir(parents=True, exist_ok=True)
    print(f"Extracting {zip_path.name} …")
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(dest_dir)
    print("  Done.")


# ---------------------------------------------------------------------------
# Post-processing: add labels to testlist files
# ---------------------------------------------------------------------------

def _build_class_index(class_ind_path: Path) -> dict:
    """Parse classInd.txt → {class_name: int_label}."""
    mapping = {}
    with open(class_ind_path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            idx, name = line.split(None, 1)
            mapping[name.strip()] = int(idx)
    return mapping


def add_labels_to_testlists(ann_dir: Path) -> None:
    """UCF-101 testlist files have no labels — add them from classInd.txt."""
    class_ind = ann_dir / "classInd.txt"
    if not class_ind.exists():
        print("  [warn] classInd.txt not found; skipping label injection.")
        return

    label_map = _build_class_index(class_ind)

    for fold in (1, 2, 3):
        tl = ann_dir / f"testlist{fold:02d}.txt"
        if not tl.exists():
            continue

        lines = tl.read_text().splitlines()
        updated = []
        needs_update = False
        for line in lines:
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) >= 2:
                updated.append(line)   # already has label
                continue
            # derive label from class folder name
            cls_name = Path(parts[0]).parts[0]  # e.g. "ApplyEyeMakeup"
            label    = label_map.get(cls_name, 0)
            updated.append(f"{parts[0]} {label}")
            needs_update = True

        if needs_update:
            tl.write_text("\n".join(updated) + "\n")
            print(f"  Added labels to {tl.name}")


# ---------------------------------------------------------------------------
# Organise extracted videos
# ---------------------------------------------------------------------------

def organise_videos(extract_dir: Path, videos_dir: Path) -> None:
    """Move class sub-dirs from *extract_dir* into *videos_dir*.

    The RAR extracts to:  extract_dir/UCF-101/<ClassName>/*.avi
    We want:              videos_dir/<ClassName>/*.avi
    """
    # Find the top-level directory inside the extracted archive
    candidates = [d for d in extract_dir.iterdir() if d.is_dir()]
    if not candidates:
        raise RuntimeError(f"Nothing extracted to {extract_dir}")

    # UCF-101 RAR produces a single 'UCF-101' folder
    ucf_root = None
    for c in candidates:
        if "ucf" in c.name.lower() or "101" in c.name:
            ucf_root = c
            break
    if ucf_root is None:
        ucf_root = candidates[0]

    print(f"Moving videos from {ucf_root} → {videos_dir} …")
    videos_dir.mkdir(parents=True, exist_ok=True)

    moved = 0
    for class_dir in sorted(ucf_root.iterdir()):
        if not class_dir.is_dir():
            continue
        dest = videos_dir / class_dir.name
        if dest.exists():
            print(f"  [skip] {class_dir.name}/ already present")
            continue
        shutil.move(str(class_dir), str(dest))
        moved += 1

    print(f"  Moved {moved} class directories.")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="UCF-101 downloader / extractor")
    parser.add_argument("--out",   default="dataset/ucf101",
                        help="Output root (default: dataset/ucf101)")
    parser.add_argument("--cache", default="sources/.cache",
                        help="Directory for downloaded archives")
    parser.add_argument("--skip-download", action="store_true",
                        help="Skip download if archive already cached")
    args = parser.parse_args()

    out_dir   = Path(args.out).resolve()
    cache_dir = Path(args.cache).resolve()
    cache_dir.mkdir(parents=True, exist_ok=True)

    videos_dir = out_dir / "videos"
    ann_dir    = out_dir / "annotations"

    print("=" * 60)
    print(" UCF-101 Downloader")
    print(f" Output  : {out_dir}")
    print(f" Cache   : {cache_dir}")
    print("=" * 60)

    # ------------------------------------------------------------------
    # Step 1: Download archives
    # ------------------------------------------------------------------
    rar_path = cache_dir / UCF101_RAR_FILE
    ann_path = cache_dir / UCF101_ANN_FILE

    if not args.skip_download:
        download_file(UCF101_RAR_URL, rar_path, "UCF-101 videos (~6.5 GB)")
        download_file(UCF101_ANN_URL, ann_path, "UCF-101 annotations")
    else:
        print("Skipping download (--skip-download set).")
        if not rar_path.exists():
            sys.exit(f"ERROR: {rar_path} not found. Run without --skip-download.")

    # ------------------------------------------------------------------
    # Step 2: Extract videos
    # ------------------------------------------------------------------
    if videos_dir.exists() and any(videos_dir.iterdir()):
        print(f"\nVideos directory already populated: {videos_dir}")
        print("  Skipping video extraction.")
    else:
        with tempfile.TemporaryDirectory(prefix="ucf101_extract_") as tmpdir:
            tmp_path = Path(tmpdir)
            extract_rar(rar_path, tmp_path)
            organise_videos(tmp_path, videos_dir)

    # ------------------------------------------------------------------
    # Step 3: Extract annotations
    # ------------------------------------------------------------------
    if ann_dir.exists() and any(ann_dir.glob("trainlist*.txt")):
        print(f"\nAnnotations already present: {ann_dir}")
        print("  Skipping annotation extraction.")
    else:
        with tempfile.TemporaryDirectory(prefix="ucf101_ann_") as tmpdir:
            tmp_path = Path(tmpdir)
            extract_zip(ann_path, tmp_path)

            ann_dir.mkdir(parents=True, exist_ok=True)

            # The zip extracts to a sub-directory; find .txt files
            for txt in tmp_path.rglob("*.txt"):
                dest = ann_dir / txt.name
                shutil.copy2(txt, dest)
                print(f"  Copied {txt.name}")

    # ------------------------------------------------------------------
    # Step 4: Add labels to testlist files
    # ------------------------------------------------------------------
    print("\nPost-processing annotation files …")
    add_labels_to_testlists(ann_dir)

    # ------------------------------------------------------------------
    # Step 5: Sanity check
    # ------------------------------------------------------------------
    print("\n" + "=" * 60)
    print(" Sanity check")
    print("=" * 60)

    n_classes = sum(1 for p in videos_dir.iterdir() if p.is_dir()) \
        if videos_dir.exists() else 0
    n_videos  = sum(1 for p in videos_dir.rglob("*.avi")) \
        if videos_dir.exists() else 0
    ann_files = sorted(ann_dir.glob("*.txt")) if ann_dir.exists() else []

    print(f"  Classes  : {n_classes} / 101")
    print(f"  Videos   : {n_videos} (expected ~13,320)")
    print(f"  Ann files: {[f.name for f in ann_files]}")

    if n_classes == 101 and n_videos >= 13000 and ann_files:
        print("\n✓ UCF-101 dataset ready.")
        print(f"\nStart training with:\n"
              f"  python train.py --dataset ucf101 "
              f"--data_root {out_dir} --label_ratio 0.1\n")
    else:
        print("\n⚠ Some files may be missing. Check the output above.")


if __name__ == "__main__":
    main()
