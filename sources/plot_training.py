#!/usr/bin/env python3
"""
ActNetFormer — Training & Validation Visualiser
================================================
Reads output/history.json and produces a multi-panel figure saved to
output/training_curves.png (and optionally displayed interactively).

Usage
-----
  python sources/plot_training.py                        # default path
  python sources/plot_training.py --history output/history.json
  python sources/plot_training.py --show                 # open window too
  python sources/plot_training.py --out output/curves.png

The script can also be imported and called from train.py:
  from sources.plot_training import plot_history
  plot_history("output/history.json", "output/training_curves.png")
"""

import argparse
import json
import os
from pathlib import Path
from typing import Optional


# ---------------------------------------------------------------------------
# Core plotting function
# ---------------------------------------------------------------------------

def plot_history(
    history_path: str = "output/history.json",
    out_path:     str = "output/training_curves.png",
    show:         bool = False,
) -> None:
    """Load history JSON and render training curves."""
    try:
        import matplotlib
        matplotlib.use("Agg" if not show else "TkAgg")
        import matplotlib.pyplot as plt
        import matplotlib.gridspec as gridspec
    except ImportError:
        print("[plot_training] matplotlib not installed — skipping plots.")
        print("  Install with:  pip install matplotlib")
        return

    if not os.path.exists(history_path):
        print(f"[plot_training] History file not found: {history_path}")
        return

    with open(history_path) as f:
        history = json.load(f)

    if not history:
        print("[plot_training] History is empty — nothing to plot.")
        return

    # ------------------------------------------------------------------ #
    # Extract series
    # ------------------------------------------------------------------ #
    epochs      = [r["epoch"]       for r in history]
    total_loss  = [r.get("total",   0) for r in history]
    ls_z        = [r.get("ls_z",    0) for r in history]
    ls_a        = [r.get("ls_a",    0) for r in history]
    lu_z        = [r.get("lu_z",    0) for r in history]
    lu_a        = [r.get("lu_a",    0) for r in history]
    lca         = [r.get("lca",     0) for r in history]
    train_top1  = [r.get("top1_z",  0) for r in history]
    lr_vals     = [r.get("lr",      None) for r in history]

    # Val metrics only exist on eval epochs
    val_epochs  = [r["epoch"] for r in history if "val_top1" in r]
    val_top1    = [r["val_top1"] for r in history if "val_top1" in r]
    val_top5    = [r.get("val_top5", 0) for r in history if "val_top1" in r]

    has_unlabeled  = any(v > 0 for v in lu_z)
    has_contrastive = any(v > 0 for v in lca)
    has_lr         = any(v is not None for v in lr_vals)
    has_val        = len(val_epochs) > 0

    # ------------------------------------------------------------------ #
    # Layout  (3 rows × 2 cols)
    # ------------------------------------------------------------------ #
    fig = plt.figure(figsize=(16, 14))
    fig.patch.set_facecolor("#0f1117")
    gs  = gridspec.GridSpec(3, 2, figure=fig, hspace=0.45, wspace=0.32)

    DARK_BG   = "#1a1d27"
    GRID_COL  = "#2e3347"
    TEXT_COL  = "#e0e4f0"

    COLORS = {
        "total":      "#e05c5c",
        "ls_z":       "#5c9de0",
        "ls_a":       "#5ce0b8",
        "lu_z":       "#e0c45c",
        "lu_a":       "#c45ce0",
        "lca":        "#e08a5c",
        "train_top1": "#5ce05c",
        "val_top1":   "#e0e05c",
        "val_top5":   "#5cb8e0",
        "lr":         "#c45ce0",
    }

    def _ax(pos, title):
        ax = fig.add_subplot(pos)
        ax.set_facecolor(DARK_BG)
        ax.tick_params(colors=TEXT_COL, labelsize=9)
        ax.xaxis.label.set_color(TEXT_COL)
        ax.yaxis.label.set_color(TEXT_COL)
        ax.title.set_color(TEXT_COL)
        ax.set_title(title, fontsize=11, pad=8)
        ax.set_xlabel("Epoch", fontsize=9)
        for spine in ax.spines.values():
            spine.set_edgecolor(GRID_COL)
        ax.grid(color=GRID_COL, linestyle="--", linewidth=0.6, alpha=0.7)
        return ax

    # ── Panel 1: Total loss ───────────────────────────────────────────────
    ax1 = _ax(gs[0, 0], "Total Loss")
    ax1.plot(epochs, total_loss, color=COLORS["total"], lw=1.8, label="Total")
    ax1.set_ylabel("Loss", fontsize=9)
    ax1.legend(facecolor=DARK_BG, labelcolor=TEXT_COL, fontsize=8, framealpha=0.6)

    # ── Panel 2: Supervised loss breakdown ───────────────────────────────
    ax2 = _ax(gs[0, 1], "Supervised Losses  (Ls)")
    ax2.plot(epochs, ls_z, color=COLORS["ls_z"], lw=1.6, label="Ls-Z  (3D-ResNet)")
    ax2.plot(epochs, ls_a, color=COLORS["ls_a"], lw=1.6, label="Ls-A  (ViT-S)",
             linestyle="--")
    ax2.set_ylabel("Loss", fontsize=9)
    ax2.legend(facecolor=DARK_BG, labelcolor=TEXT_COL, fontsize=8, framealpha=0.6)

    # ── Panel 3: Unsupervised loss breakdown ─────────────────────────────
    ax3 = _ax(gs[1, 0], "Unsupervised Losses  (Lu + Lca)")
    if has_unlabeled:
        ax3.plot(epochs, lu_z, color=COLORS["lu_z"], lw=1.6, label="Lu-Z")
        ax3.plot(epochs, lu_a, color=COLORS["lu_a"], lw=1.6, label="Lu-A",
                 linestyle="--")
    if has_contrastive:
        ax3.plot(epochs, lca, color=COLORS["lca"], lw=1.6, label="Lca",
                 linestyle="-.")
    if not has_unlabeled and not has_contrastive:
        ax3.text(0.5, 0.5, "No pseudo-labels activated yet\n(threshold not crossed)",
                 ha="center", va="center", transform=ax3.transAxes,
                 color=TEXT_COL, fontsize=9, alpha=0.6)
    ax3.set_ylabel("Loss", fontsize=9)
    ax3.legend(facecolor=DARK_BG, labelcolor=TEXT_COL, fontsize=8, framealpha=0.6)

    # ── Panel 4: Accuracy ────────────────────────────────────────────────
    ax4 = _ax(gs[1, 1], "Accuracy")
    ax4.plot(epochs, train_top1, color=COLORS["train_top1"], lw=1.6,
             label="Train Top-1 (3D-ResNet)", alpha=0.8)
    if has_val:
        ax4.plot(val_epochs, val_top1, color=COLORS["val_top1"], lw=2.0,
                 marker="o", markersize=4, label="Val Top-1")
        ax4.plot(val_epochs, val_top5, color=COLORS["val_top5"], lw=1.6,
                 marker="s", markersize=3, linestyle="--", label="Val Top-5")
        best_top1 = max(val_top1)
        best_ep   = val_epochs[val_top1.index(best_top1)]
        ax4.axhline(best_top1, color=COLORS["val_top1"], lw=0.8,
                    linestyle=":", alpha=0.5)
        ax4.annotate(f"Best {best_top1:.1f}% @ ep{best_ep}",
                     xy=(best_ep, best_top1),
                     xytext=(best_ep + max(1, len(epochs) * 0.05), best_top1 + 2),
                     color=COLORS["val_top1"], fontsize=8,
                     arrowprops=dict(arrowstyle="->", color=COLORS["val_top1"],
                                     lw=0.8))
    ax4.set_ylabel("Accuracy (%)", fontsize=9)
    ax4.legend(facecolor=DARK_BG, labelcolor=TEXT_COL, fontsize=8, framealpha=0.6)

    # ── Panel 5: Learning rate ────────────────────────────────────────────
    ax5 = _ax(gs[2, 0], "Learning Rate Schedule")
    if has_lr:
        lr_clean = [v if v is not None else float("nan") for v in lr_vals]
        ax5.plot(epochs, lr_clean, color=COLORS["lr"], lw=1.6)
    else:
        ax5.text(0.5, 0.5, "LR not recorded in history",
                 ha="center", va="center", transform=ax5.transAxes,
                 color=TEXT_COL, fontsize=9, alpha=0.6)
    ax5.set_ylabel("LR", fontsize=9)
    ax5.ticklabel_format(axis="y", style="sci", scilimits=(0, 0))

    # ── Panel 6: Loss all-in-one ──────────────────────────────────────────
    ax6 = _ax(gs[2, 1], "All Loss Components")
    ax6.plot(epochs, total_loss, color=COLORS["total"],  lw=2.2, label="Total",  alpha=0.9)
    ax6.plot(epochs, ls_z,       color=COLORS["ls_z"],   lw=1.2, label="Ls-Z",   alpha=0.7)
    ax6.plot(epochs, ls_a,       color=COLORS["ls_a"],   lw=1.2, label="Ls-A",   alpha=0.7, linestyle="--")
    if has_unlabeled:
        ax6.plot(epochs, lu_z,   color=COLORS["lu_z"],   lw=1.2, label="Lu-Z",   alpha=0.7)
        ax6.plot(epochs, lu_a,   color=COLORS["lu_a"],   lw=1.2, label="Lu-A",   alpha=0.7, linestyle="--")
    if has_contrastive:
        ax6.plot(epochs, lca,    color=COLORS["lca"],    lw=1.2, label="Lca",    alpha=0.7, linestyle="-.")
    ax6.set_ylabel("Loss", fontsize=9)
    ax6.legend(facecolor=DARK_BG, labelcolor=TEXT_COL, fontsize=7,
               framealpha=0.6, ncol=2)

    # ── Figure title ──────────────────────────────────────────────────────
    completed = epochs[-1]
    total_ep  = completed  # we don't know total from history alone
    if val_epochs:
        title_acc = f"   |   Best Val Top-1: {max(val_top1):.1f}%"
    else:
        title_acc = "   |   (no validation yet)"
    fig.suptitle(
        f"ActNetFormer — Training Curves  "
        f"(epoch {completed}{title_acc})",
        color=TEXT_COL, fontsize=13, y=0.98, fontweight="bold"
    )

    # ── Save ──────────────────────────────────────────────────────────────
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    print(f"[plot_training] Saved → {out_path}")

    if show:
        plt.show()

    plt.close(fig)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    p = argparse.ArgumentParser(description="Plot ActNetFormer training curves")
    p.add_argument("--history", default="output/history.json",
                   help="Path to history.json")
    p.add_argument("--out",     default="output/training_curves.png",
                   help="Output PNG path")
    p.add_argument("--show",    action="store_true",
                   help="Open interactive window (requires display)")
    args = p.parse_args()
    plot_history(args.history, args.out, args.show)


if __name__ == "__main__":
    main()
