"""
Structured logger for ActNetFormer training.

Writes every message to both stdout and a timestamped log file.
Provides helpers for formatting step-level and epoch-level summaries.
"""

import datetime
import os
import sys
import time
from typing import Dict, Optional


class Logger:
    """Tee logger — mirrors all output to a log file.

    Usage:
        log = Logger("output/train.log")
        log.info("Hello")
        log.step(epoch, step, total_steps, meters, elapsed)
        log.epoch(epoch, total_epochs, train_metrics, val_metrics, lr, elapsed)
        log.close()
    """

    # Column widths for the epoch table header / rows
    _HDR = (
        f"{'Epoch':>6} | "
        f"{'LR':>8} | "
        f"{'Loss':>8} | "
        f"{'Ls-Z':>7} | "
        f"{'Ls-A':>7} | "
        f"{'Lu-Z':>7} | "
        f"{'Lu-A':>7} | "
        f"{'Lca':>7} | "
        f"{'Tr-Top1':>8} | "
        f"{'V-Top1':>8} | "
        f"{'V-Top5':>8} | "
        f"{'Time':>8}"
    )
    _SEP = "-" * len(_HDR)

    def __init__(self, log_path: str):
        os.makedirs(os.path.dirname(log_path) or ".", exist_ok=True)
        self._file   = open(log_path, "a", buffering=1)  # line-buffered
        self._path   = log_path
        self._t_start = time.time()
        self._header_printed = False

        # Write session header
        ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        self._write(f"\n{'='*78}")
        self._write(f"  Session started at {ts}")
        self._write(f"{'='*78}")

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def info(self, msg: str) -> None:
        """Plain info line."""
        self._write(msg)

    def step(
        self,
        epoch:       int,
        step:        int,
        total_steps: int,
        meters:      Dict[str, float],
        elapsed:     float,
    ) -> None:
        """Compact per-step log line (written to file AND stdout)."""
        eta = elapsed / step * (total_steps - step) if step > 0 else 0
        line = (
            f"  [E{epoch:03d} {step:4d}/{total_steps}]"
            f"  loss={meters.get('total', 0):.4f}"
            f"  Ls={meters.get('ls_z', 0):.3f}/{meters.get('ls_a', 0):.3f}"
            f"  Lu={meters.get('lu_z', 0):.3f}/{meters.get('lu_a', 0):.3f}"
            f"  Lca={meters.get('lca', 0):.3f}"
            f"  top1={meters.get('top1_z', 0):.1f}%"
            f"  {elapsed:.1f}s  (ETA {_fmt_duration(eta)})"
        )
        self._write(line)

    def epoch(
        self,
        epoch:          int,
        total_epochs:   int,
        train_metrics:  Dict[str, float],
        val_metrics:    Optional[Dict[str, float]],
        lr:             float,
        elapsed:        float,
    ) -> None:
        """Full epoch summary row in a fixed-width table."""
        if not self._header_printed:
            self._write("")
            self._write(self._HDR)
            self._write(self._SEP)
            self._header_printed = True

        v_top1 = f"{val_metrics['top1']:8.2f}" if val_metrics else "       -"
        v_top5 = f"{val_metrics['top5']:8.2f}" if val_metrics else "       -"

        row = (
            f"{epoch:6d} | "
            f"{lr:8.6f} | "
            f"{train_metrics.get('total', 0):8.4f} | "
            f"{train_metrics.get('ls_z', 0):7.4f} | "
            f"{train_metrics.get('ls_a', 0):7.4f} | "
            f"{train_metrics.get('lu_z', 0):7.4f} | "
            f"{train_metrics.get('lu_a', 0):7.4f} | "
            f"{train_metrics.get('lca', 0):7.4f} | "
            f"{train_metrics.get('top1_z', 0):8.2f} | "
            f"{v_top1} | "
            f"{v_top5} | "
            f"{_fmt_duration(elapsed):>8}"
        )
        self._write(row)

        # Estimate remaining time
        elapsed_total = time.time() - self._t_start
        eta_total     = elapsed_total / epoch * (total_epochs - epoch)
        self._write(
            f"         Elapsed total: {_fmt_duration(elapsed_total)}"
            f"   ETA: {_fmt_duration(eta_total)}"
        )

    def best(self, epoch: int, top1: float) -> None:
        self._write(f"  ★  New best  epoch={epoch}  top1={top1:.2f}%")

    def separator(self, char: str = "-", width: int = 78) -> None:
        self._write(char * width)

    def close(self) -> None:
        ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        self._write(f"\nSession ended at {ts}")
        self._file.close()

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _write(self, msg: str) -> None:
        print(msg)
        self._file.write(msg + "\n")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _fmt_duration(seconds: float) -> str:
    """Format seconds as hh:mm:ss or mm:ss."""
    seconds = int(seconds)
    h, rem  = divmod(seconds, 3600)
    m, s    = divmod(rem, 60)
    if h:
        return f"{h:d}h{m:02d}m{s:02d}s"
    return f"{m:02d}m{s:02d}s"
