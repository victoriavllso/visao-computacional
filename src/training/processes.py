"""Process layout of the ultralytics training scripts (ROCm, 15 GB RAM)."""

import multiprocessing
import subprocess
import sys


def spawn_workers():
    """Start dataloader workers with spawn instead of fork.

    ultralytics forks new workers after the GPU is set up: when it rebuilds
    the train loader for the last `close_mosaic` epochs and for the final
    validation (2 x workers). On ROCm each such fork took ~1.6 GB of its own
    memory (against ~0.6 GB for the first ones), and the final validation
    pushed a 15 GB machine out of memory. Spawned workers start clean; the
    epoch time is the same.
    """
    multiprocessing.set_start_method("spawn", force=True)


def run_folds_apart(folds):
    """Run this script once per fold, each in a fresh process.

    One process training fold after fold doesn't give the previous fold's
    model and GPU caches back: on ROCm it held ~9.5 GB by the second fold.
    The children get the same arguments with a single `--folds` (the last
    one wins in argparse) and without `--install`, which the caller does
    once at the end.
    """
    argv = [a for a in sys.argv[1:] if a != "--install"]
    for fold in folds:
        subprocess.run(
            [sys.executable, sys.argv[0], *argv, "--folds", fold], check=True
        )
