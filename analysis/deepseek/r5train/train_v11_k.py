"""R5-TRAIN kernel: the published V11 training script, forked for CPU tininess.

ONE CHANGE under test (everything else identical, same seeds/anchors/lr):
    K_slate 6  ->  25      (train on the deployed slate width: 24 same-formula
                            negatives per anchor instead of 5)

The other edits are CPU plumbing only (2 dataloader workers instead of 8,
Windows spawn support) and do not touch the model, loss, sampler or LR schedule.
Pass --k_slate 6 to reproduce the original arm.
"""
from __future__ import annotations

import multiprocessing as mp
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

os.cpu_count = lambda: 2  # -> n_workers = min(8, 2) = 2 on CPU

import train_v11_isomer_crossphys as T  # noqa: E402


if __name__ == "__main__":
    mp.freeze_support()
    if "--k_slate" not in sys.argv:
        sys.argv += ["--k_slate", "25"]
    T.main()
