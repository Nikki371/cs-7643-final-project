#!/usr/bin/env python3

import sys
from pathlib import Path

PROJECT_RUNS_DIR = Path(__file__).resolve().parents[1]
if str(PROJECT_RUNS_DIR) not in sys.path:
    sys.path.append(str(PROJECT_RUNS_DIR))

from tinker.run_rank_sweep import run_rank_sweep

if __name__ == "__main__":
    run_rank_sweep(
        task_dir=None,
        base_model=None,
        preferred_model="openai/gpt-oss-20b",
        ranks=[8, 16, 32, 64, 128],
        seeds=[42, 43, 44, 45, 46],
        learning_rate=1e-4,
        num_steps=100,
        output_dir="experiments/lora_rank_tinker"
    )
