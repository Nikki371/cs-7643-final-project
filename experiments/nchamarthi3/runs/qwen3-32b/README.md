# Code Generation Fine-Tuning & Evaluation

## Overview

This directory contains scripts for:
1. **Rank Sweep**: Fine-tune models with different LoRA ranks
2. **Task Evaluation**: Evaluate fine-tuned models on validation tasks
3. **Analysis**: Generate bias-variance plots and accuracy metrics

## Step 1: Run Rank Sweep

Fine-tune models with different LoRA ranks (8, 16, 32, 64, 128) and seeds (42, 43).

```bash
cd experiments/nchamarthi3/runs/qwen3-32b

python3 run_rank_sweep_code_generation.py \
    --data_dir ../../data/code_generation \
    --ranks 8 16 32 64 128 \
    --seeds 42 43 \
    --num_steps 100 \
    --learning_rate 1e-4 \
    --output_dir code_generation_rank_sweep
```

**Output:**
- `code_generation_rank_sweep/rank_sweep_results.csv` - Training results
- `code_generation_rank_sweep/rank_{rank}_seed_{seed}/` - Model checkpoints
- `code_generation_rank_sweep/rank_sweep_summary.json` - Summary statistics

**Time:** ~10 experiments × ~30-60 min each = 5-10 hours total

---

## Step 2: Evaluate on Tasks

After rank sweep completes, evaluate all models on validation tasks.

```bash
python3 evaluate_on_tasks.py \
    --rank_sweep_dir code_generation_rank_sweep \
    --task_dir ../../../../datasets/small_20/tasks \
    --train_ratio 0.8 \
    --seed 42
```

**Note:** `--rank_sweep_dir` defaults to `code_generation_rank_sweep` if not specified

**Output:**
- `code_generation_rank_sweep/task_evaluation_results.csv` - Task accuracy, code length, scores

**Metrics:**
- Task accuracy: % of tasks solved correctly
- Code length: Bytes of generated code
- Score: `max(1, 2500 - code_length)` (code golf metric)

---

## Step 3: Analyze Results

Generate bias-variance plots and accuracy analysis.

```bash
python3 analyze_rank_sweep.py \
    --results_dir code_generation_rank_sweep \
    --output_dir figures
```

**Note:** Both `--results_dir` and `--output_dir` default to relative paths in script directory if not specified

**Output:**
- `figures/rank_vs_performance.png` - Loss vs rank
- `figures/bias_variance_decomposition.png` - Bias², Variance, Total Error
- `figures/rank_vs_task_accuracy.png` - Accuracy vs rank
- `figures/loss_vs_accuracy.png` - Combined loss and accuracy
- `figures/statistical_significance.png` - Box plots by rank
- `figures/bias_variance_summary.csv` - Summary table
