# Task 1 Reward Function Improvements

## Overview

Enhanced the reward function to better learn Task 1 (3×3 → 9×9 pattern replication) by adding fine-grained metrics that provide stronger learning signals.

## What Changed

### 1. Enhanced ExecutionResults (`reward_calculator.py`)

Added Task 1-specific metrics to track:
- **pixel_accuracy**: Fraction of correct pixels (0-1)
- **exact_match**: Boolean for perfect grid match
- **pattern_matches**: Count of correctly placed 3×3 patterns (0-9)
- **correct_shape**: Boolean for correct output dimensions (9×9)

### 2. New Task 1 Reward Components

The reward function now includes:

```python
# Pixel accuracy (30% weight) - gradual improvement signal
pixel_reward = pixel_accuracy * 0.3

# Exact match (50% weight) - big bonus for perfect solution
exact_match_reward = 0.5 if exact_match else 0.0

# Partial patterns (20% weight) - reward for getting individual blocks right
pattern_reward = (pattern_matches / 9.0) * 0.2

# Shape bonus (5%) - small reward for correct output dimensions
shape_bonus = 0.05 if correct_shape else 0.0
```

### 3. Enhanced Code Sandbox (`code_sandbox.py`)

Added `_compute_task1_metrics()` method that:
- Checks if output is 9×9 (correct shape)
- Computes pixel-level accuracy
- Counts how many 3×3 blocks match the input pattern
- Detects exact matches

## Why This Helps Learning

### Before (Generic Reward)
- Only binary pass/fail signal
- No feedback on partial progress
- Hard to learn from near-misses

### After (Task 1 Specific Reward)
- **Gradual feedback**: Pixel accuracy rewards getting closer
- **Structural understanding**: Pattern matching rewards understanding the 3×3 block structure
- **Clear goal**: Exact match bonus provides strong signal for perfect solutions
- **Shape guidance**: Immediate feedback if output dimensions are wrong

## Example Reward Progression

```
Attempt 1: Random output
- pixel_accuracy: 0.15 → reward: 0.045
- pattern_matches: 0 → reward: 0.0
- Total: 0.045

Attempt 2: Correct shape, some pixels right
- pixel_accuracy: 0.45 → reward: 0.135
- correct_shape: True → reward: 0.05
- pattern_matches: 2 → reward: 0.044
- Total: 0.229

Attempt 3: Most patterns correct
- pixel_accuracy: 0.85 → reward: 0.255
- correct_shape: True → reward: 0.05
- pattern_matches: 7 → reward: 0.156
- Total: 0.461

Attempt 4: Perfect solution
- pixel_accuracy: 1.0 → reward: 0.3
- exact_match: True → reward: 0.5
- pattern_matches: 9 → reward: 0.2
- correct_shape: True → reward: 0.05
- Total: 1.05
```

## How to Use

### For Task 1 Training

The reward function automatically detects Task 1 when the task has `task_type='task1'`:

```python
# In your task definition
task.task_type = 'task1'

# Reward calculator will automatically use Task 1 metrics
reward = reward_calculator.compute_reward(
    code=generated_code,
    results=execution_results,
    task_type='task1'
)
```

### Tuning Weights

You can adjust the reward weights when initializing:

```python
reward_calculator = RewardCalculator(
    pixel_accuracy_weight=0.3,    # Weight for pixel-level accuracy
    exact_match_weight=0.5,       # Weight for perfect match
    partial_pattern_weight=0.2    # Weight for pattern matching
)
```

## Key Benefits

1. **Faster Learning**: Model gets feedback on partial progress
2. **Better Exploration**: Rewards intermediate solutions, not just perfect ones
3. **Structural Understanding**: Pattern matching encourages learning the 3×3 block structure
4. **Clearer Gradients**: More informative reward signal for policy updates

## Backward Compatibility

All changes are backward compatible:
- Generic tasks still use the original reward function
- Task 1 metrics are optional (only computed when `task_type='task1'`)
- Existing code continues to work without modifications
