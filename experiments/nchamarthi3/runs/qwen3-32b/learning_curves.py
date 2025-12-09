#!/usr/bin/env python3

import json
import sys
import random
from pathlib import Path
from typing import List, Dict, Any, Optional
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

PROJECT_RUNS_DIR = Path(__file__).resolve().parents[1]
if str(PROJECT_RUNS_DIR) not in sys.path:
    sys.path.append(str(PROJECT_RUNS_DIR))

from tinker import initialize_service_client, get_recommended_model, load_arc_tasks, split_tasks
from train_lora_tinker import main as train_main
from statistical_utils import fit_power_law

plt.rcParams['figure.dpi'] = 300
plt.rcParams['savefig.dpi'] = 300


def sample_tasks_with_examples(
    tasks: List[Dict[str, Any]], 
    num_examples: int,
    seed: int = 42
) -> List[Dict[str, Any]]:
    random.seed(seed)
    
    all_examples = []
    for task in tasks:
        task_id = task.get("task_id", "unknown")
        train_examples = task.get("train", [])
        for i, ex in enumerate(train_examples):
            all_examples.append((task, i))
    
    if num_examples >= len(all_examples):
        sampled_examples = all_examples
    else:
        sampled_examples = random.sample(all_examples, num_examples)
    
    task_example_map = {}
    for task, example_idx in sampled_examples:
        task_id = task.get("task_id", "unknown")
        if task_id not in task_example_map:
            task_example_map[task_id] = {
                "task": task,
                "example_indices": []
            }
        task_example_map[task_id]["example_indices"].append(example_idx)
    
    sampled_tasks = []
    for task_id, data in task_example_map.items():
        task = data["task"].copy()
        example_indices = sorted(set(data["example_indices"]))
        
        original_train = task.get("train", [])
        task["train"] = [original_train[i] for i in example_indices if i < len(original_train)]
        
        if len(task["train"]) > 0:
            sampled_tasks.append(task)
    
    return sampled_tasks


def run_learning_curve_experiment(
    task_dir: Optional[str] = None,
    base_model: Optional[str] = None,
    dataset_sizes: List[int] = [50, 100, 200, 400],
    rank: int = 32,
    learning_rate: float = 1e-4,
    num_steps: int = 100,
    seed: int = 42,
    output_dir: str = "experiments/qwen3-32b/learning_curves",
    solutions_dir: Optional[str] = None
) -> pd.DataFrame:
    print(f"learning curves: sizes={dataset_sizes}, rank={rank}")
    
    all_tasks = load_arc_tasks(task_dir=task_dir)
    if not all_tasks:
        raise ValueError("No tasks found")
    
    train_tasks_all, val_tasks = split_tasks(all_tasks, train_ratio=0.8, seed=seed)
    
    service_client = initialize_service_client()
    if base_model is None:
        base_model = get_recommended_model(service_client, preferred_model="Qwen/Qwen3-32B")
    print(f"model: {base_model}")
    
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    all_results = []
    
    for dataset_size in dataset_sizes:
        print(f"\nsize: {dataset_size}")
        
        sampled_train_tasks = sample_tasks_with_examples(
            train_tasks_all, num_examples=dataset_size, seed=seed
        )
        
        try:
            exp_output_dir = str(output_path / f"size_{dataset_size}")
            
            import tempfile
            
            with tempfile.TemporaryDirectory() as temp_dir:
                temp_task_dir = Path(temp_dir) / "tasks"
                temp_task_dir.mkdir(parents=True)
                
                for task in sampled_train_tasks:
                    task_id = task.get("task_id", "unknown")
                    task_file = temp_task_dir / f"task{task_id}.json"
                    with open(task_file, 'w') as f:
                        json.dump(task, f)
                
                for task in val_tasks:
                    task_id = task.get("task_id", "unknown")
                    task_file = temp_task_dir / f"task{task_id}.json"
                    with open(task_file, 'w') as f:
                        json.dump(task, f)
                
                results = train_main(
                    task_dir=str(temp_task_dir),
                    base_model=base_model,
                    rank=rank,
                    learning_rate=learning_rate,
                    num_steps=num_steps,
                    train_ratio=1.0,
                    seed=seed,
                    output_dir=exp_output_dir,
                    solutions_dir=solutions_dir
                )
            
            results["dataset_size"] = dataset_size
            all_results.append(results)
            
            print(f"done: train={results['final_train_loss']:.4f}, val={results['final_val_loss']:.4f}")
            
        except Exception as e:
            print(f"failed: {e}")
            error_result = {
                "dataset_size": dataset_size,
                "error": str(e),
                "final_train_loss": None,
                "final_val_loss": None
            }
            all_results.append(error_result)
            continue
    
    df_results = pd.DataFrame(all_results)
    results_csv = output_path / "learning_curves_results.csv"
    df_results.to_csv(results_csv, index=False)
    
    return df_results


def plot_learning_curves(df: pd.DataFrame, output_dir: str):
    df_valid = df[df["final_val_loss"].notna()].copy()
    
    if len(df_valid) < 2:
        return
    
    dataset_sizes = df_valid["dataset_size"].values
    val_losses = df_valid["final_val_loss"].values
    
    try:
        a, alpha = fit_power_law(dataset_sizes.tolist(), val_losses.tolist())
        print(f"power law: err = {a:.4f} * N^(-{alpha:.4f})")
    except:
        a, alpha = None, None
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    ax.scatter(dataset_sizes, val_losses, s=100, alpha=0.7, color='blue', 
               label='Validation Loss', zorder=3)
    
    if a and alpha:
        sizes_smooth = np.logspace(np.log10(min(dataset_sizes)), 
                                   np.log10(max(dataset_sizes)), 100)
        errors_smooth = a * (sizes_smooth ** (-alpha))
        ax.plot(sizes_smooth, errors_smooth, 'r--', linewidth=2, 
                label=f'Power Law Fit: α={alpha:.3f}', zorder=2)
    
    ax.set_xlabel("Dataset Size (N)")
    ax.set_ylabel("Validation Error")
    ax.set_title("Learning Curves: Error vs Dataset Size (Qwen3-32B)")
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.legend()
    ax.grid(True, alpha=0.3, which='both')
    
    plt.tight_layout()
    
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    output_path = output_path / "learning_curves.png"
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    if a and alpha:
        power_law_results = {
            "a": float(a),
            "alpha": float(alpha),
            "formula": f"Error = {a:.4f} * N^(-{alpha:.4f})"
        }
        power_law_file = output_path.parent / "power_law_fit.json"
        with open(power_law_file, 'w') as f:
            json.dump(power_law_results, f, indent=2)


def main():
    import argparse
    
    parser = argparse.ArgumentParser()
    parser.add_argument("--task_dir", type=str, default=None)
    parser.add_argument("--base_model", type=str, default="Qwen/Qwen3-32B")
    parser.add_argument("--dataset_sizes", type=int, nargs="+", default=[50, 100, 200, 400])
    parser.add_argument("--rank", type=int, default=32)
    parser.add_argument("--learning_rate", type=float, default=1e-4)
    parser.add_argument("--num_steps", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output_dir", type=str, default="experiments/qwen3-32b/learning_curves")
    parser.add_argument("--solutions_dir", type=str, default=None)
    
    args = parser.parse_args()
    
    df_results = run_learning_curve_experiment(
        task_dir=args.task_dir,
        base_model=args.base_model,
        dataset_sizes=args.dataset_sizes,
        rank=args.rank,
        learning_rate=args.learning_rate,
        num_steps=args.num_steps,
        seed=args.seed,
        output_dir=args.output_dir,
        solutions_dir=args.solutions_dir
    )
    
    plot_learning_curves(df_results, args.output_dir)


if __name__ == "__main__":
    main()
