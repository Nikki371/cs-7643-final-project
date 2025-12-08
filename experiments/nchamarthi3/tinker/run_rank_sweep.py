#!/usr/bin/env python3

import json
from pathlib import Path
from typing import List, Dict, Any, Optional
import pandas as pd

from .setup import initialize_service_client, get_recommended_model
from .data_formatter import load_arc_tasks, create_datum_list, split_tasks
from .tokenizer_utils import get_tokenizer_for_model
from .training import train_with_tinker


def run_rank_sweep(
    task_dir: Optional[str] = None,
    base_model: Optional[str] = None,
    preferred_model: Optional[str] = None,
    ranks: List[int] = [8, 16, 32, 64, 128],
    seeds: List[int] = [42, 43],
    learning_rate: float = 1e-4,
    num_steps: int = 100,
    train_ratio: float = 0.8,
    output_dir: str = "experiments/lora_rank_tinker",
    solutions_dir: Optional[str] = None
) -> pd.DataFrame:
    print(f"Rank sweep: {ranks}, seeds: {seeds}, total: {len(ranks) * len(seeds)}")
    
    service_client = initialize_service_client()
    
    if base_model is None:
        base_model = get_recommended_model(service_client, preferred_model=preferred_model)
    print(f"Model: {base_model}")
    
    tasks = load_arc_tasks(task_dir=task_dir)
    if not tasks:
        raise ValueError("No tasks found")
    
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    all_results = []
    total_experiments = len(ranks) * len(seeds)
    experiment_num = 0
    
    for rank in ranks:
        for seed in seeds:
            experiment_num += 1
            print(f"\nExp {experiment_num}/{total_experiments} | Rank: {rank}, Seed: {seed}")
            
            try:
                train_tasks, val_tasks = split_tasks(tasks, train_ratio=train_ratio, seed=seed)
                
                temp_training_client = service_client.create_lora_training_client(
                    base_model=base_model,
                    rank=32
                )
                try:
                    tokenizer = temp_training_client.get_tokenizer()
                except:
                    tokenizer = get_tokenizer_for_model(base_model)
                
                train_data = create_datum_list(
                    train_tasks, tokenizer, max_examples_per_task=3, solutions_dir=solutions_dir
                )
                val_data = create_datum_list(
                    val_tasks, tokenizer, max_examples_per_task=2, solutions_dir=None
                )
                
                if not train_data:
                    raise ValueError("No training data")
                
                exp_output_dir = str(output_path / f"rank_{rank}_seed_{seed}")
                
                results = train_with_tinker(
                    service_client=service_client,
                    base_model=base_model,
                    rank=rank,
                    train_data=train_data,
                    val_data=val_data,
                    learning_rate=learning_rate,
                    num_steps=num_steps,
                    eval_steps=10,
                    save_steps=20,
                    output_dir=exp_output_dir,
                    seed=seed
                )
                
                results["experiment_num"] = experiment_num
                results["rank"] = rank
                results["seed"] = seed
                all_results.append(results)
                
                print(f"Done. Train: {results['final_train_loss']:.4f}, Val: {results['final_val_loss']:.4f}")
                
            except Exception as e:
                print(f"Failed: {e}")
                error_result = {
                    "rank": rank,
                    "seed": seed,
                    "experiment_num": experiment_num,
                    "error": str(e),
                    "final_train_loss": None,
                    "final_val_loss": None
                }
                all_results.append(error_result)
                continue
    
    df_results = pd.DataFrame(all_results)
    
    results_csv = output_path / "rank_sweep_results.csv"
    df_results.to_csv(results_csv, index=False)
    print(f"Saved: {results_csv}")
    
    if len(df_results) > 0:
        summary = compute_summary_statistics(df_results)
        summary_file = output_path / "rank_sweep_summary.json"
        with open(summary_file, 'w') as f:
            json.dump(summary, f, indent=2)
        print_summary(summary)
    
    return df_results


def compute_summary_statistics(df: pd.DataFrame) -> Dict[str, Any]:
    summary = {}
    
    for rank in df["rank"].unique():
        rank_data = df[df["rank"] == rank]
        valid_data = rank_data[rank_data["final_train_loss"].notna()]
        
        if len(valid_data) > 0:
            summary[f"rank_{rank}"] = {
                "count": len(valid_data),
                "train_loss_mean": float(valid_data["final_train_loss"].mean()),
                "train_loss_std": float(valid_data["final_train_loss"].std()),
                "val_loss_mean": float(valid_data["final_val_loss"].mean()) if "final_val_loss" in valid_data.columns else None,
                "val_loss_std": float(valid_data["final_val_loss"].std()) if "final_val_loss" in valid_data.columns else None,
                "avg_time": float(valid_data["total_time"].mean()) if "total_time" in valid_data.columns else None,
            }
    
    return summary


def print_summary(summary: Dict[str, Any]):
    print("\nSummary by rank:")
    print(f"{'Rank':<10} {'Count':<8} {'Train Loss':<20} {'Val Loss':<20}")
    
    for key, stats in sorted(summary.items()):
        rank = key.replace("rank_", "")
        count = stats["count"]
        train_mean = stats["train_loss_mean"]
        train_std = stats["train_loss_std"]
        val_mean = stats["val_loss_mean"]
        val_std = stats["val_loss_std"]
        
        train_str = f"{train_mean:.4f} ± {train_std:.4f}" if train_std else f"{train_mean:.4f}"
        val_str = f"{val_mean:.4f} ± {val_std:.4f}" if val_mean and val_std else (f"{val_mean:.4f}" if val_mean else "N/A")
        
        print(f"{rank:<10} {count:<8} {train_str:<20} {val_str:<20}")


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser()
    parser.add_argument("--task_dir", type=str, default=None)
    parser.add_argument("--base_model", type=str, default=None)
    parser.add_argument("--preferred_model", type=str, default=None)
    parser.add_argument("--ranks", type=int, nargs="+", default=[8, 16, 32, 64, 128])
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43])
    parser.add_argument("--learning_rate", type=float, default=1e-4)
    parser.add_argument("--num_steps", type=int, default=100)
    parser.add_argument("--output_dir", type=str, default="experiments/lora_rank_tinker")
    parser.add_argument("--solutions_dir", type=str, default=None)
    
    args = parser.parse_args()
    
    run_rank_sweep(
        task_dir=args.task_dir,
        base_model=args.base_model,
        preferred_model=args.preferred_model,
        ranks=args.ranks,
        seeds=args.seeds,
        learning_rate=args.learning_rate,
        num_steps=args.num_steps,
        output_dir=args.output_dir,
        solutions_dir=args.solutions_dir
    )
