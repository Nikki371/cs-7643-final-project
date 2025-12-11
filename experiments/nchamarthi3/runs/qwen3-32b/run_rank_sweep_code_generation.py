#!/usr/bin/env python3

import sys
import json
import pandas as pd
from pathlib import Path

PROJECT_RUNS_DIR = Path(__file__).resolve().parents[2]
if str(PROJECT_RUNS_DIR) not in sys.path:
    sys.path.append(str(PROJECT_RUNS_DIR))

SCRIPT_DIR = Path(__file__).resolve().parent

from tinker import (
    initialize_service_client,
    get_recommended_model,
    get_tokenizer_for_model,
)
from data_preparation.load_dataset import load_dataset_for_training
from tinker.training import train_with_tinker

def run_rank_sweep_code_generation(
    data_dir: str = "experiments/nchamarthi3/data/code_generation",
    base_model: str = None,
    preferred_model: str = "Qwen/Qwen3-32B",
    ranks: list = [128],
    seeds: list = [42, 43],
    learning_rates: list = [2e-5, 5e-5, 1e-4, 2e-4],
    num_steps_list: list = [200, 300, 500],
    output_dir: str = None,
    eval_steps: int = 25,
    save_steps: int = 50,
    batch_size: int = 1,
    grad_accum_steps: int = 1,
    warmup_ratio: float = 0.1,
    decay_style: str = "cosine",
    min_lr_factor: float = 0.1
):
    if output_dir is None:
        output_dir = str(SCRIPT_DIR / "code_generation_rank_sweep")
    
    total = len(ranks) * len(seeds) * len(learning_rates) * len(num_steps_list)
    print(f"rank sweep: ranks={ranks}, seeds={seeds}, lrs={learning_rates}, steps={num_steps_list}, total={total}")
    
    service_client = initialize_service_client()
    
    if base_model is None:
        base_model = get_recommended_model(service_client, preferred_model=preferred_model)
    print(f"model: {base_model}")
    
    output_path = Path(output_dir).resolve()
    output_path.mkdir(parents=True, exist_ok=True)
    
    all_results = []
    total_experiments = total
    experiment_num = 0
    
    for rank in ranks:
        for seed in seeds:
            for lr in learning_rates:
                for steps in num_steps_list:
                    experiment_num += 1
                    print(f"\n[{experiment_num}/{total_experiments}] rank={rank} seed={seed} lr={lr} steps={steps}")
                    
                    try:
                        tokenizer = get_tokenizer_for_model(base_model)
                        
                        train_data = load_dataset_for_training(
                            approach="code_generation",
                            data_dir=data_dir,
                            tokenizer=tokenizer,
                            split="train"
                        )
                        
                        val_data = load_dataset_for_training(
                            approach="code_generation",
                            data_dir=data_dir,
                            tokenizer=tokenizer,
                            split="val"
                        )
                        
                        if not train_data:
                            raise ValueError("No training data loaded")
                        
                        print(f"  data: {len(train_data)} train, {len(val_data)} val")
                        
                        lr_tag = f"{lr:.0e}".replace("-", "m")
                        exp_output_dir = str(output_path / f"rank_{rank}_seed_{seed}_lr_{lr_tag}_steps_{steps}")
                        
                        results = train_with_tinker(
                            service_client=service_client,
                            base_model=base_model,
                            rank=rank,
                            train_data=train_data,
                            val_data=val_data,
                            learning_rate=lr,
                            num_steps=steps,
                            eval_steps=eval_steps,
                            save_steps=save_steps,
                            output_dir=exp_output_dir,
                            seed=seed,
                            batch_size=batch_size,
                            grad_accum_steps=grad_accum_steps,
                            warmup_ratio=warmup_ratio,
                            decay_style=decay_style,
                            min_lr_factor=min_lr_factor
                        )
                        
                        results["experiment_num"] = experiment_num
                        results["rank"] = rank
                        results["seed"] = seed
                        results["approach"] = "code_generation"
                        results["learning_rate"] = lr
                        results["num_steps"] = steps
                        all_results.append(results)
                        
                        print(f"  done: train={results.get('final_train_loss', 0):.4f}, val={results.get('final_val_loss', 0):.4f}")
                        
                    except Exception as e:
                        print(f"  failed: {e}")
                        import traceback
                        traceback.print_exc()
                        error_result = {
                            "rank": rank,
                            "seed": seed,
                            "experiment_num": experiment_num,
                            "approach": "code_generation",
                            "error": str(e),
                            "final_train_loss": None,
                            "final_val_loss": None,
                            "learning_rate": lr,
                            "num_steps": steps
                        }
                        all_results.append(error_result)
                        continue
    
    df_results = pd.DataFrame(all_results)
    
    results_csv = output_path / "rank_sweep_results.csv"
    df_results.to_csv(results_csv, index=False)
    print(f"\nsaved: {results_csv}")
    
    if len(df_results) > 0:
        summary = compute_summary_statistics(df_results)
        summary_file = output_path / "rank_sweep_summary.json"
        with open(summary_file, 'w') as f:
            json.dump(summary, f, indent=2)
        print_summary(summary)
    
    return df_results


def compute_summary_statistics(df):
    summary = {}
    
    for rank in sorted(df["rank"].unique()):
        rank_data = df[df["rank"] == rank]
        valid_data = rank_data[rank_data["final_train_loss"].notna()]
        
        if len(valid_data) > 0:
            summary[f"rank_{rank}"] = {
                "count": len(valid_data),
                "train_loss_mean": float(valid_data["final_train_loss"].mean()),
                "train_loss_std": float(valid_data["final_train_loss"].std()),
                "val_loss_mean": float(valid_data["final_val_loss"].mean()) if valid_data["final_val_loss"].notna().any() else None,
                "val_loss_std": float(valid_data["final_val_loss"].std()) if valid_data["final_val_loss"].notna().any() else None,
                "avg_time": float(valid_data["total_time"].mean()) if "total_time" in valid_data.columns and valid_data["total_time"].notna().any() else None,
            }
    
    return summary


def print_summary(summary):
    print("\nSummary:")
    
    for key in sorted(summary.keys()):
        stats = summary[key]
        rank = key.replace("rank_", "")
        count = stats["count"]
        train_mean = stats["train_loss_mean"]
        train_std = stats["train_loss_std"]
        val_mean = stats["val_loss_mean"]
        val_std = stats["val_loss_std"]
        
        train_str = f"{train_mean:.4f}±{train_std:.4f}" if train_std else f"{train_mean:.4f}"
        val_str = f"{val_mean:.4f}±{val_std:.4f}" if val_mean and val_std else (f"{val_mean:.4f}" if val_mean else "N/A")
        print(f"rank {rank}: train={train_str}, val={val_str}")


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default="experiments/nchamarthi3/data/code_generation")
    parser.add_argument("--base_model", type=str, default=None)
    parser.add_argument("--preferred_model", type=str, default="Qwen/Qwen3-32B")
    parser.add_argument("--ranks", type=int, nargs="+", default=[128])
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43])
    parser.add_argument("--learning_rates", type=float, nargs="+", default=[2e-5, 5e-5, 1e-4, 2e-4])
    parser.add_argument("--num_steps_list", type=int, nargs="+", default=[200, 300, 500])
    parser.add_argument("--output_dir", type=str, default=None)
    parser.add_argument("--eval_steps", type=int, default=25)
    parser.add_argument("--save_steps", type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--grad_accum_steps", type=int, default=1)
    parser.add_argument("--warmup_ratio", type=float, default=0.1)
    parser.add_argument("--decay_style", type=str, default="cosine")
    parser.add_argument("--min_lr_factor", type=float, default=0.1)
    
    args = parser.parse_args()
    
    run_rank_sweep_code_generation(
        data_dir=args.data_dir,
        base_model=args.base_model,
        preferred_model=args.preferred_model,
        ranks=args.ranks,
        seeds=args.seeds,
        learning_rates=args.learning_rates,
        num_steps_list=args.num_steps_list,
        output_dir=args.output_dir,
        eval_steps=args.eval_steps,
        save_steps=args.save_steps,
        batch_size=args.batch_size,
        grad_accum_steps=args.grad_accum_steps,
        warmup_ratio=args.warmup_ratio,
        decay_style=args.decay_style,
        min_lr_factor=args.min_lr_factor
    )
