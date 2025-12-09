#!/usr/bin/env python3

import sys
import json
import re
import time
import pandas as pd
from pathlib import Path
from typing import Dict, List, Any, Optional, Tuple
from datetime import datetime

PROJECT_RUNS_DIR = Path(__file__).resolve().parents[2]
if str(PROJECT_RUNS_DIR) not in sys.path:
    sys.path.append(str(PROJECT_RUNS_DIR))

SCRIPT_DIR = Path(__file__).resolve().parent

from tinker import (
    initialize_service_client,
    get_tokenizer_for_model,
    get_recommended_model,
)
from tinker.inference import load_saved_model, generate_code, extract_code_from_response
from tinker.data_formatter import load_arc_tasks, split_tasks
from evaluation_utils import create_inference_prompt_for_task, test_solution_on_task


def evaluate_model_on_tasks(
    model_path: str,
    task_ids: List[str],
    task_dir: str = "datasets/small_20/tasks",
    base_model: str = None,
    max_tokens: int = 512,
    temperature: float = 0.2
) -> Dict[str, Any]:
    service_client = initialize_service_client()
    
    try:
        sampling_client = load_saved_model(service_client, model_path=model_path)
    except:
        if base_model:
            sampling_client = load_saved_model(service_client, model_name=base_model)
        else:
            raise ValueError(f"Could not load model from {model_path}")
    
    try:
        tokenizer = sampling_client.get_tokenizer()
    except:
        if base_model:
            tokenizer = get_tokenizer_for_model(base_model)
        else:
            raise ValueError("Could not get tokenizer")
    
    tasks = load_arc_tasks(task_dir=task_dir, task_ids=task_ids)
    
    results = {
        "model_path": model_path,
        "tasks_evaluated": len(tasks),
        "tasks_solved": 0,
        "total_score": 0,
        "total_code_length": 0,
        "task_results": []
    }
    
    for task_idx, task in enumerate(tasks, 1):
        task_id = task.get("task_id", "unknown")
        task_start = time.time()
        print(f"  [{task_idx}/{len(tasks)}] Task {task_id}...", end=" ", flush=True)
        
        prompt = create_inference_prompt_for_task(task)
        
        try:
            generated_text = generate_code(
                sampling_client=sampling_client,
                prompt=prompt,
                tokenizer=tokenizer,
                max_tokens=max_tokens,
                temperature=temperature
            )
            
            solution_code = extract_code_from_response(generated_text)
            
            if solution_code is None:
                solution_code = generated_text
                if "def p(" not in solution_code and "def solve(" not in solution_code:
                    solution_code = None
            
            if solution_code:
                if "def solve(" in solution_code:
                    solution_code = solution_code.replace("def solve(", "def p(")
                
                success, score, error = test_solution_on_task(solution_code, task)
                code_length = len(solution_code.encode('utf-8'))
                
                task_result = {
                    "task_id": task_id,
                    "success": success,
                    "score": score,
                    "code_length": code_length,
                    "error": error,
                    "generated_code": solution_code[:500]
                }
                
                if success:
                    results["tasks_solved"] += 1
                    results["total_score"] += score
                
                results["total_code_length"] += code_length
                results["task_results"].append(task_result)
                
                task_time = time.time() - task_start
                status = "ok" if success else "fail"
                print(f"{status} ({task_time:.1f}s)")
            else:
                task_result = {
                    "task_id": task_id,
                    "success": False,
                    "score": 0,
                    "code_length": 0,
                    "error": "Could not extract code",
                    "generated_code": generated_text[:500]
                }
                results["task_results"].append(task_result)
                print(f"  fail: {task_id} - no code")
                
        except Exception as e:
            task_result = {
                "task_id": task_id,
                "success": False,
                "score": 0,
                "code_length": 0,
                "error": str(e),
                "generated_code": None
            }
            results["task_results"].append(task_result)
            task_time = time.time() - task_start
            print(f"error: {str(e)[:50]} ({task_time:.1f}s)")
    
    results["accuracy"] = results["tasks_solved"] / results["tasks_evaluated"] if results["tasks_evaluated"] > 0 else 0.0
    results["avg_code_length"] = results["total_code_length"] / results["tasks_evaluated"] if results["tasks_evaluated"] > 0 else 0.0
    
    return results


def evaluate_rank_sweep_models(
    rank_sweep_dir: str,
    task_dir: str = "datasets/small_20/tasks",
    base_model: str = None,
    preferred_model: str = "Qwen/Qwen3-32B",
    train_ratio: float = 0.8,
    seed: int = 42
) -> pd.DataFrame:
    rank_sweep_path = Path(rank_sweep_dir).resolve()
    
    if not rank_sweep_path.exists():
        raise ValueError(f"Rank sweep directory not found: {rank_sweep_dir}")
    
    results_csv = rank_sweep_path / "rank_sweep_results.csv"
    if not results_csv.exists():
        raise ValueError(f"Results CSV not found: {results_csv}")
    
    df_results = pd.read_csv(results_csv)
    
    tasks = load_arc_tasks(task_dir=task_dir)
    _, val_tasks = split_tasks(tasks, train_ratio=train_ratio, seed=seed)
    val_task_ids = [task["task_id"] for task in val_tasks]
    
    print(f"\nTask eval - {len(df_results)} models, tasks: {val_task_ids}")
    
    service_client = initialize_service_client()
    if base_model is None:
        base_model = get_recommended_model(service_client, preferred_model=preferred_model)
    
    all_eval_results = []
    start_time = time.time()
    progress_log = rank_sweep_path / "evaluation_progress.log"
    eval_csv = rank_sweep_path / "task_evaluation_results.csv"
    
    already_evaluated = set()
    if eval_csv.exists() and eval_csv.stat().st_size > 10:
        try:
            existing_df = pd.read_csv(eval_csv)
            if len(existing_df) > 0:
                already_evaluated = set(zip(existing_df['rank'], existing_df['seed']))
                all_eval_results = existing_df.to_dict('records')
                print(f"Skipping {len(already_evaluated)} already done")
        except:
            pass
    
    with open(progress_log, 'a') as log_file:
        log_file.write(f"\n{'='*60}\n")
        log_file.write(f"Evaluation (re)started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        log_file.write(f"Total models: {len(df_results)}\n")
        log_file.write(f"Already evaluated: {len(already_evaluated)}\n")
        log_file.write(f"Remaining: {len(df_results) - len(already_evaluated)}\n")
        log_file.write(f"Tasks: {val_task_ids}\n")
        log_file.write("-" * 60 + "\n")
    
    for idx, row in df_results.iterrows():
        rank = row["rank"]
        seed_val = row["seed"]
        
        if (rank, seed_val) in already_evaluated:
            continue
        
        model_num = len(all_eval_results) + 1
        total_models = len(df_results)
        remaining_models = total_models - len(already_evaluated)
        current_in_remaining = model_num
        
        elapsed_time = time.time() - start_time
        avg_time_per_model = elapsed_time / current_in_remaining if current_in_remaining > 0 else 0
        estimated_remaining = avg_time_per_model * (remaining_models - current_in_remaining)
        
        print(f"\n[{model_num}/{total_models}] rank={rank} seed={seed_val} | {elapsed_time/60:.1f}m elapsed, ~{estimated_remaining/60:.1f}m left")
        
        with open(progress_log, 'a') as log_file:
            log_file.write(f"\n[{model_num}/{total_models}] {datetime.now().strftime('%H:%M:%S')} - Rank={rank}, Seed={seed_val}\n")
        
        model_path = row.get("model_path", None)
        if model_path is None:
            model_name = row.get("model_name", f"lora_rank_{rank}_steps_{row.get('num_steps', 100)}")
            if "tinker://" in str(model_name):
                model_path = model_name
            else:
                exp_dir = rank_sweep_path / f"rank_{rank}_seed_{seed_val}"
                potential_paths = [
                    exp_dir / model_name,
                    exp_dir / f"checkpoint_step_{row.get('num_steps', 100)}_rank_{rank}",
                    exp_dir
                ]
                for path in potential_paths:
                    if Path(path).exists():
                        model_path = str(path)
                        break
        
        if model_path is None:
            msg = f"Skipping rank={rank}, seed={seed_val}: model path not found"
            print(msg)
            with open(progress_log, 'a') as log_file:
                log_file.write(f"  {msg}\n")
            continue
        
        if not str(model_path).startswith("tinker://") and not Path(model_path).exists():
            msg = f"Skipping rank={rank}, seed={seed_val}: model path does not exist: {model_path}"
            print(msg)
            with open(progress_log, 'a') as log_file:
                log_file.write(f"  {msg}\n")
            continue
        
        model_start_time = time.time()
        
        try:
            eval_results = evaluate_model_on_tasks(
                model_path=str(model_path),
                task_ids=val_task_ids,
                task_dir=task_dir,
                base_model=base_model
            )
            
            model_time = time.time() - model_start_time
            eval_results["rank"] = rank
            eval_results["seed"] = seed_val
            eval_results["evaluation_time_seconds"] = model_time
            all_eval_results.append(eval_results)
            
            print(f"done: {eval_results['tasks_solved']}/{eval_results['tasks_evaluated']} solved, acc={eval_results['accuracy']:.2%}, {model_time:.1f}s")
            
            with open(progress_log, 'a') as log_file:
                log_file.write(f"  {result_msg}\n")
                log_file.write(f"  Completed in {model_time:.1f}s\n")
            
            eval_csv = rank_sweep_path / "task_evaluation_results.csv"
            if all_eval_results:
                temp_df = pd.DataFrame(all_eval_results)
                temp_df.to_csv(eval_csv, index=False)
                print(f"  saved: {len(all_eval_results)}/{total_models}")
            
        except Exception as e:
            model_time = time.time() - model_start_time
            error_msg = f"Error evaluating rank={rank}, seed={seed_val}: {e}"
            print(error_msg)
            with open(progress_log, 'a') as log_file:
                log_file.write(f"  ERROR: {error_msg}\n")
                log_file.write(f"  Failed after {model_time:.1f}s\n")
            import traceback
            traceback.print_exc()
            continue
    
    total_time = time.time() - start_time
    
    eval_df = pd.DataFrame(all_eval_results)
    
    eval_csv = rank_sweep_path / "task_evaluation_results.csv"
    eval_df.to_csv(eval_csv, index=False)
    
    print(f"\nDone: {len(all_eval_results)}/{len(df_results)} models, {total_time/60:.1f}m total")
    if len(all_eval_results) > 0:
        print(f"avg acc: {eval_df['accuracy'].mean():.2%}, best: {eval_df['accuracy'].max():.2%} (rank {int(eval_df.loc[eval_df['accuracy'].idxmax(), 'rank'])})")
    print(f"saved: {eval_csv}")
    
    with open(progress_log, 'a') as log_file:
        log_file.write(f"\n{'='*60}\n")
        log_file.write(f"Evaluation completed: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        log_file.write(f"Total time: {total_time/60:.1f} minutes\n")
        log_file.write(f"Models evaluated: {len(all_eval_results)}/{len(df_results)}\n")
        if len(all_eval_results) > 0:
            log_file.write(f"Average accuracy: {eval_df['accuracy'].mean():.2%}\n")
    
    return eval_df


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser()
    parser.add_argument("--rank_sweep_dir", type=str, default=None)
    parser.add_argument("--task_dir", type=str, default="datasets/small_20/tasks")
    parser.add_argument("--base_model", type=str, default=None)
    parser.add_argument("--preferred_model", type=str, default="Qwen/Qwen3-32B")
    parser.add_argument("--train_ratio", type=float, default=0.8)
    parser.add_argument("--seed", type=int, default=42)
    
    args = parser.parse_args()
    
    if args.rank_sweep_dir is None:
        args.rank_sweep_dir = str(SCRIPT_DIR / "code_generation_rank_sweep")
    
    evaluate_rank_sweep_models(
        rank_sweep_dir=args.rank_sweep_dir,
        task_dir=args.task_dir,
        base_model=args.base_model,
        preferred_model=args.preferred_model,
        train_ratio=args.train_ratio,
        seed=args.seed
    )
