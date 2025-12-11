#!/usr/bin/env python3

import sys
import json
import re
import time
import pandas as pd
from pathlib import Path
from typing import Dict, List, Any, Optional, Tuple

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
from evaluation_utils import (
    create_pattern_recognition_prompt, 
    create_code_generation_prompt,
    create_fix_prompt,
    extract_pattern_description,
    test_solution_on_task
)


def evaluate_single_model(
    model_path: str,
    rank: int,
    seed: int,
    task_ids: List[str],
    task_dir: str = "datasets/small_20/tasks",
    base_model: str = None,
    max_tokens: int = 3000,
    temperature: float = 0.6
) -> Dict[str, Any]:
    print(f"\nEval: rank={rank} seed={seed}, model={model_path}, tasks={len(task_ids)}")
    
    start_time = time.time()
    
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
        "rank": rank,
        "seed": seed,
        "model_path": model_path,
        "tasks_evaluated": len(tasks),
        "tasks_solved": 0,
        "total_score": 0,
        "total_code_length": 0,
        "task_results": []
    }
    
    for task in tasks:
        task_id = task.get("task_id", "unknown")
        task_start = time.time()
        print(f"task {task_id}...", end=" ")
        
        try:
            pattern_prompt = create_pattern_recognition_prompt(task)
            
            pattern_stop_sequences = [
                "\n\n\n",
                "\n\nPattern description:",
                "\n\nCode:",
                "\n<CODE_START>",
            ]
            
            pattern_text = generate_code(
                sampling_client=sampling_client,
                prompt=pattern_prompt,
                tokenizer=tokenizer,
                max_tokens=max_tokens,
                temperature=temperature,
                stop_sequences=pattern_stop_sequences
            )
            
            pattern_description = extract_pattern_description(pattern_text)
            
            max_attempts = 2
            attempt = 0
            last_code = None
            last_error = None
            success = False
            score = 0
            generated_text = ""
            attempt_logs = []
            
            while attempt < max_attempts:
                attempt += 1
                if attempt == 1:
                    code_prompt = create_code_generation_prompt(task, pattern_description)
                else:
                    previous_code = last_code if last_code else generated_text[:500]
                    code_prompt = create_fix_prompt(task, pattern_description, previous_code, last_error or "Failed on example")
                
                print(f"  attempt {attempt}...", end=" ")
                generated_text = generate_code(
                    sampling_client=sampling_client,
                    prompt=code_prompt,
                    tokenizer=tokenizer,
                    max_tokens=max_tokens,
                    temperature=temperature
                )
                
                solution_code = extract_code_from_response(generated_text)
                
                if solution_code is None:
                    solution_code = generated_text
                    if "def p(" not in solution_code and "def solve(" not in solution_code:
                        last_error = "Could not extract code"
                        last_code = generated_text[:500]
                        attempt_logs.append({
                            "attempt": attempt,
                            "code": last_code,
                            "error": last_error
                        })
                        continue
                
                if "def solve(" in solution_code:
                    solution_code = solution_code.replace("def solve(", "def p(")
                
                last_code = solution_code
                success, score, error = test_solution_on_task(solution_code, task)
                
                if success:
                    last_error = None
                    attempt_logs.append({
                        "attempt": attempt,
                        "code": solution_code,
                        "error": None
                    })
                    print("pass")
                    break
                
                last_error = error or "Failed on example"
                attempt_logs.append({
                    "attempt": attempt,
                    "code": solution_code,
                    "error": last_error
                })
                print(f"fail: {last_error}")
            
            task_time = time.time() - task_start
            code_length = len(last_code.encode('utf-8')) if last_code else 0
            
            task_result = {
                "task_id": task_id,
                "success": success,
                "score": score if success else 0,
                "code_length": code_length,
                "error": last_error,
                "generated_code": (last_code or generated_text)[:500],
                "pattern_description": pattern_description[:500],
                "time_seconds": task_time,
                "attempts": attempt,
                "attempt_logs": attempt_logs
            }
            
            if success:
                results["tasks_solved"] += 1
                results["total_score"] += score
            
            results["total_code_length"] += code_length
            results["task_results"].append(task_result)
            
            status = "ok" if success else "fail"
            print(f"{status} ({task_time:.1f}s, try {attempt})")
        
        except Exception as e:
            task_time = time.time() - task_start
            task_result = {
                "task_id": task_id,
                "success": False,
                "score": 0,
                "code_length": 0,
                "error": str(e),
                "generated_code": None,
                "pattern_description": None,
                "time_seconds": task_time
            }
            results["task_results"].append(task_result)
            print(f"error: {str(e)[:40]} ({task_time:.1f}s)")
    
    total_time = time.time() - start_time
    results["accuracy"] = results["tasks_solved"] / results["tasks_evaluated"] if results["tasks_evaluated"] > 0 else 0.0
    results["avg_code_length"] = results["total_code_length"] / results["tasks_evaluated"] if results["tasks_evaluated"] > 0 else 0.0
    results["total_time_seconds"] = total_time
    
    print(f"\nDone: {results['tasks_solved']}/{results['tasks_evaluated']} solved, acc={results['accuracy']:.2%}, {total_time:.1f}s")
    
    return results


def main():
    import argparse
    
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--rank", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--task_dir", type=str, default="datasets/small_20/tasks")
    parser.add_argument("--task_ids", type=str, nargs="+", default=None)
    parser.add_argument("--train_ratio", type=float, default=0.8)
    parser.add_argument("--seed_split", type=int, default=42)
    parser.add_argument("--base_model", type=str, default=None)
    parser.add_argument("--preferred_model", type=str, default="Qwen/Qwen3-32B")
    parser.add_argument("--output", type=str, help="Output JSON file")
    
    args = parser.parse_args()
    
    if args.task_ids is None:
        tasks = load_arc_tasks(task_dir=args.task_dir)
        _, val_tasks = split_tasks(tasks, train_ratio=args.train_ratio, seed=args.seed_split)
        task_ids = [task["task_id"] for task in val_tasks]
    else:
        task_ids = args.task_ids
    
    base_model = args.base_model
    if base_model is None:
        service_client = initialize_service_client()
        base_model = get_recommended_model(service_client, preferred_model=args.preferred_model)
    
    results = evaluate_single_model(
        model_path=args.model_path,
        rank=args.rank,
        seed=args.seed,
        task_ids=task_ids,
        task_dir=args.task_dir,
        base_model=base_model
    )
    
    if args.output:
        with open(args.output, 'w') as f:
            json.dump(results, f, indent=2, default=str)
        print(f"saved: {args.output}")
    
    return results


if __name__ == "__main__":
    main()
