#!/usr/bin/env python3

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, Any, Optional

PROJECT_RUNS_DIR = Path(__file__).resolve().parents[1]
if str(PROJECT_RUNS_DIR) not in sys.path:
    sys.path.append(str(PROJECT_RUNS_DIR))

from tinker import (
    initialize_service_client,
    load_arc_tasks,
    create_inference_prompt,
    load_saved_model,
    generate_code as tinker_generate_code,
    get_tokenizer_for_model,
)


def solve_task(sampling_client, task: Dict[str, Any], task_id: Optional[str] = None, model_name: str = "openai/gpt-oss-20b") -> str:
    prompt = create_inference_prompt(task)
    
    if task_id:
        print(f"\nTask: {task_id}")
    
    tokenizer = get_tokenizer_for_model(model_name)
    
    generated_code = tinker_generate_code(
        sampling_client, 
        prompt, 
        tokenizer,
        max_tokens=500, 
        temperature=0.3
    )
    
    print(generated_code)
    
    return generated_code


def main(
    model_path: Optional[str] = None,
    model_name: Optional[str] = None,
    task_dir: Optional[str] = None,
    task_id: Optional[str] = None,
    output_file: Optional[str] = None
):
    service_client = initialize_service_client()
    
    if model_path is None and model_name is None:
        results_file = Path("experiments/tinker/results_rank_32_seed_42.json")
        if results_file.exists():
            with open(results_file, 'r') as f:
                results = json.load(f)
            if 'checkpoint_path' in results:
                model_path = results['checkpoint_path']
            elif 'model_name' in results:
                model_name = results['model_name']
    
    sampling_client = load_saved_model(service_client, model_path=model_path, model_name=model_name)
    base_model_name = model_name or model_path or "openai/gpt-oss-20b"
    
    tasks = load_arc_tasks(task_dir=task_dir)
    if not tasks:
        raise ValueError(f"No tasks found")
    
    results = {}
    
    if task_id:
        task = next((t for t in tasks if t.get("task_id") == task_id), None)
        if not task:
            raise ValueError(f"Task {task_id} not found")
        
        code = solve_task(sampling_client, task, task_id, model_name=base_model_name)
        results[task_id] = {
            "task_id": task_id,
            "generated_code": code
        }
    else:
        for task in tasks:
            tid = task.get("task_id", "unknown")
            try:
                code = solve_task(sampling_client, task, tid, model_name=base_model_name)
                results[tid] = {
                    "task_id": tid,
                    "generated_code": code
                }
            except Exception as e:
                print(f"Error task {tid}: {e}")
                results[tid] = {"task_id": tid, "error": str(e)}
    
    if output_file:
        with open(output_file, 'w') as f:
            json.dump(results, f, indent=2)
    
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, default=None)
    parser.add_argument("--model_name", type=str, default=None)
    parser.add_argument("--task_dir", type=str, default=None)
    parser.add_argument("--task_id", type=str, default=None)
    parser.add_argument("--output_file", type=str, default=None)
    
    args = parser.parse_args()
    
    main(
        model_path=args.model_path,
        model_name=args.model_name,
        task_dir=args.task_dir,
        task_id=args.task_id,
        output_file=args.output_file
    )
