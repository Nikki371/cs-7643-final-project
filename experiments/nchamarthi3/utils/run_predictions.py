#!/usr/bin/env python3

import json
import os
import glob
import argparse
from typing import Optional
from solution_utils import execute_solution


def find_solution_file(solutions_dir: str, task_id: str) -> Optional[str]:
    for name in [f"task{task_id}.py", f"{task_id}.py", f"solution_{task_id}.py"]:
        path = os.path.join(solutions_dir, name)
        if os.path.exists(path):
            return path
    return None


def run_predictions(solutions_dir, tasks_dir, output_file):
    if not os.path.exists(solutions_dir):
        print(f"Solutions dir not found: {solutions_dir}")
        return
    if not os.path.exists(tasks_dir):
        print(f"Tasks dir not found: {tasks_dir}")
        return

    task_files = glob.glob(os.path.join(tasks_dir, "*.json"))

    results = {}
    for task_file in task_files:
        filename = os.path.basename(task_file)
        if not filename.endswith('.json'):
            continue
        
        task_id = filename.replace(".json", "").replace("task", "")
        solution_file = find_solution_file(solutions_dir, task_id)
        if not solution_file:
            continue
        
        try:
            with open(task_file, 'r') as f:
                task_data = json.load(f)
        except Exception as e:
            print(f"Task {task_id}: read error - {e}")
            continue
        
        examples = []
        if 'train' in task_data:
            examples.extend(task_data['train'])
        if 'test' in task_data:
            examples.extend(task_data['test'])
        
        try:
            with open(solution_file, "rb") as f:
                code = f.read()
            
            p = execute_solution(code)
            if p is None:
                print(f"Task {task_id}: no function found")
                continue
            
            task_answers = []
            for i, example in enumerate(examples):
                inp = example['input']
                try:
                    inp_copy = json.loads(json.dumps(inp))
                    out = json.loads(json.dumps(p(inp_copy)))
                    task_answers.append({
                        "input": inp,
                        "expected_output": example.get('output'),
                        "predicted_output": out
                    })
                except Exception as e:
                    task_answers.append({
                        "input": inp,
                        "expected_output": example.get('output'),
                        "error": str(e)
                    })
            
            results[task_id] = task_answers
        except Exception as e:
            print(f"Task {task_id}: {e}")

    os.makedirs(os.path.dirname(os.path.abspath(output_file)), exist_ok=True)
    with open(output_file, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"Saved: {output_file}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--solutions-dir", required=True)
    parser.add_argument("--tasks-dir", required=True)
    parser.add_argument("--output-file", required=True)
    
    args = parser.parse_args()
    run_predictions(args.solutions_dir, args.tasks_dir, args.output_file)
