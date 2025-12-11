#!/usr/bin/env python3

import json
from pathlib import Path

def extract_patterns():
    base_dir = Path("experiments/nchamarthi3/runs/qwen3-32b/benchmarks/base_model")
    patterns = {}
    
    for task_file in sorted(base_dir.glob("task*.json")):
        data = json.load(task_file.open())
        task_id = data["task_results"][0]["task_id"]
        pattern = data["task_results"][0]["pattern_description"]
        patterns[task_id] = pattern
        print(f"Extracted pattern for task {task_id}")
    
    output_file = Path("experiments/nchamarthi3/data/code_generation/patterns.json")
    output_file.parent.mkdir(parents=True, exist_ok=True)
    output_file.write_text(json.dumps(patterns, indent=2))
    print(f"\nTotal: {len(patterns)} pattern descriptions saved to {output_file}")
    
    return patterns

if __name__ == "__main__":
    extract_patterns()
