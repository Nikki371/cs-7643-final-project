#!/usr/bin/env python3

import sys
from pathlib import Path
from code_generation import prepare_code_generation_data

def main():
    project_root = Path(__file__).parent.parent.parent.parent
    
    result = prepare_code_generation_data(
        task_dir=str(project_root / "datasets/small_20/tasks"),
        solutions_dir=str(project_root / "experiments/nchamarthi3/runs/kaggle-1st-place/solutions"),
        output_dir=str(project_root / "experiments/nchamarthi3/data/code_generation_improved"),
        train_ratio=0.8,
        seed=42,
        use_solutions=True,
        include_arc_gen=True,
        patterns_file=str(project_root / "experiments/nchamarthi3/data/code_generation/patterns.json"),
        use_gemini_solutions=True
    )
    
    print("\n=== Data Generation Complete ===")
    print(f"Output: {result['metadata']['num_train_examples']} train, {result['metadata']['num_val_examples']} val")
    print(f"Train tasks: {result['metadata']['num_train_tasks']}")
    print(f"Val tasks: {result['metadata']['num_val_tasks']}")
    
    return result

if __name__ == "__main__":
    main()
