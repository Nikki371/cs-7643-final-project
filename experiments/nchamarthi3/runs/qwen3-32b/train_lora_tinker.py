#!/usr/bin/env python3

import sys
from pathlib import Path
from typing import Optional

PROJECT_RUNS_DIR = Path(__file__).resolve().parents[1]
if str(PROJECT_RUNS_DIR) not in sys.path:
    sys.path.append(str(PROJECT_RUNS_DIR))

from tinker import (
    initialize_service_client,
    get_recommended_model,
    load_arc_tasks,
    create_datum_list,
    split_tasks,
    get_tokenizer_for_model,
    train_with_tinker,
)


def main(
    task_dir: Optional[str] = None,
    base_model: Optional[str] = None,
    rank: int = 32,
    learning_rate: float = 1e-4,
    num_steps: int = 100,
    train_ratio: float = 0.8,
    seed: int = 42,
    output_dir: str = "experiments/qwen3-32b",
    solutions_dir: Optional[str] = None
):
    service_client = initialize_service_client()
    
    if base_model is None:
        base_model = get_recommended_model(service_client, preferred_model="Qwen/Qwen3-32B")
    print(f"model: {base_model}")
    
    tasks = load_arc_tasks(task_dir=task_dir)
    if not tasks:
        raise ValueError("No tasks found")
    
    train_tasks, val_tasks = split_tasks(tasks, train_ratio=train_ratio, seed=seed)
    
    temp_training_client = service_client.create_lora_training_client(
        base_model=base_model,
        rank=rank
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
        output_dir=output_dir,
        seed=seed
    )
    
    print(f"done: train={results.get('final_train_loss', 0):.4f}, val={results.get('final_val_loss', 0):.4f}")
    
    return results


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser()
    parser.add_argument("--task_dir", type=str, default=None)
    parser.add_argument("--base_model", type=str, default="Qwen/Qwen3-32B")
    parser.add_argument("--rank", type=int, default=32)
    parser.add_argument("--learning_rate", type=float, default=1e-4)
    parser.add_argument("--num_steps", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output_dir", type=str, default="experiments/qwen3-32b")
    parser.add_argument("--solutions_dir", type=str, default=None)
    
    args = parser.parse_args()
    
    main(
        task_dir=args.task_dir,
        base_model=args.base_model,
        rank=args.rank,
        learning_rate=args.learning_rate,
        num_steps=args.num_steps,
        seed=args.seed,
        output_dir=args.output_dir,
        solutions_dir=args.solutions_dir
    )
