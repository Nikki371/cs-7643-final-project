#!/usr/bin/env python3

import sys
from pathlib import Path

PROJECT_RUNS_DIR = Path(__file__).resolve().parents[2]
if str(PROJECT_RUNS_DIR) not in sys.path:
    sys.path.append(str(PROJECT_RUNS_DIR))

from tinker import (
    initialize_service_client,
    get_recommended_model,
    get_tokenizer_for_model,
    train_with_tinker,
)
from data_preparation.load_dataset import load_dataset_for_training


def main(
    data_dir: str = "experiments/nchamarthi3/data/code_generation",
    base_model: str = None,
    rank: int = 32,
    learning_rate: float = 1e-4,
    num_steps: int = 100,
    seed: int = 42,
    output_dir: str = "experiments/nchamarthi3/runs/qwen3-32b/code_generation"
):
    service_client = initialize_service_client()
    
    if base_model is None:
        base_model = get_recommended_model(service_client, preferred_model="Qwen/Qwen3-32B")
    print(f"model: {base_model}")
    
    temp_training_client = service_client.create_lora_training_client(
        base_model=base_model,
        rank=rank
    )
    try:
        tokenizer = temp_training_client.get_tokenizer()
    except:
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
    
    print(f"data: {len(train_data)} train, {len(val_data)} val")
    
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
    parser.add_argument("--data_dir", type=str, default="experiments/nchamarthi3/data/code_generation")
    parser.add_argument("--base_model", type=str, default=None)
    parser.add_argument("--rank", type=int, default=32)
    parser.add_argument("--learning_rate", type=float, default=1e-4)
    parser.add_argument("--num_steps", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output_dir", type=str, default="experiments/nchamarthi3/runs/qwen3-32b/code_generation")
    
    args = parser.parse_args()
    
    main(
        data_dir=args.data_dir,
        base_model=args.base_model,
        rank=args.rank,
        learning_rate=args.learning_rate,
        num_steps=args.num_steps,
        seed=args.seed,
        output_dir=args.output_dir
    )
