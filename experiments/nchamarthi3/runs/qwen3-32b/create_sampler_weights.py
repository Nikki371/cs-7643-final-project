#!/usr/bin/env python3

import json
import sys
from pathlib import Path

PROJECT_RUNS_DIR = Path(__file__).resolve().parents[2]
if str(PROJECT_RUNS_DIR) not in sys.path:
    sys.path.append(str(PROJECT_RUNS_DIR))

from tinker import initialize_service_client

def create_sampler_weights(
    checkpoint_paths: dict,
    output_file: str = "sampler_paths_improved.json"
):
    service_client = initialize_service_client()
    sampler_paths = {}
    
    for rank, checkpoint_path in checkpoint_paths.items():
        print(f"rank {rank}: {checkpoint_path}")
        
        try:
            print(f"  loading state from: {checkpoint_path}")
            training_client = service_client.create_training_client_from_state(checkpoint_path)
            
            sampler_name = f"sampler_rank_{rank}_seed_44_improved"
            print(f"  saving: {sampler_name}")
            
            save_future = training_client.save_weights_for_sampler(name=sampler_name)
            result = save_future.result()
            
            sampler_path = result.path
            print(f"  saved: {sampler_path}")
            
            sampler_paths[rank] = sampler_path
            
            if hasattr(training_client, 'close'):
                training_client.close()
                
        except Exception as e:
            print(f"  error: {e}")
            import traceback
            traceback.print_exc()
            continue
    
    output_path = Path(output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_path, 'w') as f:
        json.dump(sampler_paths, f, indent=2)
    
    print(f"\nsaved paths: {output_file}")
    return sampler_paths


if __name__ == "__main__":
    checkpoint_paths = {
        "16": "tinker://6407b041-e56a-5078-a332-8de4330737c8:train:1/weights/checkpoint_step_100_rank_16",
        "32": "tinker://a2cd1988-bb23-5964-bd88-c83a3d3da122:train:1/weights/checkpoint_step_100_rank_32",
        "64": "tinker://ec75f7cc-10e8-5587-beb6-c73163112f82:train:1/weights/checkpoint_step_100_rank_64",
        "128": "tinker://1ce10629-016e-531e-a0c6-b81783e1dc10:train:1/weights/checkpoint_step_100_rank_128"
    }
    
    sampler_paths = create_sampler_weights(
        checkpoint_paths,
        output_file="experiments/nchamarthi3/runs/qwen3-32b/sampler_paths_improved.json"
    )
    
    print("\nsampler paths:")
    for rank, path in sampler_paths.items():
        print(f"  rank {rank}: {path}")
