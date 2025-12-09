#!/usr/bin/env python3

import sys
import json
from pathlib import Path
from typing import Optional, List, Dict, Any

PROJECT_RUNS_DIR = Path(__file__).resolve().parents[1]
if str(PROJECT_RUNS_DIR) not in sys.path:
    sys.path.append(str(PROJECT_RUNS_DIR))

from .setup import initialize_service_client


def get_training_run_details(service_client, training_run_id: str) -> Dict[str, Any]:
    rest_client = service_client.create_rest_client()
    
    try:
        training_run = rest_client.get_training_run(training_run_id).result()
        
        details = {
            "training_run_id": training_run.training_run_id,
            "base_model": getattr(training_run, 'base_model', None),
            "is_lora": getattr(training_run, 'is_lora', None),
            "lora_rank": getattr(training_run, 'lora_rank', None),
            "created_at": getattr(training_run, 'created_at', None),
            "updated_at": getattr(training_run, 'updated_at', None),
            "status": getattr(training_run, 'status', None),
        }
        
        try:
            checkpoints = rest_client.list_checkpoints(training_run_id).result()
            details["checkpoints"] = []
            for checkpoint in checkpoints.checkpoints:
                cp_info = {
                    "checkpoint_id": checkpoint.checkpoint_id,
                    "tinker_path": checkpoint.tinker_path,
                    "created_at": getattr(checkpoint, 'created_at', None),
                    "size_bytes": getattr(checkpoint, 'size_bytes', None),
                }
                details["checkpoints"].append(cp_info)
            details["num_checkpoints"] = len(details["checkpoints"])
        except Exception as e:
            details["checkpoints_error"] = str(e)
            details["num_checkpoints"] = 0
        
        return details
    except Exception as e:
        return {"error": str(e), "training_run_id": training_run_id}


def list_all_training_runs(service_client, limit: int = 100, prefix: Optional[str] = None) -> List[Dict[str, Any]]:
    rest_client = service_client.create_rest_client()
    
    all_runs = []
    offset = 0
    
    while True:
        try:
            response = rest_client.list_training_runs(limit=limit, offset=offset).result()
            runs = response.training_runs
            
            if not runs:
                break
            
            for run in runs:
                run_id = run.training_run_id
                if prefix and not run_id.startswith(prefix):
                    continue
                
                run_info = {
                    "training_run_id": run_id,
                    "base_model": getattr(run, 'base_model', None),
                    "is_lora": getattr(run, 'is_lora', None),
                    "lora_rank": getattr(run, 'lora_rank', None),
                    "created_at": getattr(run, 'created_at', None),
                }
                all_runs.append(run_info)
            
            if len(runs) < limit:
                break
            
            offset += limit
            
        except Exception as e:
            print(f"Error listing runs: {e}")
            break
    
    return all_runs


def get_training_runs_by_prefix(service_client, prefix: str) -> List[Dict[str, Any]]:
    print(f"Searching for training runs with prefix: {prefix}")
    
    all_runs = list_all_training_runs(service_client, limit=100, prefix=prefix)
    
    print(f"Found {len(all_runs)} training runs with prefix '{prefix}'")
    
    detailed_runs = []
    for i, run_info in enumerate(all_runs, 1):
        run_id = run_info["training_run_id"]
        print(f"\n[{i}/{len(all_runs)}] Fetching details for: {run_id}")
        
        details = get_training_run_details(service_client, run_id)
        detailed_runs.append(details)
        
        if "error" not in details:
            print(f"  Base Model: {details.get('base_model', 'N/A')}")
            print(f"  LoRA: {details.get('is_lora', 'N/A')}, Rank: {details.get('lora_rank', 'N/A')}")
            print(f"  Checkpoints: {details.get('num_checkpoints', 0)}")
        else:
            print(f"  Error: {details['error']}")
    
    return detailed_runs


def main():
    import argparse
    
    parser = argparse.ArgumentParser(description="Get training run details from Tinker API")
    parser.add_argument("--train_id", type=str, help="Specific training run ID")
    parser.add_argument("--prefix", type=str, help="Prefix to search for (e.g., '99459f6e-c15a-5616-a784-120e0451f277:train:')")
    parser.add_argument("--list_all", action="store_true", help="List all training runs")
    parser.add_argument("--output", type=str, help="Output JSON file")
    
    args = parser.parse_args()
    
    service_client = initialize_service_client()
    
    if args.train_id:
        print(f"Fetching details for training run: {args.train_id}")
        details = get_training_run_details(service_client, args.train_id)
        results = [details]
        
    elif args.prefix:
        results = get_training_runs_by_prefix(service_client, args.prefix)
        
    elif args.list_all:
        print("Listing all training runs...")
        results = list_all_training_runs(service_client, limit=100)
        print(f"\nFound {len(results)} total training runs")
        
    else:
        parser.print_help()
        return
    
    if args.output:
        with open(args.output, 'w') as f:
            json.dump(results, f, indent=2, default=str)
        print(f"\nSaved results to: {args.output}")
    else:
        print("\n" + "="*60)
        print("Results:")
        print("="*60)
        print(json.dumps(results, indent=2, default=str))
    
    return results


if __name__ == "__main__":
    main()
