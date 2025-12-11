#!/usr/bin/env python3

import sys
import os
import subprocess
import time
from pathlib import Path
from datetime import datetime

PROJECT_RUNS_DIR = Path(__file__).resolve().parents[2]
if str(PROJECT_RUNS_DIR) not in sys.path:
    sys.path.append(str(PROJECT_RUNS_DIR))

SCRIPT_DIR = Path(__file__).resolve().parent

configs = [
    {"lr": 2e-5, "steps": 300, "seed": 42, "rank": 128},
    {"lr": 5e-5, "steps": 200, "seed": 42, "rank": 128},
    {"lr": 1e-4, "steps": 200, "seed": 42, "rank": 128},
    {"lr": 2e-4, "steps": 200, "seed": 42, "rank": 128},
    {"lr": 1e-4, "steps": 300, "seed": 43, "rank": 128},
]

MAX_PARALLEL = 2

def launch_training(config, idx):
    lr = config["lr"]
    steps = config["steps"]
    seed = config["seed"]
    rank = config["rank"]
    
    output_dir = SCRIPT_DIR / "code_generation_rank_sweep" / f"rank_{rank}_seed_{seed}_lr_{lr:.0e}_steps_{steps}"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    data_dir = PROJECT_RUNS_DIR / "data" / "code_generation"
    
    log_file = output_dir / "training.log"
    
    cmd = [
        sys.executable,
        str(SCRIPT_DIR / "train_code_generation.py"),
        "--data_dir", str(data_dir),
        "--rank", str(rank),
        "--learning_rate", str(lr),
        "--num_steps", str(steps),
        "--seed", str(seed),
        "--output_dir", str(output_dir)
    ]
    
    print(f"[{idx+1}/5] Launching: lr={lr:.0e} steps={steps} seed={seed} rank={rank}")
    print(f"  Log: {log_file}")
    
    with open(log_file, 'w') as f:
        f.write(f"Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"Command: {' '.join(cmd)}\n")
        f.write("="*60 + "\n\n")
    
    env = dict(os.environ)
    env['PYTHONUNBUFFERED'] = '1'
    
    proc = subprocess.Popen(
        cmd,
        stdout=open(log_file, 'a'),
        stderr=subprocess.STDOUT,
        cwd=SCRIPT_DIR,
        env=env
    )
    
    return proc, log_file, config

if __name__ == "__main__":
    print("="*60)
    print(f"Training Sweep - {len(configs)} configs, {MAX_PARALLEL} parallel")
    print("="*60)
    
    start_time = time.time()
    active_processes = []
    completed_count = 0
    config_queue = list(enumerate(configs))
    
    while config_queue or active_processes:
        while len(active_processes) < MAX_PARALLEL and config_queue:
            idx, config = config_queue.pop(0)
            proc, log_file, cfg = launch_training(config, idx)
            active_processes.append((idx, proc, log_file, cfg))
            time.sleep(3)
        
        for i in range(len(active_processes) - 1, -1, -1):
            idx, proc, log_file, cfg = active_processes[i]
            ret = proc.poll()
            if ret is not None:
                elapsed = time.time() - start_time
                status = "ok" if ret == 0 else f"error (code {ret})"
                completed_count += 1
                print(f"[{completed_count}/{len(configs)}] Done: lr={cfg['lr']:.0e} steps={cfg['steps']} seed={cfg['seed']} - {status} ({elapsed/60:.1f}m)")
                active_processes.pop(i)
        
        if active_processes or config_queue:
            time.sleep(10)
    
    total_time = time.time() - start_time
    print(f"\nAll jobs complete in {total_time/60:.1f}m")
    print("Results in: code_generation_rank_sweep/")
