#!/usr/bin/env python3

import json
import math
import time
from pathlib import Path
from typing import List, Dict, Any, TYPE_CHECKING

if TYPE_CHECKING:
    import tinker
    from tinker import types


def train_with_tinker(
    service_client,
    base_model: str,
    rank: int,
    train_data: List["types.Datum"],
    val_data: List["types.Datum"],
    learning_rate: float = 1e-4,
    num_steps: int = 100,
    eval_steps: int = 10,
    save_steps: int = 20,
    output_dir: str = "experiments/tinker",
    seed: int = 42,
    batch_size: int = 1,
    grad_accum_steps: int = 1,
    warmup_ratio: float = 0.1,
    decay_style: str = "cosine",
    min_lr_factor: float = 0.1
) -> Dict[str, Any]:
    print(f"train {base_model} rank {rank} steps {num_steps} lr {learning_rate}")
    
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    training_client = service_client.create_lora_training_client(
        base_model=base_model,
        rank=rank
    )
    
    train_losses = []
    val_losses = []
    step_times = []
    
    start_time = time.time()
    total_steps = num_steps
    warmup_steps = max(1, int(total_steps * warmup_ratio)) if warmup_ratio > 0 else 0
    min_lr = max(1e-8, learning_rate * min_lr_factor)
    
    def current_lr(step_idx: int) -> float:
        if warmup_steps and step_idx < warmup_steps:
            return learning_rate * float(step_idx + 1) / float(warmup_steps)
        after = step_idx - warmup_steps
        remain = max(1, total_steps - warmup_steps)
        frac = min(1.0, max(0.0, float(after) / float(remain)))
        if decay_style == "linear":
            return learning_rate - (learning_rate - min_lr) * frac
        if decay_style == "cosine":
            return min_lr + 0.5 * (learning_rate - min_lr) * (1.0 + math.cos(math.pi * frac))
        return learning_rate
    
    from tinker import types
    
    for step in range(total_steps):
        step_start = time.time()
        lr_now = current_lr(step)
        accum_loss = 0.0
        accum_batches = 0
        
        for acc_step in range(max(1, grad_accum_steps)):
            global_idx = step * max(1, grad_accum_steps) + acc_step
            batch_indices = [
                (global_idx * batch_size + i) % len(train_data)
                for i in range(batch_size)
            ]
            batch = [train_data[idx] for idx in batch_indices]
            if not batch:
                batch = [train_data[0]]
            
            try:
                fwd_bwd_future = training_client.forward_backward(batch, loss_fn="cross_entropy")
                fwd_bwd_result = fwd_bwd_future.result()
                loss = fwd_bwd_result.metrics.get('loss:sum', 0.0)
                accum_loss += loss
                accum_batches += 1
            except Exception as e:
                print(f"step {step+1} fwd/bwd err {e}")
                continue
        
        try:
            optim_future = training_client.optim_step(
                types.AdamParams(learning_rate=lr_now)
            )
            optim_future.result()
        except Exception as e:
            print(f"step {step+1} optim err {e}")
            continue
        
        avg_loss = accum_loss / accum_batches if accum_batches else 0.0
        train_losses.append(avg_loss)
        
        step_time = time.time() - step_start
        step_times.append(step_time)
        
        if (step + 1) % 10 == 0:
            window = train_losses[-10:]
            print(f"step {step+1}/{total_steps} loss {avg_loss:.4f} avg {sum(window)/len(window):.4f} lr {lr_now:.2e}")
        
        if (step + 1) % eval_steps == 0 and val_data:
            val_loss = evaluate_model(training_client, val_data[:20])
            val_losses.append({
                "step": step + 1,
                "loss": val_loss
            })
            print(f"val {val_loss:.4f} at {step+1}")
        
        if (step + 1) % save_steps == 0:
            checkpoint_name = f"checkpoint_step_{step+1}_rank_{rank}"
            try:
                save_result = training_client.save_state(name=checkpoint_name)
                checkpoint_path = save_result.result().path
            except:
                pass
    
    total_time = time.time() - start_time
    
    final_val_loss = None
    if val_data:
        final_val_loss = evaluate_model(training_client, val_data[:20])
        print(f"final val {final_val_loss:.4f}")
    
    model_name = f"lora_rank_{rank}_steps_{num_steps}"
    model_path = None
    try:
        save_result = training_client.save_weights_and_get_sampling_client(name=model_name)
        if hasattr(save_result, 'path'):
            model_path = save_result.path
        elif hasattr(save_result, 'result'):
            result = save_result.result()
            if hasattr(result, 'path'):
                model_path = result.path
    except Exception as e:
        print(f"Warning: Could not save model weights: {e}")
        pass
    finally:
        try:
            if hasattr(training_client, 'close'):
                training_client.close()
        except:
            pass
    
    if model_path is None:
        model_path = f"tinker://{model_name}"
    
    results = {
        "rank": rank,
        "seed": seed,
        "base_model": base_model,
        "learning_rate": learning_rate,
        "num_steps": num_steps,
        "batch_size": batch_size,
        "grad_accum_steps": grad_accum_steps,
        "warmup_ratio": warmup_ratio,
        "decay_style": decay_style,
        "min_lr_factor": min_lr_factor,
        "train_losses": train_losses,
        "val_losses": val_losses,
        "final_train_loss": train_losses[-1] if train_losses else None,
        "final_val_loss": final_val_loss,
        "total_time": total_time,
        "avg_step_time": sum(step_times) / len(step_times) if step_times else None,
        "model_name": model_name,
        "model_path": model_path
    }
    
    results_file = output_path / f"results_rank_{rank}_seed_{seed}.json"
    with open(results_file, 'w') as f:
        json.dump(results, f, indent=2)
    
    return results


def evaluate_model(training_client, val_data) -> float:
    from tinker import types
    if not val_data:
        return 0.0
    
    losses = []
    for datum in val_data[:10]:
        try:
            fwd_bwd_future = training_client.forward_backward([datum], loss_fn="cross_entropy")
            fwd_bwd_result = fwd_bwd_future.result()
            loss = fwd_bwd_result.metrics.get('loss:sum', 0.0)
            losses.append(loss)
        except:
            continue
    
    return sum(losses) / len(losses) if losses else 0.0
