#!/usr/bin/env python3

import json
from pathlib import Path
from typing import List, Dict, Any, Tuple, Optional, TYPE_CHECKING

if TYPE_CHECKING:
    from tinker import types


def grid_to_text(grid: List[List[int]]) -> str:
    rows = []
    for row in grid:
        row_str = " ".join(str(cell) for cell in row)
        rows.append(row_str)
    return "\n".join(rows)


def grid_to_python_repr(grid: List[List[int]]) -> str:
    return str(grid).replace("], [", "],\n[")


def create_training_prompt(
    task: Dict[str, Any], 
    example_idx: int = 0,
    solution_code: Optional[str] = None
) -> Tuple[str, str]:
    train_examples = task.get("train", [])
    if example_idx >= len(train_examples):
        example_idx = 0
    
    example = train_examples[example_idx]
    context_examples = [ex for i, ex in enumerate(train_examples) if i != example_idx]
    
    prompt_parts = []
    prompt_parts.append("ARC-AGI Task: Given input-output examples, write ONLY Python code (no comments, no prose). Implement function `p(g)` that takes a 2D grid `g` and returns the transformed grid.")
    prompt_parts.append("")
    prompt_parts.append("Use the examples to infer the transformation.")
    prompt_parts.append("")
    
    if context_examples:
        prompt_parts.append("Examples:")
        for i, ex in enumerate(context_examples[:3], 1):
            prompt_parts.append(f"Example {i}:")
            prompt_parts.append(f"Input grid:\n{grid_to_python_repr(ex['input'])}")
            prompt_parts.append(f"Output grid:\n{grid_to_python_repr(ex['output'])}")
            prompt_parts.append("")
    
    prompt_parts.append("Test case:")
    prompt_parts.append(f"Input grid:\n{grid_to_python_repr(example['input'])}")
    prompt_parts.append("")
    prompt_parts.append("Complete the function starting from:")
    prompt_parts.append("def p(g):")
    
    input_prompt = "\n".join(prompt_parts)
    
    if solution_code:
        if "def p(" not in solution_code:
            if "def solve(" in solution_code:
                solution_code = solution_code.replace("def solve(", "def p(")
            else:
                solution_code = f"def p(g):\n    {solution_code}"
        target_output = solution_code
    else:
        target_output_grid = grid_to_python_repr(example['output'])
        target_output = f"def p(g):\n    return {target_output_grid}"
    
    return input_prompt, target_output


def create_inference_prompt(task: Dict[str, Any]) -> str:
    train_examples = task.get("train", [])
    
    prompt_parts = []
    prompt_parts.append("ARC-AGI Task: Given input-output examples, write ONLY the Python function `solve(g)` that takes a 2D grid `g` and returns the transformed grid. Return code only, no analysis.")
    prompt_parts.append("")
    prompt_parts.append("The function should implement the pattern shown in the examples below.")
    prompt_parts.append("")
    
    if train_examples:
        prompt_parts.append("Examples:")
        for i, ex in enumerate(train_examples[:3], 1):
            prompt_parts.append(f"Example {i}:")
            prompt_parts.append(f"Input grid:\n{grid_to_python_repr(ex['input'])}")
            prompt_parts.append(f"Output grid:\n{grid_to_python_repr(ex['output'])}")
            prompt_parts.append("")
    
    if "test" in task and len(task["test"]) > 0:
        test_input = task["test"][0]["input"]
        prompt_parts.append("Test case:")
        prompt_parts.append(f"Input grid:\n{grid_to_python_repr(test_input)}")
        prompt_parts.append("")
    
    prompt_parts.append("Write ONLY the Python function:")
    prompt_parts.append("")
    
    return "\n".join(prompt_parts)


def load_arc_tasks(task_dir: Optional[str] = None, task_ids: Optional[List[str]] = None) -> List[Dict[str, Any]]:
    if task_dir is None:
        project_root = Path(__file__).parent.parent.parent.parent
        task_dir = project_root / "datasets" / "small_20" / "tasks"
    
    task_dir = Path(task_dir)
    tasks = []
    
    if task_ids is None:
        task_files = sorted(task_dir.glob("task*.json"))
    else:
        task_files = [task_dir / f"task{task_id}.json" for task_id in task_ids]
    
    for task_file in task_files:
        if not task_file.exists():
            continue
        
        try:
            with open(task_file, 'r') as f:
                task = json.load(f)
                task_id = task_file.stem.replace("task", "")
                task["task_id"] = task_id
                tasks.append(task)
        except Exception as e:
            continue
    
    return tasks


def create_datum_from_task(
    task: Dict[str, Any], 
    tokenizer, 
    example_idx: int = 0,
    solution_code: Optional[str] = None
):
    from tinker import types
    input_prompt, target_output = create_training_prompt(task, example_idx, solution_code)
    
    input_tokens = tokenizer.encode(input_prompt, add_special_tokens=True)
    target_tokens = tokenizer.encode(target_output, add_special_tokens=False)
    
    input_tokens = [int(x) for x in input_tokens]
    target_tokens = [int(x) for x in target_tokens]
    
    full_sequence = input_tokens + target_tokens
    model_input_tokens = full_sequence[:-1]
    target_tokens_shifted = full_sequence[1:]
    
    weights = [0] * len(input_tokens) + [1] * len(target_tokens)
    weights_shifted = weights[1:]
    
    model_input = types.ModelInput.from_ints(model_input_tokens)
    
    target_list = [int(x) for x in target_tokens_shifted]
    weights_list = [int(x) for x in weights_shifted]
    
    datum = types.Datum(
        model_input=model_input,
        loss_fn_inputs={
            "target_tokens": target_list,
            "weights": weights_list
        }
    )
    
    return datum


def create_datum_list(
    tasks: List[Dict[str, Any]], 
    tokenizer, 
    max_examples_per_task: int = 5,
    solutions_dir: Optional[str] = None
):
    from tinker import types
    datum_list = []
    
    def load_solution(task_id: str) -> Optional[str]:
        if solutions_dir is None:
            return None
        solution_file = Path(solutions_dir) / f"task{task_id}.py"
        if solution_file.exists():
            try:
                with open(solution_file, 'r') as f:
                    code = f.read().strip()
                    if "def p(" in code or "p = " in code:
                        return code
                    if "def solve(" in code:
                        return code.replace("def solve(", "def p(")
            except:
                pass
        return None
    
    for task in tasks:
        train_examples = task.get("train", [])
        num_examples = min(len(train_examples), max_examples_per_task)
        task_id = task.get("task_id", "unknown")
        
        solution_code = load_solution(task_id)
        
        for i in range(num_examples):
            try:
                datum = create_datum_from_task(
                    task, tokenizer, example_idx=i, solution_code=solution_code
                )
                datum_list.append(datum)
            except:
                continue
    
    return datum_list


def split_tasks(tasks: List[Dict[str, Any]], train_ratio: float = 0.8, seed: int = 42) -> Tuple[List[Dict], List[Dict]]:
    import random
    
    random.seed(seed)
    shuffled_tasks = tasks.copy()
    random.shuffle(shuffled_tasks)
    
    split_idx = int(len(shuffled_tasks) * train_ratio)
    train_tasks = shuffled_tasks[:split_idx]
    val_tasks = shuffled_tasks[split_idx:]
    
    return train_tasks, val_tasks
