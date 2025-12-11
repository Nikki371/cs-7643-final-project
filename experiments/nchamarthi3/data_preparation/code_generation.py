#!/usr/bin/env python3

import json
from pathlib import Path
from typing import List, Dict, Any, Tuple, Optional
import random


def grid_to_python_repr(grid: List[List[int]]) -> str:
    return str(grid).replace("], [", "],\n[")


def normalize_solution_code(code: str) -> str:
    code = code.strip()
    
    if "def p(" in code:
        return code
    
    if "def solve(" in code:
        return code.replace("def solve(", "def p(")
    
    if code.startswith("p=") or code.startswith("p ="):
        lambda_expr = code.split("=", 1)[1].strip()
        if lambda_expr.startswith("lambda"):
            lambda_parts = lambda_expr.split(":", 1)
            if len(lambda_parts) == 2:
                lambda_params = lambda_parts[0].replace("lambda", "").strip()
                lambda_body = lambda_parts[1].strip()
                
                if lambda_params.startswith("*"):
                    return f"def p(g):\n    return ({lambda_expr})(*g)"
                elif lambda_params == "g":
                    return f"def p(g):\n    return {lambda_body}"
                else:
                    return f"def p(g):\n    return ({lambda_expr})(g)"
        
        return f"def p(g):\n    return {lambda_expr}"
    
    return f"def p(g):\n    {code}"


class CodeGenerationFormatter:
    def __init__(
        self,
        use_solutions: bool = True,
        max_few_shot_examples: int = 3,
        include_arc_gen: bool = False,
        patterns_file: Optional[str] = None
    ):
        self.use_solutions = use_solutions
        self.max_few_shot_examples = max_few_shot_examples
        self.include_arc_gen = include_arc_gen
        self.patterns = {}
        
        if patterns_file and Path(patterns_file).exists():
            with open(patterns_file, 'r') as f:
                self.patterns = json.load(f)
            print(f"Loaded {len(self.patterns)} pattern descriptions")
    
    def create_prompt(
        self,
        task: Dict[str, Any],
        example_idx: int = 0,
        solution_code: Optional[str] = None
    ) -> Tuple[str, str]:
        train_examples = task.get("train", [])
        if example_idx >= len(train_examples):
            example_idx = 0
        
        example = train_examples[example_idx]
        context_examples = [ex for i, ex in enumerate(train_examples) if i != example_idx]
        
        return self.create_prompt_for_example(example, context_examples, solution_code)
    
    def create_training_examples(
        self,
        task: Dict[str, Any],
        solution_code: Optional[str] = None,
        use_arc_gen: bool = False
    ) -> List[Dict[str, str]]:
        examples = []
        train_examples = task.get("train", [])
        arc_gen_examples = task.get("arc-gen", []) if use_arc_gen else []
        
        all_examples = train_examples + arc_gen_examples
        task_id = task.get("task_id", "unknown")
        
        for i, example in enumerate(all_examples):
            is_arc_gen = i >= len(train_examples)
            example_idx = i if not is_arc_gen else f"arc_gen_{i - len(train_examples)}"
            
            context_examples = [ex for j, ex in enumerate(all_examples) if j != i]
            
            prompt, target = self.create_prompt_for_example(
                example=example,
                context_examples=context_examples,
                solution_code=solution_code,
                task_id=task_id
            )
            
            examples.append({
                "input": prompt,
                "output": target,
                "task_id": task_id,
                "example_idx": example_idx,
                "source": "arc_gen" if is_arc_gen else "train"
            })
        
        return examples
    
    def create_prompt_for_example(
        self,
        example: Dict[str, Any],
        context_examples: List[Dict[str, Any]],
        solution_code: Optional[str] = None,
        task_id: Optional[str] = None
    ) -> Tuple[str, str]:
        prompt_parts = []
        
        pattern = self.patterns.get(task_id, "") if task_id else ""
        
        if pattern:
            prompt_parts.append("ARC-AGI Task: Implement the Python function `p(g)` based on the identified transformation pattern.")
            prompt_parts.append("")
            prompt_parts.append("Transformation Pattern:")
            prompt_parts.append(pattern)
            prompt_parts.append("")
        else:
            prompt_parts.append("ARC-AGI Task: Given input-output examples, write ONLY Python code (no comments, no prose). Implement function `p(g)` that takes a 2D grid `g` and returns the transformed grid.")
            prompt_parts.append("")
            prompt_parts.append("Use the examples to infer the transformation.")
            prompt_parts.append("")
        
        if context_examples:
            prompt_parts.append("Examples:" if pattern else "Examples:")
            for i, ex in enumerate(context_examples[:self.max_few_shot_examples], 1):
                prompt_parts.append(f"Example {i}:")
                prompt_parts.append(f"Input grid:\n{grid_to_python_repr(ex['input'])}")
                prompt_parts.append(f"Output grid:\n{grid_to_python_repr(ex['output'])}")
                prompt_parts.append("")
        
        prompt_parts.append("Test case:")
        prompt_parts.append(f"Input grid:\n{grid_to_python_repr(example['input'])}")
        prompt_parts.append("")
        prompt_parts.append("Write ONLY Python code (no comments, no prose). Wrap your code in markers:")
        prompt_parts.append("<CODE_START>")
        prompt_parts.append("def p(g):")
        prompt_parts.append("<CODE_END>")
        
        input_prompt = "\n".join(prompt_parts)
        
        if solution_code and self.use_solutions:
            solution_code = normalize_solution_code(solution_code)
            target_output = f"<CODE_START>\n{solution_code}\n<CODE_END>"
        else:
            target_output_grid = grid_to_python_repr(example['output'])
            target_output = f"<CODE_START>\ndef p(g):\n    return {target_output_grid}\n<CODE_END>"
        
        return input_prompt, target_output


def load_solution(task_id: str, solutions_dir: Optional[str], use_gemini: bool = True) -> Optional[str]:
    if use_gemini:
        gemini_dir = Path(__file__).parent.parent / "runs" / "gemini3-pro" / "tasks"
        gemini_file = gemini_dir / f"task{task_id}" / "solution.py"
        
        if gemini_file.exists():
            try:
                code = gemini_file.read_text().strip()
                if not code:
                    pass
                else:
                    if "def solve(" in code:
                        code = code.replace("def solve(", "def p(")
                    return code
            except Exception as e:
                print(f"Warning: Could not load Gemini solution for task{task_id}: {e}")
    
    if solutions_dir is None:
        return None
    solution_file = Path(solutions_dir) / f"task{task_id}.py"
    if solution_file.exists():
        try:
            with open(solution_file, 'r') as f:
                code = f.read().strip()
                if not code:
                    return None
                if "def p(" in code or "p = " in code or code.strip().startswith("p="):
                    return code
                if "def solve(" in code:
                    return code.replace("def solve(", "def p(")
        except Exception:
            pass
    return None


def create_code_generation_dataset(
    tasks: List[Dict[str, Any]],
    solutions_dir: Optional[str] = None,
    use_solutions: bool = True,
    include_arc_gen: bool = True,
    patterns_file: Optional[str] = None,
    use_gemini_solutions: bool = True
) -> List[Dict[str, str]]:
    formatter = CodeGenerationFormatter(
        use_solutions=use_solutions,
        include_arc_gen=include_arc_gen,
        patterns_file=patterns_file
    )
    
    all_examples = []
    
    for task in tasks:
        task_id = task.get("task_id", "unknown")
        solution_code = load_solution(task_id, solutions_dir, use_gemini=use_gemini_solutions) if use_solutions else None
        
        if solution_code is None and use_solutions:
            print(f"Warning: No solution found for task {task_id}")
            continue
        
        examples = formatter.create_training_examples(
            task,
            solution_code=solution_code,
            use_arc_gen=include_arc_gen
        )
        
        all_examples.extend(examples)
    
    return all_examples


def prepare_code_generation_data(
    task_dir: str,
    solutions_dir: Optional[str] = None,
    output_dir: str = "experiments/nchamarthi3/data/code_generation",
    train_ratio: float = 0.8,
    seed: int = 42,
    use_solutions: bool = True,
    include_arc_gen: bool = True,
    patterns_file: Optional[str] = None,
    use_gemini_solutions: bool = True
) -> Dict[str, Any]:
    import json
    import random
    from pathlib import Path
    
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
    
    def split_tasks(tasks: List[Dict[str, Any]], train_ratio: float = 0.8, seed: int = 42) -> Tuple[List[Dict], List[Dict]]:
        random.seed(seed)
        shuffled_tasks = tasks.copy()
        random.shuffle(shuffled_tasks)
        
        split_idx = int(len(shuffled_tasks) * train_ratio)
        train_tasks = shuffled_tasks[:split_idx]
        val_tasks = shuffled_tasks[split_idx:]
        
        return train_tasks, val_tasks
    
    if solutions_dir is None:
        solutions_dir = str(Path(__file__).parent.parent.parent / "runs" / "kaggle-1st-place" / "solutions")
    
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    tasks = load_arc_tasks(task_dir=task_dir)
    train_tasks, val_tasks = split_tasks(tasks, train_ratio=train_ratio, seed=seed)
    
    train_examples = create_code_generation_dataset(
        train_tasks,
        solutions_dir=solutions_dir,
        use_solutions=use_solutions,
        include_arc_gen=include_arc_gen,
        patterns_file=patterns_file,
        use_gemini_solutions=use_gemini_solutions
    )
    
    val_examples = create_code_generation_dataset(
        val_tasks,
        solutions_dir=None,
        use_solutions=False,
        include_arc_gen=False,
        patterns_file=patterns_file,
        use_gemini_solutions=False
    )
    
    train_file = output_path / "train.jsonl"
    val_file = output_path / "val.jsonl"
    metadata_file = output_path / "metadata.json"
    
    with open(train_file, 'w') as f:
        for ex in train_examples:
            f.write(json.dumps(ex) + '\n')
    
    with open(val_file, 'w') as f:
        for ex in val_examples:
            f.write(json.dumps(ex) + '\n')
    
    num_train_from_train = sum(1 for ex in train_examples if ex.get("source") == "train")
    num_train_from_arc_gen = sum(1 for ex in train_examples if ex.get("source") == "arc_gen")
    
    metadata = {
        "approach": "code_generation",
        "num_train_examples": len(train_examples),
        "num_val_examples": len(val_examples),
        "num_train_tasks": len(train_tasks),
        "num_val_tasks": len(val_tasks),
        "num_train_from_train": num_train_from_train,
        "num_train_from_arc_gen": num_train_from_arc_gen,
        "use_solutions": use_solutions,
        "include_arc_gen": include_arc_gen,
        "solutions_dir": str(solutions_dir) if solutions_dir else None,
        "note": "Training uses ALL examples from train + arc-gen. Validation uses only train examples for verification."
    }
    
    with open(metadata_file, 'w') as f:
        json.dump(metadata, f, indent=2)
    
    print(f"code gen: {len(train_examples)} train, {len(val_examples)} val -> {output_path}")
    
    return {
        "train_file": str(train_file),
        "val_file": str(val_file),
        "metadata_file": str(metadata_file),
        "metadata": metadata
    }
