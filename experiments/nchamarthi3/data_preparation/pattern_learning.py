#!/usr/bin/env python3

import json
from pathlib import Path
from typing import List, Dict, Any, Tuple, Optional
import random


def grid_to_python_repr(grid: List[List[int]]) -> str:
    return str(grid).replace("], [", "],\n[")


def extract_pattern_features(input_grid: List[List[int]], output_grid: List[List[int]]) -> Dict[str, Any]:
    in_h, in_w = len(input_grid), len(input_grid[0]) if input_grid else 0
    out_h, out_w = len(output_grid), len(output_grid[0]) if output_grid else 0
    
    in_colors = set()
    out_colors = set()
    for row in input_grid:
        in_colors.update(row)
    for row in output_grid:
        out_colors.update(row)
    
    return {
        "input_shape": (in_h, in_w),
        "output_shape": (out_h, out_w),
        "shape_changed": (in_h, in_w) != (out_h, out_w),
        "input_colors": sorted(in_colors),
        "output_colors": sorted(out_colors),
        "color_mapping": len(in_colors) == len(out_colors),
        "size_ratio": (out_h * out_w) / (in_h * in_w) if (in_h * in_w) > 0 else 1.0
    }


class PatternLearningFormatter:
    def __init__(
        self,
        use_pattern_descriptions: bool = True,
        include_negative_examples: bool = True
    ):
        self.use_pattern_descriptions = use_pattern_descriptions
        self.include_negative_examples = include_negative_examples
    
    def create_pattern_description(self, features: Dict[str, Any]) -> str:
        desc_parts = []
        
        if features["shape_changed"]:
            desc_parts.append(f"Grid size changes from {features['input_shape']} to {features['output_shape']}")
        else:
            desc_parts.append(f"Grid size remains {features['input_shape']}")
        
        if features["color_mapping"]:
            desc_parts.append(f"Color mapping: {len(features['input_colors'])} colors")
        
        if features["size_ratio"] != 1.0:
            if features["size_ratio"] > 1.0:
                desc_parts.append(f"Grid expands by {features['size_ratio']:.2f}x")
            else:
                desc_parts.append(f"Grid shrinks by {1/features['size_ratio']:.2f}x")
        
        return ". ".join(desc_parts) + "."
    
    def create_prompt(
        self,
        input_grid: List[List[int]],
        output_grid: List[List[int]],
        context_examples: Optional[List[Dict[str, Any]]] = None,
        is_negative: bool = False
    ) -> Tuple[str, str]:
        features = extract_pattern_features(input_grid, output_grid)
        
        prompt_parts = []
        prompt_parts.append("ARC-AGI Pattern Learning: Predict the output grid from the input grid.")
        prompt_parts.append("")
        
        if self.use_pattern_descriptions:
            pattern_desc = self.create_pattern_description(features)
            prompt_parts.append(f"Pattern: {pattern_desc}")
            prompt_parts.append("")
        
        if context_examples:
            prompt_parts.append("Similar examples:")
            for i, ex in enumerate(context_examples[:2], 1):
                prompt_parts.append(f"Example {i}:")
                prompt_parts.append(f"Input:\n{grid_to_python_repr(ex['input'])}")
                prompt_parts.append(f"Output:\n{grid_to_python_repr(ex['output'])}")
                prompt_parts.append("")
        
        prompt_parts.append("Input grid:")
        prompt_parts.append(grid_to_python_repr(input_grid))
        prompt_parts.append("")
        prompt_parts.append("Output grid:")
        
        input_prompt = "\n".join(prompt_parts)
        
        if is_negative:
            wrong_output = self._generate_wrong_output(input_grid, output_grid)
            target_output = grid_to_python_repr(wrong_output)
        else:
            target_output = grid_to_python_repr(output_grid)
        
        return input_prompt, target_output
    
    def _generate_wrong_output(self, input_grid: List[List[int]], correct_output: List[List[int]]) -> List[List[int]]:
        h, w = len(correct_output), len(correct_output[0]) if correct_output else 0
        
        wrong = [[0] * w for _ in range(h)]
        for i in range(h):
            for j in range(w):
                if i < len(input_grid) and j < len(input_grid[0]):
                    wrong[i][j] = input_grid[i][j]
                else:
                    wrong[i][j] = random.randint(0, 9)
        
        return wrong
    
    def create_training_examples(
        self,
        task: Dict[str, Any],
        use_arc_gen: bool = True
    ) -> List[Dict[str, Any]]:
        examples = []
        train_examples = task.get("train", [])
        
        for i, ex in enumerate(train_examples):
            context = [e for j, e in enumerate(train_examples) if j != i]
            
            prompt, target = self.create_prompt(
                ex['input'],
                ex['output'],
                context_examples=context[:2] if context else None,
                is_negative=False
            )
            
            examples.append({
                "input": prompt,
                "output": target,
                "task_id": task.get("task_id", "unknown"),
                "example_idx": i,
                "source": "train",
                "is_negative": False
            })
            
            if self.include_negative_examples and random.random() < 0.3:
                prompt_neg, target_neg = self.create_prompt(
                    ex['input'],
                    ex['output'],
                    context_examples=None,
                    is_negative=True
                )
                examples.append({
                    "input": prompt_neg,
                    "output": target_neg,
                    "task_id": task.get("task_id", "unknown"),
                    "example_idx": f"{i}_negative",
                    "source": "train",
                    "is_negative": True
                })
        
        if use_arc_gen:
            arc_gen = task.get("arc-gen", [])
            for i, ex in enumerate(arc_gen[:20]):
                prompt, target = self.create_prompt(
                    ex['input'],
                    ex['output'],
                    context_examples=None,
                    is_negative=False
                )
                examples.append({
                    "input": prompt,
                    "output": target,
                    "task_id": task.get("task_id", "unknown"),
                    "example_idx": f"arc_gen_{i}",
                    "source": "arc_gen",
                    "is_negative": False
                })
        
        return examples


def create_pattern_learning_dataset(
    tasks: List[Dict[str, Any]],
    use_pattern_descriptions: bool = True,
    include_negative_examples: bool = True,
    include_arc_gen: bool = True
) -> List[Dict[str, Any]]:
    formatter = PatternLearningFormatter(
        use_pattern_descriptions=use_pattern_descriptions,
        include_negative_examples=include_negative_examples
    )
    
    all_examples = []
    
    for task in tasks:
        examples = formatter.create_training_examples(
            task,
            use_arc_gen=include_arc_gen
        )
        all_examples.extend(examples)
    
    return all_examples


def prepare_pattern_learning_data(
    task_dir: str,
    output_dir: str = "experiments/data/pattern_learning",
    train_ratio: float = 0.8,
    seed: int = 42,
    use_pattern_descriptions: bool = True,
    include_negative_examples: bool = True,
    include_arc_gen: bool = True
) -> Dict[str, Any]:
    import json
    import sys
    from pathlib import Path
    
    tinker_path = Path(__file__).parent.parent / "tinker"
    if str(tinker_path) not in sys.path:
        sys.path.insert(0, str(tinker_path))
    from data_formatter import load_arc_tasks, split_tasks
    
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    tasks = load_arc_tasks(task_dir=task_dir)
    train_tasks, val_tasks = split_tasks(tasks, train_ratio=train_ratio, seed=seed)
    
    train_examples = create_pattern_learning_dataset(
        train_tasks,
        use_pattern_descriptions=use_pattern_descriptions,
        include_negative_examples=include_negative_examples,
        include_arc_gen=include_arc_gen
    )
    
    val_examples = create_pattern_learning_dataset(
        val_tasks,
        use_pattern_descriptions=use_pattern_descriptions,
        include_negative_examples=False,
        include_arc_gen=False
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
    
    num_negative = sum(1 for ex in train_examples if ex.get("is_negative", False))
    num_arc_gen = sum(1 for ex in train_examples if ex.get("source") == "arc_gen")
    
    metadata = {
        "approach": "pattern_learning",
        "num_train_examples": len(train_examples),
        "num_val_examples": len(val_examples),
        "num_train_tasks": len(train_tasks),
        "num_val_tasks": len(val_tasks),
        "num_negative_examples": num_negative,
        "num_arc_gen_examples": num_arc_gen,
        "use_pattern_descriptions": use_pattern_descriptions,
        "include_negative_examples": include_negative_examples,
        "include_arc_gen": include_arc_gen
    }
    
    with open(metadata_file, 'w') as f:
        json.dump(metadata, f, indent=2)
    
    print(f"pattern learning: {len(train_examples)} train, {len(val_examples)} val -> {output_path}")
    
    return {
        "train_file": str(train_file),
        "val_file": str(val_file),
        "metadata_file": str(metadata_file),
        "metadata": metadata
    }
