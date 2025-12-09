#!/usr/bin/env python3

from typing import Dict, Any, Tuple
from tinker.data_formatter import grid_to_python_repr
from utils.solution_utils import execute_solution


def create_inference_prompt_for_task(task: Dict[str, Any]) -> str:
    train_examples = task.get("train", [])
    
    prompt_parts = []
    prompt_parts.append("ARC-AGI Task: Given input-output examples, write ONLY Python code (no comments, no prose). Implement function `p(g)` that takes a 2D grid `g` and returns the transformed grid.")
    prompt_parts.append("")
    prompt_parts.append("Use the examples to infer the transformation.")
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
    
    prompt_parts.append("Complete the function starting from:")
    prompt_parts.append("def p(g):")
    
    return "\n".join(prompt_parts)


def test_solution_on_task(solution_code: str, task: Dict[str, Any]) -> Tuple[bool, int, str]:
    try:
        p = execute_solution(solution_code)
        if p is None:
            return False, 0, "Function 'p' or 'solve' not found"
        
        for example in task.get('train', []):
            try:
                result = p(example['input'])
                if result != example['output']:
                    return False, 0, f"Failed on train example"
            except Exception as e:
                return False, 0, f"Error on train example: {str(e)}"
        
        for example in task.get('test', []):
            try:
                result = p(example['input'])
                if result != example['output']:
                    return False, 0, f"Failed on test example"
            except Exception as e:
                return False, 0, f"Error on test example: {str(e)}"
        
        code_length = len(solution_code.encode('utf-8'))
        score = max(1, 2500 - code_length)
        return True, score, None
        
    except Exception as e:
        return False, 0, f"Execution error: {str(e)}"
