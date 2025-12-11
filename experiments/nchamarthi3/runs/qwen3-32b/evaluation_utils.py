#!/usr/bin/env python3

from typing import Dict, Any, Tuple, Optional
from tinker.data_formatter import grid_to_python_repr
from utils.solution_utils import execute_solution


ACT_FRAMEWORK_PROMPT = """You are an ARC-style puzzle solver. Follow the ACT framework:

1) ACT Understanding:
   - Anchors: Identify stable structures/objects (specific colors, corners, largest objects)
   - Clues: Find relationships (e.g., "objects move towards color 8", "patterns repeat every 3 rows")
   - Transforms: Define the operation (e.g., Rotate, Tile, Flood Fill, Sort by Size)

2) Pattern Recognition Checklist:
   - Dimensions: Same size? Multiplied size? (Transformation/Tiling/Upscaling)
   - Values: Non-zero count changes? New values? Value mapping?
   - Regions: Objects? Symmetry? Boundaries?
   - Repeating patterns/cycles (modulo)?
   - Position-dependent (order, first/last)?
   - Conditional rules?
   - Neighbor dependencies?

Be concise. Output only the transformation pattern description."""


def create_pattern_recognition_prompt(task: Dict[str, Any]) -> str:
    train_examples = task.get("train", [])
    
    prompt_parts = []
    prompt_parts.append(ACT_FRAMEWORK_PROMPT)
    prompt_parts.append("")
    prompt_parts.append("Analyze the following input-output examples to identify the transformation pattern:")
    prompt_parts.append("")
    
    if train_examples:
        for i, ex in enumerate(train_examples[:3], 1):
            input_grid = ex['input']
            output_grid = ex['output']
            in_h, in_w = len(input_grid), len(input_grid[0]) if input_grid else 0
            out_h, out_w = len(output_grid), len(output_grid[0]) if output_grid else 0
            
            prompt_parts.append(f"Example {i}:")
            prompt_parts.append(f"Input grid (size: {in_h}x{in_w}):\n{grid_to_python_repr(input_grid)}")
            prompt_parts.append(f"Output grid (size: {out_h}x{out_w}):\n{grid_to_python_repr(output_grid)}")
            prompt_parts.append("")
    
    prompt_parts.append("Describe the transformation pattern using ACT framework:")
    prompt_parts.append("- Anchors:")
    prompt_parts.append("- Clues:")
    prompt_parts.append("- Transforms:")
    prompt_parts.append("- Pattern description:")
    
    return "\n".join(prompt_parts)


def create_code_generation_prompt(task: Dict[str, Any], pattern_description: str) -> str:
    train_examples = task.get("train", [])
    
    prompt_parts = []
    prompt_parts.append("ARC-AGI Task: Implement the Python function `p(g)` based on the identified transformation pattern.")
    prompt_parts.append("")
    prompt_parts.append("Transformation Pattern:")
    prompt_parts.append(pattern_description)
    prompt_parts.append("")
    
    if train_examples:
        prompt_parts.append("Examples (for reference):")
        for i, ex in enumerate(train_examples[:3], 1):
            input_grid = ex['input']
            output_grid = ex['output']
            in_h, in_w = len(input_grid), len(input_grid[0]) if input_grid else 0
            out_h, out_w = len(output_grid), len(output_grid[0]) if output_grid else 0
            
            prompt_parts.append(f"Example {i}:")
            prompt_parts.append(f"Input (size: {in_h}x{in_w}): {grid_to_python_repr(input_grid)}")
            prompt_parts.append(f"Output (size: {out_h}x{out_w}): {grid_to_python_repr(output_grid)}")
            prompt_parts.append("")
    
    if "test" in task and len(task["test"]) > 0:
        test_input = task["test"][0]["input"]
        test_h, test_w = len(test_input), len(test_input[0]) if test_input else 0
        prompt_parts.append("Test case:")
        prompt_parts.append(f"Input grid (size: {test_h}x{test_w}):\n{grid_to_python_repr(test_input)}")
        prompt_parts.append("")
    
    prompt_parts.append("Write ONLY Python code (no comments, no prose). Wrap your code in markers:")
    prompt_parts.append("<CODE_START>")
    prompt_parts.append("def p(g):")
    prompt_parts.append("<CODE_END>")
    
    return "\n".join(prompt_parts)


def create_fix_prompt(task: Dict[str, Any], pattern_description: str, previous_code: str, error: str) -> str:
    train_examples = task.get("train", [])
    
    prompt_parts = []
    prompt_parts.append("ARC-AGI Task: Fix the Python function `p(g)` so it matches the transformation pattern.")
    prompt_parts.append("")
    prompt_parts.append("Transformation Pattern:")
    prompt_parts.append(pattern_description)
    prompt_parts.append("")
    prompt_parts.append("Previous attempt:")
    prompt_parts.append("<CODE_START>")
    prompt_parts.append(previous_code.strip())
    prompt_parts.append("<CODE_END>")
    prompt_parts.append(f"Failure: {error}")
    prompt_parts.append("")
    
    if train_examples:
        prompt_parts.append("Examples (for reference):")
        for i, ex in enumerate(train_examples[:3], 1):
            input_grid = ex['input']
            output_grid = ex['output']
            in_h, in_w = len(input_grid), len(input_grid[0]) if input_grid else 0
            out_h, out_w = len(output_grid), len(output_grid[0]) if output_grid else 0
            
            prompt_parts.append(f"Example {i}:")
            prompt_parts.append(f"Input (size: {in_h}x{in_w}): {grid_to_python_repr(input_grid)}")
            prompt_parts.append(f"Output (size: {out_h}x{out_w}): {grid_to_python_repr(output_grid)}")
            prompt_parts.append("")
    
    if "test" in task and len(task["test"]) > 0:
        test_input = task["test"][0]["input"]
        test_h, test_w = len(test_input), len(test_input[0]) if test_input else 0
        prompt_parts.append("Test case:")
        prompt_parts.append(f"Input grid (size: {test_h}x{test_w}):\n{grid_to_python_repr(test_input)}")
        prompt_parts.append("")
    
    prompt_parts.append("Return only Python code. Wrap with:")
    prompt_parts.append("<CODE_START>")
    prompt_parts.append("def p(g):")
    prompt_parts.append("<CODE_END>")
    
    return "\n".join(prompt_parts)


def extract_pattern_description(pattern_response: str) -> str:
    pattern_response = pattern_response.strip()
    
    if not pattern_response:
        return "No pattern identified"
    
    lines = pattern_response.split('\n')
    pattern_lines = []
    capturing = False
    
    for line in lines:
        line_lower = line.lower()
        if any(keyword in line_lower for keyword in ["anchors:", "clues:", "transforms:", "pattern description:", "transformation"]):
            capturing = True
        
        if capturing:
            pattern_lines.append(line)
            if len(pattern_lines) > 20:
                break
    
    if pattern_lines:
        result = '\n'.join(pattern_lines).strip()
        if len(result) > 800:
            return result[:800]
        return result
    
    if len(pattern_response) > 800:
        return pattern_response[:800]
    
    return pattern_response


def create_inference_prompt_for_task(task: Dict[str, Any]) -> str:
    return create_pattern_recognition_prompt(task)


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
