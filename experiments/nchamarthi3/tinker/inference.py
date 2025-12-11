#!/usr/bin/env python3

import re
from typing import Optional, TYPE_CHECKING

if TYPE_CHECKING:
    import tinker


def load_saved_model(
    service_client, 
    model_path: Optional[str] = None, 
    model_name: Optional[str] = None
):
    if model_path:
        try:
            sampling_client = service_client.create_sampling_client(model_path=model_path)
            return sampling_client
        except Exception as e:
            raise ValueError(f"Couldn't load from path '{model_path}': {e}")
    
    elif model_name:
        if model_name.startswith("tinker://"):
            try:
                sampling_client = service_client.create_sampling_client(model_path=model_name)
                return sampling_client
            except:
                pass
        try:
            sampling_client = service_client.create_sampling_client(base_model=model_name)
            return sampling_client
        except Exception as e:
            raise ValueError(f"Couldn't load model '{model_name}': {e}")
    else:
        raise ValueError("Need model_path or model_name")


def generate_code(
    sampling_client,
    prompt: str,
    tokenizer,
    max_tokens: int = 320,
    temperature: float = 0.2,
    top_p: float = 0.95,
    top_k: int = 20,
    stop_sequences: Optional[list] = None
) -> str:
    from tinker import types
    if stop_sequences is None:
        stop_sequences = [
            "<CODE_END>",
            "\n\n",
            "\n#",
            "\nWe ",
            "\nObserv",
            "\nTest case:",
            "\nExample",
            "\nReturn ",
        ]
    
    input_tokens = tokenizer.encode(prompt, add_special_tokens=True)
    model_input = types.ModelInput.from_ints(input_tokens)
    
    sampling_params = types.SamplingParams(
        max_tokens=max_tokens,
        temperature=temperature,
        top_p=top_p,
        top_k=top_k,
        stop_sequences=stop_sequences,
    )
    
    result = sampling_client.sample(
        prompt=model_input,
        num_samples=1,
        sampling_params=sampling_params,
    ).result()
    
    generated_tokens = result.sequences[0].tokens
    generated_text = tokenizer.decode(generated_tokens, skip_special_tokens=True)
    
    return generated_text


def extract_code_from_response(response: str) -> Optional[str]:
    CODE_START = "<CODE_START>"
    CODE_END = "<CODE_END>"
    
    start_idx = response.find(CODE_START)
    end_idx = response.find(CODE_END)
    
    if start_idx != -1 and end_idx != -1 and end_idx > start_idx:
        code = response[start_idx + len(CODE_START):end_idx].strip()
        
        if code:
            code = _normalize_extracted_code(code)
            if code:
                return code
    
    pattern = r'def\s+solve\s*\([^)]*\)\s*:.*?(?=\n\s*\n|\n(?:def|class|#|$)|\Z)'
    match = re.search(pattern, response, re.DOTALL)
    
    if match:
        code = match.group(0).strip()
        if 'return' in code or 'lambda' in code or len(code) > 20:
            lines = code.split('\n')
            func_line_idx = next((i for i, line in enumerate(lines) if 'def solve' in line), None)
            if func_line_idx is not None:
                code = '\n'.join(lines[func_line_idx:])
                return code
    
    lambda_pattern = r'(?:solve\s*=\s*)?lambda\s+[^:]+:.*?(?=\n\n|\n(?:def|class|#|$)|\Z)'
    lambda_match = re.search(lambda_pattern, response, re.DOTALL)
    if lambda_match:
        code = lambda_match.group(0).strip()
        if code.startswith('lambda') or 'lambda' in code:
            lambda_part = code.split('lambda')[1] if 'lambda' in code else code
            if lambda_part:
                code = f"def solve(g):\n    return (lambda{lambda_part})(g)"
                return code
    
    code_block_pattern = r'```(?:python)?\s*\n(.*?)\n```'
    code_block_match = re.search(code_block_pattern, response, re.DOTALL)
    if code_block_match:
        code = code_block_match.group(1).strip()
        if 'def solve' in code or 'solve' in code or 'lambda' in code:
            return code
    
    func_pattern = r'def\s+\w+\s*\([^)]*\)\s*:.*?(?=\n\s*\n|\n(?:def|class|#|$)|\Z)'
    func_matches = re.finditer(func_pattern, response, re.DOTALL)
    for match in func_matches:
        code = match.group(0).strip()
        if ('(g)' in code or '(g,' in code or 'grid' in code.lower()) and 'return' in code:
            if not code.startswith('def solve'):
                code = re.sub(r'def\s+\w+\s*\(', 'def solve(', code, count=1)
            return code
    
    return_pattern = r'return\s+.*'
    return_match = re.search(return_pattern, response, re.DOTALL)
    if return_match:
        lines = response.split('\n')
        for i, line in enumerate(lines):
            if 'return' in line:
                context_lines = lines[max(0, i-5):i+1]
                code_snippet = '\n'.join(context_lines)
                if any(keyword in code_snippet for keyword in ['[', ']', 'for', 'if', 'in', 'range']):
                    code = f"def solve(g):\n    {code_snippet}"
                    return code
    
    return None


def _normalize_extracted_code(code: str) -> Optional[str]:
    code = code.strip()
    if not code:
        return None
    
    code = code.rstrip('`').strip()
    
    if code.startswith('```'):
        code = code[3:].lstrip('python').strip()
    if code.endswith('```'):
        code = code[:-3].strip()
    
    lines = code.split('\n')
    cleaned_lines = []
    in_function = False
    
    for line in lines:
        stripped = line.strip()
        if not stripped:
            continue
        
        if stripped.startswith('#'):
            continue
        
        if stripped.startswith('```') or stripped == '```':
            continue
        
        if 'def p(' in stripped or 'def solve(' in stripped:
            in_function = True
            if 'def solve(' in stripped:
                cleaned_lines.append(line.replace('def solve(', 'def p('))
            else:
                cleaned_lines.append(line)
        elif in_function:
            cleaned_lines.append(line)
    
    if not cleaned_lines:
        if 'def p(' in code or 'def solve(' in code:
            cleaned_lines = [line for line in lines if line.strip() and not line.strip().startswith('#') and not line.strip().startswith('```')]
        else:
            if any(keyword in code for keyword in ['return', 'lambda', '[', ']', 'for', 'if']):
                cleaned_lines = [f"def p(g):", f"    {code}"]
    
    if not cleaned_lines:
        return None
    
    result = '\n'.join(cleaned_lines)
    result = result.rstrip('`').strip()
    
    if not result.startswith('def p(') and not result.startswith('def solve('):
        if 'def solve(' in result:
            result = result.replace('def solve(', 'def p(')
        else:
            result = f"def p(g):\n    {result}"
    
    if 'def solve(' in result:
        result = result.replace('def solve(', 'def p(')
    
    return result
