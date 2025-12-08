#!/usr/bin/env python3

import re
from typing import Optional
import tinker
from tinker import types


def load_saved_model(
    service_client: tinker.ServiceClient, 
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
    sampling_client: tinker.SamplingClient,
    prompt: str,
    tokenizer,
    max_tokens: int = 320,
    temperature: float = 0.2,
    top_p: float = 0.95,
    top_k: int = 20,
    stop_sequences: Optional[list] = None
) -> str:
    if stop_sequences is None:
        stop_sequences = [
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
