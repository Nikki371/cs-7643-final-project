#!/usr/bin/env python3

import json
import sys
from pathlib import Path
from typing import List, Dict, Any, Optional

def load_jsonl(file_path: str) -> List[Dict[str, Any]]:
    examples = []
    with open(file_path, 'r') as f:
        for line in f:
            examples.append(json.loads(line.strip()))
    return examples


def load_code_generation_dataset(
    data_dir: str,
    split: str = "train"
) -> List[Dict[str, Any]]:
    data_path = Path(data_dir)
    file_path = data_path / f"{split}.jsonl"
    
    if not file_path.exists():
        raise FileNotFoundError(f"Dataset file not found: {file_path}")
    
    return load_jsonl(str(file_path))


def load_pattern_learning_dataset(
    data_dir: str,
    split: str = "train"
) -> List[Dict[str, Any]]:
    data_path = Path(data_dir)
    file_path = data_path / f"{split}.jsonl"
    
    if not file_path.exists():
        raise FileNotFoundError(f"Dataset file not found: {file_path}")
    
    return load_jsonl(str(file_path))


def convert_to_tinker_datum(
    example: Dict[str, Any],
    tokenizer
):
    import tinker
    from tinker import types
    input_text = example["input"]
    target_text = example["output"]
    
    input_tokens = tokenizer.encode(input_text, add_special_tokens=True)
    target_tokens = tokenizer.encode(target_text, add_special_tokens=False)
    
    input_tokens = [int(x) for x in input_tokens]
    target_tokens = [int(x) for x in target_tokens]
    
    full_sequence = input_tokens + target_tokens
    model_input_tokens = full_sequence[:-1]
    target_tokens_shifted = full_sequence[1:]
    
    weights = [0] * len(input_tokens) + [1] * len(target_tokens)
    weights_shifted = weights[1:]
    
    model_input = types.ModelInput.from_ints(model_input_tokens)
    
    return types.Datum(
        model_input=model_input,
        loss_fn_inputs={
            "target_tokens": [int(x) for x in target_tokens_shifted],
            "weights": [int(x) for x in weights_shifted]
        }
    )


def load_dataset_for_training(
    approach: str,
    data_dir: str,
    tokenizer,
    split: str = "train",
    max_examples: Optional[int] = None
):
    if approach == "code_generation":
        examples = load_code_generation_dataset(data_dir, split=split)
    elif approach == "pattern_learning":
        examples = load_pattern_learning_dataset(data_dir, split=split)
    else:
        raise ValueError(f"Unknown approach: {approach}. Use 'code_generation' or 'pattern_learning'")
    
    if max_examples:
        examples = examples[:max_examples]
    
    datum_list = []
    for ex in examples:
        try:
            datum = convert_to_tinker_datum(ex, tokenizer)
            datum_list.append(datum)
        except Exception:
            continue
    
    return datum_list
