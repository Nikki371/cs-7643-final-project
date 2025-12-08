#!/usr/bin/env python3

from typing import Optional


def get_tokenizer_for_model(model_name: str):
    try:
        from transformers import AutoTokenizer
        
        if "/" in model_name:
            try:
                tokenizer = AutoTokenizer.from_pretrained(model_name)
                if tokenizer.pad_token is None:
                    tokenizer.pad_token = tokenizer.eos_token
                return tokenizer
            except:
                pass
        
        model_lower = model_name.lower()
        
        if "qwen" in model_lower:
            try:
                tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-7B-Instruct")
                if tokenizer.pad_token is None:
                    tokenizer.pad_token = tokenizer.eos_token
                return tokenizer
            except:
                pass
        elif "gpt" in model_lower or "oss" in model_lower:
            try:
                tokenizer = AutoTokenizer.from_pretrained("gpt2")
                if tokenizer.pad_token is None:
                    tokenizer.pad_token = tokenizer.eos_token
                return tokenizer
            except:
                pass
        
        tokenizer = AutoTokenizer.from_pretrained("gpt2")
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        
        return tokenizer
        
    except ImportError:
        raise ImportError("transformers not found. pip install transformers")
