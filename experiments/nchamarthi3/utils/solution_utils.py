#!/usr/bin/env python3

import json
import os
from typing import Dict, Optional, Callable, Tuple


def load_task(task_num: int, tasks_dir: str = '.') -> Optional[Dict]:
    task_file = os.path.join(tasks_dir, f"task{task_num:03d}.json")
    if not os.path.exists(task_file):
        return None
    try:
        with open(task_file) as f:
            return json.load(f)
    except Exception:
        return None


def execute_solution(code: str) -> Optional[Callable]:
    namespace = {}
    exec(code, namespace)
    return namespace.get('solve') or namespace.get('p')


def test_solution(code: str, task: Dict) -> Tuple[int, int]:
    try:
        p = execute_solution(code)
        if p is None:
            return 0, len(task.get('train', []))
        train_examples = task.get('train', [])
        passed = sum(1 for ex in train_examples if p(ex['input']) == ex['output'])
        return passed, len(train_examples)
    except Exception:
        return 0, len(task.get('train', []))
