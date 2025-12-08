#!/usr/bin/env python3

import json
import os
import time
from typing import Dict, List, Tuple, Optional
from multiprocessing import Pool, cpu_count
import glob
from solution_utils import load_task, execute_solution

__all__ = ['load_task', 'BenchmarkResults', 'test_solution', 'run_benchmark', 'print_summary', 'run_parallel_judge']


class BenchmarkResults:
    def __init__(self):
        self.total_tasks = 0
        self.solved_tasks = 0
        self.failed_tasks = 0
        self.scores = []
        self.code_lengths = []
        self.task_results = {}
        
    def add_result(self, task_num: int, solved: bool, score: int = 0, code_length: int = 0, error: str = None):
        self.total_tasks += 1
        if solved:
            self.solved_tasks += 1
            self.scores.append(score)
            self.code_lengths.append(code_length)
        else:
            self.failed_tasks += 1
        self.task_results[task_num] = {'solved': solved, 'score': score, 'code_length': code_length, 'error': error}
    
    def get_summary(self) -> Dict:
        return {
            'total_tasks': self.total_tasks,
            'solved_tasks': self.solved_tasks,
            'failed_tasks': self.failed_tasks,
            'success_rate': self.solved_tasks / self.total_tasks if self.total_tasks > 0 else 0,
            'avg_score': sum(self.scores) / len(self.scores) if self.scores else 0,
            'avg_code_length': sum(self.code_lengths) / len(self.code_lengths) if self.code_lengths else 0,
            'total_score': sum(self.scores),
            'max_possible_score': self.total_tasks * 2500
        }
    
    def save(self, filepath: str):
        data = {'summary': self.get_summary(), 'task_results': self.task_results}
        with open(filepath, 'w') as f:
            json.dump(data, f, indent=2)
        print(f"Saved: {filepath}")


def test_solution(task_num: int, solution_code: str, tasks_dir: str = '.') -> Tuple[bool, int, str]:
    task = load_task(task_num, tasks_dir)
    if not task:
        return False, 0, "Task not found"
    
    try:
        p = execute_solution(solution_code)
        if p is None:
            return False, 0, "Function 'solve' or 'p' not found"
        
        for example in task['train']:
            if p(example['input']) != example['output']:
                return False, 0, "Failed on training examples"
        
        for example in task['test']:
            if p(example['input']) != example['output']:
                return False, 0, "Failed on test examples"
        
        for example in task['arc-gen'][:10]:
            if p(example['input']) != example['output']:
                return False, 0, "Failed on arc-gen examples"
        
        code_length = len(solution_code.encode('utf-8'))
        score = max(1, 2500 - code_length)
        return True, score, None
        
    except Exception as e:
        return False, 0, f"Execution error: {str(e)}"


def find_solution_file(solutions_dir: str, task_num: int) -> Optional[str]:
    subdir = os.path.join(solutions_dir, f"task{task_num:03d}", "solution.py")
    flat = os.path.join(solutions_dir, f"task{task_num:03d}.py")
    return subdir if os.path.exists(subdir) else flat if os.path.exists(flat) else None


def run_benchmark(task_nums: List[int], solutions_dir: str, tasks_dir: str = '.') -> BenchmarkResults:
    results = BenchmarkResults()
    
    for task_num in task_nums:
        solution_file = find_solution_file(solutions_dir, task_num)
        if not solution_file:
            results.add_result(task_num, False, error="Solution file not found")
            continue
        
        try:
            with open(solution_file) as f:
                solution_code = f.read()
            
            success, score, error = test_solution(task_num, solution_code, tasks_dir)
            code_length = len(solution_code.encode('utf-8'))
            results.add_result(task_num, success, score, code_length, error)
            
            if success:
                print(f"Task {task_num:03d}: ✓ {score} ({code_length}b)")
            else:
                print(f"Task {task_num:03d}: ✗ {error}")
        except Exception as e:
            results.add_result(task_num, False, error=str(e))
            print(f"Task {task_num:03d}: ✗ {e}")
    
    return results


def print_summary(results: BenchmarkResults):
    summary = results.get_summary()
    print(f"\nSolved: {summary['solved_tasks']}/{summary['total_tasks']} ({summary['success_rate']*100:.1f}%)")
    print(f"Score: {summary['total_score']}/{summary['max_possible_score']} (avg: {summary['avg_score']:.1f})")
    print(f"Avg length: {summary['avg_code_length']:.1f}b")


_SOLUTIONS_DIR = None
_TASKS_DIR = None


def _init_worker(solutions_dir: str, tasks_dir: str):
    global _SOLUTIONS_DIR, _TASKS_DIR
    _SOLUTIONS_DIR = solutions_dir
    _TASKS_DIR = tasks_dir


def _judge_task(task_id_str: str) -> Optional[str]:
    clean_id = task_id_str.replace("task", "").replace(".json", "")
    
    solution_paths = [
        os.path.join(_SOLUTIONS_DIR, f"task{clean_id}.py"),
        os.path.join(_SOLUTIONS_DIR, f"{clean_id}.py"),
        os.path.join(_SOLUTIONS_DIR, f"task{clean_id}", "solution.py")
    ]
    solution_file = next((p for p in solution_paths if os.path.exists(p)), None)
    if not solution_file:
        return None
    
    try:
        with open(solution_file, "rb") as f:
            code = f.read()
        
        task_path = os.path.join(_TASKS_DIR, f"task{clean_id}.json")
        if not os.path.exists(task_path):
            task_path = os.path.join(_TASKS_DIR, f"{clean_id}.json")
        if not os.path.exists(task_path):
            return f"Task {clean_id}: FAIL (no task file)"
        
        task = json.load(open(task_path))
        tests = sum(task.values(), [])
        
        start = time.process_time()
        p = execute_solution(code)
        if p is None:
            return f"Task {clean_id}: FAIL (no function)"
        
        for test in tests:
            output = json.loads(json.dumps(p(test["input"])))
            if output != test["output"]:
                elapsed = time.process_time() - start
                return f"Task {clean_id}: FAIL ({elapsed:.3f}s)"
        
        elapsed = time.process_time() - start
        return f"Task {clean_id}: PASS ({elapsed:.3f}s)"
    except Exception as e:
        return f"Task {clean_id}: FAIL ({e})"


def run_parallel_judge(solutions_dir: str, tasks_dir: str, jobs: int = None) -> None:
    if jobs is None:
        jobs = cpu_count()
    
    task_files = sorted(glob.glob(os.path.join(tasks_dir, "*.json")))
    task_ids = [os.path.basename(f).replace(".json", "") for f in task_files]
    
    with Pool(jobs, initializer=_init_worker, initargs=(solutions_dir, tasks_dir)) as pool:
        results = pool.map(_judge_task, task_ids)
    
    for res in results:
        if res:
            print(res)


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', choices=['benchmark', 'judge'], default='benchmark')
    parser.add_argument('--tasks', type=str, default='1')
    parser.add_argument('--solutions-dir', type=str, default='.')
    parser.add_argument('--tasks-dir', type=str, default='datasets/small_20/tasks')
    parser.add_argument('--output', type=str, default='benchmark_results.json')
    parser.add_argument('-j', '--jobs', type=int, default=None)
    
    args = parser.parse_args()
    
    if args.mode == 'judge':
        run_parallel_judge(args.solutions_dir, args.tasks_dir, args.jobs)
    else:
        task_nums = []
        for part in args.tasks.split(','):
            if '-' in part:
                start, end = map(int, part.split('-'))
                task_nums.extend(range(start, end + 1))
            else:
                task_nums.append(int(part))
        
        results = run_benchmark(task_nums, args.solutions_dir, args.tasks_dir)
        print_summary(results)
        results.save(args.output)
