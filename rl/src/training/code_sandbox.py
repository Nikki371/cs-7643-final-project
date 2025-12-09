"""
Safe code execution sandbox for evaluating generated code.
"""

import ast
import sys
import io
import signal
import traceback
from contextlib import contextmanager
from typing import List, Any, Optional, Dict
import resource
import os
import numpy as np
from .reward_calculator import ExecutionResults
from src.data import Task


class TimeoutException(Exception):
    """Exception raised when code execution times out."""
    pass


class CodeSandbox:
    """Isolated execution environment for generated code."""
    
    def __init__(
        self,
        timeout: float = 5.0,
        memory_limit: int = 512 * 1024 * 1024,  # 512 MB
        enable_restrictions: bool = True
    ):
        """
        Initialize code sandbox.
        
        Args:
            timeout: Maximum execution time in seconds
            memory_limit: Maximum memory usage in bytes
            enable_restrictions: Whether to enable security restrictions
        """
        self.timeout = timeout
        self.memory_limit = memory_limit
        self.enable_restrictions = enable_restrictions
    
    def execute(self, code: str, task: Task) -> ExecutionResults:
        """
        Execute generated code and evaluate against task examples.
        
        Args:
            code: Generated Python code (may include markdown)
            task: Task with test examples
            
        Returns:
            ExecutionResults with test outcomes (includes extracted_code for scoring)
        """
        print(f"  [Sandbox] Executing code for task {task.task_id if hasattr(task, 'task_id') else 'unknown'}")
        print(f"  [Sandbox] Task has task_type: {hasattr(task, 'task_type')}")
        if hasattr(task, 'task_type'):
            print(f"  [Sandbox] task_type = {task.task_type}")
        print(f"  [Sandbox] Generated code:\n{code}\n[END CODE]")
        
        # Extract code from markdown if present
        extracted_code = self._extract_code_from_markdown(code)
        print(f"  [Sandbox] After markdown extraction:\n{extracted_code}\n[END EXTRACTED]")
        
        # First validate syntax
        if not self.validate_syntax(extracted_code):
            print(f"  [Sandbox] Syntax validation FAILED")
            try:
                ast.parse(extracted_code)
            except SyntaxError as e:
                print(f"  [Sandbox] Syntax error: {e}")
            return ExecutionResults(
                success=False,
                outputs=[],
                errors="Syntax error in generated code",
                syntax_valid=False,
                extracted_code=extracted_code  # Store for code golf scoring
            )
        print(f"  [Sandbox] Syntax validation passed")
        
        # Execute code and test against examples
        try:
            # Extract the function from code
            namespace = {}
            
            print(f"  [Sandbox] Executing code to extract function...")
            with self._timeout_context(self.timeout):
                with self._memory_limit_context(self.memory_limit):
                    with self._restricted_context():
                        exec(extracted_code, namespace)
            
            # Find the main function (assume it's the first function defined)
            func = self._extract_function(namespace)
            
            if func is None:
                print(f"  [Sandbox] No function found in generated code")
                return ExecutionResults(
                    success=False,
                    outputs=[],
                    errors="No function found in generated code",
                    extracted_code=extracted_code
                )
            
            print(f"  [Sandbox] Function extracted, calling _test_function...")
            # Test against examples
            results = self._test_function(func, task)
            # Add extracted code for scoring
            results.extracted_code = extracted_code
            
            # Generate visualization after LLM response
            print(f"  [Sandbox] Generating visualization...")
            self.save_visualization(task, results, step=0)
            
            return results
            
        except TimeoutException:
            return ExecutionResults(
                success=False,
                outputs=[],
                errors="Execution timeout",
                timeout=True,
                extracted_code=extracted_code
            )
        except MemoryError:
            return ExecutionResults(
                success=False,
                outputs=[],
                errors="Memory limit exceeded",
                memory_exceeded=True,
                extracted_code=extracted_code
            )
        except Exception as e:
            return ExecutionResults(
                success=False,
                outputs=[],
                errors=f"{type(e).__name__}: {str(e)}\n{traceback.format_exc()}",
                extracted_code=extracted_code
            )
    
    def validate_syntax(self, code: str) -> bool:
        """
        Validate Python syntax.
        
        Args:
            code: Python code string
            
        Returns:
            True if syntax is valid
        """
        try:
            ast.parse(code)
            return True
        except SyntaxError:
            return False
    
    def _extract_function(self, namespace: Dict) -> Optional[callable]:
        """
        Extract the main function from namespace.
        
        Args:
            namespace: Execution namespace
            
        Returns:
            Function object or None
        """
        # First try to find 'solve' function (our standard name)
        if 'solve' in namespace and callable(namespace['solve']):
            print(f"  [Sandbox] Found 'solve' function")
            return namespace['solve']
        
        # Otherwise look for any callable function (not built-ins)
        for name, obj in namespace.items():
            if (callable(obj) and 
                not name.startswith('_') and 
                name not in ['__builtins__', '__name__', '__doc__', '__package__', '__loader__', '__spec__']):
                print(f"  [Sandbox] Found function: {name}")
                return obj
        
        print(f"  [Sandbox] No function found in namespace. Available: {list(namespace.keys())}")
        return None
    
    def _test_function(self, func: callable, task: Task) -> ExecutionResults:
        """
        Test function against task examples with partial grid matching.
        
        Args:
            func: Function to test
            task: Task with examples
            
        Returns:
            ExecutionResults with test outcomes
        """
        print(f"  [Sandbox._test_function] Starting test")
        outputs = []
        total_score = 0.0
        total = 0
        errors = []
        
        # Task 1 specific metrics
        total_pixel_accuracy = 0.0
        total_exact_matches = 0
        total_pattern_matches = 0
        total_correct_shapes = 0
        is_task1 = hasattr(task, 'task_type') and task.task_type == 'task1'
        
        # Debug: Check if task type is set
        print(f"  [Sandbox._test_function] is_task1={is_task1}")
        if hasattr(task, 'task_type'):
            print(f"  [Sandbox._test_function] Task type: {task.task_type}")
        else:
            print(f"  [Sandbox._test_function] No task_type attribute found")
        
        # Test on training examples
        for example in task.train_examples:
            total += 1
            try:
                with self._timeout_context(self.timeout):
                    result = func(example.input_grid)
                    outputs.append(result)
                    
                    # Compute partial match score for this test case
                    match_score = self._compute_grid_similarity(result, example.output_grid)
                    total_score += match_score
                    
                    # Compute Task 1 specific metrics
                    if is_task1:
                        pixel_acc, exact, patterns, correct_shape = self._compute_task1_metrics(
                            result, example.input_grid, example.output_grid
                        )
                        total_pixel_accuracy += pixel_acc
                        total_exact_matches += (1 if exact else 0)
                        total_pattern_matches += patterns
                        total_correct_shapes += (1 if correct_shape else 0)
                    
            except Exception as e:
                errors.append(f"Example {total}: {type(e).__name__}: {str(e)}")
                outputs.append(None)
                # No score for failed execution
        
        # Average score across all test cases
        test_pass_rate = total_score / total if total > 0 else 0.0
        success = test_pass_rate >= 0.99  # Consider success if 99%+ match
        
        error_msg = "\n".join(errors) if errors else None
        
        # Build results with Task 1 metrics if applicable
        results = ExecutionResults(
            success=success,
            outputs=outputs,
            errors=error_msg,
            test_pass_rate=test_pass_rate,
            syntax_valid=True
        )
        
        if is_task1 and total > 0:
            results.pixel_accuracy = total_pixel_accuracy / total
            results.exact_match = (total_exact_matches == total)
            results.pattern_matches = total_pattern_matches // total  # Average patterns matched
            results.correct_shape = (total_correct_shapes == total)
        
        return results
    
    def _compute_task1_metrics(
        self, 
        output_grid: Any, 
        input_grid: List[List[int]], 
        expected_grid: List[List[int]]
    ) -> tuple:
        """
        Compute Task 1 specific metrics for pattern replication.
        
        Task 1: 3x3 input -> 9x9 output with 0 or more copies of the pattern
        
        Args:
            output_grid: Generated output grid
            input_grid: 3x3 input pattern
            expected_grid: Expected 9x9 output
            
        Returns:
            (pixel_accuracy, exact_match, pattern_matches, correct_shape)
        """
        # Default values
        pixel_accuracy = 0.0
        exact_match = False
        pattern_matches = 0
        correct_shape = False
        
        # Validate output
        if not isinstance(output_grid, list) or len(output_grid) == 0:
            return (pixel_accuracy, exact_match, pattern_matches, correct_shape)
        
        if not isinstance(output_grid[0], list):
            return (pixel_accuracy, exact_match, pattern_matches, correct_shape)
        
        # Check shape
        out_rows = len(output_grid)
        out_cols = len(output_grid[0]) if output_grid else 0
        exp_rows = len(expected_grid)
        exp_cols = len(expected_grid[0]) if expected_grid else 0
        
        correct_shape = (out_rows == exp_rows and out_cols == exp_cols)
        
        # Compute pixel accuracy
        if correct_shape:
            matching_pixels = 0
            total_pixels = exp_rows * exp_cols
            
            for i in range(exp_rows):
                for j in range(exp_cols):
                    if i < len(output_grid) and j < len(output_grid[i]):
                        if output_grid[i][j] == expected_grid[i][j]:
                            matching_pixels += 1
            
            pixel_accuracy = matching_pixels / total_pixels if total_pixels > 0 else 0.0
            exact_match = (matching_pixels == total_pixels)
        
        # Count correctly placed 3x3 patterns
        # The 9x9 output is divided into 9 3x3 blocks
        if correct_shape and exp_rows == 9 and exp_cols == 9:
            in_rows = len(input_grid)
            in_cols = len(input_grid[0]) if input_grid else 0
            
            if in_rows == 3 and in_cols == 3:
                for block_i in range(3):  # 3 blocks vertically
                    for block_j in range(3):  # 3 blocks horizontally
                        # Check if this 3x3 block matches the input pattern
                        block_matches = True
                        expected_block_matches = True
                        
                        for i in range(3):
                            for j in range(3):
                                out_row = block_i * 3 + i
                                out_col = block_j * 3 + j
                                
                                # Check if output block matches input pattern
                                if output_grid[out_row][out_col] != input_grid[i][j]:
                                    block_matches = False
                                
                                # Check if expected block has the pattern
                                if expected_grid[out_row][out_col] != input_grid[i][j]:
                                    expected_block_matches = False
                        
                        # Only count if both output and expected have the pattern here
                        if block_matches and expected_block_matches:
                            pattern_matches += 1
        
        return (pixel_accuracy, exact_match, pattern_matches, correct_shape)
    
    def _compute_grid_similarity(self, grid1: Any, grid2: List[List[int]]) -> float:
        """
        Compute similarity between two grids (0.0 to 1.0).
        
        Gives partial credit based on:
        - Correct dimensions
        - Matching cells
        
        Args:
            grid1: Generated grid
            grid2: Expected grid
            
        Returns:
            Similarity score (0.0 = no match, 1.0 = perfect match)
        """
        # Check if grid1 is valid
        if not isinstance(grid1, list):
            return 0.0
        
        if len(grid1) == 0:
            return 0.0
        
        # Check dimensions
        expected_rows = len(grid2)
        expected_cols = len(grid2[0]) if grid2 else 0
        actual_rows = len(grid1)
        
        if actual_rows == 0:
            return 0.0
        
        if not isinstance(grid1[0], list):
            return 0.0
        
        actual_cols = len(grid1[0]) if grid1 else 0
        
        # Partial credit for correct dimensions
        dim_score = 0.0
        if actual_rows == expected_rows:
            dim_score += 0.1
        if actual_cols == expected_cols:
            dim_score += 0.1
        
        # Count matching cells
        matching_cells = 0
        total_cells = 0
        
        for i in range(min(actual_rows, expected_rows)):
            if i >= len(grid1) or not isinstance(grid1[i], list):
                continue
            if i >= len(grid2):
                continue
                
            for j in range(min(actual_cols, expected_cols)):
                total_cells += 1
                if j < len(grid1[i]) and j < len(grid2[i]):
                    if grid1[i][j] == grid2[i][j]:
                        matching_cells += 1
        
        # Cell match score (0.8 weight)
        cell_score = (matching_cells / total_cells * 0.8) if total_cells > 0 else 0.0
        
        # Total score
        return dim_score + cell_score
    
    def _grids_equal(self, grid1: Any, grid2: List[List[int]]) -> bool:
        """
        Check if two grids are equal.
        
        Args:
            grid1: First grid
            grid2: Second grid
            
        Returns:
            True if grids are equal
        """
        if not isinstance(grid1, list):
            return False
        
        if len(grid1) != len(grid2):
            return False
        
        for row1, row2 in zip(grid1, grid2):
            if not isinstance(row1, list):
                return False
            if len(row1) != len(row2):
                return False
            if row1 != row2:
                return False
        
        return True
    
    @contextmanager
    def _timeout_context(self, seconds: float):
        """
        Context manager for timeout.
        
        Args:
            seconds: Timeout in seconds
        """
        def timeout_handler(signum, frame):
            raise TimeoutException("Code execution timed out")
        
        # Set up signal handler (Unix only)
        if sys.platform != 'win32':
            old_handler = signal.signal(signal.SIGALRM, timeout_handler)
            signal.alarm(int(seconds))
        
        try:
            yield
        finally:
            if sys.platform != 'win32':
                signal.alarm(0)
                signal.signal(signal.SIGALRM, old_handler)
    
    @contextmanager
    def _memory_limit_context(self, max_memory: int):
        """
        Context manager for memory limit.
        
        Args:
            max_memory: Maximum memory in bytes
        """
        original_limit = None
        
        if sys.platform != 'win32' and self.enable_restrictions:
            try:
                # Set memory limit (Unix only)
                soft, hard = resource.getrlimit(resource.RLIMIT_AS)
                original_limit = (soft, hard)
                # Only set if our limit is less than current hard limit
                if max_memory < hard or hard == resource.RLIM_INFINITY:
                    resource.setrlimit(resource.RLIMIT_AS, (max_memory, hard))
            except (ValueError, OSError):
                # Memory limiting not supported on this system
                pass
        
        try:
            yield
        finally:
            if original_limit and sys.platform != 'win32' and self.enable_restrictions:
                try:
                    # Restore original limit
                    resource.setrlimit(resource.RLIMIT_AS, original_limit)
                except (ValueError, OSError):
                    pass
    
    @contextmanager
    def _restricted_context(self):
        """
        Context manager for restricted execution.
        
        Restricts access to dangerous operations.
        """
        # For now, just a placeholder
        # In production, you'd want to use more sophisticated sandboxing
        # like Docker containers, separate processes, or RestrictedPython
        
        try:
            yield
        finally:
            pass
    
    def _extract_code_from_markdown(self, code: str) -> str:
        """
        Extract Python code from markdown code blocks.
        
        Args:
            code: Raw code string that might contain markdown
            
        Returns:
            Extracted Python code
        """
        # Remove markdown code fences
        lines = code.strip().split('\n')
        
        # Check if there are any code fences
        has_fences = any(line.strip().startswith('```') for line in lines)
        
        if not has_fences:
            # No markdown, return as-is
            return code
        
        # Find all code blocks and extract them separately
        code_blocks = []
        in_code_block = False
        current_block = []
        
        for line in lines:
            stripped = line.strip()
            
            # Check for code block start/end
            if stripped.startswith('```'):
                if in_code_block:
                    # End of code block - save it
                    if current_block:
                        code_blocks.append('\n'.join(current_block))
                    current_block = []
                in_code_block = not in_code_block
                continue
            
            # Only keep lines that are inside code blocks
            if in_code_block:
                current_block.append(line)
        
        # Filter out incomplete blocks (those without proper function definition)
        complete_blocks = []
        for block in code_blocks:
            # A complete block should have 'def' and 'return'
            if 'def ' in block and 'return' in block:
                complete_blocks.append(block)
        
        # If no complete blocks, try all blocks
        if not complete_blocks:
            complete_blocks = code_blocks
        
        # If we have multiple code blocks, prefer the best one
        if len(complete_blocks) > 1:
            # Find the best block (longest complete function)
            best_block = None
            best_score = -1
            
            for block in complete_blocks:
                score = 0
                # Prefer blocks with 'def solve'
                if 'def solve' in block:
                    score += 100
                # Prefer blocks with 'return'
                if 'return' in block:
                    score += 50
                # Prefer longer blocks
                score += len(block)
                
                # Check if it's syntactically valid
                try:
                    ast.parse(block)
                    score += 200  # Big bonus for valid syntax
                except:
                    score -= 100  # Penalty for invalid syntax
                
                if score > best_score:
                    best_score = score
                    best_block = block
            
            return best_block if best_block else complete_blocks[0]
        elif complete_blocks:
            return complete_blocks[0]
        else:
            # No complete blocks found, return original
            return code
    
    def capture_output(self, code: str, inputs: List[Any]) -> List[Any]:
        """
        Execute code and capture outputs for given inputs.
        
        Args:
            code: Python code
            inputs: List of input values
            
        Returns:
            List of output values
        """
        outputs = []
        
        try:
            namespace = {}
            exec(code, namespace)
            func = self._extract_function(namespace)
            
            if func is None:
                return outputs
            
            for inp in inputs:
                try:
                    with self._timeout_context(self.timeout):
                        output = func(inp)
                        outputs.append(output)
                except Exception:
                    outputs.append(None)
        
        except Exception:
            pass
        
        return outputs
    
    def save_visualization(
        self,
        task: Task,
        results: ExecutionResults,
        step: int,
        output_dir: str = "outputs/visualizations"
    ):
        """
        Save visualization of task input/output and generated output.
        
        Args:
            task: Task with examples
            results: Execution results with outputs
            step: Training step number
            output_dir: Directory to save visualizations
        """
        try:
            # Import visualization utilities
            import sys
            sys.path.append('.')
            from viz.visualization_utils import ARCTaskVisualizer
            
            # Create output directory
            os.makedirs(output_dir, exist_ok=True)
            
            visualizer = ARCTaskVisualizer()
            
            # Visualize first training example
            if task.train_examples and results.outputs:
                example = task.train_examples[0]
                generated_output = results.outputs[0]
                
                # Convert to numpy arrays
                input_grid = np.array(example.input_grid)
                expected_output = np.array(example.output_grid)
                
                # Handle generated output
                if generated_output is not None and isinstance(generated_output, list):
                    try:
                        generated_output = np.array(generated_output)
                    except:
                        generated_output = None
                
                # Create comparison visualization
                if generated_output is not None:
                    import matplotlib.pyplot as plt
                    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
                    
                    # Plot input
                    visualizer._plot_grid(axes[0], input_grid, "Input")
                    
                    # Plot expected output
                    visualizer._plot_grid(axes[1], expected_output, "Expected Output")
                    
                    # Plot generated output
                    visualizer._plot_grid(axes[2], generated_output, "Generated Output")
                    
                    # Add metrics if available
                    title = f"Step {step}"
                    if hasattr(results, 'pixel_accuracy') and results.pixel_accuracy is not None:
                        title += f" | Pixel Acc: {results.pixel_accuracy:.2%}"
                    if hasattr(results, 'exact_match') and results.exact_match:
                        title += " | ✓ EXACT MATCH"
                    
                    fig.suptitle(title, fontsize=14, fontweight='bold')
                    plt.tight_layout()
                    
                    # Save
                    task_id = task.task_id if hasattr(task, 'task_id') else 'unknown'
                    save_path = os.path.join(output_dir, f"step_{step:04d}_task_{task_id}.png")
                    plt.savefig(save_path, bbox_inches='tight', dpi=150)
                    plt.close(fig)
                    
                    print(f"  [Viz] Saved visualization to {save_path}")
                
        except Exception as e:
            print(f"  [Viz] Failed to save visualization: {e}")
            # Don't fail training if visualization fails
            pass
