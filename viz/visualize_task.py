"""
Generic ARC-AGI Task Visualizer
================================
Visualize any task from the Google Code Golf 2025 competition.

Usage:
    cd viz
    python3 visualize_task.py <task_number>
    python3 visualize_task.py 001
    python3 visualize_task.py 40
"""

import sys
import json
import numpy as np
import subprocess
import platform
from pathlib import Path
from visualization_utils import ARCTaskVisualizer

def open_image(image_path: str):
    """Open image using system default viewer."""
    try:
        if platform.system() == 'Darwin':  # macOS
            subprocess.run(['open', image_path], check=True)
        elif platform.system() == 'Windows':
            subprocess.run(['start', image_path], shell=True, check=True)
        else:  # Linux
            subprocess.run(['xdg-open', image_path], check=True)
    except Exception as e:
        print(f"   ⚠️  Could not auto-open image: {e}")

def visualize_task(task_number: str):
    """
    Visualize any ARC task - shows training examples only.
    
    Args:
        task_number: Task number (e.g., '001', '040')
    """
    # Ensure task number is properly formatted (e.g., 001, 040)
    if task_number.isdigit():
        task_number = task_number.zfill(3)
    
    # Paths relative to viz/ folder
    data_dir = Path("..") / "google-code-golf-2025"
    output_dir = Path("images")
    output_dir.mkdir(exist_ok=True)
    
    # Load task file
    task_file = data_dir / f"task{task_number}.json"
    
    if not task_file.exists():
        print(f"❌ Error: Task file not found: {task_file}")
        return False
    
    with open(task_file, 'r') as f:
        task_data = json.load(f)
    
    # Initialize visualizer
    visualizer = ARCTaskVisualizer()
    
    print(f"TASK {task_number}: {len(task_data['train'])} train examples")
    
    # Collect training pairs (ignore arc-gen)
    train_pairs = []
    for i, pair in enumerate(task_data['train']):
        input_grid = np.array(pair['input'])
        output_grid = np.array(pair['output'])
        train_pairs.append((input_grid, output_grid))
        print(f"  {i+1}. {input_grid.shape} → {output_grid.shape}")
    
    # Limit to max 5 examples if dataset is large
    max_examples = 5
    if len(train_pairs) > max_examples:
        print(f"⚠️  Dataset large, showing first {max_examples} examples only")
        train_pairs = train_pairs[:max_examples]
    
    # Create visualization filename
    save_path = output_dir / f"task{task_number}_train.png"
    
    # Visualize all training examples
    print(f"📊 Creating visualization...")
    visualizer.display_task_pairs(train_pairs, 
                                  task_name=f"Task {task_number}",
                                  save_path=str(save_path))
    
    # Open the image
    print(f"🖼️  Opening image...")
    open_image(str(save_path))
    
    return True


def main():
    """Main entry point."""
    if len(sys.argv) < 2:
        print("Usage: python3 visualize_task.py <task_number>")
        print("\nExamples:")
        print("  python3 visualize_task.py 001")
        print("  python3 visualize_task.py 40")
        sys.exit(1)
    
    # Parse task number from argument
    task_arg = sys.argv[1]
    task_number = task_arg.replace('task', '').replace('Task', '')
    
    success = visualize_task(task_number)
    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()
