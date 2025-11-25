# ARC-AGI Task Visualizer

Visualize any task from the Google Code Golf 2025 competition with proper ARC-AGI coloring.

## 📁 Folder Structure

```
viz/
├── README.md                  # This file
├── visualize_task.py          # Main visualization script
├── visualization_utils.py     # Core utilities & color palette
└── images/                    # Generated visualizations
    ├── task001_train.png
    ├── task040_train.png
    └── ...
```

## 🚀 Quick Start

```bash
# Navigate to viz folder
cd viz

# Visualize any task
python3 visualize_task.py 1
python3 visualize_task.py 40
python3 visualize_task.py 188
```

## 📊 What It Does

1. **Loads task** from `../google-code-golf-2025/taskXXX.json`
2. **Shows training examples** (ignores arc-gen data)
3. **Limits to 5 examples** if dataset is large
4. **Saves to** `images/taskXXX_train.png`
5. **Auto-opens** the image

## 🎨 Visualization Features

- ✅ Proper ARC-AGI color palette (10 colors: 0-9)
- ✅ Grid lines for easy cell counting
- ✅ Grid dimensions displayed (e.g., 3×3, 9×9)
- ✅ Input → Output side by side
- ✅ All training examples in one image

## 📋 Example Output

For Task 001 with 5 training examples:

```
TASK 001: 5 train examples
  1. (3, 3) → (9, 9)
  2. (3, 3) → (9, 9)
  3. (3, 3) → (9, 9)
  4. (3, 3) → (9, 9)
  5. (3, 3) → (9, 9)
📊 Creating visualization...
   ✅ Saved to: images/task001_train.png
🖼️  Opening image...
```

## 🎯 Use Cases

### Task Categorization
Quickly visualize tasks to classify them into categories:
- Size Change (114 tasks)
- Filling (93 tasks)
- Logic (88 tasks)
- Complex (62 tasks)
- Tiling (24 tasks)
- Value Mapping (12 tasks)
- Geometric (7 tasks)

### Pattern Analysis
Identify transformation patterns:
- Tiling/Expansion
- Rotation/Reflection
- Color mapping
- Object detection
- Grid operations

### Error Analysis
Compare model predictions with ground truth by visualizing:
- Failed tasks
- Edge cases
- Difficult patterns

## 🔧 Requirements

```bash
pip install matplotlib numpy seaborn
```

Or use the setup script:
```bash
cd ..
python3 setup_visualization.py
```

## 🎨 ARC Color Palette

| Value | Color   | Hex     |
|-------|---------|---------|
| 0     | Black   | #000000 |
| 1     | Blue    | #0074D9 |
| 2     | Red     | #FF4136 |
| 3     | Green   | #2ECC40 |
| 4     | Yellow  | #FFDC00 |
| 5     | Gray    | #AAAAAA |
| 6     | Magenta | #F012BE |
| 7     | Orange  | #FF851B |
| 8     | Cyan    | #7FDBFF |
| 9     | Maroon  | #870C25 |

## 💡 Tips

1. **Batch process**: Visualize multiple tasks at once
   ```bash
   for i in 1 7 40 87 188; do python3 visualize_task.py $i; done
   ```

---

**Project**: CS7643 Deep Learning Final Project  
**Competition**: Google Code Golf 2025 / ARC Prize 2025  
**Date**: November 2025
