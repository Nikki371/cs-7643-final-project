"""
Create Small ARC Dataset (20 tasks across categories)
"""
import json
import shutil
from pathlib import Path

TARGET_COUNTS = {
    "size_change": 5,
    "filling": 5,
    "logic": 4,
    "complex": 2,
    "tiling": 2,
    "value_mapping": 1,
    "geometric": 0  # optional
}
# ensure total 20; if geometric 0, add 1 from geometric? adjust
TOTAL_TARGET = 20

# If geometric count 0, we can pull from other categories. Let's include 1 geometric to cover all categories.
TARGET_COUNTS["geometric"] = 0  # placeholder

# We'll compute dynamic counts to sum 20 while ensuring at least 1 geometric
BASE_COUNTS = {
    "size_change": 5,
    "filling": 5,
    "logic": 4,
    "complex": 2,
    "tiling": 2,
    "value_mapping": 1,
    "geometric": 1,
}
assert sum(BASE_COUNTS.values()) == TOTAL_TARGET
TARGET_COUNTS = BASE_COUNTS

CATEGORY_OVERRIDES = {
    "006": "Logic",
    "008": "Logic",
    "015": "Filling",
    "019": "Complex",
    "022": "Complex"
}


def main():
    root = Path(".")
    cat_json = Path("viz/categories/task_categories.json")
    if not cat_json.exists():
        cat_json = root / "viz/categories/task_categories.json"
    with open(cat_json, 'r') as f:
        data = json.load(f)
    categories = data["categories"]
    
    selected = []
    for cat, count in TARGET_COUNTS.items():
        tasks = sorted(categories.get(cat, []))
        if len(tasks) < count:
            raise ValueError(f"Category {cat} has only {len(tasks)} tasks, need {count}")
        for task_id in tasks[:count]:
            selected.append({
                "task_id": str(task_id).zfill(3),
                "category": cat.replace('_', ' ').title()
            })
    
    # Sort by task id
    selected.sort(key=lambda x: int(x['task_id']))

    # Apply manual overrides (e.g., task006 -> Logic)
    for row in selected:
        if row['task_id'] in CATEGORY_OVERRIDES:
            row['category'] = CATEGORY_OVERRIDES[row['task_id']]
    
    # Output paths
    dataset_dir = Path("viz/datasets/small_20")
    tasks_dir = dataset_dir / "tasks"
    dataset_dir.mkdir(parents=True, exist_ok=True)
    tasks_dir.mkdir(parents=True, exist_ok=True)
    
    # Write JSON
    json_path = dataset_dir / "task_subset_20.json"
    with open(json_path, 'w') as f:
        json.dump(selected, f, indent=2)
    
    # Write CSV
    csv_path = dataset_dir / "task_subset_20.csv"
    with open(csv_path, 'w') as f:
        f.write("task_id,category\n")
        for row in selected:
            f.write(f"{row['task_id']},{row['category']}\n")
    
    # Copy task files
    source_dir = root / "google-code-golf-2025"
    for row in selected:
        task_file = source_dir / f"task{row['task_id']}.json"
        if task_file.exists():
            shutil.copy(task_file, tasks_dir / task_file.name)
        else:
            print(f"Warning: {task_file} not found")
    
    # Summary
    print("Created small dataset with 20 tasks:")
    for row in selected:
        print(f"  task{row['task_id']} -> {row['category']}")
    print(f"\nFiles:\n  {json_path}\n  {csv_path}\n  {tasks_dir}/taskXXX.json")

if __name__ == "__main__":
    main()
