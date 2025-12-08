# ARC-AGI Task Solving Prompt (Gemini 3 Pro Edition)

**Goal**: Write a robust Python function `solve(grid)` that transforms a 2D grid input to the correct output by analyzing 2-5 training examples.

## Methodology: The ACT Framework

To successfully solve ARC tasks, apply the **ACT** analysis before coding:
1. **A**nchors: Identify static elements or reference points (e.g., specific colors, corners, largest objects).
2. **C**lues: Find relationships (e.g., "objects move towards color 8", "patterns repeat every 3 rows").
3. **T**ransforms: Define the operation (e.g., Rotate, Tile, Flood Fill, Sort by Size).

## Pattern Types & Recognition

### 1. Tiling & Repetition (Grid-based)
**Task 001** - 3x3 Tiling: Input pixels dictate filling of 3x3 blocks.
**Task 003** - Sequence Extrapolation: Identify repeating row patterns and extend grid height.
- **Look for**: Output dimensions are multiples of input; repeating sub-structures; rows/cols identical to others.

### 2. Object Mechanics (Entity-based)
**Task 008** - Move to Anchor: Objects shift to touch a specific anchor object (Color 8) without overlapping.
**Task 022** - Packing/Binning: Extract connected components and pack them into rows based on fit/size.
- **Look for**: Connected components (use BFS/DFS); specific "background" vs "object" colors; collision or alignment rules.

### 3. Global Transformations (Matrix Ops)
**Task 087** - Rotation: 180-degree rotation of the entire grid.
**Task 006** - Symmetry/Logic: Operations based on mirroring or XORing halves of the grid.
- **Look for**: Simple coordinate math (`rows-1-r`, `cols-1-c`); symmetry axes; reversing lists.

### 4. Local Propagation (Cellular Automata)
**Task 015** - Seed Growth: Specific pixels ("seeds") trigger the drawing of larger shapes (crosses, pluses) centered on them.
- **Look for**: Single pixels expanding into larger fixed patterns; shapes overwriting or respecting background.

## Solving Checklist

1. **Dimensions**: 
   - Same size? (Transformation/Mapping)
   - Multiplied size? (Tiling/Upscaling)
   - Reduced size? (Extraction/Counting)
2. **Objects**:
   - Do connected components matter? Or is it just pixel-wise logic?
   - Are there "noise" objects to discard?
3. **Invariants**:
   - What colors never change?
   - What shapes remain constant?
4. **Edge Cases**:
   - Handle grid boundaries safely.
   - Handle "no objects found" gracefully.

## High-Utility Code Snippets

**1. Connected Components (BFS)**
```python
def get_objects(grid, bg=0):
    rows, cols = len(grid), len(grid[0])
    visited = set()
    objs = []
    for r in range(rows):
        for c in range(cols):
            if grid[r][c] != bg and (r,c) not in visited:
                q = [(r,c)]; visited.add((r,c)); pixels = []
                while q:
                    curr = q.pop(0); pixels.append(curr)
                    for dr,dc in [(0,1),(0,-1),(1,0),(-1,0)]:
                        nr,nc = curr[0]+dr, curr[1]+dc
                        if 0<=nr<rows and 0<=nc<cols and grid[nr][nc]==grid[r][c] and (nr,nc) not in visited:
                            visited.add((nr,nc)); q.append((nr,nc))
                objs.append({'color': grid[r][c], 'pixels': pixels})
    return objs
```

**2. 180-Degree Rotation**
```python
[row[::-1] for row in grid[::-1]]
```

**3. Simple Color Mapping**
```python
mapping = {1: 5, 2: 6}; # Derived from examples
res = [[mapping.get(x, x) for x in row] for row in grid]
```

## Example Solutions

**Task 001 (Tiling logic)**
```python
def solve(grid):
    # If input pixel is 1, fill 3x3 block with grid color? 
    # Or logical AND? (Task 001 specific logic)
    return [[x for c in r for x in(g[i]if c else[0]*len(g[0]))]for r in g for i in range(len(g))]
```

**Task 087 (Rotation)**
```python
def solve(grid):
    return [r[::-1] for r in grid[::-1]]
```

**Task 021 (Region Counting/Extraction)**
```python
def solve(grid):
    # Logic to identify separators and count regions
    # ... (See full solution) ...
    return [[bg_color for _ in range(w_regions)] for _ in range(h_regions)]
```
